"""Public entry point: Sheath / solve() returning a Result."""

from __future__ import annotations

import asyncio
import dataclasses
import inspect
import os
import weakref
from contextlib import aclosing, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable

from .config import SheathConfig
from .publish import OnPublish
from .status import StatusEvent
from .behaviors import Behaviors
from .prompts import PromptOverrides
from .screen import ContentScreen, check_screen
from .screen_judge import NO_CLIENT, JudgeScreen
from .session import check_behavior_types
from .subagents import SpawnPolicy, SubagentSpec
from .trust import ToolTrust, TrustRule

if TYPE_CHECKING:
    from .conversation import Conversation
    from .profiles import Profile

_StatusSink = Callable[[StatusEvent], None]


@dataclass
class Result:
    final_text: str
    handles: dict[str, Any]
    files: list[str]
    session_dir: Path
    error: str | None = None
    # Tool results rejected during this turn, sub-agents' included. The run may still have
    # succeeded: the model was told and could try again.
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ToolFactory:
    """A deferred tool: ``build()`` is called once per conversation.

    Marked explicitly rather than detected, because a plain python tool is itself a
    callable -- sniffing would silently misclassify a user's zero-argument tool as a
    factory and call it at setup time.
    """
    build: Callable[[], Any]


def tool_factory(build: Callable[[], Any]) -> ToolFactory:
    """Wrap a zero-argument callable so each conversation gets its own tool instance.

    Use this for anything stateful or connected -- an MCP server above all. A single live
    MCPTool shared across conversations is owned and closed by whichever session finishes
    first, which is both a lifecycle bug and a cross-conversation leak.
    """
    if not callable(build):
        raise TypeError(f"tool_factory expects a zero-argument callable, got {type(build)!r}")
    return ToolFactory(build)


def expand_tools(tools: list | None) -> list:
    """Resolve ToolFactory entries into fresh instances; pass everything else through."""
    return [t.build() if isinstance(t, ToolFactory) else t for t in (tools or [])]


def _dotenv_value(name: str) -> str | None:
    """Read one value from ./.env without touching os.environ."""
    from ._dotenv import dotenv_values

    return dotenv_values().get(name)


def _default_openai_client(model: str) -> Any:
    """The built-in OpenAI client for ``model``. It reads ``./.env`` when that file exists
    (``OpenAIChatClient`` raises for a missing file it is given); otherwise only the
    environment."""
    from agent_framework.openai import OpenAIChatClient

    if Path(".env").is_file():
        return OpenAIChatClient(model=model, env_file_path=".env")
    return OpenAIChatClient(model=model)


def _merge_agent_kwargs(base: Mapping[str, Any], override: Mapping[str, Any] | None
                        ) -> dict[str, Any]:
    """``override`` wins key by key; ``default_options`` merge one level down."""
    merged = {**base, **(override or {})}
    options = {**(base.get("default_options") or {}),
               **((override or {}).get("default_options") or {})}
    if options:
        merged["default_options"] = options
    return merged


class Sheath:
    """Reusable sheath: builds a Session per run via the composable create_agent path."""

    def __init__(self, config: SheathConfig | None = None, client: Any | None = None,
                 *, tools: list | None = None,
                 bundles: tuple[str, ...] = ("code", "files", "web"),
                 on_status: _StatusSink | None = None,
                 agent_instructions: str | None = None,
                 on_publish: OnPublish | None = None,
                 agent_kwargs: dict[str, Any] | None = None,
                 subagents: Mapping[str, SubagentSpec] | None = None,
                 spawn: SpawnPolicy | None = None,
                 behaviors: Behaviors | None = None,
                 prompt_overrides: PromptOverrides | None = None,
                 client_factory: Callable[[str], Any] | None = None,
                 subagent_middleware: Callable[[str], Any] | None = None,
                 transcript_redact: Callable[[str], str] | None = None,
                 trust_rules: Mapping[str | tuple[str, str], TrustRule] | None = None,
                 screen: ContentScreen | None = None) -> None:
        """``transcript_redact`` is applied to every string the session transcript records,
        after sheath's own redaction (``SheathConfig.transcript``). ``trust_rules`` decide per
        call whether a tool's result is trusted, and ``screen`` scans what is not
        (``SheathConfig.screen``): see ``Session.create``. A ``JudgeScreen`` without a client gets
        one from ``client_factory``, or the built-in OpenAI client if ``client`` is not given."""
        check_behavior_types(behaviors, prompt_overrides)
        if transcript_redact is not None and not callable(transcript_redact):
            raise TypeError("transcript_redact must be a function that takes and returns a string")
        ToolTrust(rules={} if trust_rules is None else trust_rules)   # raises if one is invalid
        if screen is not None:
            check_screen(screen)
        cfg = config or SheathConfig()
        if cfg.search.api_key is None:
            key = os.environ.get("TAVILY_API_KEY") or _dotenv_value("TAVILY_API_KEY")
            if key:
                # A copy: constructing a Sheath must not rewrite the caller's config, and
                # must not export a .env file into this process's environment.
                cfg = dataclasses.replace(
                    cfg, search=dataclasses.replace(cfg.search, api_key=key))
        self.config = cfg
        self._agent_instructions = agent_instructions
        self._on_publish = on_publish
        self._agent_kwargs = dict(agent_kwargs or {})
        self._subagents = None if subagents is None else dict(subagents)
        self._spawn = spawn
        self._behaviors = behaviors
        self._prompt_overrides = prompt_overrides
        self._client_factory = client_factory
        self._subagent_middleware = subagent_middleware
        self._client = client
        self._tools = tools or []
        self._bundles = bundles
        self._on_status = on_status
        self._manager = None
        self._lock_check: Any = None   # a LockCheck when built by from_profile
        # A profile-built Sheath's redaction of the secrets its MCP servers declare, applied
        # to a run's error text (Result.error).
        self._redact: Callable[[str], str] | None = None
        self._transcript_redact = transcript_redact
        self._trust_rules = trust_rules
        self._screen = screen
        # The judge with a client made here, for each event loop.
        self._judges: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, JudgeScreen] = (
            weakref.WeakKeyDictionary())
        # The secrets a profile declares, read anew for each conversation: kept out of transcripts.
        self._secrets: Callable[[], Iterable[str]] = tuple

    def _make_client(self):
        if self._client is not None:
            return self._client
        return _default_openai_client(self.config.model)

    def _subagent_client_factory(self) -> Callable[[str], Any] | None:
        """The caller's factory; else, with no injected client, one building OpenAI clients."""
        if self._client_factory is not None:
            return self._client_factory
        if self._client is not None:
            return None

        return _default_openai_client

    def _session_screen(self) -> ContentScreen | None:
        """The screen for a new session. A judge without a client gets one, made once for each
        event loop: the client's open connections cannot be used in another. ``ValueError`` if it
        cannot have one."""
        judge = self._screen
        if not isinstance(judge, JudgeScreen) or not self.config.screen.enabled:
            return judge
        if judge.client is None:
            loop = asyncio.get_running_loop()
            made = self._judges.get(loop)
            if made is None:
                factory = self._subagent_client_factory()
                if judge.model is None:
                    raise ValueError("the JudgeScreen has no model: name a small one, "
                                     "JudgeScreen(model=...)")
                if factory is None:
                    raise ValueError(NO_CLIENT)
                made = judge.with_client(factory(judge.model))
                # An open connection refers to its loop, so weak keys alone may keep both.
                for old in [ref() for ref in self._judges.keyrefs()]:
                    if old is not None and old.is_closed():
                        self._judges.pop(old, None)
                self._judges[loop] = made
            judge = made
        if judge.client is self._client:
            raise ValueError("the JudgeScreen has the agent's own client: give it another one, "
                             "or have client_factory return a new client for each call")
        return judge

    def _merged_agent_kwargs(self, override: dict[str, Any] | None) -> dict[str, Any]:
        """Per-call ``agent_kwargs`` win key by key; ``default_options`` merge one level down."""
        return _merge_agent_kwargs(self._agent_kwargs, override)

    @classmethod
    def from_profile(cls, profile: Profile | str | os.PathLike, *,
                     root_dir: str | os.PathLike | None = None, _lock_check: bool = True,
                     _lock_folder: str | None = None, _lock_warn: bool = True,
                     _observe: Callable[[str], list] | None = None, **kwargs: Any) -> Sheath:
        """Build a Sheath from a profile folder (loaded with ``load_profile``) or a loaded
        ``Profile``. This imports the references to code that the profile names.

        ``root_dir`` sets ``config.root_dir``. Any ``Sheath(...)`` keyword in ``kwargs``
        replaces the profile's value (the profile's is then never built), except
        ``agent_kwargs``, which merges over the profile's key by key (``default_options`` one
        level down). ``client_factory=`` without ``client=`` replaces only the factory (used
        for sub-agents); the main client is still built from the profile's ``[model]``,
        just as ``Sheath`` keeps the two apart. A keyword whose ``Sheath`` default is ``None``
        (``client=None``, ``client_factory=None``, ``config=None``, ...) counts as not given:
        ``None`` means "the default", and a profile's default is its own value. Raises
        ``ProfileError`` for a profile that cannot be loaded or built.

        ``tools=`` given here replaces the profile's tools and MCP servers, and with them what
        ``sheath.toml`` trusts of these and its trust rules: a tool given here is not trusted for
        having the same name. Say what you trust with ``config=`` (``ScreenConfig``) and
        ``trust_rules=``. Tools given for one call or conversation (``solve(tools=)``,
        ``aopen(tools=)``) join the profile's instead, and its trust goes by name: one with a
        name that the profile trusts, or has a rule for, is trusted or judged like its own.

        Profile tools are trusted host code: every reference is imported in this process, and
        any callable it names becomes a tool the model can call, running outside the sandbox.
        Build only from profiles whose code you would run yourself.

        Each conversation is checked against the profile's ``sheath.lock`` (see
        ``sheath.lock_runtime``): drift is reported once per conversation as a
        ``SheathDriftWarning`` and a status event (``tool="sheath"``), and the run goes on.
        A host that escalates the warning to an error (``warnings.simplefilter("error",
        SheathDriftWarning)``) aborts the run instead: drift of the top agent raises before its
        request reaches the model; drift of a sub-agent stops that sub-agent unsent and is
        raised once the turn ends. The keywords given here, and a call's own overrides, are
        not locked and never drift: they are named in a ``not locked: ...`` line and what they
        replace is left out of the comparison. ``_lock_check=False`` (the lock capture's) turns the check off;
        ``_lock_folder`` is the folder as the reports name it (default: as given);
        ``_lock_warn=False`` (the profile test runner's) gives drift as the status event only,
        never as a ``SheathDriftWarning``, so no warnings filter can make it abort the run.

        ``_observe`` (the profile test runner's tool recorder) is called with each agent's path
        (``""`` for the top agent) and returns middleware that only watches. The top agent's
        is added after any host ``middleware``, and each sub-agent's after the host's own
        ``subagent_middleware``, which it wraps. It is not a host keyword: the lock check never
        names it, and it turns no comparison off. The top agent's is built once per ``Sheath``
        and shared by its conversations.
        """
        unknown = sorted(set(kwargs) - _INIT_KEYWORDS)
        if unknown:
            raise TypeError(f"Sheath.from_profile() got unexpected keyword arguments: "
                            f"{', '.join(unknown)}")
        kwargs = {k: v for k, v in kwargs.items()
                  if not (v is None and k in _NONE_DEFAULT_KEYWORDS)}
        from .lock_capture import profile_secrets
        from .profile_build import _build
        from .profiles import Profile, load_profile

        folder = _lock_folder
        if not isinstance(profile, Profile):
            folder = folder or os.fspath(profile)
            profile = load_profile(profile)
        built = _build(profile, skip=frozenset(kwargs) - {"agent_kwargs"},
                       config=kwargs.get("config"))
        check = None
        if _lock_check:
            from .lock_runtime import LockCheck

            check = LockCheck(profile, folder or str(profile.root), kwargs, warn=_lock_warn)
            built = check.tag(built)
        merged = {**built, **kwargs}
        agent_kwargs = _merge_agent_kwargs(built.get("agent_kwargs") or {},
                                           kwargs.get("agent_kwargs"))
        if agent_kwargs or "agent_kwargs" in kwargs:
            merged["agent_kwargs"] = agent_kwargs
        if root_dir is not None:
            merged["config"] = dataclasses.replace(merged.get("config") or SheathConfig(),
                                                   root_dir=Path(root_dir))
        if _observe is not None:
            merged = _observed(merged, _observe)
        sheath = cls(**merged)
        sheath._lock_check = check
        sheath._redact = _declared_redactor(profile)
        sheath._secrets = lambda: profile_secrets(profile)
        return sheath

    def _sessions(self):
        if self._manager is None:
            from .manager import SessionManager
            self._manager = SessionManager(self, idle_ttl_s=self.config.idle_ttl_s)
        return self._manager

    async def aopen(self, session_id: str | None = None, *,
                    tools: list | None = None,
                    agent_instructions: str | None = None,
                    on_publish: OnPublish | None = None,
                    agent_kwargs: dict[str, Any] | None = None,
                    subagents: Mapping[str, SubagentSpec] | None = None,
                    spawn: SpawnPolicy | None = None,
                    behaviors: Behaviors | None = None,
                    prompt_overrides: PromptOverrides | None = None,
                    keep: bool | None = None) -> Conversation:
        """Open (or resume) a persistent continuous Conversation by id.

        Lazy manager init is single-event-loop safe (the None-check/assign has no ``await``); it is
        not safe to first-touch ``aopen`` from multiple OS threads — drive continuous sessions from
        one loop, the v1 contract for both AG-UI and the async terminal loop.

        ``agent_instructions``, ``on_publish``, ``agent_kwargs`` and ``subagents`` (``{}`` means
        none), ``spawn``, ``behaviors`` and ``prompt_overrides`` override the Sheath-level
        defaults for this conversation. ``keep`` overrides
        ``SheathConfig.keep_conversation_workspaces``: when true, closing the conversation (or its
        idle expiry) releases it but leaves its workspace directory on disk.
        """
        check_behavior_types(behaviors, prompt_overrides)
        return await self._sessions().aopen(session_id, tools=tools,
                                            agent_instructions=agent_instructions,
                                            on_publish=on_publish, agent_kwargs=agent_kwargs,
                                            subagents=subagents, spawn=spawn,
                                            behaviors=behaviors,
                                            prompt_overrides=prompt_overrides, keep=keep)

    async def aclose_sessions(self) -> None:
        """Close every live continuous Conversation (host shutdown)."""
        if self._manager is not None:
            await self._manager.aclose()

    async def sweep_sessions(self) -> None:
        """Reap idle continuous Conversations past their TTL."""
        if self._manager is not None:
            await self._manager.sweep()

    async def asolve(self, problem: str, tools: list | None = None, *,
                     on_status: _StatusSink | None = None, keep: bool = False,
                     agent_instructions: str | None = None,
                     agent_kwargs: dict[str, Any] | None = None,
                     subagents: Mapping[str, SubagentSpec] | None = None,
                     spawn: SpawnPolicy | None = None,
                     behaviors: Behaviors | None = None,
                     prompt_overrides: PromptOverrides | None = None) -> Result:
        """Run one ephemeral one-shot: open a Conversation, ask, reap the workspace (unless ``keep``,
        or ``config.root_dir`` was there before the run: such a folder is never deleted).

        The one-shot uses ``config.root_dir`` verbatim. With ``root_dir=None`` each call gets its own
        auto-allocated dir, so parallel ``solve``/``asolve`` calls are isolated. With a **pinned**
        ``root_dir`` they share that dir — and since the one that made it reaps it on completion, concurrent
        one-shots on the same pinned root are unsafe (the first to finish deletes it mid-run). For
        concurrent one-shots either leave ``root_dir`` unset or use a separate Sheath per call.
        """
        from .conversation import Conversation

        check_behavior_types(behaviors, prompt_overrides)
        sink = on_status if on_status is not None else self._on_status
        check = self._lock_check
        with check.scope() if check is not None else nullcontext() as scope:
            conv = await Conversation.acreate(**self._oneshot_kwargs(
                tools, keep=keep, agent_instructions=agent_instructions,
                agent_kwargs=agent_kwargs, subagents=subagents, spawn=spawn,
                behaviors=behaviors, prompt_overrides=prompt_overrides))
        if conv.session.root_pre_existing:
            conv.reap_on_close = False   # the caller's folder, with whatever was in it
        conv.redact = self._redact
        if sink is not None:
            conv.session.subscribe(sink)
        if check is not None:
            check.attach(conv, scope, _given(
                tools=tools, agent_instructions=agent_instructions, agent_kwargs=agent_kwargs,
                subagents=subagents, spawn=spawn, behaviors=behaviors,
                prompt_overrides=prompt_overrides))
        try:
            return await conv.aask(problem)
        finally:
            await conv.aclose()

    def _oneshot_kwargs(self, tools: list | None = None, *, keep: bool = False,
                        agent_instructions: str | None = None,
                        agent_kwargs: dict[str, Any] | None = None,
                        subagents: Mapping[str, SubagentSpec] | None = None,
                        spawn: SpawnPolicy | None = None,
                        behaviors: Behaviors | None = None,
                        prompt_overrides: PromptOverrides | None = None) -> dict[str, Any]:
        """The ``Conversation.acreate`` keywords of a one-shot: per-call values over this
        Sheath's. Builds the client and expands tool factories (an MCP server is built, not
        connected). Shared by ``asolve`` and the lock capture, so both build the same agent."""
        return dict(
            id="oneshot", config=self.config, client=self._make_client(),
            tools=expand_tools(self._tools) + expand_tools(tools),
            bundles=self._bundles, reap_on_close=not keep,
            agent_instructions=(agent_instructions if agent_instructions is not None
                                else self._agent_instructions),
            on_publish=self._on_publish,
            agent_kwargs=self._merged_agent_kwargs(agent_kwargs),
            subagents=subagents if subagents is not None else self._subagents,
            spawn=spawn if spawn is not None else self._spawn,
            behaviors=behaviors if behaviors is not None else self._behaviors,
            prompt_overrides=(prompt_overrides if prompt_overrides is not None
                              else self._prompt_overrides),
            client_factory=self._subagent_client_factory(),
            subagent_middleware=self._subagent_middleware,
            secrets=self._secrets(), transcript_redact=self._transcript_redact,
            trust_rules=self._trust_rules, screen=self._session_screen())

    async def agui_stream(self, input_data: dict, *, tools: list | None = None,
                          **agui_kwargs: Any) -> AsyncIterator[Any]:
        """Yield AG-UI events for one request, reusing a persistent workspace per ``threadId``.

        The workspace (handles, sandbox files) persists across turns; conversation history stays
        with the official AG-UI wrapper (CopilotKit replays ``messages``). The thread's workspace
        is reaped only by ``close``/TTL, never at end-of-request. Requires the ``agui`` extra.

        For a ``Sheath`` built with ``from_profile``, lock drift a host escalated to an error
        arrives as a ``SheathDriftWarning`` raised out of this stream (not a ``RUN_ERROR``
        event), on that request and on every later one of the thread.
        """
        thread_id = input_data.get("threadId") or input_data.get("thread_id")
        if not thread_id:
            # The threadId IS the persistence key; without it aopen(None) would mint a fresh,
            # unreachable Conversation per request (an unbounded leak). Fail loud instead.
            raise ValueError("agui_stream requires input_data['threadId']")
        conv = await self._sessions().aopen(thread_id, tools=tools)
        # The conversation serializes turns and stamps activity; see Conversation.astream_agui.
        async with aclosing(conv.astream_agui(input_data, **agui_kwargs)) as events:
            async for event in events:
                yield event

    def solve(self, problem: str, tools: list | None = None, *,
              on_status: _StatusSink | None = None, keep: bool = False,
              agent_instructions: str | None = None,
              agent_kwargs: dict[str, Any] | None = None,
              subagents: Mapping[str, SubagentSpec] | None = None,
              spawn: SpawnPolicy | None = None,
              behaviors: Behaviors | None = None,
              prompt_overrides: PromptOverrides | None = None) -> Result:
        return asyncio.run(self.asolve(problem, tools=tools, on_status=on_status, keep=keep,
                                       agent_instructions=agent_instructions,
                                       agent_kwargs=agent_kwargs, subagents=subagents,
                                       spawn=spawn, behaviors=behaviors,
                                       prompt_overrides=prompt_overrides))


def _declared_redactor(profile: Profile) -> Callable[[str], str] | None:
    """``text`` with every secret ``profile``'s MCP servers declare redacted; ``None`` for a
    profile that declares none."""
    from .lock_capture import declared_servers, redact_declared

    servers = declared_servers(profile)
    if not servers:
        return None
    return lambda text: redact_declared(text, servers)


def _observed(merged: dict[str, Any], observe: Callable[[str], list]) -> dict[str, Any]:
    """``merged`` (``Sheath`` keywords) with ``observe``'s middleware added: the top agent's
    after its ``agent_kwargs`` middleware, and each sub-agent's after the host's
    ``subagent_middleware`` (wrapped, so the host's still runs)."""
    from .delegation import middleware_for

    host = merged.get("subagent_middleware")

    def subagent_middleware(path: str) -> list:
        return [*middleware_for(host, path), *observe(path)]

    out = dict(merged)
    out["subagent_middleware"] = subagent_middleware
    agent_kwargs = dict(out.get("agent_kwargs") or {})
    own = agent_kwargs.get("middleware")
    own = [] if own is None else list(own) if isinstance(own, (list, tuple)) else [own]
    agent_kwargs["middleware"] = [*own, *observe("")]
    out["agent_kwargs"] = agent_kwargs
    return out


def _given(**kwargs: Any) -> dict[str, Any]:
    """The keywords a caller gave (``None`` is "not given")."""
    return {k: v for k, v in kwargs.items() if v is not None}


_INIT_KEYWORDS = frozenset(inspect.signature(Sheath.__init__).parameters) - {"self"}
# The keywords for which ``Sheath(...)`` reads ``None`` as "use the default".
_NONE_DEFAULT_KEYWORDS = frozenset(
    name for name, param in inspect.signature(Sheath.__init__).parameters.items()
    if name != "self" and param.default is None)


def solve(problem: str, *, tools: list | None = None,
          config: SheathConfig | None = None, client: Any | None = None,
          on_status: _StatusSink | None = None, keep: bool = False,
          agent_instructions: str | None = None,
          subagents: Mapping[str, SubagentSpec] | None = None,
          spawn: SpawnPolicy | None = None,
          behaviors: Behaviors | None = None,
          prompt_overrides: PromptOverrides | None = None,
          client_factory: Callable[[str], Any] | None = None,
          subagent_middleware: Callable[[str], Any] | None = None,
          trust_rules: Mapping[str | tuple[str, str], TrustRule] | None = None,
          screen: ContentScreen | None = None) -> Result:
    """One-shot convenience: build a Sheath and solve a single problem (ephemeral unless keep)."""
    return Sheath(config, client=client, tools=tools, on_status=on_status,
                  agent_instructions=agent_instructions,
                  subagents=subagents, spawn=spawn, behaviors=behaviors,
                  prompt_overrides=prompt_overrides, client_factory=client_factory,
                  subagent_middleware=subagent_middleware, trust_rules=trust_rules,
                  screen=screen).solve(problem, keep=keep)


# --- the profile lock -------------------------------------------------------------------------

if TYPE_CHECKING:
    from .lock import DriftReport, Lock, LockError


def _load(path: Profile | str | os.PathLike) -> tuple[Profile, str]:
    """The profile at ``path`` (or ``path`` itself, loaded) and the folder as messages name it."""
    from .profiles import Profile, load_profile

    if isinstance(path, Profile):
        return path, str(path.root)
    return load_profile(path), os.fspath(path)


def _missing_lock_error(folder: str) -> LockError:
    """The ``LockError`` for a profile folder with no ``sheath.lock``."""
    from .lock import LOCK_FILE, LockError

    return LockError(f"no {LOCK_FILE} in {folder}; run sheath lock {folder} to create it")


def lock_profile(path: Profile | str | os.PathLike, *, probe: bool = False) -> Lock:
    """Capture the profile folder at ``path`` (or a loaded ``Profile``) in full and write its
    ``sheath.lock``; return the lock written. The capture builds the agents with recording
    clients and connects the MCP servers to list their tools; no model is called. With
    ``probe=True``, one minimal call per configured model records the model ids it answers as
    (``snapshots``): the only path that calls a model. Without it, the previous lock's
    snapshots are kept for each model still configured (none if it cannot be read).

    Raises ``ProfileError`` for a profile that cannot be loaded or built, and ``LockError``
    (naming the server) when an MCP server cannot be connected; nothing is written then."""
    from .lock import LockError, read_lock, write_lock
    from .lock_capture import capture_full, probe_models

    profile, _ = _load(path)
    kept: dict[str, str] = {}
    if not probe:
        try:
            previous = read_lock(profile.root)
        except LockError:
            previous = None
        kept = _kept_snapshots(profile, previous)

    async def capture() -> Lock:
        lock = await capture_full(profile)
        snapshots = await probe_models(profile) if probe else kept
        return dataclasses.replace(lock, snapshots=snapshots)

    lock = asyncio.run(capture())
    write_lock(profile.root, lock)
    return lock


def check_profile(path: Profile | str | os.PathLike, *, static: bool = False) -> DriftReport:
    """Compare the profile folder at ``path`` (or a loaded ``Profile``) with its
    ``sheath.lock``, writing nothing. The full check builds the agents as ``lock_profile``
    does (no model call); an MCP server that cannot be connected is left out of both sides
    and listed in ``not_checked`` (its declaration is still compared). With ``static=True``
    only what the files say is compared: nothing is imported, started or connected.

    Raises ``LockError`` when there is no lock, or it cannot be read; ``ProfileError`` for a
    profile that cannot be loaded or built."""
    from .lock import compare, read_lock
    from .lock_capture import capture_reachable, capture_static

    profile, folder = _load(path)
    locked = read_lock(profile.root)
    if locked is None:
        raise _missing_lock_error(folder)
    if static:
        return compare(locked, capture_static(profile), static=True)
    current, unreachable = asyncio.run(capture_reachable(profile))
    report = compare(_without_servers(locked, unreachable), current)
    return dataclasses.replace(report, notices=current.notices,
                               not_checked=tuple(f'MCP server "{n}"' for n in unreachable))


def diff_profile(path: Profile | str | os.PathLike) -> str:
    """A unified diff of the profile folder's ``sheath.lock`` against what ``sheath lock``
    would write now (a fresh full capture, with the snapshots it keeps; ``""`` when they
    match); writes nothing, calls no model. Raises ``LockError`` when there is no lock, it
    cannot be read, or an MCP server cannot be connected; ``ProfileError`` for a profile that
    cannot be loaded or built."""
    from .lock import diff, read_lock
    from .lock_capture import capture_full

    profile, folder = _load(path)
    locked = read_lock(profile.root)
    if locked is None:
        raise _missing_lock_error(folder)
    current = asyncio.run(capture_full(profile))
    current = dataclasses.replace(current, snapshots=_kept_snapshots(profile, locked))
    return diff(locked, current)


def _kept_snapshots(profile: Profile, previous: Lock | None) -> dict[str, str]:
    """The snapshots a re-lock without ``--probe`` keeps from ``previous``: those of each
    model the profile still configures."""
    if previous is None:
        return {}
    from .lock_capture import configured_models

    models = configured_models(profile)
    return {m: s for m, s in previous.snapshots.items() if m in models}


def _without_servers(lock: Lock, names: tuple[str, ...]) -> Lock:
    """``lock`` without the tools and ``[[mcp]]`` entries of the MCP servers ``names``."""
    if not names:
        return lock
    sources = {f"mcp:{n}" for n in names}
    agents = tuple(dataclasses.replace(a, tools=tuple(t for t in a.tools
                                                      if t.source not in sources))
                   for a in lock.agents)
    return dataclasses.replace(lock, agents=agents,
                               mcp=tuple(m for m in lock.mcp if m.name not in names))
