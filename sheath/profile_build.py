"""Turn a loaded ``Profile`` into the keyword arguments of ``Sheath``.

This is the only place a profile's code runs: the references to tools, trust rules, a classifier
and a client factory that it names are imported here, and nothing else. MCP servers become
``tool_factory`` builds, so each conversation gets its own server. Their ``{ env = "NAME" }``
values, and the model's ``api_key``, are read only when a server or client is built (from
``os.environ``, then ``./.env``, which is never exported). No ``ProfileError`` raised here
contains a resolved value.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import sys
from collections.abc import Collection, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

from .api import ToolFactory, tool_factory
from .config import SheathConfig
from .paths import PathEscapesRootError, safe_path
from .profile_overrides import drops_screen_text, screen_text_dropped
from .profile_roles import RoleSpec
from .profile_tables import Problem, _join
from .profile_tools import EnvRef, McpSpec
from .profiles import PROFILE_FILE, ModelSpec, Profile, ProfileError
from .prompts import PromptOverrides
from .screen import ScreenUnavailable, check_screen, default_screen
from .screen_judge import JudgeScreen
from .subagents import SubagentSpec
from .trust import ToolTrust, TrustRule

_PACKAGE_PREFIX = "_sheath_profile_"


def build_sheath_kwargs(profile: Profile) -> dict[str, Any]:
    """The keyword arguments for ``Sheath(...)`` that ``profile`` describes. Imports the
    references the profile names; raises ``ProfileError`` when one fails, or when the content
    screen is on and there is nothing to scan with."""
    return _build(profile, skip=frozenset())


def _build(profile: Profile, *, skip: Collection[str],
           config: SheathConfig | None = None) -> dict[str, Any]:
    """``build_sheath_kwargs``, leaving out (and so never importing or calling) the keywords in
    ``skip``, which the caller supplies itself. ``config`` is the one it supplies, if it does: it
    then says whether the content screen is on."""
    if "tools" in skip:     # what the profile trusts is of its own tools, not of the caller's
        profile = dataclasses.replace(profile, mcp={}, trusted=(), trust_rules={})
    screened = (config or profile.config).screen.enabled
    if screened:    # the loader has looked only if the file itself turns the screen on
        _check_screen_text(profile, skip)
    screen = profile.screen_config()
    kwargs: dict[str, Any] = {
        "config": (profile.config if screen == profile.config.screen
                   else dataclasses.replace(profile.config, screen=screen)),
        "bundles": profile.bundles,
        "agent_instructions": profile.agent_instructions,
        "behaviors": profile.behaviors,
        "prompt_overrides": profile.prompt_overrides,
        "spawn": profile.spawn,
    }
    if "tools" not in skip:
        kwargs["tools"] = _tools(profile.root, profile.tools, profile.mcp, file=PROFILE_FILE)
    if profile.subagents and "subagents" not in skip:
        kwargs["subagents"] = {name: _subagent(profile.root, name, role)
                               for name, role in profile.subagents.items()}
    if "trust_rules" not in skip:
        rules = _trust_rules(profile.root, profile.trust_rules, profile.mcp, file=PROFILE_FILE)
        if rules:
            kwargs["trust_rules"] = rules
    if "screen" not in skip and screened:
        named = profile.judge_model is not None or profile.classifier is not None
        if named or config is None:     # else the session finds the default for the host's config
            kwargs["screen"] = _screen(profile)
    if profile.model.store:
        kwargs["agent_kwargs"] = {"default_options": {"store": True}}
    factory = None if "client_factory" in skip and "client" in skip else _client_factory(
        profile.root, profile.model)
    if factory is not None:
        if "client_factory" not in skip:
            kwargs["client_factory"] = factory
        if "client" not in skip:
            kwargs["client"] = _first_client(factory, profile.model)
    return {k: v for k, v in kwargs.items() if k not in skip}


def _first_client(factory: Callable[[str], Any], model: ModelSpec) -> Any:
    """``factory(model.name)``; an error from a user's factory becomes a ``ProfileError``
    (the built-in factories raise their own, with no key in them)."""
    try:
        return factory(model.name)
    except ProfileError:
        raise
    except (Exception, SystemExit) as e:
        raise ProfileError([Problem(
            PROFILE_FILE, "model.client_factory",
            f"{json.dumps(model.client_factory)} failed to build a client: "
            f"{type(e).__name__}: {e}",
            "fix the factory, or check the environment it reads.")]) from e


# --- tools ------------------------------------------------------------------------------------

def _tools(root: Path, refs: tuple[str, ...], servers: Mapping[str, McpSpec], *,
           file: str) -> list[Any]:
    tools = [_import_tool(root, ref, file=file, key=f"tools.python[{i}]")
             for i, ref in enumerate(refs)]
    tools += [_mcp_factory(spec, file=file) for spec in servers.values()]
    return tools


def _subagent(root: Path, name: str, role: RoleSpec) -> SubagentSpec:
    return SubagentSpec(
        description=role.description, instructions=role.instructions, bundles=role.bundles,
        tools=tuple(_tools(root, role.tools, role.mcp, file=f"agents/{name}.toml")),
        model=role.model, max_round_trips=role.max_round_trips, timeout_s=role.timeout_s,
        can_spawn=role.can_spawn,
        message_to=role.message_to, write_to=role.write_to, behaviors=role.behaviors,
        prompt_overrides=role.prompt_overrides,
        trust=_role_trust(root, role, file=f"agents/{name}.toml"))


# --- the content screen -----------------------------------------------------------------------

def _role_trust(root: Path, role: RoleSpec, *, file: str) -> ToolTrust | None:
    trust = ToolTrust(
        tools=role.trusted,
        mcp_tools={name: s.trusted_tools for name, s in role.mcp.items() if s.trusted_tools},
        rules=_trust_rules(root, role.trust_rules, role.mcp, file=file))
    return trust if trust != ToolTrust() else None


def _trust_rules(root: Path, refs: Mapping[str, str], servers: Mapping[str, McpSpec], *,
                 file: str) -> dict[str | tuple[str, str], TrustRule]:
    """One agent's rules: ``refs`` for its host tools, and each server's own."""
    rules: dict[str | tuple[str, str], TrustRule] = {
        tool: _import_rule(root, ref, file=file, key=_join("tools.trust_rules", tool))
        for tool, ref in refs.items()}
    for name, server in servers.items():
        base = _join(_join("mcp", name), "trust_rules")
        for tool, ref in server.trust_rules.items():
            rules[name, tool] = _import_rule(root, ref, file=file, key=_join(base, tool))
    return rules


def _import_rule(root: Path, ref: str, *, file: str, key: str) -> TrustRule:
    rule = _resolve(root, ref, file=file, key=key)
    if not callable(rule):
        raise ProfileError([Problem(
            file, key, f"{json.dumps(ref)} is a {type(rule).__name__}, not a function.",
            "name a function that takes a call's arguments as a dict and returns True if its "
            "result is trusted.")])
    return rule


def _check_screen_text(profile: Profile, skip: Collection[str]) -> None:
    """Refuse an override that takes out what the notices of the content screen mean."""
    def dropped(overrides: PromptOverrides | None) -> bool:
        return overrides is not None and drops_screen_text(overrides.fragments.get("screen"))

    key, own_file = "instructions.override.screen", "instructions/screen.md"
    problems = []
    if "prompt_overrides" not in skip and dropped(profile.prompt_overrides):
        problems.append(screen_text_dropped(own_file, "") if (profile.root / own_file).is_file()
                        else screen_text_dropped(PROFILE_FILE, key))
    if "subagents" not in skip:
        problems += [screen_text_dropped(f"agents/{name}.toml", key)
                     for name, role in profile.subagents.items()
                     if dropped(role.prompt_overrides)]
    if problems:
        raise ProfileError(problems)


def _screen(profile: Profile) -> Any:
    """What scans untrusted text: the model judge, the profile's own screen or the default."""
    if profile.judge_model is not None:
        return JudgeScreen(model=profile.judge_model)    # the Sheath gives it a client
    if profile.classifier is None:
        try:
            return default_screen()
        except ScreenUnavailable as e:
            raise ProfileError([Problem(
                PROFILE_FILE, "screen.enabled", str(e),
                "do that, or name a judge_model or a classifier in [screen].")]) from e
    return _own_screen(profile.root, profile.classifier, key="screen.classifier")


def _own_screen(root: Path, ref: str, *, key: str) -> Any:
    """The screen that ``ref`` names, or that the function it names returns: called here, once."""
    from .screen_local import LocalScreen, ScreenModel

    found, is_or_returned = _resolve(root, ref, file=PROFILE_FILE, key=key), "is"
    try:
        if inspect.isfunction(found):
            found, is_or_returned = _made_screen(found, ref, key=key), "returned"
        if isinstance(found, ScreenModel):
            return LocalScreen(found)
    except ScreenUnavailable as e:
        raise ProfileError([Problem(PROFILE_FILE, key, str(e), "do that, or name another "
                                    "classifier.")]) from e
    try:
        check_screen(found)
    except TypeError:
        what = ("a class" if isinstance(found, type) else "a function" if
                inspect.isroutine(found) else f"a {type(found).__name__}")
        raise ProfileError([Problem(
            PROFILE_FILE, key, f"{json.dumps(ref)} {is_or_returned} {what}, not a screen.",
            "name a ScreenModel, a screen itself (an object with a name, a string, and a "
            "screen(texts) method), or a function without arguments that returns one of "
            "these.")]) from None
    return found


def _made_screen(make: Callable[[], Any], ref: str, *, key: str) -> Any:
    """What ``make`` returns. Its errors become a ``ProfileError``, but for the
    ``ScreenUnavailable`` of a screen that says what it lacks."""
    try:
        inspect.signature(make, follow_wrapped=False).bind()    # as it is called
    except TypeError:
        raise ProfileError([Problem(
            PROFILE_FILE, key, f"{json.dumps(ref)} needs arguments, and is called with none.",
            "give each parameter a default.")]) from None
    try:
        made = make()
    except (ProfileError, ScreenUnavailable):
        raise
    except (Exception, SystemExit) as e:
        raise ProfileError([Problem(
            PROFILE_FILE, key, f"{json.dumps(ref)} failed: {type(e).__name__}: {e}",
            "fix the function, or check the environment it reads.")]) from e
    if inspect.isawaitable(made):
        if inspect.iscoroutine(made):
            made.close()
        raise ProfileError([Problem(
            PROFILE_FILE, key, f"{json.dumps(ref)} returned an awaitable, not a screen.",
            "make it a plain function, not an async one.")])
    return made


def _is_tool(obj: Any) -> bool:
    from agent_framework import FunctionTool

    from .spill import looks_like_mcp
    return (callable(obj) or isinstance(obj, (ToolFactory, FunctionTool))
            or looks_like_mcp(obj))


def _import_tool(root: Path, ref: str, *, file: str, key: str) -> Any:
    obj = _resolve(root, ref, file=file, key=key)
    if not _is_tool(obj):
        raise ProfileError([Problem(
            file, key, f"{json.dumps(ref)} is a {type(obj).__name__}, not a tool.",
            "name a function, a tool_factory(...) or an agent-framework tool object.")])
    return obj


def _resolve(root: Path, ref: str, *, file: str, key: str) -> Any:
    """The object a ``module:attr`` reference names. ``tools.*`` is the profile's own package,
    loaded under a name private to the folder; anything else is imported normally. A failed
    import of the profile's package leaves none of it in ``sys.modules``, so a retry starts
    clean."""
    module_name, _, attr = ref.partition(":")
    local = module_name == "tools" or module_name.startswith("tools.")
    private = _private_name(root)
    try:
        if local:
            package = _tools_package(root, private, file=file, key=key)
            rest = module_name[len("tools"):]
            module = package if not rest else importlib.import_module(private + rest)
        else:
            module = importlib.import_module(module_name)
    except BaseException as e:
        if local:
            _forget(private)
        if isinstance(e, ProfileError) or not isinstance(e, (Exception, SystemExit)):
            raise
        raise ProfileError([Problem(
            file, key, f"{json.dumps(ref)} failed to import: {type(e).__name__}: {e}",
            "fix the error in the module, or remove the reference.")]) from e
    if local:
        outside = _loaded_outside(root, private)
        if outside is not None:
            _forget(private)
            raise ProfileError([Problem(
                file, key, f"{json.dumps(ref)} loaded {outside} from outside the profile folder.",
                "keep every module of tools/ inside the profile folder (no links out of it).")])
    try:
        return getattr(module, attr)
    except AttributeError:
        raise ProfileError([Problem(
            file, key, f"{json.dumps(ref)}: the module has no attribute {attr!r}.",
            "correct the name after the colon.")]) from None


def _private_name(root: Path) -> str:
    return _PACKAGE_PREFIX + hashlib.sha256(str(root).encode()).hexdigest()[:12]


def _under(private: str) -> list[str]:
    return [n for n in list(sys.modules) if n == private or n.startswith(private + ".")]


def _forget(private: str) -> None:
    for name in _under(private):
        sys.modules.pop(name, None)


def _loaded_outside(root: Path, private: str) -> str | None:
    """The first module of the profile's package (as ``tools.<x>``) whose file is outside the
    profile folder, or ``None``."""
    for name in _under(private):
        module = sys.modules.get(name)
        file = getattr(module, "__file__", None)
        places = [file] if file else list(getattr(module, "__path__", None) or ())
        for place in places:
            try:
                safe_path(root, place)
            except PathEscapesRootError:
                return "tools" + name[len(private):]
    return None


def _tools_package(root: Path, private: str, *, file: str, key: str) -> ModuleType:
    """The profile's ``tools/`` package, under ``private``. ``sys.path`` is not changed;
    modules inside it import each other relatively."""
    if private in sys.modules:
        return sys.modules[private]
    try:
        init = safe_path(root, "tools/__init__.py")
    except PathEscapesRootError:
        raise ProfileError([Problem(file, key, "the tools package resolves outside the profile "
                                    "folder.", "keep tools/ inside the profile folder (no links "
                                    "out of it).")]) from None
    spec = importlib.util.spec_from_file_location(
        private, init, submodule_search_locations=[str(init.parent)])
    if spec is None or spec.loader is None:
        raise ProfileError([Problem(file, key, "the tools package cannot be loaded.",
                                    "create tools/__init__.py (it may be empty).")])
    module = importlib.util.module_from_spec(spec)
    sys.modules[private] = module
    spec.loader.exec_module(module)
    return module


# --- MCP servers ------------------------------------------------------------------------------

class _EnvReader:
    """Reads a variable from ``os.environ``, then ``./.env`` (parsed at most once, never
    exported). ``None`` when neither sets it."""

    def __init__(self) -> None:
        self._dotenv: dict[str, str | None] | None = None

    def __call__(self, name: str) -> str | None:
        found = os.environ.get(name)
        if found is None:
            if self._dotenv is None:
                from ._dotenv import dotenv_values
                self._dotenv = dotenv_values()
            found = self._dotenv.get(name)
        return found


def _mcp_factory(spec: McpSpec, *, file: str) -> ToolFactory:
    """A ``tool_factory`` building a fresh tool for the server per conversation; its secrets
    are read at build time."""
    def build() -> Any:
        from agent_framework import MCPStdioTool, MCPStreamableHTTPTool

        missing: list[Problem] = []
        read = _EnvReader()

        def resolve(table: str, entries: Mapping[str, str | EnvRef]) -> dict[str, str]:
            out: dict[str, str] = {}
            for entry, value in entries.items():
                if isinstance(value, EnvRef):
                    found = read(value.name)
                    if found is None:
                        missing.append(Problem(
                            file, _join(_join(_join("mcp", spec.name), table), entry),
                            f"{value.name} is not set; the server cannot start.",
                            f"export {value.name}, or add it to ./.env."))
                        continue
                    value = found
                out[entry] = value
            return out

        env = resolve("env", spec.env)
        headers = resolve("headers", spec.headers)
        if missing:
            raise ProfileError(missing)
        options: dict[str, Any] = {
            k: v for k, v in (("allowed_tools", None if spec.allowed_tools is None
                               else list(spec.allowed_tools)),
                              ("tool_name_prefix", spec.tool_name_prefix),
                              ("request_timeout", spec.request_timeout),
                              ("description", spec.description)) if v is not None}
        if spec.transport == "stdio":
            if spec.args:
                options["args"] = list(spec.args)
            if spec.env:
                options["env"] = env
            return MCPStdioTool(name=spec.name, command=spec.command, **options)
        if spec.headers:
            options["static_headers"] = headers
        return MCPStreamableHTTPTool(name=spec.name, url=spec.url, **options)

    return tool_factory(build)


# --- the chat client --------------------------------------------------------------------------

def _client_factory(root: Path, model: ModelSpec) -> Callable[[str], Any] | None:
    """The function building a chat client for a model name, or ``None`` for the default
    (OpenAI, configured from the environment). API keys always come from the environment."""
    if model.provider == "factory":
        assert model.client_factory is not None   # the loader requires it
        factory = _resolve(root, model.client_factory, file=PROFILE_FILE,
                           key="model.client_factory")
        if not callable(factory):
            raise ProfileError([Problem(
                PROFILE_FILE, "model.client_factory",
                f"{json.dumps(model.client_factory)} is a {type(factory).__name__}, not a "
                "function.", "name a function that takes a model name and returns a chat "
                "client.")])
        return factory
    if model.provider == "openai" and model.base_url is None and model.api_key is None:
        return None   # the default client: OpenAI, OPENAI_API_KEY from the environment
    options: dict[str, Any] = {}
    if model.provider == "openai":
        if model.base_url is not None:
            options["base_url"] = model.base_url
    else:
        options["azure_endpoint"] = model.azure_endpoint
        if model.api_version is not None:
            options["api_version"] = model.api_version
    api_key = model.api_key

    def factory(name: str) -> Any:
        from agent_framework.openai import OpenAIChatClient

        kwargs: dict[str, Any] = {"model": name, **options}
        key = None
        if api_key is not None:
            key = _EnvReader()(api_key.name)
            if key is None:
                raise ProfileError([Problem(
                    PROFILE_FILE, "model.api_key",
                    f"{api_key.name} is not set; the model's API key is read from it.",
                    f"export {api_key.name}, or add it to ./.env.")])
            kwargs["api_key"] = key
        if Path(".env").is_file():
            kwargs["env_file_path"] = ".env"   # OpenAIChatClient requires the file it is given
        try:
            return OpenAIChatClient(**kwargs)
        except Exception as e:
            message = f"{type(e).__name__}: {e}"
            if key:
                message = message.replace(key, "[redacted]")
            raise ProfileError([Problem(
                PROFILE_FILE, "model", f"the chat client could not be built: {message}",
                "check the [model] settings and the environment.")]) from None
    return factory
