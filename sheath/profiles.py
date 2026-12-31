"""Load and validate a profile folder: a ``sheath.toml`` plus Markdown that describe one agent.

``load_profile`` parses and checks a folder offline: it imports nothing the profile names and
opens no network connection. It returns a frozen ``Profile``, or raises ``ProfileError`` listing
every problem it found, each naming the file, the dotted key and the fix.

``PROFILE_DOCUMENT`` is the one description of what ``sheath.toml`` may contain. The loader checks against it and the JSON Schema is generated from it, so the two cannot
disagree. The config tables are derived from the config dataclasses, so a field added to one is
accepted without editing this module.
"""

from __future__ import annotations

import dataclasses
import json
import os
import tomllib
import unicodedata
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal, Optional
from urllib.parse import urlsplit

from .behaviors import Behaviors
from .bundles import BUNDLE_TOOL_NAMES, selected_bundles
from .config import (DocumentConfig, FetchConfig, SandboxConfig, ScreenConfig, SearchConfig,
                     SheathConfig)
from .paths import PathEscapesRootError, safe_path
from .profile_overrides import (BEHAVIORS_KEY, INSTRUCTIONS_KEY, TOOL_DESCRIPTIONS_KEY,
                                parse_overrides)
from .profile_roles import ROLE_DOCUMENT, RoleSpec, _RoleLoader  # noqa: F401
from .profile_tables import (NO_DEFAULT, Choice, Key, MapOf, Problem, Table, _Checker,  # noqa: F401
                             _coerce, _dataclass_keys, _describe, _join, _kind, _sentence,
                             _where, check_document)
from .profile_tools import (_REF_HINT, _REF_PATTERN, MCP_KEY, MCP_SERVER, TOOLS_KEY,  # noqa: F401
                            TOOLS_TABLE, ENV_REF_TABLE, EnvRef, McpSpec, _dotenv_names,
                            _check_code_ref, _frozen_map, _url_has_credentials,
                            parse_tools_and_mcp)
from .prompts import Override, PromptOverrides
from .subagents import SpawnPolicy, validate_spawn_policy

PROFILE_FILE = "sheath.toml"
SUPPORTED_FORMAT = 1
DEFAULT_INSTRUCTIONS = "instructions.md"
DEFAULT_BUNDLES = ("code", "files", "web")
RESERVED_FOLDERS = ("skills",)
_API_KEY_FIX = ('write it as api_key = { env = "NAME" }, and set NAME in the environment or in '
                "./.env; a key is never written into the file.")
_LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")


class ProfileError(ValueError):
    """A profile that cannot be loaded. ``problems`` holds every problem found."""

    def __init__(self, problems: typing.Iterable[Problem]) -> None:
        self.problems: tuple[Problem, ...] = tuple(problems)
        super().__init__("\n".join(str(p) for p in self.problems))


# --- what a profile produces -----------------------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    """The ``[model]`` table: which model, and how its chat client is built."""

    name: str
    provider: Literal["openai", "azure_openai", "factory"] = "openai"
    base_url: str | None = None
    azure_endpoint: str | None = None
    api_version: str | None = None
    client_factory: str | None = None   # "module:attr", with provider = "factory"
    store: bool = False                 # provider-side storage of responses
    api_key: EnvRef | None = None       # the variable holding the key; required off OpenAI


@dataclass(frozen=True)
class Profile:
    """A loaded profile folder. Inspect or adjust it (``dataclasses.replace``) before building.

    It is shallowly frozen: its fields cannot be reassigned, but ``config`` is a mutable
    ``SheathConfig``, and every ``Sheath`` built from this ``Profile`` shares that one object
    (it is copied only to set ``root_dir=``, fill in a search key or add the trusted tools).
    Never set an attribute on ``profile.config``; to vary it, build a new one with
    ``dataclasses.replace`` --
    ``dataclasses.replace(profile, config=dataclasses.replace(profile.config, ...))``.
    """

    root: Path
    name: str
    description: str
    model: ModelSpec
    bundles: tuple[str, ...]
    behaviors: Behaviors
    config: SheathConfig
    agent_instructions: str | None
    prompt_overrides: PromptOverrides | None
    tools: tuple[str, ...]
    mcp: Mapping[str, McpSpec]
    subagents: Mapping[str, RoleSpec]
    spawn: SpawnPolicy | None
    notices: tuple[Problem, ...]
    # The content screen: which one (at most one is set; neither means the local classifier), and
    # what is trusted of the top agent's ``tools``. A server's trusted tools are in its McpSpec.
    judge_model: str | None = None
    classifier: str | None = None       # "module:attr"
    trusted: tuple[str, ...] = ()
    trust_rules: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "trust_rules", _frozen_map(self.trust_rules))

    def screen_config(self) -> ScreenConfig:
        """``config.screen`` with what the profile trusts by name for the top agent."""
        screen = self.config.screen
        servers = {name: (*screen.trusted_mcp_tools.get(name, ()), *server.trusted_tools)
                   for name, server in self.mcp.items() if server.trusted_tools}
        return dataclasses.replace(
            screen, trusted_tools=(*screen.trusted_tools, *self.trusted),
            trusted_mcp_tools={**screen.trusted_mcp_tools, **servers})


# SheathConfig fields that [limits] does not set: they are not the profile's to set, or have a
# table of their own, or belong to [agent].
_NOT_LIMITS = ("model", "root_dir", "allow_importable_root", "cleanup", "sandbox", "fetch",
               "search", "documents", "screen",
               "transcript")

# ScreenConfig fields that are set beside the tools they are about.
_TRUST_ELSEWHERE = {
    "trusted_tools": "name the profile's own tools in trusted, in [tools].",
    "trusted_mcp_tools": "name a server's tools in trusted_tools, in its [mcp.<name>] table.",
}

PROFILE_DOCUMENT = Table(doc="A sheath profile (sheath.toml).", keys={
    "format": Key(Literal[SUPPORTED_FORMAT], required=True,
                  doc=f"The profile format; this version of sheath reads {SUPPORTED_FORMAT}.",
                  fix=f"set `format = {SUPPORTED_FORMAT}` at the top of sheath.toml, the format "
                      "this version of sheath reads (upgrade sheath for a newer one)."),
    "agent": Key(required=True, type=Table(doc="The agent this profile describes.", keys={
        "name": Key(str, required=True, doc="The agent's name."),
        "description": Key(str, default="", doc="What the agent is for."),
        "instructions": Key(str, default=DEFAULT_INSTRUCTIONS,
                            doc="The domain prompt: a Markdown file, relative to the folder."),
        "bundles": Key(tuple[Literal[tuple(BUNDLE_TOOL_NAMES)], ...], default=DEFAULT_BUNDLES,
                       nonempty=True, doc="The tool bundles the agent gets."),
        "transcript": dataclasses.replace(
            _dataclass_keys(SheathConfig, exclude=_NOT_LIMITS[:-1])["transcript"],
            doc="What the session transcript records: full, metadata (no content), or off."),
    })),
    "model": Key(required=True, type=Table(
        target=ModelSpec, doc="The model, and how its chat client is built.",
        keys={**_dataclass_keys(ModelSpec, exclude=("api_key",), changes={
            "client_factory": {"pattern": _REF_PATTERN, "pattern_hint": _REF_HINT}}),
              "api_key": Key(Choice((ENV_REF_TABLE,)), fix=_API_KEY_FIX,
                             doc='The environment variable holding the API key, as '
                                 '{ env = "NAME" }; required with base_url or azure_openai.')})),
    "behaviors": BEHAVIORS_KEY,
    "limits": Key(Table(target=SheathConfig, doc="SheathConfig fields.",
                        keys=_dataclass_keys(SheathConfig, exclude=_NOT_LIMITS))),
    "sandbox": Key(Table(target=SandboxConfig, doc="SandboxConfig fields: how run_python runs.",
                         # Python's SandboxConfig takes any executable; a profile may name
                         # only the two runtimes sheath hardens, since whatever it names runs
                         # every run_python call.
                         keys=_dataclass_keys(SandboxConfig, changes={
                             "container_runtime": {
                                 "type": Optional[Literal["podman", "docker"]]}}))),
    "fetch": Key(Table(target=FetchConfig, doc="FetchConfig fields.",
                       keys=_dataclass_keys(FetchConfig))),
    "search": Key(Table(target=SearchConfig, doc="SearchConfig fields.",
                        keys=_dataclass_keys(SearchConfig, exclude=("api_key",)),
                        forbidden={"api_key": "remove it and set TAVILY_API_KEY in the "
                                              "environment or in .env instead."})),
    "documents": Key(Table(target=DocumentConfig, doc="DocumentConfig fields.",
                           keys=_dataclass_keys(DocumentConfig))),
    "screen": Key(Table(
        target=ScreenConfig, doc="The content screen: untrusted tool results are scanned for "
                                 "planted instructions. A filter, not a security boundary.",
        keys={**_dataclass_keys(ScreenConfig, exclude=tuple(_TRUST_ELSEWHERE)),
              "judge_model": Key(str, pattern=r".*\S.*", pattern_hint="the name of a model",
                                 doc="Have this model judge each text, through the profile's "
                                     "client; it should be a small one."),
              "classifier": Key(str, pattern=_REF_PATTERN, pattern_hint=_REF_HINT,
                                doc='A screen of your own, a ScreenModel for the local '
                                    'classifier, or a function without arguments that returns '
                                    'one of these, as "module:attr"; leave this and '
                                    "judge_model out for the default local classifier.")},
        forbidden=_TRUST_ELSEWHERE)),
    "instructions": INSTRUCTIONS_KEY,
    "tool_descriptions": TOOL_DESCRIPTIONS_KEY,
    "tools": TOOLS_KEY,
    "mcp": MCP_KEY,
    "spawn": Key(Table(target=SpawnPolicy,
                       doc="SpawnPolicy fields: bounds on sub-agents the model creates; omit the "
                           "table for no spawning.",
                       keys=_dataclass_keys(SpawnPolicy))),
})

# The top-level tables of sheath.toml, by name (a view of PROFILE_DOCUMENT).
PROFILE_TABLES: Mapping[str, Table] = MappingProxyType(
    {name: key.type for name, key in PROFILE_DOCUMENT.keys.items()
     if isinstance(key.type, Table)})

# The tables whose values become SheathConfig's nested configs (field name == table name).
_CONFIG_PARTS = ("sandbox", "fetch", "search", "documents", "screen")


# --- the loader ------------------------------------------------------------------------------

def load_profile(path: str | os.PathLike) -> Profile:
    """Parse and check the profile folder at ``path``. Runs no code and opens no network
    connection. Raises ``ProfileError`` with every problem found."""
    given = os.fspath(path)
    root = Path(given).resolve()
    if not root.is_dir():
        raise ProfileError([Problem(given, "", "is not a folder.",
                                    "pass the profile folder (the one holding sheath.toml), or "
                                    "create one with `sheath init <dir>`.")])
    return _Loader(root).load()


def _endpoint(url: str) -> tuple[str, str] | None:
    """``(scheme, host)`` of an http(s) URL with a host, else ``None``. Only these two parts
    are ever shown: never the user info, port, path or query."""
    try:
        parts = urlsplit(url)
        scheme, host = parts.scheme.lower(), parts.hostname
    except ValueError:
        return None
    if scheme not in ("http", "https") or not host:
        return None
    return scheme, host


class _Loader(_RoleLoader):
    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root
        self.notices: list[Problem] = []
        self.raw: dict[str, Any] = {}
        self.values: dict[str, Any] = {}

    def problem(self, key: str, message: str, fix: str, *, file: str = PROFILE_FILE) -> None:
        super().problem(key, message, fix, file=file)

    def notice(self, key: str, message: str, fix: str, *, file: str = PROFILE_FILE) -> None:
        self.notices.append(Problem(file, key, message, fix))

    def fail(self) -> ProfileError:
        return ProfileError(self.problems)

    # -- reading files --

    def rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def read_text(self, path: Path) -> str | None:
        """Read a file already confirmed to be inside the folder, as UTF-8."""
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            self.problem("", "is not valid UTF-8 text.", "save it as UTF-8.", file=self.rel(path))
        except OSError as e:
            self.problem("", f"cannot be read ({e.strerror or e}).",
                         "check the file's permissions.", file=self.rel(path))
        return None

    def read_document(self) -> dict[str, Any] | None:
        path = self.root / PROFILE_FILE
        if not path.exists() and not path.is_symlink():
            self.problem("", "not found in the profile folder.",
                         "create it, or start from a template with `sheath init <dir>`.")
            return None
        try:
            resolved = safe_path(self.root, PROFILE_FILE)
        except PathEscapesRootError:
            self.problem("", "resolves outside the profile folder; it was not read.",
                         "replace the link with the file itself.")
            return None
        if not resolved.is_file():
            self.problem("", "is not a file.", "make sheath.toml a regular file.")
            return None
        text = self.read_text(resolved)
        if text is None:
            return None
        try:
            return tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            self.problem("", f"is not valid TOML: {_sentence(str(e))}",
                         "correct the syntax at that line and column.")
            return None

    def read_toml(self, path: Path, rel: str) -> dict[str, Any] | None:
        """Parse a TOML file found in the folder; a link out of the folder is never read."""
        try:
            resolved = safe_path(self.root, rel)
        except PathEscapesRootError:
            self.problem("", "resolves outside the profile folder; it was not read.",
                         "replace the link with the file itself.", file=rel)
            return None
        if not resolved.is_file():
            self.problem("", "is not a file.", "make it a regular file.", file=rel)
            return None
        text = self.read_text(resolved)
        if text is None:
            return None
        try:
            return tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            self.problem("", f"is not valid TOML: {_sentence(str(e))}",
                         "correct the syntax at that line and column.", file=rel)
            return None

    def markdown(self, rel: str, *, key: str, explicit: bool,
                 file: str = PROFILE_FILE) -> str | None:
        """The text of the Markdown file ``rel`` (from the folder), trailing newlines stripped.
        ``None`` when an implicit default is absent. A path that leaves the folder, through
        ``..``, an absolute path or a symlink, is an error and is never read."""
        def problem(key: str, message: str, fix: str) -> None:
            self.problem(key, message, fix, file=file)

        if not rel.strip():
            problem(key, "is empty.",
                         "name a Markdown file in the profile folder, or remove the key.")
            return None
        if any(unicodedata.category(c).startswith("C") for c in rel):
            problem(key, "contains a control character.", "name a plain file path.")
            return None
        try:
            target = safe_path(self.root, rel)
            exists, is_file = target.exists(), target.is_file()
        except PathEscapesRootError:
            problem(key, f"{json.dumps(rel)} resolves outside the profile folder; it was "
                              "not read.",
                         "name a file inside the profile folder (paths are relative to it).")
            return None
        except (OSError, ValueError) as e:
            problem(key, f"is not a usable path ({getattr(e, 'strerror', None) or e}).",
                         "name a file inside the profile folder (paths are relative to it).")
            return None
        if not exists:
            if explicit:
                problem(key, f"{json.dumps(rel)} does not exist.",
                             "create it, or correct the path (relative to the profile folder).")
            return None
        if not is_file:
            problem(key, f"{json.dumps(rel)} is not a file.", "name a Markdown file.")
            return None
        text = self.read_text(target)
        return None if text is None else text.rstrip("\n")

    def scan_instructions(self) -> list[tuple[str, str, Override]]:
        """The overrides in ``instructions/``: ``<fragment>.md`` replaces and
        ``<fragment>.append.md`` appends. Anything else in the folder is a problem."""
        folder = self.root / "instructions"
        if not self.folder_inside("instructions"):
            return []
        if folder.exists() and not folder.is_dir():
            self.problem("", "is not a folder.", "make instructions a folder of Markdown "
                         "files, or remove it.", file="instructions")
            return []
        if not folder.is_dir():
            return []
        found: list[tuple[str, str, Override]] = []
        for entry in sorted(folder.iterdir(), key=lambda e: e.name):
            rel = self.rel(entry)
            if entry.is_dir():
                self.problem("", "is a folder; instructions/ holds only Markdown files.",
                             "remove it, or move its files up into instructions/.", file=rel)
                continue
            if entry.suffix != ".md":
                self.problem("", "is not a Markdown file.",
                             "name overrides <fragment>.md or <fragment>.append.md, or remove "
                             "the file.", file=rel)
                continue
            stem = entry.name[:-len(".md")]
            append = stem.endswith(".append")
            name = stem[:-len(".append")] if append else stem
            text = self.markdown(rel, key="", explicit=True, file=rel)
            if text is None:
                continue
            if append and not text.strip():
                self.problem("", "is empty; appending nothing does nothing.",
                             "write the text, or delete the file.", file=rel)
                continue
            if not append and not text.strip():
                text = ""   # an empty replacement blanks the fragment
            found.append((name, rel, Override(append=text) if append else Override(replace=text)))
        return found

    # -- rules across keys --

    def check_model(self) -> None:
        present = set(self.raw.get("model") or ())
        values = self.values.get("model", {})
        if "provider" in present and "provider" not in values:
            return   # the provider itself is wrong; the rules below would only add noise
        provider = values.get("provider", "openai")
        if provider == "factory" and "client_factory" not in present:
            self.problem("model.client_factory", 'missing; provider = "factory" requires it.',
                         f"add client_factory, {_REF_HINT}, naming a function that takes a "
                         "model name and returns a chat client.")
        only = {"client_factory": "factory", "azure_endpoint": "azure_openai",
                "api_version": "azure_openai", "base_url": "openai"}
        for key, needs in only.items():
            if key in present and provider != needs:
                self.problem(f"model.{key}",
                             f'applies only with provider = "{needs}"; provider is '
                             f'"{provider}".',
                             f'set provider = "{needs}", or remove {key}.')
        if provider == "azure_openai" and "azure_endpoint" not in present:
            self.problem("model.azure_endpoint", 'missing; provider = "azure_openai" requires it.',
                         "add azure_endpoint, the https URL of your Azure OpenAI resource.")
        for key in ("base_url", "azure_endpoint"):
            if key in values and provider == only[key] and _endpoint(values[key]) is None:
                self.problem(f"model.{key}", "must be an http or https URL with a host.",
                             "write a URL such as https://host/v1.")
        if provider == "factory" and "api_key" in present:
            self.problem("model.api_key", 'does not apply with provider = "factory"; the factory '
                         "builds its own client.", "remove api_key.")
        elif "api_key" not in present and (provider == "azure_openai" or "base_url" in present):
            self.problem("model.api_key",
                         "missing; a model endpoint other than OpenAI's needs the key named, so "
                         "that OPENAI_API_KEY is never sent to it.",
                         'add api_key = { env = "NAME" }, naming the variable that holds the key '
                         "for this endpoint.")

    def check_screen(self) -> None:
        screen = self.values.get("screen", {})
        if "classifier" not in screen:
            return
        if "judge_model" in screen:
            self.problem("screen.classifier", "cannot be set together with judge_model.",
                         "keep one of them, or neither for the default local classifier.")
        problem, notice = _check_code_ref(screen["classifier"], self.root, file=PROFILE_FILE,
                                          key="screen.classifier")
        if problem is not None:
            self.problems.append(problem)
        if notice is not None:
            self.notices.append(notice)

    def check_role_bundles(self, roles: Mapping[str, RoleSpec], raw_agent: Mapping[str, Any],
                           agent: Mapping[str, Any]) -> None:
        """A role's bundles must lie within the top agent's selection."""
        if "bundles" in raw_agent and "bundles" not in agent:
            return   # the top agent's bundles are wrong; that problem is already reported
        top = selected_bundles(agent.get("bundles", DEFAULT_BUNDLES))
        for name, role in roles.items():
            if role.bundles is None:
                continue
            outside = [b for b in selected_bundles(role.bundles) if b not in top]
            if outside:
                self.problem("bundles", f"{', '.join(outside)} "
                             f"{'is' if len(outside) == 1 else 'are'} not among the top "
                             "agent's bundles; a role gets only bundles the top agent has.",
                             f"use only {', '.join(top)}, or add the bundle to [agent] bundles "
                             "in sheath.toml.", file=f"agents/{name}.toml")

    # -- building --

    def construct(self, name: str, cls: type, values: Mapping[str, Any]) -> Any:
        """``cls(**values)``; a constructor's error becomes a problem on the table."""
        if (PROFILE_FILE, name) in self.bad:
            return None
        try:
            return cls(**values)
        except (TypeError, ValueError) as e:
            self.problem(name, _sentence(str(e)), f"correct the values in [{name}].")
            return None

    def build_config(self, model_name: str | None) -> SheathConfig | None:
        parts = {}
        for t in _CONFIG_PARTS:
            cls = PROFILE_TABLES[t].target
            fields = {f.name for f in dataclasses.fields(cls)}     # judge_model is not one
            parts[t] = self.construct(t, cls, {k: v for k, v in self.values.get(t, {}).items()
                                               if k in fields})
        if model_name is None or any(v is None for v in parts.values()):
            return None
        agent = self.values.get("agent", {})
        return self.construct("limits", SheathConfig,
                              {**self.values.get("limits", {}), **parts,
                               **{k: agent[k] for k in ("transcript",) if k in agent},
                               "model": model_name, "root_dir": None})

    def build_spawn(self) -> SpawnPolicy | None:
        if "spawn" not in self.raw:
            return None
        policy = self.construct("spawn", SpawnPolicy, self.values.get("spawn", {}))
        if policy is None:
            return None
        try:
            # The client factory is built with the Sheath; only the policy is checked here.
            validate_spawn_policy(policy, client_factory=lambda model: None)
        except (TypeError, ValueError) as e:
            self.problem("spawn", _sentence(str(e)), "correct the values in [spawn].")
            return None
        return policy

    def collect_notices(self) -> None:
        model = self.values.get("model", {})
        for key in ("base_url", "azure_endpoint"):
            if key in model and _endpoint(model[key]) is not None \
                    and _url_has_credentials(model[key]):
                self.notice(f"model.{key}",
                            "contains what looks like a credential (user info, or a secret "
                            "query parameter).",
                            'remove it from the URL and name the key with api_key = '
                            '{ env = "NAME" }.')
            if key not in model or "api_key" not in model:
                continue
            scheme, host = _endpoint(model[key])
            shown = f"{scheme}://[{host}]" if ":" in host else f"{scheme}://{host}"
            self.notice(f"model.{key}",
                        f"the key in {model['api_key']['env']} is sent to {shown}.",
                        "use this endpoint only if you trust it with that key.")
            if scheme == "http" and host not in _LOCAL_HOSTS:
                self.notice(f"model.{key}", f"the key and every request to {shown} are sent "
                            "unencrypted.", "use an https URL.")
        var = (model.get("api_key") or {}).get("env")
        if var is not None and var not in os.environ and var not in _dotenv_names():
            self.notice("model.api_key", f"{var} is not set in this environment; the model "
                        "client cannot be built.", f"export {var}, or add it to ./.env.")
        sandbox = self.values.get("sandbox", {})
        if sandbox.get("backend") == "local":
            self.notice("sandbox.backend", "code runs on the host without isolation.",
                        'remove it (or set backend = "container") to run code in an isolated '
                        "container.")
        if sandbox.get("network") is True:
            self.notice("sandbox.network", "sandbox code can reach the network.",
                        "set network = false unless the code must reach the network.")
        hosts = self.values.get("fetch", {}).get("allow_private_hosts", ())
        if hosts:
            self.notice("fetch.allow_private_hosts",
                        f"fetch_url may reach these internal hosts: {', '.join(hosts)}.",
                        "list only the internal hosts the agent needs.")
        for folder in RESERVED_FOLDERS:
            if (self.root / folder).is_dir():
                self.notice("", "reserved; not loaded by this version.",
                            "remove the folder, or keep it for a later version of sheath.",
                            file=f"{folder}/")

    def load(self) -> Profile:
        doc = self.read_document()
        if doc is None:
            raise self.fail()
        self.raw = doc
        self.values = self.check_document(doc, PROFILE_DOCUMENT, file=PROFILE_FILE)
        self.check_model()
        self.check_screen()

        agent = self.values.get("agent", {})
        raw_agent = doc.get("agent") if isinstance(doc.get("agent"), dict) else {}
        instructions = None
        if "instructions" not in raw_agent or "instructions" in agent:
            instructions = self.markdown(agent.get("instructions", DEFAULT_INSTRUCTIONS),
                                         key="agent.instructions",
                                         explicit="instructions" in raw_agent)

        folder_files = self.scan_instructions()
        overrides, found, notices = parse_overrides(
            self.values.get("instructions", {}).get("override"),
            self.values.get("tool_descriptions"), file=PROFILE_FILE, folder_files=folder_files,
            screened=self.screened)
        self.problems.extend(found)
        self.notices.extend(notices)

        refs, servers, found, notices = parse_tools_and_mcp(
            self.values.get("tools"), self.values.get("mcp"), root=self.root, file=PROFILE_FILE)
        self.problems.extend(found)
        self.notices.extend(notices)

        model_values = dict(self.values.get("model", {}))
        if "api_key" in model_values:
            # A malformed { env = ... } table was already reported; leave it out.
            env = model_values.pop("api_key").get("env")
            if env is not None:
                model_values["api_key"] = EnvRef(env)
        model = self.construct("model", ModelSpec, model_values)
        behaviors = self.construct("behaviors", Behaviors, self.values.get("behaviors", {}))
        roles = self.load_roles()
        self.check_role_bundles(roles, raw_agent, agent)
        config = self.build_config(model.name if model is not None else None)
        spawn = self.build_spawn()
        if self.problems:
            raise self.fail()
        self.collect_notices()
        screen, tools = self.values.get("screen", {}), self.values.get("tools", {})
        return Profile(
            root=self.root,
            name=agent["name"],
            description=agent.get("description", ""),
            model=model,
            bundles=agent.get("bundles", DEFAULT_BUNDLES),
            behaviors=behaviors,
            config=config,
            agent_instructions=instructions,
            prompt_overrides=overrides,
            tools=refs,
            mcp=MappingProxyType(servers),
            subagents=MappingProxyType(roles),
            spawn=spawn,
            notices=tuple(self.notices),
            judge_model=screen.get("judge_model"),
            classifier=screen.get("classifier"),
            trusted=tools.get("trusted", ()),
            trust_rules=tools.get("trust_rules", {}),
        )
