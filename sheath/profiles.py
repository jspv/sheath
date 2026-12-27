"""Load and validate a profile folder: a ``sheath.toml`` plus Markdown that describe one agent.

``load_profile`` parses and checks a folder offline: it imports nothing the profile names and
opens no network connection. It returns a frozen ``Profile``, or raises ``ProfileError`` listing
every problem it found, each naming the file, the dotted key and the fix.

``PROFILE_DOCUMENT`` is the one description of what ``sheath.toml`` may contain. The loader checks against it and the JSON Schema is generated from it, so the two cannot
disagree. The config tables are derived from the config dataclasses, so a field added to one is
accepted without editing this module.
"""

from __future__ import annotations

import importlib.util
import json
import os
import re
import tomllib
import unicodedata
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal
from urllib.parse import parse_qsl, urlsplit

from .behaviors import Behaviors
from .bundles import BUNDLE_TOOL_NAMES
from .config import DocumentConfig, FetchConfig, SandboxConfig, SearchConfig, SheathConfig
from .paths import PathEscapesRootError, safe_path
from .profile_tables import (NO_DEFAULT, Choice, Key, MapOf, Problem, Table, _Checker,  # noqa: F401
                             _coerce, _dataclass_keys, _describe, _join, _kind, _sentence,
                             _where, check_document)
from .prompts import FRAGMENTS, Override, PromptOverrides, _known_tool_names
from .subagents import SpawnPolicy, validate_spawn_policy

PROFILE_FILE = "sheath.toml"
SUPPORTED_FORMAT = 1
DEFAULT_INSTRUCTIONS = "instructions.md"
DEFAULT_BUNDLES = ("code", "files", "web")
RESERVED_FOLDERS = ("skills",)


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


@dataclass(frozen=True)
class EnvRef:
    """A secret read from the environment (or ``./.env``) when the server starts."""

    name: str


def _frozen_map(value: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(value))


@dataclass(frozen=True)
class McpSpec:
    """One ``[mcp.<name>]`` server: a stdio command or a streamable-HTTP URL."""

    name: str
    transport: Literal["stdio", "http"]
    command: str | None = None
    args: tuple[str, ...] = ()
    env: Mapping[str, str | EnvRef] = field(default_factory=lambda: MappingProxyType({}))
    url: str | None = None
    headers: Mapping[str, str | EnvRef] = field(default_factory=lambda: MappingProxyType({}))
    allowed_tools: tuple[str, ...] | None = None
    tool_name_prefix: str | None = None
    request_timeout: int | None = None
    description: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "env", _frozen_map(self.env))
        object.__setattr__(self, "headers", _frozen_map(self.headers))


@dataclass(frozen=True)
class RoleSpec:
    """One sub-agent role from ``agents/<name>.toml``. It inherits nothing from the top agent:
    an absent ``[behaviors]`` or override table is ``None``."""

    description: str
    instructions: str | None = None
    bundles: tuple[str, ...] | None = None
    tools: tuple[str, ...] = ()
    mcp: Mapping[str, McpSpec] = field(default_factory=lambda: MappingProxyType({}))
    model: str | None = None
    max_round_trips: int | None = None
    can_spawn: bool = False
    message_to: tuple[str, ...] = ()
    write_to: tuple[str, ...] = ()
    behaviors: Behaviors | None = None
    prompt_overrides: PromptOverrides | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "mcp", _frozen_map(self.mcp))


@dataclass(frozen=True)
class Profile:
    """A loaded profile folder. Inspect or adjust it (``dataclasses.replace``) before building."""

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



_REF_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*"
_REF_HINT = 'a "module:attr" reference, such as "mypkg.clients:make_client"'

_SERVER_NAME = r"[A-Za-z][A-Za-z0-9_-]{0,63}"
_SECRET_FIX = 'write it as a string, or as { env = "NAME" } to read it from the environment.'
_SECRET_VALUE = Key(Choice((str, Table(keys={
    "env": Key(str, required=True, pattern=r"[A-Za-z_][A-Za-z0-9_]*",
               pattern_hint="an environment variable name (letters, digits and _)",
               doc="The environment variable to read.")}))),
    fix=_SECRET_FIX)

MCP_SERVER = Table(doc="An MCP server: set command (stdio) or url (streamable HTTP).", keys={
    "command": Key(str, doc="The program that starts a stdio server."),
    "args": Key(tuple[str, ...], doc="Arguments for command."),
    "env": Key(MapOf(_SECRET_VALUE, doc="Environment for the server process."),
               doc="Environment for the server process; a value is a string or "
                   '{ env = "NAME" }.'),
    "url": Key(str, doc="The http(s) URL of a streamable-HTTP server."),
    "headers": Key(MapOf(_SECRET_VALUE, doc="Request headers."),
                   doc='Request headers; a value is a string or { env = "NAME" }.'),
    "allowed_tools": Key(tuple[str, ...], nonempty=True,
                         doc="Expose only these tools of the server."),
    "tool_name_prefix": Key(str, doc="Prefix for the names of the server's tools."),
    "request_timeout": Key(int, doc="Seconds to wait for a server response."),
    "description": Key(str, doc="What the server is for."),
})
TOOLS_TABLE = Table(doc="Python tools the agent gets.", keys={
    "python": Key(tuple[str, ...], pattern=_REF_PATTERN, pattern_hint=_REF_HINT,
                  doc='Tool functions, each "module:attr"; "tools.<x>:attr" is the profile\'s '
                      "own tools/ package."),
})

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
    })),
    "model": Key(required=True, type=Table(
        target=ModelSpec, doc="The model, and how its chat client is built.",
        keys=_dataclass_keys(ModelSpec, changes={
            "client_factory": {"pattern": _REF_PATTERN, "pattern_hint": _REF_HINT}}))),
    "behaviors": Key(Table(target=Behaviors, doc="Opt-in agent behaviors.",
                           keys=_dataclass_keys(Behaviors))),
    "limits": Key(Table(target=SheathConfig, doc="SheathConfig fields.",
                        keys=_dataclass_keys(SheathConfig, exclude=(
                            "model", "root_dir", "cleanup", "sandbox", "fetch", "search",
                            "documents")))),
    "sandbox": Key(Table(target=SandboxConfig, doc="SandboxConfig fields: how run_python runs.",
                         keys=_dataclass_keys(SandboxConfig))),
    "fetch": Key(Table(target=FetchConfig, doc="FetchConfig fields.",
                       keys=_dataclass_keys(FetchConfig))),
    "search": Key(Table(target=SearchConfig, doc="SearchConfig fields.",
                        keys=_dataclass_keys(SearchConfig, exclude=("api_key",)),
                        forbidden={"api_key": "remove it and set TAVILY_API_KEY in the "
                                              "environment or in .env instead."})),
    "documents": Key(Table(target=DocumentConfig, doc="DocumentConfig fields.",
                           keys=_dataclass_keys(DocumentConfig))),
    "instructions": Key(Table(doc="Overrides of the built-in instruction texts.", keys={
        "override": Key(MapOf(
            Key(Table(keys={
                "replace": Key(str, doc="Replace the fragment's text."),
                "append": Key(str, doc="Add a paragraph after the fragment's text."),
            }), doc="Set exactly one of replace or append."),
            doc="Fragment overrides, by fragment name (see `sheath instructions`)."),
            doc="Overrides by fragment name; instructions/<fragment>.md files do the same."),
    })),
    "tool_descriptions": Key(MapOf(
        Key(str, doc="The new description."),
        doc="Replacement descriptions of built-in tools, by tool name.")),
    "tools": Key(TOOLS_TABLE),
    "mcp": Key(MapOf(Key(MCP_SERVER), name_pattern=_SERVER_NAME,
                     name_hint="a letter, then up to 63 letters, digits, _ or -",
                     doc="MCP servers, by name."),
              doc="MCP servers the agent can use; each is a table named for the server."),
    "spawn": Key(Table(target=SpawnPolicy,
                       doc="SpawnPolicy fields: bounds on sub-agents the model creates; omit the "
                           "table for no spawning.",
                       keys=_dataclass_keys(SpawnPolicy))),
})

_ROLE_NAME = r"[A-Za-z][A-Za-z0-9_-]{0,63}"
_ROLE_NAME_HINT = "a letter, then up to 63 letters, digits, _ or -"
_TOP = PROFILE_DOCUMENT.keys

ROLE_DOCUMENT = Table(doc="A sub-agent role (agents/<name>.toml).", keys={
    "description": Key(str, required=True,
                       doc="What the role is for; the parent model sees this when choosing."),
    "prompt": Key(str, doc="The role's prompt: a Markdown file, relative to the profile folder "
                           "(default agents/<name>.md when it exists)."),
    "bundles": Key(tuple[Literal[tuple(BUNDLE_TOOL_NAMES)], ...], nonempty=True,
                   doc="The tool bundles the role gets; omit to use the parent's."),
    "model": Key(str, doc="The model the role runs on; omit to use the profile's."),
    "max_round_trips": Key(int, doc="Tool-loop budget per task."),
    "can_spawn": Key(bool, default=False,
                     doc="Give the role spawn_subagent (needs a [spawn] table in sheath.toml)."),
    "message_to": Key(tuple[str, ...], pattern=_ROLE_NAME, pattern_hint=_ROLE_NAME_HINT,
                      doc="Other roles it may message."),
    "write_to": Key(tuple[str, ...], doc="Workspace paths it may write besides its folder."),
    "behaviors": _TOP["behaviors"],
    "instructions": _TOP["instructions"],
    "tool_descriptions": _TOP["tool_descriptions"],
    "tools": _TOP["tools"],
    "mcp": _TOP["mcp"],
})

# The top-level tables of sheath.toml, by name (a view of PROFILE_DOCUMENT).
PROFILE_TABLES: Mapping[str, Table] = MappingProxyType(
    {name: key.type for name, key in PROFILE_DOCUMENT.keys.items()
     if isinstance(key.type, Table)})

# The tables whose values become SheathConfig's nested configs (field name == table name).
_CONFIG_PARTS = ("sandbox", "fetch", "search", "documents")



# --- instruction overrides ---------------------------------------------------------------------

def parse_overrides(table: Mapping[str, Any] | None, tool_table: Mapping[str, Any] | None, *,
                    file: str, override_key: str = "instructions.override",
                    tools_key: str = "tool_descriptions",
                    folder_files: Sequence[tuple[str, str, Override]] | None = None,
                    ) -> tuple[PromptOverrides | None, list[Problem], list[Problem]]:
    """Merge the overrides one file declares into a ``PromptOverrides``.

    ``table`` and ``tool_table`` are the checked values of the file's override table (fragment
    name -> ``{replace}`` or ``{append}``) and tool-description table (tool name -> text), found
    at ``override_key`` and ``tools_key``. ``folder_files`` holds ``(fragment, path, Override)``
    read from ``instructions/``. Returns ``(overrides or None when nothing is overridden,
    problems, notices)``; problems name ``file`` (or the folder file) and a key relative to it.
    """
    problems: list[Problem] = []
    notices: list[Problem] = []
    # fragment -> [(where it came from, file, key, override)]
    found: dict[str, list[tuple[str, str, str, Override]]] = {}
    known = ", ".join(FRAGMENTS)

    for name, rel, ov in folder_files or ():
        if name not in FRAGMENTS:
            problems.append(Problem(rel, "", f"{name!r} is not a known instruction fragment.",
                                    f"rename the file to one of: {known}."))
            continue
        found.setdefault(name, []).append((rel, rel, "", ov))
    for name, raw in (table or {}).items():
        key = _join(override_key, name)
        if name not in FRAGMENTS:
            problems.append(Problem(file, key, "is not a known instruction fragment.",
                                    f"use one of: {known}."))
            continue
        if len(raw) != 1:
            problems.append(Problem(file, key, "must set exactly one of replace or append.",
                                    'write `{ replace = "..." }` or `{ append = "..." }`.'))
            continue
        found.setdefault(name, []).append((f"{file} {key}", file, key, Override(**raw)))

    fragments: dict[str, Override] = {}
    for name, sources in found.items():
        if len(sources) > 1:
            _, last_file, last_key, _ = sources[-1]
            problems.append(Problem(
                last_file, last_key,
                "is set by more than one source: " + " and ".join(s[0] for s in sources) + ".",
                "keep one of them."))
            continue
        where, src_file, src_key, ov = sources[0]
        try:
            PromptOverrides(fragments={name: ov})
        except (TypeError, ValueError) as e:
            problems.append(Problem(src_file, src_key, _sentence(str(e)),
                                    "keep every <placeholder> of the default in the text; "
                                    "it is filled in when the prompt is built."))
            continue
        fragments[name] = ov
        if FRAGMENTS[name].protective:
            notices.append(Problem(
                src_file, src_key,
                "overrides a fragment that carries a safety statement; the code still enforces "
                "confinement, but the model is no longer told about it.",
                "keep the safety statement in your text, or remove the override."))

    descriptions: dict[str, str] = {}
    known_tools = _known_tool_names()
    tools = ", ".join(known_tools)
    for tool, text in (tool_table or {}).items():
        key = _join(tools_key, tool)
        if tool not in known_tools:
            problems.append(Problem(file, key, "is not a built-in tool.", f"use one of: {tools}."))
            continue
        try:
            PromptOverrides(tool_descriptions={tool: text})
        except (TypeError, ValueError) as e:
            problems.append(Problem(file, key, _sentence(str(e)), "write a non-empty description."))
            continue
        descriptions[tool] = text

    overrides = (PromptOverrides(fragments=fragments, tool_descriptions=descriptions)
                 if fragments or descriptions else None)
    return overrides, problems, notices


# --- tool references and MCP servers -----------------------------------------------------------

_CREDENTIAL_WORDS = frozenset({"token", "secret", "password", "passwd", "auth", "authorization",
                               "credential", "credentials", "apikey"})
_CREDENTIAL_PREFIXES = ("sk-", "ghp_", "gho_", "xoxb-", "xoxp-", "AKIA")
_LONG_TOKEN = re.compile(r"[A-Za-z0-9+/=_-]{32,}")


def _name_is_credential(name: str) -> bool:
    """Whether a key names a credential, by whole words: ``API_KEY``, ``X-Auth-Token``,
    ``GITHUB_TOKEN`` and ``AUTH_MODE`` match (``auth`` is a word of the last, so it is noticed
    too: the notice is advisory and never shows a value); ``AUTHOR`` does not."""
    words = [w.lower() for w in re.split(r"[^A-Za-z0-9]+|(?<=[a-z0-9])(?=[A-Z])", name) if w]
    return (any(w in _CREDENTIAL_WORDS for w in words)
            or any(a == "api" and b == "key" for a, b in zip(words, words[1:])))


def _looks_like_credential(name: str, value: str) -> bool:
    return bool(_name_is_credential(name) or value.startswith(_CREDENTIAL_PREFIXES)
                or _LONG_TOKEN.fullmatch(value))


def _url_has_credentials(url: str) -> bool:
    parts = urlsplit(url)
    return bool(parts.username or parts.password
                or any(_name_is_credential(k) for k, _ in parse_qsl(parts.query)))


def _dotenv_names() -> set[str]:
    """The variable names ``./.env`` sets (names only; values are never kept)."""
    try:
        text = Path(".env").read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return set()
    names = set()
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("export "):
            line = line[len("export "):].lstrip()
        name, sep, _ = line.partition("=")
        if sep and not line.startswith("#"):
            names.add(name.strip())
    return names


def _check_tool_ref(ref: str, root: Path) -> tuple[str, str] | None:
    """``(message, fix)`` when the reference cannot be right, else ``None``. Runs no code."""
    module = ref.partition(":")[0]
    parts = module.split(".")
    if parts[0] == "tools":
        base = Path(*parts)
        try:
            package = safe_path(root, "tools/__init__.py")
            candidates = [safe_path(root, f"{base}.py"), safe_path(root, f"{base}/__init__.py")]
        except PathEscapesRootError:
            return ("resolves outside the profile folder.",
                    "keep tools/ inside the profile folder (no links out of it).")
        if not package.is_file():
            return ("names the profile's own tools package, but tools/__init__.py does not "
                    "exist.", "create tools/__init__.py (it may be empty).")
        if len(parts) > 1 and not any(c.is_file() for c in candidates):
            return (f"has no module file: neither {base.as_posix()}.py nor "
                    f"{base.as_posix()}/__init__.py exists in the profile folder.",
                    "create the module, or correct the name.")
        return None
    try:
        found = importlib.util.find_spec(parts[0]) is not None
    except (ImportError, ValueError, AttributeError):
        found = False
    if not found:
        return ("is not importable in this environment.",
                "install it, or check the spelling.")
    return None


def parse_tools_and_mcp(tools_table: Mapping[str, Any] | None,
                        mcp_table: Mapping[str, Any] | None, *, root: Path, file: str,
                        tools_key: str = "tools", mcp_key: str = "mcp",
                        ) -> tuple[tuple[str, ...], dict[str, McpSpec], list[Problem],
                                   list[Problem]]:
    """Check the tool references and MCP servers one file declares, without running code or
    opening a connection.

    ``tools_table`` and ``mcp_table`` are the checked values of the file's ``[tools]`` table and
    ``[mcp]`` map, found at ``tools_key`` and ``mcp_key``; ``root`` is the profile folder (where
    ``tools/`` lives). Returns ``(references that passed, servers that passed, problems,
    notices)``; problems name ``file`` and a key relative to it. No problem or notice contains
    a value from an ``env`` or ``headers`` table.
    """
    problems: list[Problem] = []
    notices: list[Problem] = []

    refs: list[str] = []
    python_key = _join(tools_key, "python")
    for i, ref in enumerate((tools_table or {}).get("python", ())):
        key = f"{python_key}[{i}]"
        error = _check_tool_ref(ref, root)
        if error is None:
            refs.append(ref)
        else:
            problems.append(Problem(file, key, f"{json.dumps(ref)} {error[0]}", error[1]))

    servers: dict[str, McpSpec] = {}
    dotenv: set[str] | None = None
    for name, raw in (mcp_table or {}).items():
        base = _join(mcp_key, name)
        before = len(problems)
        has_command, has_url = "command" in raw, "url" in raw
        if has_command == has_url:
            problems.append(Problem(
                file, base, "must set exactly one of command (a stdio server) or url (an HTTP "
                "server).", "set command for a program, or url for a streamable-HTTP server."))
        if has_url:
            url_key = _join(base, "url")
            try:
                parts = urlsplit(raw["url"])
                scheme, hostname = parts.scheme.lower(), parts.hostname
            except ValueError:
                scheme = hostname = None   # malformed (e.g. a bad IPv6 host); never echoed
                problems.append(Problem(file, url_key, "is not a valid URL.",
                                        "write a URL such as https://host/path."))
            if scheme is None:
                pass
            elif scheme in ("ws", "wss"):
                problems.append(Problem(file, url_key, "WebSocket MCP servers are not "
                                        "supported yet.", "use a streamable-HTTP http(s) URL."))
            elif scheme not in ("http", "https") or not hostname:
                problems.append(Problem(
                    file, url_key, "must be an http or https URL"
                    + (f" (the scheme is {scheme!r})." if scheme else "."),
                    "write a URL such as https://host/path."))
            for other in ("args", "env"):
                if other in raw:
                    problems.append(Problem(file, _join(base, other),
                                            "applies only to a stdio server (command), not url.",
                                            f"remove {other}, or use command instead of url."))
        if has_command and "headers" in raw:
            problems.append(Problem(file, _join(base, "headers"),
                                    "applies only to an HTTP server (url), not command.",
                                    "remove headers, or use url instead of command."))
        if "request_timeout" in raw and raw["request_timeout"] <= 0:
            problems.append(Problem(file, _join(base, "request_timeout"),
                                    "must be a positive number of seconds.",
                                    "set it to a positive integer, e.g. 30."))
        if len(problems) > before:
            continue

        notices.append(Problem(
            file, base, "makes its own network calls, which the egress guard does not filter.",
            "declare only servers you trust, and set allowed_tools to the tools needed."))
        if has_url and _url_has_credentials(raw["url"]):
            notices.append(Problem(
                file, _join(base, "url"),
                "contains what looks like a credential (user info, or a secret query "
                "parameter).",
                "move it to a header: headers = { Authorization = { env = \"NAME\" } }."))
        for table_name in ("env", "headers"):
            for entry, value in raw.get(table_name, {}).items():
                key = _join(_join(base, table_name), entry)
                if isinstance(value, dict):
                    var = value["env"]
                    if var not in os.environ:
                        if dotenv is None:
                            dotenv = _dotenv_names()
                        if var not in dotenv:
                            notices.append(Problem(
                                file, key, f"{var} is not set in this environment; the server "
                                "will fail to start.",
                                f"export {var}, or add it to ./.env."))
                elif _looks_like_credential(entry, value):
                    notices.append(Problem(
                        file, key, "looks like a credential written into the file.",
                        'reference it as { env = "NAME" } instead, and set NAME in the '
                        "environment or in ./.env."))
        servers[name] = McpSpec(
            name=name, transport="stdio" if has_command else "http",
            command=raw.get("command"), args=raw.get("args", ()),
            env={k: EnvRef(v["env"]) if isinstance(v, dict) else v
                 for k, v in raw.get("env", {}).items()},
            url=raw.get("url"),
            headers={k: EnvRef(v["env"]) if isinstance(v, dict) else v
                     for k, v in raw.get("headers", {}).items()},
            allowed_tools=raw.get("allowed_tools"), tool_name_prefix=raw.get("tool_name_prefix"),
            request_timeout=raw.get("request_timeout"), description=raw.get("description"))
    return tuple(refs), servers, problems, notices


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


class _Loader(_Checker):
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

    # -- sub-agent roles --

    def scan_roles(self) -> dict[str, tuple[str, Path]]:
        """The role files in ``agents/``: ``{name: (relative path, path)}``. Anything that is
        not ``<name>.toml`` (or the ``<name>.md`` of one) is a problem."""
        folder = self.root / "agents"
        if folder.exists() and not folder.is_dir():
            self.problem("", "is not a folder.", "make agents a folder of role files, or "
                         "remove it.", file="agents")
            return {}
        if not folder.is_dir():
            return {}
        entries = sorted(folder.iterdir(), key=lambda e: e.name)
        stems = {e.name[:-len(".toml")] for e in entries if e.name.endswith(".toml")}
        roles: dict[str, tuple[str, Path]] = {}
        folded: dict[str, str] = {}
        for entry in entries:
            rel = self.rel(entry)
            if entry.is_dir():
                self.problem("", "is a folder; agents/ holds only role files.",
                             "remove it, or move its files up into agents/.", file=rel)
            elif entry.suffix == ".toml":
                name = entry.name[:-len(".toml")]
                if not re.fullmatch(_ROLE_NAME, name):
                    self.problem("", f"{json.dumps(name)} is not a valid role name.",
                                 f"rename the file: the name is {_ROLE_NAME_HINT}.", file=rel)
                elif name.lower() in folded:
                    self.problem("", f"has the same name as agents/{folded[name.lower()]}.toml "
                                 "ignoring case.", "rename one of them.", file=rel)
                else:
                    folded[name.lower()] = name
                    roles[name] = (rel, entry)
            elif entry.suffix == ".md" and entry.name[:-len(".md")] in stems:
                continue   # the prompt of a role
            elif entry.suffix == ".md":
                self.problem("", "is a prompt with no role: there is no agents/"
                             f"{entry.name[:-len('.md')]}.toml.",
                             "create the .toml, or remove the file.", file=rel)
            else:
                self.problem("", "is not a role file.",
                             "name roles <name>.toml, with an optional <name>.md prompt, or "
                             "remove the file.", file=rel)
        return roles

    def load_role(self, name: str, rel: str, path: Path, names: set[str]
                  ) -> RoleSpec | None:
        before = len(self.problems)
        doc = self.read_toml(path, rel)
        if doc is None:
            return None
        values = self.check_document(doc, ROLE_DOCUMENT, file=rel)

        def problem(key: str, message: str, fix: str) -> None:
            self.problem(key, message, fix, file=rel)

        instructions = None
        if "prompt" in values or "prompt" not in doc:
            instructions = self.markdown(values.get("prompt", f"agents/{name}.md"),
                                         key="prompt", explicit="prompt" in doc, file=rel)
        for i, target in enumerate(values.get("message_to", ())):
            if target == name:
                problem(f"message_to[{i}]", "is the role itself.", "name another role.")
            elif target not in names:
                known = ", ".join(sorted(names - {name})) or "none"
                problem(f"message_to[{i}]", f"{json.dumps(target)} is not a role of this "
                        f"profile.", f"name a role defined in agents/ (others here: {known}).")
        if values.get("can_spawn") and "spawn" not in self.raw:
            problem("can_spawn", "is true, but sheath.toml has no [spawn] table.",
                    "add a [spawn] table to sheath.toml, or set can_spawn = false.")
        if values.get("max_round_trips", 1) < 1:
            problem("max_round_trips", "must be at least 1.", "set a positive number.")

        ov = values.get("instructions", {}).get("override")
        overrides, found, notices = parse_overrides(ov, values.get("tool_descriptions"),
                                                    file=rel)
        self.problems.extend(found)
        self.notices.extend(notices)
        refs, servers, found, notices = parse_tools_and_mcp(
            values.get("tools"), values.get("mcp"), root=self.root, file=rel)
        self.problems.extend(found)
        self.notices.extend(notices)

        behaviors = None
        if "behaviors" in values and (rel, "behaviors") not in self.bad:
            try:
                behaviors = Behaviors(**values["behaviors"])
            except (TypeError, ValueError) as e:
                problem("behaviors", _sentence(str(e)), "correct the values in [behaviors].")
        if len(self.problems) > before or "description" not in values:
            return None
        return RoleSpec(
            description=values["description"], instructions=instructions,
            bundles=values.get("bundles"), tools=refs, mcp=servers, model=values.get("model"),
            max_round_trips=values.get("max_round_trips"),
            can_spawn=values.get("can_spawn", False),
            message_to=values.get("message_to", ()), write_to=values.get("write_to", ()),
            behaviors=behaviors, prompt_overrides=overrides)

    def load_roles(self) -> dict[str, RoleSpec]:
        found = self.scan_roles()
        names = set(found)
        roles = {}
        for name in sorted(found):
            role = self.load_role(name, *found[name], names)
            if role is not None:
                roles[name] = role
        return roles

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
        parts = {t: self.construct(t, PROFILE_TABLES[t].target, self.values.get(t, {}))
                 for t in _CONFIG_PARTS}
        if model_name is None or any(v is None for v in parts.values()):
            return None
        return self.construct("limits", SheathConfig,
                              {**self.values.get("limits", {}), **parts,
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
            self.values.get("tool_descriptions"), file=PROFILE_FILE, folder_files=folder_files)
        self.problems.extend(found)
        self.notices.extend(notices)

        refs, servers, found, notices = parse_tools_and_mcp(
            self.values.get("tools"), self.values.get("mcp"), root=self.root, file=PROFILE_FILE)
        self.problems.extend(found)
        self.notices.extend(notices)

        model = self.construct("model", ModelSpec, self.values.get("model", {}))
        behaviors = self.construct("behaviors", Behaviors, self.values.get("behaviors", {}))
        roles = self.load_roles()
        config = self.build_config(model.name if model is not None else None)
        spawn = self.build_spawn()
        if self.problems:
            raise self.fail()
        self.collect_notices()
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
        )
