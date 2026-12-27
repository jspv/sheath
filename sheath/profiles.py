"""Load and validate a profile folder: a ``sheath.toml`` plus Markdown that describe one agent.

``load_profile`` parses and checks a folder offline: it imports nothing the profile names and
opens no network connection. It returns a frozen ``Profile``, or raises ``ProfileError`` listing
every problem it found, each naming the file, the dotted key and the fix.

``PROFILE_TABLES`` (with ``TOP_LEVEL_KEYS``) is the one description of what ``sheath.toml`` may
contain. The loader checks against it and the JSON Schema is generated from it, so the two cannot
disagree. The config tables are derived from the config dataclasses, so a field added to one is
accepted without editing this module.
"""

from __future__ import annotations

import dataclasses
import datetime
import difflib
import json
import os
import re
import tomllib
import types
import unicodedata
import typing
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from .behaviors import Behaviors
from .bundles import BUNDLE_TOOL_NAMES
from .config import DocumentConfig, FetchConfig, SandboxConfig, SearchConfig, SheathConfig
from .paths import PathEscapesRootError, safe_path
from .prompts import PromptOverrides
from .subagents import SpawnPolicy, validate_spawn_policy

PROFILE_FILE = "sheath.toml"
SUPPORTED_FORMAT = 1
DEFAULT_INSTRUCTIONS = "instructions.md"
DEFAULT_BUNDLES = ("code", "files", "web")
RESERVED_FOLDERS = ("skills",)


# --- problems --------------------------------------------------------------------------------

@dataclass(frozen=True)
class Problem:
    """One error or notice: the file (relative to the profile folder), the dotted key (``""``
    for the file as a whole), what is wrong, and how to fix it."""

    file: str
    key: str
    message: str
    fix: str

    def __str__(self) -> str:
        return f"{self.file}: {self.key}: {self.message} Fix: {self.fix}"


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
    mcp: Mapping[str, McpSpec]           # noqa: F821  (defined with MCP support)
    subagents: Mapping[str, RoleSpec]    # noqa: F821  (defined with sub-agent roles)
    spawn: SpawnPolicy | None
    notices: tuple[Problem, ...]


# --- the key table ---------------------------------------------------------------------------

class _NoDefault:
    def __repr__(self) -> str:
        return "NO_DEFAULT"


NO_DEFAULT: Any = _NoDefault()   # a Key with no default to show (required, or computed)


@dataclass(frozen=True)
class Key:
    """One key of a table. ``type`` is a Python annotation: ``str``, ``int``, ``float``,
    ``bool``, a ``Literal`` of strings or integers, ``tuple[X, ...]`` (a TOML array) of those, or
    ``X | None`` (TOML has no null, so ``None`` only means the key may be left out)."""

    type: Any
    required: bool = False
    default: Any = NO_DEFAULT
    pattern: str | None = None           # a regex a string value must match in full
    pattern_hint: str = ""               # the pattern in words, for errors
    doc: str = ""


@dataclass(frozen=True)
class Table:
    """One ``[table]`` of ``sheath.toml``. ``target`` is the dataclass its keys come from, if
    any. ``forbidden`` maps keys a profile must never set to the fix that says where they go."""

    keys: Mapping[str, Key]
    required: bool = False
    doc: str = ""
    target: type | None = None
    forbidden: Mapping[str, str] = field(default_factory=dict)


def _strip_optional(tp: Any) -> Any:
    if typing.get_origin(tp) in (typing.Union, types.UnionType):
        args = [a for a in typing.get_args(tp) if a is not type(None)]
        if len(args) == 1:
            return args[0]
    return tp


def _is_supported(tp: Any, *, in_array: bool = False) -> bool:
    tp = _strip_optional(tp)
    origin = typing.get_origin(tp)
    if origin is Literal:
        return all(isinstance(a, (str, int)) and not isinstance(a, bool)
                   for a in typing.get_args(tp))
    if origin is tuple:
        args = typing.get_args(tp)
        return (not in_array and len(args) == 2 and args[1] is Ellipsis
                and _is_supported(args[0], in_array=True))
    return tp in (str, int, float, bool)


def _dataclass_keys(cls: type, *, exclude: tuple[str, ...] = (),
                    changes: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Key]:
    """The keys of a table that sets ``cls``'s fields, minus ``exclude``. A field type the
    loader cannot check fails here, at import, rather than being accepted unchecked."""
    hints = typing.get_type_hints(cls)
    keys: dict[str, Key] = {}
    for f in dataclasses.fields(cls):
        if f.name in exclude:
            continue
        tp = hints[f.name]
        if not _is_supported(tp):
            raise TypeError(f"{cls.__name__}.{f.name}: type {tp!r} cannot be set from a profile; "
                            f"exclude it or teach sheath.profiles to check it")
        required = f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
        default = NO_DEFAULT if f.default is dataclasses.MISSING else f.default
        keys[f.name] = Key(tp, required=required, default=default)
    for name, change in (changes or {}).items():
        keys[name] = dataclasses.replace(keys[name], **change)
    return keys


_REF_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*"
_REF_HINT = 'a "module:attr" reference, such as "mypkg.clients:make_client"'

TOP_LEVEL_KEYS: Mapping[str, Key] = MappingProxyType({
    "format": Key(Literal[SUPPORTED_FORMAT], required=True,
                  doc=f"The profile format; this version of sheath reads {SUPPORTED_FORMAT}."),
})

PROFILE_TABLES: Mapping[str, Table] = MappingProxyType({
    "agent": Table(required=True, doc="The agent this profile describes.", keys={
        "name": Key(str, required=True, doc="The agent's name."),
        "description": Key(str, default="", doc="What the agent is for."),
        "instructions": Key(str, default=DEFAULT_INSTRUCTIONS,
                            doc="The domain prompt: a Markdown file, relative to the folder."),
        "bundles": Key(tuple[Literal[tuple(BUNDLE_TOOL_NAMES)], ...], default=DEFAULT_BUNDLES,
                       doc="The tool bundles the agent gets."),
    }),
    "model": Table(required=True, target=ModelSpec,
                   doc="The model, and how its chat client is built.",
                   keys=_dataclass_keys(ModelSpec, changes={
                       "client_factory": {"pattern": _REF_PATTERN, "pattern_hint": _REF_HINT}})),
    "behaviors": Table(target=Behaviors, doc="Opt-in agent behaviors.",
                       keys=_dataclass_keys(Behaviors)),
    "limits": Table(target=SheathConfig, doc="SheathConfig fields.",
                    keys=_dataclass_keys(SheathConfig, exclude=(
                        "model", "root_dir", "cleanup", "sandbox", "fetch", "search",
                        "documents"))),
    "sandbox": Table(target=SandboxConfig, doc="SandboxConfig fields: how run_python runs.",
                     keys=_dataclass_keys(SandboxConfig)),
    "fetch": Table(target=FetchConfig, doc="FetchConfig fields.",
                   keys=_dataclass_keys(FetchConfig)),
    "search": Table(target=SearchConfig, doc="SearchConfig fields.",
                    keys=_dataclass_keys(SearchConfig, exclude=("api_key",)),
                    forbidden={"api_key": "remove it and set TAVILY_API_KEY in the environment "
                                          "or in .env instead."}),
    "documents": Table(target=DocumentConfig, doc="DocumentConfig fields.",
                       keys=_dataclass_keys(DocumentConfig)),
    "spawn": Table(target=SpawnPolicy,
                   doc="SpawnPolicy fields: bounds on sub-agents the model creates; omit the "
                       "table for no spawning.",
                   keys=_dataclass_keys(SpawnPolicy)),
})

# The tables whose values become SheathConfig's nested configs (field name == table name).
_CONFIG_PARTS = ("sandbox", "fetch", "search", "documents")


# --- value checks ----------------------------------------------------------------------------

_NOUNS: dict[Any, tuple[str, str]] = {
    str: ("a string", "strings"), int: ("an integer", "integers"),
    float: ("a number", "numbers"), bool: ("a boolean (true or false)", "booleans"),
}


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, (tuple, list)):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    return repr(value)


def _choices(values: typing.Iterable[Any]) -> str:
    return ", ".join(_toml_value(v) for v in values)


def _describe(tp: Any, *, plural: bool = False) -> str:
    tp = _strip_optional(tp)
    origin = typing.get_origin(tp)
    if origin is Literal:
        return "values from: " + _choices(typing.get_args(tp)) if plural else \
            "one of: " + _choices(typing.get_args(tp))
    if origin is tuple:
        return "an array of " + _describe(typing.get_args(tp)[0], plural=True)
    return _NOUNS[tp][1 if plural else 0]


def _kind(value: Any) -> str:
    """How a TOML value is named in errors (never the value itself)."""
    if isinstance(value, bool):
        return "a boolean"
    if isinstance(value, int):
        return "an integer"
    if isinstance(value, float):
        return "a float"
    if isinstance(value, str):
        return "a string"
    if isinstance(value, list):
        return "an array"
    if isinstance(value, dict):
        return "a table"
    if isinstance(value, (datetime.date, datetime.time)):
        return "a date or time"
    return type(value).__name__


def _coerce(value: Any, tp: Any) -> tuple[Any, str | None]:
    """``(converted, None)`` when ``value`` fits ``tp``, else ``(None, message)``. Arrays become
    tuples, an integer becomes a float where a float is declared, and a boolean is never taken
    for a number."""
    tp = _strip_optional(tp)
    origin = typing.get_origin(tp)
    if origin is Literal:
        allowed = typing.get_args(tp)
        kinds = {type(a) for a in allowed}
        if isinstance(value, bool) or type(value) not in kinds:
            return None, f"expected {_describe(tp)}; got {_kind(value)}."
        if value not in allowed:
            return None, f"{_toml_value(value)} is not one of: {_choices(allowed)}."
        return value, None
    if origin is tuple:
        if not isinstance(value, list):
            return None, f"expected {_describe(tp)}; got {_kind(value)}."
        items = []
        for i, item in enumerate(value, start=1):
            converted, error = _coerce(item, typing.get_args(tp)[0])
            if error is not None:
                return None, f"item {i}: {error}"
            items.append(converted)
        return tuple(items), None
    if tp is bool:
        ok = isinstance(value, bool)
    elif tp is int:
        ok = isinstance(value, int) and not isinstance(value, bool)
    elif tp is float:
        ok = isinstance(value, (int, float)) and not isinstance(value, bool)
        value = float(value) if ok else value
    else:
        ok = isinstance(value, tp)
    if not ok:
        return None, f"expected {_describe(tp)}; got {_kind(value)}."
    return value, None


def _type_fix(name: str, key: Key) -> str:
    tp = _strip_optional(key.type)
    item = typing.get_args(tp)[0] if typing.get_origin(tp) is tuple else tp
    if typing.get_origin(item) is Literal:
        return f"use {_describe(item, plural=item is not tp)}."
    example = ""
    if key.default is not NO_DEFAULT and key.default is not None:
        example = f", e.g. {name} = {_toml_value(key.default)}"
    return f"set it to {_describe(tp)}{example}."


def _where(table: str) -> str:
    return f"in [{table}]" if table else "at the top level (before any [table])"


def _known_keys(table: str) -> list[str]:
    if table:
        return list(PROFILE_TABLES[table].keys)
    return [*TOP_LEVEL_KEYS, *PROFILE_TABLES]


def _unknown_key_fix(name: str, table: str) -> str:
    """Point at the key that was probably meant: the same key in another table, else the
    closest key in this table, else the closest key in another table; then list this table's
    keys."""
    known = _known_keys(table)
    listing = f"Known keys {_where(table)}: {', '.join(known)}."
    others = {t: _known_keys(t) for t in ("", *PROFILE_TABLES) if t != table}
    exact = [t for t, keys in others.items() if name in keys]
    if exact:
        return (f'"{name}" belongs {" or ".join(_where(t) for t in exact)}; move it there. '
                f"{listing}")
    close = difflib.get_close_matches(name, known, n=1, cutoff=0.6)
    if close:
        return f'did you mean "{close[0]}"? {listing}'
    elsewhere = [k for keys in others.values() for k in keys]
    close = difflib.get_close_matches(name, elsewhere, n=1, cutoff=0.6)
    if close:
        tables = [t for t, keys in others.items() if close[0] in keys]
        return (f'did you mean "{close[0]}" {" or ".join(_where(t) for t in tables)}? '
                f"{listing}")
    return f"remove it. {listing}"


def _sentence(text: str) -> str:
    return text if text.endswith((".", "?", "!")) else text + "."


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


class _Loader:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.problems: list[Problem] = []
        self.notices: list[Problem] = []
        self.raw: dict[str, Any] = {}
        self.values: dict[str, dict[str, Any]] = {}
        self.bad_tables: set[str] = set()

    def problem(self, key: str, message: str, fix: str, *, file: str = PROFILE_FILE) -> None:
        self.problems.append(Problem(file, key, message, fix))
        self.bad_tables.add(key.split(".", 1)[0])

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

    def markdown(self, rel: str, *, key: str, explicit: bool) -> str | None:
        """The text of the Markdown file ``rel`` (from the folder), trailing newlines stripped.
        ``None`` when an implicit default is absent. A path that leaves the folder, through
        ``..``, an absolute path or a symlink, is an error and is never read."""
        if not rel.strip():
            self.problem(key, "is empty.",
                         "name a Markdown file in the profile folder, or remove the key.")
            return None
        if any(unicodedata.category(c).startswith("C") for c in rel):
            self.problem(key, "contains a control character.", "name a plain file path.")
            return None
        try:
            target = safe_path(self.root, rel)
            exists, is_file = target.exists(), target.is_file()
        except PathEscapesRootError:
            self.problem(key, f"{json.dumps(rel)} resolves outside the profile folder; it was "
                              "not read.",
                         "name a file inside the profile folder (paths are relative to it).")
            return None
        except (OSError, ValueError) as e:
            self.problem(key, f"is not a usable path ({getattr(e, 'strerror', None) or e}).",
                         "name a file inside the profile folder (paths are relative to it).")
            return None
        if not exists:
            if explicit:
                self.problem(key, f"{json.dumps(rel)} does not exist.",
                             "create it, or correct the path (relative to the profile folder).")
            return None
        if not is_file:
            self.problem(key, f"{json.dumps(rel)} is not a file.", "name a Markdown file.")
            return None
        text = self.read_text(target)
        return None if text is None else text.rstrip("\n")

    # -- checking tables --

    def check_document(self, doc: dict[str, Any]) -> None:
        for name, value in doc.items():
            if name == "format":
                self.check_format(value)
            elif name not in PROFILE_TABLES:
                self.problem(name, "unknown key.", _unknown_key_fix(name, ""))
            elif not isinstance(value, dict):
                self.problem(name, f"expected a table; got {_kind(value)}.",
                             f"write it as a [{name}] table.")
            else:
                self.values[name] = self.check_table(name, value, PROFILE_TABLES[name])
        if "format" not in doc:
            self.problem("format", "missing required key.",
                         f"add `format = {SUPPORTED_FORMAT}` as the first line of sheath.toml.")
        for name, table in PROFILE_TABLES.items():
            if table.required and name not in doc:
                needed = ", ".join(k for k, key in table.keys.items() if key.required)
                self.problem(name, f"missing required table [{name}].",
                             f"add a [{name}] table with {needed}.")

    def check_format(self, value: Any) -> None:
        _, error = _coerce(value, TOP_LEVEL_KEYS["format"].type)
        if error is None:
            return
        fix = f"set `format = {SUPPORTED_FORMAT}`, the format this version of sheath reads"
        if isinstance(value, int) and not isinstance(value, bool):
            self.problem("format", f"unsupported format {value}.",
                         f"{fix}, or upgrade sheath if the profile needs a newer one.")
        else:
            self.problem("format", f"expected the integer {SUPPORTED_FORMAT}; got "
                                   f"{_kind(value)}.", f"{fix}.")

    def check_table(self, name: str, raw: dict[str, Any], table: Table) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, value in raw.items():
            dotted = f"{name}.{key}"
            if key in table.forbidden:
                self.problem(dotted, "cannot be set in a profile.", table.forbidden[key])
                continue
            spec = table.keys.get(key)
            if spec is None:
                self.problem(dotted, "unknown key.", _unknown_key_fix(key, name))
                continue
            converted, error = _coerce(value, spec.type)
            if error is not None:
                self.problem(dotted, error, _type_fix(key, spec))
                continue
            if spec.pattern is not None and not re.fullmatch(spec.pattern, converted):
                self.problem(dotted, f"is not {spec.pattern_hint}.",
                             f"write it as {spec.pattern_hint}.")
                continue
            out[key] = converted
        for key, spec in table.keys.items():
            if spec.required and key not in raw:
                self.problem(f"{name}.{key}", "missing required key.",
                             f"add {key} ({_describe(spec.type)}) to the [{name}] table.")
        return out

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
        if name in self.bad_tables:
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
        self.check_document(doc)
        self.check_model()

        agent = self.values.get("agent", {})
        raw_agent = doc.get("agent") if isinstance(doc.get("agent"), dict) else {}
        instructions = None
        if "instructions" not in raw_agent or "instructions" in agent:
            instructions = self.markdown(agent.get("instructions", DEFAULT_INSTRUCTIONS),
                                         key="agent.instructions",
                                         explicit="instructions" in raw_agent)

        model = self.construct("model", ModelSpec, self.values.get("model", {}))
        behaviors = self.construct("behaviors", Behaviors, self.values.get("behaviors", {}))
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
            prompt_overrides=None,
            tools=(),
            mcp=MappingProxyType({}),
            subagents=MappingProxyType({}),
            spawn=spawn,
            notices=tuple(self.notices),
        )
