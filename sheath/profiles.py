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
import datetime
import difflib
import json
import math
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
        where = f"{self.file}: {self.key}" if self.key else self.file
        return f"{where}: {self.message} Fix: {self.fix}"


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
#
# A file's shape is a ``Table``. Each ``Key`` has a form: a Python annotation for a value
# (``str``, ``int``, ``float``, ``bool``, a ``Literal`` of strings or integers,
# ``tuple[X, ...]`` for a TOML array of those, ``X | None`` for a key that may be left out, as
# TOML has no null), a ``Table`` (fixed keys), a ``MapOf`` (keys the author names, every value
# of one form), or a ``Choice`` (any one of several forms).

class _NoDefault:
    def __repr__(self) -> str:
        return "NO_DEFAULT"


NO_DEFAULT: Any = _NoDefault()   # a Key with no default to show (required, or computed)


@dataclass(frozen=True)
class Key:
    """One key. ``pattern`` (a regex matched in full) applies to a string value, or to every
    string of an array. ``nonempty`` refuses an empty array. ``fix`` replaces the generic fix
    for a missing or invalid value."""

    type: Any
    required: bool = False
    default: Any = NO_DEFAULT
    pattern: str | None = None
    pattern_hint: str = ""               # the pattern in words, for errors
    nonempty: bool = False
    fix: str = ""
    doc: str = ""


@dataclass(frozen=True)
class Table:
    """A table with fixed keys. ``target`` is the dataclass its keys come from, if any.
    ``forbidden`` maps keys a profile must never set to the fix that says where they go."""

    keys: Mapping[str, Key]
    doc: str = ""
    target: type | None = None
    forbidden: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class MapOf:
    """A table whose keys the author names (``[mcp.<name>]``, ``env = { NAME = ... }``), each
    name matching ``name_pattern`` and each value checked against ``value``."""

    value: Key
    name_pattern: str | None = None
    name_hint: str = ""
    doc: str = ""


@dataclass(frozen=True)
class Choice:
    """A value of any one of ``forms``: annotations, plus at most one ``Table`` or ``MapOf``,
    which a TOML table is checked against."""

    forms: tuple[Any, ...]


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


def _describe(form: Any, *, plural: bool = False) -> str:
    if isinstance(form, Key):
        return _describe(form.type, plural=plural)
    if isinstance(form, (Table, MapOf)):
        return "tables" if plural else "a table"
    if isinstance(form, Choice):
        return " or ".join(_describe(f, plural=plural) for f in form.forms)
    tp = _strip_optional(form)
    origin = typing.get_origin(tp)
    if origin is Literal:
        return ("values from: " if plural else "one of: ") + _choices(typing.get_args(tp))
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
    """``(converted, None)`` when ``value`` fits the annotation ``tp``, else ``(None, message)``.
    Arrays become tuples, an integer becomes a float where a float is declared, a boolean is
    never taken for a number, and a float must be finite (``inf`` would lift a limit)."""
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
        if ok and not math.isfinite(value):
            return None, "expected a finite number; got inf or nan."
        value = float(value) if ok else value
    else:
        ok = isinstance(value, tp)
    if not ok:
        return None, f"expected {_describe(tp)}; got {_kind(value)}."
    return value, None


def _type_fix(name: str, key: Key) -> str:
    if key.fix:
        return key.fix
    if isinstance(key.type, (Table, MapOf, Choice)):
        return f"use {_describe(key.type)}."
    tp = _strip_optional(key.type)
    item = typing.get_args(tp)[0] if typing.get_origin(tp) is tuple else tp
    if typing.get_origin(item) is Literal:
        return f"use {_describe(item, plural=item is not tp)}."
    example = ""
    if key.default is not NO_DEFAULT and key.default is not None:
        example = f", e.g. {name} = {_toml_value(key.default)}"
    return f"set it to {_describe(tp)}{example}."


def _key_text(name: str) -> str:
    """A key as TOML writes it in a dotted key: bare when it can be, else quoted."""
    return name if re.fullmatch(r"[A-Za-z0-9_-]+", name) else json.dumps(name)


def _join(prefix: str, name: str) -> str:
    return f"{prefix}.{_key_text(name)}" if prefix else _key_text(name)


def _where(path: str) -> str:
    return f"in [{path}]" if path else "at the top level (before any [table])"


def _table_set(root: Table) -> dict[str, Table]:
    """The tables of a file that unknown-key suggestions search, by display path: the top
    level (``""``), each table under it, and each named table (``mcp.<name>``)."""
    tables = {"": root}
    for name, key in root.keys.items():
        if isinstance(key.type, Table):
            tables[name] = key.type
        elif isinstance(key.type, MapOf) and isinstance(key.type.value.type, Table):
            tables[f"{name}.<name>"] = key.type.value.type
    return tables


def _unknown_key_fix(name: str, table: Table, tables: Mapping[str, Table]) -> str:
    """Point at the key that was probably meant: the same key in another table of the file,
    else the closest key in this table, else the closest key in another table; then list this
    table's keys. A table outside ``tables`` (an inline table) gets only its own keys."""
    path = next((p for p, t in tables.items() if t is table), None)
    known = list(table.keys)
    listing = (f"Known keys {_where(path)}: {', '.join(known)}." if path is not None
               else f"Known keys: {', '.join(known)}.")
    close = difflib.get_close_matches(name, known, n=1, cutoff=0.6)
    if path is None:
        return f'did you mean "{close[0]}"? {listing}' if close else f"remove it. {listing}"
    others = {p: t for p, t in tables.items() if p != path}
    exact = [(p, t.keys[name]) for p, t in others.items() if name in t.keys]
    if exact:
        p, key = exact[0]
        if isinstance(key.type, (Table, MapOf)):
            return f'"{name}" is a table: put it under [{_join(p, name)}]. {listing}'
        return (f'"{name}" belongs {" or ".join(_where(p) for p, _ in exact)}; move it there. '
                f"{listing}")
    if close:
        return f'did you mean "{close[0]}"? {listing}'
    elsewhere = [k for t in others.values() for k in t.keys]
    close = difflib.get_close_matches(name, elsewhere, n=1, cutoff=0.6)
    if close:
        found = [p for p, t in others.items() if close[0] in t.keys]
        return (f'did you mean "{close[0]}" {" or ".join(_where(p) for p in found)}? '
                f"{listing}")
    return f"remove it. {listing}"


def _sentence(text: str) -> str:
    return text if text.endswith((".", "?", "!")) else text + "."


class _Checker:
    """Checks TOML values against the key table, collecting every problem."""

    def __init__(self) -> None:
        self.problems: list[Problem] = []
        self.bad: set[tuple[str, str]] = set()   # (file, top-level key) with a problem

    def problem(self, key: str, message: str, fix: str, *, file: str = PROFILE_FILE) -> None:
        self.problems.append(Problem(file, key, message, fix))
        self.bad.add((file, key.split(".", 1)[0]))

    def check_document(self, doc: Mapping[str, Any], root: Table, *, file: str) -> dict:
        return self.check_table("", doc, root, file=file, tables=_table_set(root))

    def check_table(self, prefix: str, raw: Mapping[str, Any], table: Table, *, file: str,
                    tables: Mapping[str, Table]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name, value in raw.items():
            dotted = _join(prefix, name)
            if name in table.forbidden:
                self.problem(dotted, "cannot be set in a profile.", table.forbidden[name],
                             file=file)
                continue
            key = table.keys.get(name)
            if key is None:
                self.problem(dotted, "unknown key.", _unknown_key_fix(name, table, tables),
                             file=file)
                continue
            ok, converted = self.check_value(value, key, dotted, name, file=file, tables=tables)
            if ok:
                out[name] = converted
        for name, key in table.keys.items():
            if key.required and name not in raw:
                dotted = _join(prefix, name)
                if key.fix:
                    fix = key.fix
                elif isinstance(key.type, Table):
                    needed = ", ".join(k for k, sub in key.type.keys.items() if sub.required)
                    fix = f"add a [{dotted}] table" + (f" with {needed}." if needed else ".")
                else:
                    fix = f"add {name} ({_describe(key)}) {_where(prefix)}."
                what = "table" if isinstance(key.type, (Table, MapOf)) else "key"
                self.problem(dotted, f"missing required {what}.", fix, file=file)
        return out

    def check_value(self, value: Any, key: Key, dotted: str, name: str, *, file: str,
                    tables: Mapping[str, Table]) -> tuple[bool, Any]:
        form = key.type
        if isinstance(form, Choice):
            nested = [f for f in form.forms if isinstance(f, (Table, MapOf))]
            if isinstance(value, dict) and nested:
                form = nested[0]
            else:
                for alternative in form.forms:
                    if not isinstance(alternative, (Table, MapOf)) and \
                            _coerce(value, alternative)[1] is None:
                        form = alternative
                        break
                else:
                    self.problem(dotted, f"expected {_describe(form)}; got {_kind(value)}.",
                                 _type_fix(name, key), file=file)
                    return False, None
        if isinstance(form, Table):
            if not isinstance(value, dict):
                self.problem(dotted, f"expected a table; got {_kind(value)}.",
                             f"write it as a [{dotted}] table.", file=file)
                return False, None
            return True, self.check_table(dotted, value, form, file=file, tables=tables)
        if isinstance(form, MapOf):
            if not isinstance(value, dict):
                self.problem(dotted, f"expected a table; got {_kind(value)}.",
                             f"write it as a table of {_describe(form.value, plural=True)}.",
                             file=file)
                return False, None
            out = {}
            for item_name, item in value.items():
                item_dotted = _join(dotted, item_name)
                if form.name_pattern is not None and \
                        not re.fullmatch(form.name_pattern, item_name):
                    self.problem(item_dotted, "is not a valid name.",
                                 f"use {form.name_hint or 'another name'}.", file=file)
                    continue
                ok, converted = self.check_value(item, form.value, item_dotted, item_name,
                                                 file=file, tables=tables)
                if ok:
                    out[item_name] = converted
            return True, out
        converted, error = _coerce(value, form)
        if error is not None:
            self.problem(dotted, error, _type_fix(name, key), file=file)
            return False, None
        if key.pattern is not None:
            strings = converted if isinstance(converted, tuple) else (converted,)
            for i, s in enumerate(strings, start=1):
                if isinstance(s, str) and not re.fullmatch(key.pattern, s):
                    where = f"item {i}: " if isinstance(converted, tuple) else ""
                    self.problem(dotted, f"{where}is not {key.pattern_hint}.",
                                 f"write it as {key.pattern_hint}.", file=file)
                    return False, None
        if key.nonempty and converted == ():
            fix = (f"omit the key for the default, or list the {name} you want."
                   if key.default is not NO_DEFAULT else f"list at least one of the {name}.")
            self.problem(dotted, "is empty.", fix, file=file)
            return False, None
        return True, converted


def check_document(doc: Mapping[str, Any], root: Table, *, file: str
                   ) -> tuple[dict[str, Any], list[Problem]]:
    """Check a parsed TOML document against ``root``: ``(valid values, problems)``. Problems
    name ``file``. Only the values that passed are returned."""
    checker = _Checker()
    values = checker.check_document(doc, root, file=file)
    return values, checker.problems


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
