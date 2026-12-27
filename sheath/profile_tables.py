"""The key-table forms and the checker behind profile files.

A file's shape is a ``Table`` of ``Key``s; ``MapOf`` and ``Choice`` describe keys the author
names and values of one of several forms. ``check_document`` checks a parsed TOML document
against a root table and collects every problem. The profile loader, the role files and the
JSON Schema generator all read these forms, so they cannot disagree.
"""

from __future__ import annotations

import dataclasses
import datetime
import difflib
import json
import math
import re
import typing
import types
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal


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


class _ItemError(str):
    """A message about one item of an array; ``index`` is its 0-based position."""

    index: int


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
        for i, item in enumerate(value):
            converted, error = _coerce(item, typing.get_args(tp)[0])
            if error is not None:
                message = _ItemError(error)
                message.index = i
                return None, message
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

    def problem(self, key: str, message: str, fix: str, *, file: str) -> None:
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
                before = len(self.problems)
                ok, converted = self.check_value(item, form.value, item_dotted, item_name,
                                                 file=file, tables=tables)
                # A named table with a problem inside is dropped whole, not returned half-checked.
                if ok and len(self.problems) == before:
                    out[item_name] = converted
            return True, out
        converted, error = _coerce(value, form)
        if error is not None:
            at = f"{dotted}[{error.index}]" if isinstance(error, _ItemError) else dotted
            self.problem(at, str(error), _type_fix(name, key), file=file)
            return False, None
        if key.pattern is not None:
            strings = converted if isinstance(converted, tuple) else (converted,)
            for i, s in enumerate(strings, start=1):
                if isinstance(s, str) and not re.fullmatch(key.pattern, s):
                    at = f"{dotted}[{i - 1}]" if isinstance(converted, tuple) else dotted
                    self.problem(at, f"is not {key.pattern_hint}.",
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
