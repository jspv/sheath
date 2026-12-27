"""Test cases for a profile: ``tests/<name>.toml`` files and the deterministic checks on a run.

A case names a task, optional input files from the profile folder, a time limit and one or more
``[[check]]`` tables, each with exactly one check kind. Cases are read and checked like the
profile's own files, with the same key-table forms, so every problem is reported at once and the
JSON Schema (``case_schema``) cannot disagree with the loader. ``evaluate`` judges one check
against a ``RunRecord`` of what a run produced; it never calls a model.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

from .paths import PathEscapesRootError, safe_path
from .profile_tables import Key, Table, _Checker
from .profiles import ProfileError

TESTS_DIR = "tests"
DEFAULT_TIMEOUT_S = 600.0

_TEXT = r"[\s\S]*\S[\s\S]*"
_TEXT_HINT = "text that is not empty"

# The check kinds, in the order errors list them.
CHECK_KINDS = ("answer_contains", "answer_not_contains", "answer_matches", "tool_called",
               "tool_not_called", "file_exists", "handle_kind")
HANDLE_KINDS = ("json", "text", "dataframe", "binary")


def _text_key(doc: str) -> Key:
    return Key(str, pattern=_TEXT, pattern_hint=_TEXT_HINT, doc=doc)


CHECK_TABLE = Table(doc="One check on the run; set exactly one key.", keys={
    "answer_contains": _text_key("The final answer contains this text (case-sensitive)."),
    "answer_not_contains": _text_key("The final answer does not contain this text."),
    "answer_matches": _text_key("A Python regular expression the final answer matches "
                                "(re.search)."),
    "tool_called": _text_key("A tool the top agent or any sub-agent role called."),
    "tool_not_called": _text_key("A tool that no agent called."),
    "file_exists": _text_key("A path, relative to the run's workspace, that exists after the "
                             "run."),
    "handle_kind": Key(Literal[HANDLE_KINDS],
                       doc="At least one handle of this kind was produced."),
})

CASE_DOCUMENT = Table(doc="A test case for a profile (tests/<name>.toml). Its checks are the "
                          "[[check]] tables, each an entry of the check array.", keys={
    "task": Key(str, required=True, pattern=_TEXT, pattern_hint=_TEXT_HINT,
                doc="The task given to the agent."),
    "inputs": Key(tuple[str, ...], default=(),
                  doc="Files in the profile folder staged for the run."),
    "timeout_s": Key(float, default=DEFAULT_TIMEOUT_S,
                     doc="Seconds the run may take; a positive number."),
})

CHECK_KEY = "check"


# --- what a case and a run are ---------------------------------------------------------------

@dataclass(frozen=True)
class Check:
    kind: str
    value: str


@dataclass(frozen=True)
class Case:
    name: str
    file: str
    task: str
    inputs: tuple[Path, ...]
    timeout_s: float
    checks: tuple[Check, ...]


@dataclass(frozen=True)
class RunRecord:
    """What a run produced. A ``tools_used`` entry is ``(agent, tool)``; agent ``None`` is the
    top agent."""

    final_text: str
    tools_used: tuple[tuple[str | None, str], ...]
    handle_kinds: tuple[str, ...]
    workspace: Path | None
    error: str | None = None


@dataclass(frozen=True)
class CheckResult:
    check: Check
    passed: bool
    detail: str


# --- loading ---------------------------------------------------------------------------------

def _leaves_folder(path: str) -> bool:
    """Whether a relative path is absolute or climbs out with ``..``, lexically."""
    return (PurePosixPath(path).is_absolute() or PureWindowsPath(path).is_absolute()
            or ".." in PurePosixPath(path.replace("\\", "/")).parts)


class _CaseLoader(_Checker):
    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root
        self._given: set[str] = set()

    def read(self, path: Path, rel: str) -> dict[str, Any] | None:
        try:
            resolved = safe_path(self.root, rel)
        except PathEscapesRootError:
            self.problem("", "resolves outside the profile folder; it was not read.",
                         "replace the link with the file itself.", file=rel)
            return None
        if not resolved.is_file():
            self.problem("", "is not a file.", "make it a regular file.", file=rel)
            return None
        try:
            return tomllib.loads(resolved.read_text(encoding="utf-8"))
        except tomllib.TOMLDecodeError as e:
            self.problem("", f"is not valid TOML: {e}.",
                         "correct the syntax at that line and column.", file=rel)
        except UnicodeDecodeError:
            self.problem("", "is not valid UTF-8 text.", "save it as UTF-8.", file=rel)
        except OSError as e:
            self.problem("", f"cannot be read ({e.strerror or e}).",
                         "check the file's permissions.", file=rel)
        return None

    def input_path(self, raw: str, key: str, rel: str) -> Path | None:
        fix = "name a file inside the profile folder (paths are relative to it)."
        if _leaves_folder(raw):
            self.problem(key, f"{json.dumps(raw)} leaves the profile folder; it was not read.",
                         fix, file=rel)
            return None
        try:
            resolved = safe_path(self.root, raw)
        except PathEscapesRootError:
            self.problem(key, f"{json.dumps(raw)} resolves outside the profile folder; it was "
                         "not read.", fix, file=rel)
            return None
        except (OSError, ValueError) as e:
            self.problem(key, f"is not a usable path ({getattr(e, 'strerror', None) or e}).",
                         fix, file=rel)
            return None
        if not resolved.exists():
            self.problem(key, f"{json.dumps(raw)} does not exist.",
                         "create it, or correct the path (relative to the profile folder).",
                         file=rel)
            return None
        return resolved

    def load_checks(self, raw: Any, rel: str) -> tuple[Check, ...]:
        if not isinstance(raw, list) or not raw or not all(isinstance(c, dict) for c in raw):
            if CHECK_KEY in self._given:
                self.problem(CHECK_KEY, "must be an array of tables, with at least one entry.",
                             "write each check as a [[check]] table.", file=rel)
            else:
                self.problem(CHECK_KEY, "missing required [[check]] table.",
                             "add at least one [[check]] with one check key, e.g. "
                             'answer_contains = "text".', file=rel)
            return ()
        tables = {"": CHECK_TABLE}
        checks: list[Check] = []
        for i, item in enumerate(raw):
            prefix = f"{CHECK_KEY}[{i}]"
            before = len(self.problems)
            values = self.check_table(prefix, item, CHECK_TABLE, file=rel, tables=tables)
            if len(self.problems) > before:
                continue
            if len(values) != 1:
                known = ", ".join(CHECK_KINDS)
                if not values:
                    self.problem(prefix, "has no check.", f"set one of: {known}.", file=rel)
                else:
                    self.problem(prefix, f"has {len(values)} checks ({', '.join(values)}); "
                                 "a check holds exactly one.",
                                 "put each in its own [[check]] table.", file=rel)
                continue
            (kind, value), = values.items()
            if kind == "answer_matches":
                try:
                    re.compile(value)
                except re.error as e:
                    self.problem(f"{prefix}.{kind}", f"is not a valid regular expression: {e}.",
                                 "write a Python regular expression (re.search).", file=rel)
                    continue
            if kind == "file_exists" and _leaves_folder(value):
                self.problem(f"{prefix}.{kind}", f"{json.dumps(value)} leaves the run's "
                             "workspace.", "name a path inside the workspace: relative, with "
                             "no .. segment.", file=rel)
                continue
            checks.append(Check(kind, value))
        return tuple(checks)

    def load_case(self, name: str, path: Path) -> Case | None:
        rel = f"{TESTS_DIR}/{path.name}"
        before = len(self.problems)
        doc = self.read(path, rel)
        if doc is None:
            return None
        self._given = set(doc)
        body = {k: v for k, v in doc.items() if k != CHECK_KEY}
        values = self.check_table("", body, CASE_DOCUMENT, file=rel,
                                  tables={"": CASE_DOCUMENT})
        if values.get("timeout_s", 1.0) <= 0:
            self.problem("timeout_s", "must be positive.", "set a number of seconds above 0.",
                         file=rel)
        inputs = []
        for i, raw in enumerate(values.get("inputs", ())):
            resolved = self.input_path(raw, f"inputs[{i}]", rel)
            if resolved is not None:
                inputs.append(resolved)
        checks = self.load_checks(doc.get(CHECK_KEY), rel)
        if len(self.problems) > before or "task" not in values:
            return None
        return Case(name=name, file=rel, task=values["task"], inputs=tuple(inputs),
                    timeout_s=values.get("timeout_s", DEFAULT_TIMEOUT_S), checks=checks)


def load_cases(profile_root: Path | str, names: Sequence[str] | None = None
               ) -> tuple[Case, ...]:
    """The cases in ``<profile_root>/tests/*.toml``, sorted by name (the file stem), or only
    those in ``names``. Raises ``ProfileError`` carrying every problem found."""
    root = Path(profile_root)
    loader = _CaseLoader(root)
    folder = root / TESTS_DIR
    files: dict[str, Path] = {}
    if folder.is_dir():
        for entry in sorted(folder.iterdir(), key=lambda e: e.name):
            if entry.suffix == ".toml" and not entry.is_dir():
                files[entry.name[:-len(".toml")]] = entry
    wanted = list(files)
    if names is not None:
        for name in names:
            if name not in files:
                known = ", ".join(files) or "none"
                loader.problem("", f"no test case named {json.dumps(name)}.",
                               f"name one of the cases in tests/ (known: {known}).",
                               file=TESTS_DIR)
        wanted = [n for n in files if n in set(names)]
    cases = []
    for name in wanted:
        case = loader.load_case(name, files[name])
        if case is not None:
            cases.append(case)
    if loader.problems:
        raise ProfileError(loader.problems)
    return tuple(cases)


# --- evaluating ------------------------------------------------------------------------------

def _who(agent: str | None) -> str:
    return "the top agent" if agent is None else f"role {json.dumps(agent)}"


def _excerpt(text: str, limit: int = 200) -> str:
    text = text if len(text) <= limit else text[:limit] + "..."
    return json.dumps(text)


def evaluate(check: Check, run: RunRecord) -> CheckResult:
    """Judge one check against what a run produced. Deterministic; never raises on a bad
    check, it fails with a detail instead."""
    kind, value = check.kind, check.value
    quoted = json.dumps(value)

    def result(passed: bool, detail: str) -> CheckResult:
        return CheckResult(check, passed, detail)

    if kind == "answer_contains":
        if value in run.final_text:
            return result(True, f"the answer contains {quoted}.")
        return result(False, f"looked for {quoted} in the answer; it is not there. "
                      f"Answer: {_excerpt(run.final_text)}")
    if kind == "answer_not_contains":
        if value not in run.final_text:
            return result(True, f"the answer does not contain {quoted}.")
        return result(False, f"the answer should not contain {quoted}, but it does. "
                      f"Answer: {_excerpt(run.final_text)}")
    if kind == "answer_matches":
        try:
            found = re.search(value, run.final_text)
        except re.error as e:
            return result(False, f"{quoted} is not a valid regular expression: {e}.")
        if found:
            return result(True, f"the answer matches {quoted} (found {_excerpt(found.group(0))}).")
        return result(False, f"looked for a match of {quoted} in the answer; none found. "
                      f"Answer: {_excerpt(run.final_text)}")
    if kind == "tool_called":
        callers = sorted({a or "" for a, t in run.tools_used if t == value})
        if callers:
            names = ", ".join(_who(a or None) for a in callers)
            return result(True, f"tool {quoted} was called by {names}.")
        used = ", ".join(sorted({t for _, t in run.tools_used})) or "none"
        return result(False, f"looked for a call to tool {quoted}; none was made. "
                      f"Tools used: {used}.")
    if kind == "tool_not_called":
        callers = sorted({a or "" for a, t in run.tools_used if t == value})
        if not callers:
            return result(True, f"tool {quoted} was not called.")
        names = ", ".join(_who(a or None) for a in callers)
        return result(False, f"tool {quoted} should not be called, but {names} called it.")
    if kind == "file_exists":
        if run.workspace is None:
            return result(False, f"looked for {quoted} in the workspace; the run kept no "
                          "workspace.")
        try:
            target = safe_path(run.workspace, value)
        except PathEscapesRootError:
            return result(False, f"{quoted} resolves outside the workspace (a symlink or path "
                          "leaves it), so it was not looked at.")
        except (OSError, ValueError) as e:
            return result(False, f"{quoted} is not a usable path ({e}).")
        if target.exists():
            return result(True, f"{quoted} exists in the workspace.")
        return result(False, f"looked for {quoted} in the workspace; it is not there.")
    if kind == "handle_kind":
        if value in run.handle_kinds:
            return result(True, f"a handle of kind {quoted} was produced.")
        found = ", ".join(sorted(set(run.handle_kinds))) or "none"
        return result(False, f"looked for a handle of kind {quoted}; handle kinds produced: "
                      f"{found}.")
    return result(False, f"unknown check kind {json.dumps(kind)}; known: "
                  f"{', '.join(CHECK_KINDS)}.")
