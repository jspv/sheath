"""Test cases for a profile: ``tests/<name>.toml`` files and the deterministic checks on a run.

A case names a task, optional input files from the profile folder, a time limit and one or more
``[[check]]`` tables, each with exactly one check kind. Cases are read and checked like the
profile's own files, with the same key-table forms, so every problem is reported at once and the
JSON Schema (``case_schema``) cannot disagree with the loader. ``evaluate`` judges one check
against a ``RunRecord`` of what a run produced; it never calls a model.

``test_profile`` (and its async twin ``atest_profile``) runs the cases: each in a conversation
of its own, with its inputs staged, its tool calls recorded and its workspace kept, and returns
a ``ProfileTestReport`` of every check, the answer, the tools used and the lock check's report.
"""

from __future__ import annotations

import json
import os
import re
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any, Literal

from .paths import PathEscapesRootError, safe_path
from .profile_tables import Key, Table, _Checker
from .profiles import ProfileError

if TYPE_CHECKING:
    from .profiles import Profile
    from .status import StatusEvent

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
                     doc="Seconds the model run may take (building the agent, starting MCP "
                         "servers and staging inputs are not counted); a positive number."),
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
        if self._exposes_profile(key, raw, PurePosixPath(raw.replace("\\", "/")).parts, rel):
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
        # Again on the resolved path, so a link to one of these is refused too.
        if self._exposes_profile(key, raw, resolved.relative_to(self.root.resolve()).parts, rel):
            return None
        if not resolved.exists():
            self.problem(key, f"{json.dumps(raw)} does not exist.",
                         "create it, or correct the path (relative to the profile folder).",
                         file=rel)
            return None
        return resolved

    def _exposes_profile(self, key: str, raw: str, parts: tuple[str, ...], rel: str) -> bool:
        """Refuse an input that is the profile folder itself, ``sheath.lock``, or any path
        through a ``.env`` or ``.sheath``: staged, the model could read its secrets, its lock
        or old workspaces. ``parts`` is the path relative to the folder."""
        names = [part.casefold() for part in parts if part not in ("", ".")]
        if not names:
            what = "is the profile folder itself, with its .env, sheath.lock and workspaces"
        elif names == ["sheath.lock"]:
            what = "is the profile's sheath.lock"
        elif ".env" in names:
            what = "is or is inside a .env file, which holds secrets"
        elif ".sheath" in names:
            what = "is or is inside .sheath, which holds old workspaces"
        else:
            return False
        self.problem(key, f"{json.dumps(raw)} {what}; staged, the model could read it, so it "
                     "was not read.", "name the fixture files, or a fixtures folder.", file=rel)
        return True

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


# --- running ---------------------------------------------------------------------------------

@dataclass(frozen=True)
class CaseResult:
    """One case's run. ``passed`` is false when ``error`` is set (a run error, a timeout or an
    exception), whatever the checks say. ``drift`` holds every notice the lock check gave for
    the run, not only drift (the drift report, the ``not locked`` line, the no-lock notice, a
    check that could not run), or ``None``; the text report labels it ``lock:``. It never
    fails a case.
    ``workspace`` is the kept workspace, or ``None`` when none was made."""

    name: str
    passed: bool
    checks: tuple[CheckResult, ...]
    final_text: str
    tools_used: tuple[tuple[str | None, str], ...]
    drift: str | None
    workspace: Path | None
    error: str | None
    seconds: float


@dataclass(frozen=True)
class ProfileTestReport:
    """Every case's result, in case-name order. ``model_override`` is the ``model=`` the run
    gave the top agent in place of the profile's, or ``None``."""

    profile: str
    model_override: str | None
    cases: tuple[CaseResult, ...]

    @property
    def exit_code(self) -> int:
        """2 when any case had a run error, else 1 when any check failed or no case ran (as
        ``sheath test`` exits for a profile with no cases), else 0."""
        if not self.cases:
            return 1
        if any(c.error is not None for c in self.cases):
            return 2
        return 0 if all(c.passed for c in self.cases) else 1

    def format(self) -> str:
        """The text report: a summary, then per case each check's pass or fail, the answer,
        the tools used, the lock check's report and the kept workspace."""
        errors = sum(c.error is not None for c in self.cases)
        passed = sum(c.passed for c in self.cases)
        failed = len(self.cases) - passed - errors
        lines = [f"sheath test {self.profile}: {len(self.cases)} case"
                 f"{'' if len(self.cases) == 1 else 's'}, {passed} passed, {failed} failed, "
                 f"{errors} error{'' if errors == 1 else 's'}"]
        if self.model_override is not None:
            lines.append(f"model overridden: {self.model_override} (the top agent only; the "
                         "lock check reports the change as drift)")
        if not self.cases:
            lines.append("no test cases (add tests/<name>.toml to the profile)")
        for case in self.cases:
            status = "ERROR" if case.error is not None else "PASS" if case.passed else "FAIL"
            lines += ["", f"{status} {case.name} ({case.seconds:.1f}s)"]
            if case.error is not None:
                lines.append(_indented("error: ", case.error))
            for r in case.checks:
                mark = "pass" if r.passed else "FAIL"
                lines.append(f"  {mark} {r.check.kind} {json.dumps(r.check.value)}: {r.detail}")
            lines.append(_indented("answer: ", case.final_text or "(none)"))
            lines.append(f"  tools: {_tools_line(case.tools_used)}")
            if case.drift:
                lines.append(_indented("lock: ", case.drift))
            lines.append(f"  workspace: {case.workspace if case.workspace else '(none)'}")
        return "\n".join(lines) + "\n"

    def to_json(self) -> dict[str, Any]:
        """The report as JSON-ready data, with the same fields as the text report."""
        return {
            "profile": self.profile,
            "model_override": self.model_override,
            "exit_code": self.exit_code,
            "cases": [{
                "name": c.name,
                "passed": c.passed,
                "checks": [{"kind": r.check.kind, "value": r.check.value, "passed": r.passed,
                            "detail": r.detail} for r in c.checks],
                "final_text": c.final_text,
                "tools_used": [[agent, tool] for agent, tool in c.tools_used],
                "drift": c.drift,
                "workspace": None if c.workspace is None else str(c.workspace),
                "error": c.error,
                "seconds": float(c.seconds),
            } for c in self.cases],
        }


def _indented(label: str, text: str) -> str:
    """``text`` under ``label``, each later line lined up beneath the first."""
    pad = "  " + " " * len(label)
    first, *rest = text.splitlines() or [""]
    return "\n".join([f"  {label}{first}", *(pad + line for line in rest)])


def _tools_line(tools_used: tuple[tuple[str | None, str], ...]) -> str:
    counts: dict[tuple[str | None, str], int] = {}
    for call in tools_used:
        counts[call] = counts.get(call, 0) + 1
    if not counts:
        return "none"
    return ", ".join((tool if agent is None else f"{agent}: {tool}")
                     + (f" (x{n})" if n > 1 else "") for (agent, tool), n in counts.items())


class _Recorder:
    """The tool calls of one case's run, as ``(agent, tool)``; agent ``None`` is the top agent.
    ``middleware(path)`` is the ``_observe`` hook ``Sheath.from_profile`` takes."""

    def __init__(self) -> None:
        self.calls: list[tuple[str | None, str]] = []

    def middleware(self, path: str) -> list:
        from agent_framework import FunctionMiddleware

        calls, agent = self.calls, (path or None)

        class _RecordToolCalls(FunctionMiddleware):
            async def process(self, context: Any, call_next: Any) -> None:
                calls.append((agent, str(context.function.name)))
                await call_next()

        return [_RecordToolCalls()]


def _override_model(profile: Profile, model: str) -> Profile:
    """``profile`` with ``model`` for its top agent only: ``[model] name`` (the client built
    for the top agent) and ``config.model`` (what the default OpenAI client is built for). A
    role with no model of its own is given the profile's, so it keeps the one it ran with."""
    import dataclasses
    from types import MappingProxyType

    original = profile.model.name
    roles = {name: role if role.model is not None else dataclasses.replace(role, model=original)
             for name, role in profile.subagents.items()}
    return dataclasses.replace(
        profile, model=dataclasses.replace(profile.model, name=model),
        config=dataclasses.replace(profile.config, model=model),
        subagents=MappingProxyType(roles))


def _conversation_id(case: Case) -> str:
    import uuid

    from .paths import validate_segment

    wanted = f"test-{case.name}-{uuid.uuid4().hex[:8]}"
    try:
        return validate_segment(wanted, what="conversation id")
    except ValueError:
        return f"test-{uuid.uuid4().hex}"


def _input_ids(inputs: Sequence[Path]) -> list[str]:
    """An id for each input, its file or folder name; a name already taken (ignoring case, as
    a case-insensitive file system does) gets ``-2``, ``-3``, ... before its suffix."""
    taken: set[str] = set()
    out = []
    for path in inputs:
        name = path.name
        stem, suffix = (path.stem, path.suffix) if path.is_file() else (name, "")
        n = 1
        while name.casefold() in taken:
            n += 1
            name = f"{stem}-{n}{suffix}"
        taken.add(name.casefold())
        out.append(name)
    return out


# A test seam: a test replaces it to make opening the conversation raise.
async def _open(sheath: Any, conv_id: str) -> Any:
    return await sheath.aopen(conv_id, keep=True)


async def _stage(conv: Any, inputs: Sequence[Path]) -> list[str]:
    """Stage each input (a file with ``aadd_input``, a folder with ``aadd_input_tree``), and
    return the workspace paths of the files, which the task names (the session announces the
    folders itself)."""
    named = []
    for path, input_id in zip(inputs, _input_ids(inputs)):
        if path.is_dir():
            await conv.aadd_input_tree(path, input_id=input_id)
        else:
            handle = await conv.aadd_input(path, input_id=input_id, name=input_id)
            named.append(f"{handle.path} (handle {handle.id})")
    return named


def _task_text(task: str, files: list[str]) -> str:
    if not files:
        return task
    return task + "\n\nInput files: " + "; ".join(files) + "."


async def _run_case(case: Case, profile: Profile, folder: str | None, *,
                    root_dir: str | os.PathLike | None,
                    on_status: Callable[[StatusEvent], None] | None,
                    redact: Callable[[str], str] | None,
                    sheath_kwargs: dict[str, Any]) -> CaseResult:
    import asyncio
    import time

    from .api import Sheath
    from .lock_runtime import is_lock_notice
    from .manager import _conv_root

    start = time.monotonic()
    recorder = _Recorder()
    notices: list[str] = []

    def sink(event: Any) -> None:
        if is_lock_notice(event):
            notices.append(event.message.rstrip("\n"))
        if on_status is not None:
            on_status(event)

    final_text, handle_kinds, workspace, error = "", (), None, None
    sheath = None
    conv_id = _conversation_id(case)
    try:
        # _lock_warn=False: drift is reported (the status event), never raised, whatever the
        # host's warnings filter says.
        sheath = Sheath.from_profile(profile, root_dir=root_dir, _lock_folder=folder,
                                     _lock_warn=False, _observe=recorder.middleware,
                                     on_status=sink,
                                     **sheath_kwargs)
        workspace = _conv_root(sheath.config, conv_id)
        conv = await _open(sheath, conv_id)
        workspace = conv.session.root
        files = await _stage(conv, case.inputs)
        try:
            result = await asyncio.wait_for(conv.aask(_task_text(case.task, files)),
                                            timeout=case.timeout_s)
        except TimeoutError:
            error = (f"TimeoutError: the run took longer than timeout_s "
                     f"({case.timeout_s:g} s) and was stopped")
        else:
            final_text, error = result.final_text, result.error
            handle_kinds = tuple(h.get("kind", "") for h in result.handles.values()
                                 if isinstance(h, dict) and h.get("input_id") is None)
    except Exception as e:  # noqa: BLE001 - one case's failure never ends the run
        error = _redacted(f"{type(e).__name__}: {e}", redact)
    finally:
        if sheath is not None:
            try:
                await sheath.aclose_sessions()
            except Exception as e:  # noqa: BLE001
                if error is None:
                    error = _redacted(f"{type(e).__name__}: {e}", redact)
    if workspace is not None and not Path(workspace).is_dir():
        workspace = None
    run = RunRecord(final_text=final_text, tools_used=tuple(recorder.calls),
                    handle_kinds=handle_kinds, workspace=workspace, error=error)
    checks = tuple(evaluate(check, run) for check in case.checks)
    return CaseResult(
        name=case.name, passed=error is None and all(c.passed for c in checks), checks=checks,
        final_text=final_text, tools_used=run.tools_used,
        drift="\n".join(notices) if notices else None, workspace=workspace, error=error,
        seconds=time.monotonic() - start)


def _redacted(text: str, redact: Callable[[str], str] | None) -> str:
    if redact is None:
        return text
    try:
        return redact(text)
    except Exception:  # noqa: BLE001 - say less rather than leak
        return text.split(":", 1)[0]


# The runner's own Sheath.from_profile keywords: a host that passed one would change what the
# runner records or reports.
_RUNNER_KEYWORDS = frozenset({"_observe", "_lock_folder", "_lock_warn", "_lock_check"})


async def atest_profile(path: str | os.PathLike | Profile, cases: Sequence[str] | None = None,
                        *, model: str | None = None, jobs: int = 1,
                        root_dir: str | os.PathLike | None = None,
                        on_status: Callable[[StatusEvent], None] | None = None,
                        _client: Any = None,
                        **sheath_kwargs: Any) -> ProfileTestReport:
    """Run the profile's test cases (``tests/<name>.toml``; only those named in ``cases``, if
    given) and judge each by its checks. The async twin of ``test_profile``."""
    import asyncio

    from .api import _declared_redactor
    from .profiles import Profile, load_profile

    from .api import _INIT_KEYWORDS

    # A typo would otherwise fail every case separately, after each built its agent.
    private = sorted(set(sheath_kwargs) & _RUNNER_KEYWORDS)
    if private:
        raise TypeError(f"test_profile() does not take {', '.join(private)}: the runner sets "
                        "it for each case itself")
    unknown = sorted(set(sheath_kwargs) - _INIT_KEYWORDS)
    if unknown:
        raise TypeError(f"test_profile() got unexpected keyword arguments: {', '.join(unknown)} "
                        "(other keywords must be Sheath.from_profile keywords)")
    if isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1:
        raise ValueError(f"jobs must be an integer >= 1, got {jobs!r}")
    if model is not None:
        # model= replaces the top agent's model in the profile; a host client, config or
        # subagents decide the model themselves, so the override would silently not apply.
        clash = [k for k in ("client", "config", "subagents") if k in sheath_kwargs]
        if clash:
            raise ValueError(f"model= does not combine with {clash[0]}=: the {clash[0]} you "
                             "passed decides the model, so the override would not apply")
    if _client is not None:
        sheath_kwargs = {**sheath_kwargs, "client": _client}   # the CLI's injected test client
    if isinstance(cases, str):
        cases = [cases]
    if isinstance(path, Profile):
        profile, folder, shown = path, None, str(path.root)
    else:
        profile = load_profile(path)
        folder = shown = os.fspath(path)
    loaded = load_cases(profile.root, cases)
    try:
        redact = _declared_redactor(profile)
    except Exception:  # noqa: BLE001 - a declaration the redactor cannot read: say less
        def redact(text: str) -> str:
            return text.split(":", 1)[0]
    if model is not None:
        profile = _override_model(profile, model)
    slots = asyncio.Semaphore(jobs)

    async def one(case: Case) -> CaseResult:
        async with slots:
            return await _run_case(case, profile, folder, root_dir=root_dir,
                                   on_status=on_status, redact=redact,
                                   sheath_kwargs=sheath_kwargs)

    results = await asyncio.gather(*(one(c) for c in loaded))
    return ProfileTestReport(profile=shown, model_override=model, cases=tuple(results))


def test_profile(path: str | os.PathLike | Profile, cases: Sequence[str] | None = None, *,
                 model: str | None = None, jobs: int = 1,
                 root_dir: str | os.PathLike | None = None,
                 on_status: Callable[[StatusEvent], None] | None = None,
                 _client: Any = None,
                 **sheath_kwargs: Any) -> ProfileTestReport:
    """Run the test cases of the profile at ``path`` (a folder, or a loaded ``Profile``), or
    only those named in ``cases``, and return a ``ProfileTestReport``.

    This runs the profile for real: its tools are imported, its MCP servers started and its
    tools' side effects happen. Each case runs in a conversation of its own, built with
    ``Sheath.from_profile`` (``sheath_kwargs`` are its keywords, ``root_dir`` its root), with
    its inputs staged (a file with ``add_input``, a folder with ``add_input_tree``, each under
    its own name; the task names the staged files), and asked its task under its
    ``timeout_s``. The workspace is kept. Up to ``jobs`` cases run at once; the results are in
    case-name order. A run error, a timeout or an exception fails that case only (its
    ``error``, redacted of the profile's declared secrets) and the other cases still run.

    The tools each agent called are recorded by middleware the lock check does not count as a
    host addition. Drift against ``sheath.lock`` is reported in each case's ``drift`` and
    never fails it (the text report labels it ``lock:``). It is not given as a
    ``SheathDriftWarning``, so a warnings filter that makes that an error does not stop the
    run. ``model`` replaces the top agent's model for the run (roles keep the model they had);
    the lock check then reports the change as drift, and the report says the model was
    overridden. ``on_status`` receives every case's status events.

    Raises, before any case runs: ``ProfileError`` when the profile or a case cannot be
    loaded; ``ValueError`` for ``jobs`` below 1 or for ``model`` combined with ``client``,
    ``config`` or ``subagents``; ``TypeError`` for a keyword that is not a
    ``Sheath.from_profile`` keyword, or is one of the runner's own (``_observe``,
    ``_lock_folder``, ``_lock_warn``, ``_lock_check``). Sync: from async code use
    ``atest_profile``."""
    import asyncio

    return asyncio.run(atest_profile(path, cases, model=model, jobs=jobs, root_dir=root_dir,
                                     on_status=on_status, _client=_client,
                                     **sheath_kwargs))


# pytest collects a test_* function a host's test module imports; these are not tests.
test_profile.__test__ = False   # type: ignore[attr-defined]
atest_profile.__test__ = False   # type: ignore[attr-defined]
