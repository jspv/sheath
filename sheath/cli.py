"""Thin CLI over Sheath.solve()."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import warnings
from importlib import resources
from pathlib import Path
from typing import Callable

from .api import Sheath, check_profile, diff_profile, lock_profile
from .config import SheathConfig
from .lock import LOCK_FILE, LockError, SheathDriftWarning, compare, read_lock
from .lock_capture import capture_static
from .lock_runtime import is_lock_notice
from .sandbox import SandboxRuntimeUnavailable
from .workspace import UnsafeRootError
from .profile_schema import case_schema, profile_schema, role_schema
from .profile_tables import Problem
from .profiles import Profile, ProfileError, load_profile
from .prompts import FRAGMENTS
from .status import StatusEvent

SUBCOMMANDS = ("init", "validate", "run", "schema", "lock", "test")

_EPILOG = """\
profile commands (a folder holding sheath.toml):
  sheath init <dir> [--name NAME] [--export-instructions]   create a starter profile
  sheath validate <dir>                                     check a profile offline
  sheath run <dir> "<task>" [-v] [--root R]                 run a task with a profile
  sheath test <dir> [case ...] [--model M] [-j N] [--json]  run a profile's test cases
  sheath schema [--role | --test]                           print the JSON Schema
  sheath lock <dir> [--check [--static]|--diff|--probe]     pin a profile in sheath.lock
"""


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sheath", description="Run the data-integration sheath.",
                                epilog=_EPILOG,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("problem", help="The task to solve.")
    p.add_argument("--model", default="gpt-6.1-sol",
                   help="Model for the built-in OpenAI client (the CLI uses that client; "
                        "to use another provider, drive Sheath from Python with your own client).")
    p.add_argument("--root", default=None, help="Workspace root dir (default: a fresh session dir).")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Print live tool status to stderr as the task runs.")
    return p


def make_status_printer(write: Callable[[str], None] | None = None):
    """A status sink for --verbose: formats each StatusEvent to a line."""
    if write is None:
        def write(line: str) -> None:
            print(line, file=sys.stderr)

    def on_status(event: StatusEvent) -> None:
        progress = ""
        if event.current is not None and event.total is not None:
            progress = f" [{event.current:g}/{event.total:g}]"
        who = f"[{event.agent}] " if event.agent else ""
        write(f"→ {who}{event.tool}: {event.message}{progress}")

    return on_status


def _run_status_printer(verbose: bool) -> Callable[[StatusEvent], None]:
    """``sheath run``'s status sink: the lock check's reports and notices on stderr, always,
    as they are; with ``verbose``, every other event as ``--verbose`` prints it."""
    printer = make_status_printer() if verbose else None

    def on_status(event: StatusEvent) -> None:
        if is_lock_notice(event):
            print(event.message, file=sys.stderr)
        elif printer is not None:
            printer(event)

    return on_status


def _print_result(result) -> int:
    if result.final_text:
        print(result.final_text)
    if result.error:
        print(f"\n[run did not complete: {result.error}]")
    for warning in result.warnings:
        print(f"[warning: {warning}]", file=sys.stderr)
    print(f"\n[session: {result.session_dir}]")
    return 1 if result.error else 0


def _template(name: str) -> str:
    return (resources.files("sheath") / "templates" / "profile" / name).read_text(
        encoding="utf-8")


def _cmd_init(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="sheath init", description="Create a starter profile.")
    p.add_argument("dir")
    p.add_argument("--name", default=None, help="Agent name (default: the folder's name).")
    p.add_argument("--export-instructions", action="store_true",
                   help="Also write every built-in prompt fragment to instructions/.")
    args = p.parse_args(argv)
    d = Path(args.dir)
    if d.exists() and (not d.is_dir() or any(d.iterdir())):
        print(f"error: {d} exists and is not an empty folder. Fix: choose a new folder.")
        return 1
    name = args.name or d.resolve().name
    files = {
        "sheath.toml": _template("sheath.toml").replace("{{name}}", json.dumps(name, ensure_ascii=False)[1:-1]),
        "instructions.md": _template("instructions.md"),
        "AGENTS.md": _template("AGENTS.md"),
        ".gitignore": _template("gitignore"),
        "sheath.schema.json": json.dumps(profile_schema(), indent=2) + "\n",
    }
    if args.export_instructions:
        for frag_name, frag in FRAGMENTS.items():
            files[f"instructions/{frag_name}.md"] = frag.default + "\n"
    for rel, content in files.items():
        target = d / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    print(f"Created profile in {d}:")
    for rel in files:
        print(f"  {rel}")
    print(f'\nNext:\n  sheath validate {d}\n  sheath run {d} "<task>"')
    return 0


def _print_problems(error: ProfileError) -> int:
    for problem in error.problems:
        print(f"error: {problem}")
    n = len(error.problems)
    print(f"{n} error(s)")
    return 1


def _cmd_validate(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="sheath validate",
                                description="Check a profile folder (offline).")
    p.add_argument("dir")
    args = p.parse_args(argv)
    try:
        profile = load_profile(args.dir)
    except ProfileError as e:
        return _print_problems(e)
    for notice in profile.notices:
        print(f"notice: {notice}")
    for notice in _lock_notices(profile, args.dir):
        print(f"notice: {notice}")
    print(f"ok: {args.dir}")
    return 0


def _lock_notices(profile: Profile, folder: str) -> list[str]:
    """The static lock check as notices: each line of the drift report (its header aside),
    a lock that cannot be read, or the hint to create one."""
    try:
        locked = read_lock(profile.root)
        if locked is None:
            return [f"no {LOCK_FILE}; run sheath lock {folder} to pin this profile"]
        report = compare(locked, capture_static(profile), static=True)
    except LockError as e:
        text = str(e)
        return [text if text.startswith(LOCK_FILE) else f"the lock check could not run: {text}"]
    lines = report.format(folder).splitlines()
    if report.has_drift:
        lines = lines[1:]   # "this run differs from ...": validate runs nothing
    return [line.strip() for line in lines]


_PROBE_LINE = ("probe: calling each configured model once (one minimal request) to record "
               "the model id it answers as")


def _cmd_lock(argv: list[str]) -> int:
    p = argparse.ArgumentParser(
        prog="sheath lock",
        description=f"Write {LOCK_FILE}, a record of what a profile folder turns into, or "
                    "compare the folder with it. No model is called, except with --probe.")
    p.add_argument("dir")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true",
                      help=f"Compare with {LOCK_FILE}; write nothing. Exit 0 if it matches, "
                           "1 on drift, 3 if an MCP server could not be reached.")
    mode.add_argument("--diff", action="store_true",
                      help=f"Print a unified diff of {LOCK_FILE} against a fresh capture.")
    mode.add_argument("--probe", action="store_true",
                      help="Also record each configured model's snapshot: one minimal model "
                           "call per model (the only option that calls a model).")
    p.add_argument("--static", action="store_true",
                   help="With --check: compare only what the files say (no imports, no MCP "
                        "servers, no secrets needed).")
    args = p.parse_args(argv)
    if args.static and not args.check:
        print("error: --static applies to --check only. Fix: sheath lock <dir> --check --static.")
        return 1
    try:
        with warnings.catch_warnings():
            # The framework flags some of what sheath builds (its agent loop middleware) as
            # experimental; that is for a run to say, not for a lock command. Only here, for
            # this command: a library call leaves the process's filters alone.
            try:
                from agent_framework._feature_stage import ExperimentalWarning
            except ImportError:      # moved: the notice is then shown, nothing else breaks
                pass
            else:
                warnings.filterwarnings("ignore", category=ExperimentalWarning,
                                        module=r"sheath(\.|$)")
            if args.check:
                return _lock_check(args.dir, static=args.static)
            if args.diff:
                return _lock_diff(args.dir)
            return _lock_write(args.dir, probe=args.probe)
    except ProfileError as e:
        return _print_problems(e)
    except LockError as e:
        print(f"error: {e}")
        return 1
    except OSError as e:   # writing the lock, or the capture's temporary workspace
        print(f"error: {e}")
        return 1
    except (ValueError, TypeError) as e:
        # A setting sheath refuses while building the agents, as sheath run reports it.
        print(f"error: {e}")
        print("1 error(s)")
        return 1


def _lock_check(folder: str, *, static: bool) -> int:
    report = check_profile(folder, static=static)
    for notice in report.notices:
        print(f"notice: {notice}")
    text = report.format(folder)
    if text:
        print(text, end="")
    if report.has_drift:
        return 1
    if report.not_checked:
        return 3
    versions = (f" (versions differ: {'; '.join(report.context)}; re-lock to record them)"
                if report.context else "")
    print(f"ok: {folder} matches its {LOCK_FILE}{versions}")
    return 0


def _lock_diff(folder: str) -> int:
    print(diff_profile(folder), end="")
    return 0


def _lock_write(folder: str, *, probe: bool) -> int:
    profile = load_profile(folder)
    try:
        previous = read_lock(profile.root)
    except LockError as e:
        print(f"notice: the previous {LOCK_FILE} cannot be read, so it is replaced: {e}")
        previous = None
    if probe:
        print(_PROBE_LINE)
    lock = lock_profile(profile, probe=probe)
    for notice in lock.notices:
        print(f"notice: {notice}")
    print(f"wrote {folder if folder.endswith('/') else folder + '/'}{LOCK_FILE}")
    if previous is not None:
        lines = compare(previous, lock).drift_lines(folder, hints=False)
        if lines:
            print("changes from the previous lock:")
            print("\n".join(lines))
    return 0


def _cmd_run(argv: list[str], client) -> int:
    p = argparse.ArgumentParser(prog="sheath run", description="Run a task with a profile.")
    p.add_argument("dir")
    p.add_argument("problem", help="The task to solve.")
    p.add_argument("--root", default=None, help="Workspace root dir.")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Print live tool status to stderr as the task runs.")
    args = p.parse_args(argv)
    on_status = _run_status_printer(args.verbose)
    try:
        profile = load_profile(args.dir)
        for notice in profile.notices:
            print(f"notice: {notice}", file=sys.stderr)
        # An injected client (tests) replaces the profile's; otherwise the profile's [model]
        # builds it.
        extra = {} if client is None else {"client": client}
        with warnings.catch_warnings():
            # The lock check's reports reach stderr once, from their status events; Python's
            # own display of the SheathDriftWarning would print each report a second time.
            warnings.simplefilter("ignore", SheathDriftWarning)
            agent = Sheath.from_profile(profile, root_dir=args.root, _lock_folder=args.dir,
                                        **extra)
            # The run itself captures its errors in the result; what escapes solve() is raised
            # while the agent is set up: an unset { env } variable of an MCP server (a
            # ProfileError), or a setting sheath refuses when building the agent.
            result = agent.solve(args.problem, on_status=on_status, keep=True)
    except ProfileError as e:
        return _print_problems(e)
    except (ValueError, TypeError) as e:
        print(f"error: {e}")
        print("1 error(s)")
        return 1
    return _print_result(result)


def _test_status_printer(verbose: bool) -> Callable[[StatusEvent], None] | None:
    """``sheath test``'s status sink: with ``verbose``, each event but the lock check's (the
    report carries those, once per case) as ``--verbose`` prints it, on stderr."""
    if not verbose:
        return None
    printer = make_status_printer()

    def on_status(event: StatusEvent) -> None:
        if not is_lock_notice(event):
            printer(event)

    return on_status


class _UsageError(Exception):
    pass


def _redacted_error(e: BaseException, profile: Profile | None) -> str:
    """``<Type>: <message>`` with every secret ``profile`` declares redacted; only the type
    when there is no profile to redact with, or its redactor fails (say less rather than
    leak)."""
    from .api import _declared_redactor

    text = f"{type(e).__name__}: {e}"
    if profile is None:
        return type(e).__name__
    try:
        redact = _declared_redactor(profile)
        return text if redact is None else redact(text)
    except Exception:  # noqa: BLE001
        return type(e).__name__


class _ReportingParser(argparse.ArgumentParser):
    """A parser whose usage errors raise ``_UsageError`` instead of exiting 2, so ``sheath
    test`` reports them as it reports a bad case file (exit 1; one JSON document with
    ``--json``) and exit 2 keeps meaning a run error. ``--help`` still exits 0."""

    def error(self, message: str):
        raise _UsageError(message)


def _cmd_test(argv: list[str], client) -> int:
    p = _ReportingParser(
        prog="sheath test",
        description="Run a profile's test cases (tests/<name>.toml). This runs the profile "
                    "for real: its tools are imported, its MCP servers started and their side "
                    "effects happen. Exit 0 if every case passes; 1 on a failed check, and "
                    "also, before any case runs, on a usage error, a profile or case file with "
                    "errors, an unknown case name or no cases; 2 on a run error (2 wins over "
                    "1).")
    p.add_argument("dir")
    p.add_argument("cases", nargs="*", help="Case names to run (default: all).")
    p.add_argument("--model", default=None,
                   help="Run the top agent on this model instead of the profile's.")
    p.add_argument("-j", "--jobs", type=int, default=1, help="Cases to run at once.")
    p.add_argument("--json", action="store_true", help="Print the report as JSON.")
    p.add_argument("--root", default=None, help="Workspace root dir.")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Print live tool status to stderr as the cases run.")
    from .profile_tests import test_profile

    def fail(errors: list[dict], lines: list[str], *, as_json: bool | None = None,
             code: int = 1) -> int:
        # --json: stdout is one JSON document whatever happens; the text goes to stderr.
        as_json = args.json if as_json is None else as_json
        out = sys.stderr if as_json else sys.stdout
        for line in lines:
            print(line, file=out)
        if as_json:
            shown = None if args is None else args.dir   # null: the command line was not read
            print(json.dumps({"profile": shown, "errors": errors, "exit_code": code}, indent=2))
        return code

    args = None
    try:
        args = p.parse_args(argv)
    except _UsageError as e:
        # A typo in a flag is a usage error (exit 1), not a run error (exit 2).
        message = f"{e}. Fix: see sheath test --help."
        # --json, --json=VALUE, or a prefix argparse would take for it (--js, --jso).
        wants_json = any(a.startswith("--js") and "--json".startswith(a.partition("=")[0])
                         for a in argv)
        return fail([{"message": message}], [f"error: {message}"], as_json=wants_json)

    # Profile tools run in this process, so a tool's print() would land on stdout; under
    # --json, stdout holds only the JSON document, so everything else printed goes to stderr.
    quiet = contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext()
    profile = None
    try:
        with quiet:
            # Loaded here only to print its notices. test_profile loads it again from the path,
            # not this Profile, so the report and the lock notices name the folder as typed.
            profile = load_profile(args.dir)
            for notice in profile.notices:
                print(f"notice: {notice}", file=sys.stderr)
            with warnings.catch_warnings():
                # The report carries each case's lock check once; Python's own display of a
                # SheathDriftWarning would print it a second time.
                warnings.simplefilter("ignore", SheathDriftWarning)
                report = test_profile(args.dir, args.cases or None,
                                      model=args.model, jobs=args.jobs, root_dir=args.root,
                                      on_status=_test_status_printer(args.verbose),
                                      _client=client)
    except ProfileError as e:
        errors = [{"file": q.file, "key": q.key, "message": q.message, "fix": q.fix}
                  if isinstance(q, Problem) else {"message": str(q)} for q in e.problems]
        return fail(errors, [f"error: {q}" for q in e.problems] + [f"{len(e.problems)} error(s)"])
    except (ValueError, TypeError) as e:
        return fail([{"message": str(e)}], [f"error: {e}", "1 error(s)"])
    except Exception as e:
        if not args.json:
            raise
        # --json: still one JSON document. An unexpected failure is a run error (exit 2), its
        # message redacted of the profile's declared secrets, or cut to its type without them.
        message = _redacted_error(e, profile)
        return fail([{"message": message}], [f"error: {message}", "1 error(s)"], code=2)
    if not report.cases:
        message = (f"{args.dir} has no test cases. Fix: add tests/<name>.toml (a task and "
                   "[[check]] tables); see section 12, \"Testing a profile: sheath test\", of "
                   "docs/customizing.md.")
        return fail([{"message": message}], [f"error: {message}"])
    if args.json:
        print(json.dumps(report.to_json(), indent=2))
    else:
        print(report.format(), end="")
    return report.exit_code


def _cmd_schema(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="sheath schema", description="Print a JSON Schema.")
    which = p.add_mutually_exclusive_group()
    which.add_argument("--role", action="store_true", help="The role-file schema.")
    which.add_argument("--test", action="store_true", help="The test-case schema.")
    args = p.parse_args(argv)
    schema = case_schema() if args.test else role_schema() if args.role else profile_schema()
    print(json.dumps(schema, indent=2))
    return 0


def run_cli(argv: list[str] | None = None, client=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in SUBCOMMANDS:
        command, rest = argv[0], argv[1:]
        if command == "init":
            return _cmd_init(rest)
        if command == "validate":
            return _cmd_validate(rest)
        if command == "run":
            return _cmd_run(rest, client)
        if command == "lock":
            return _cmd_lock(rest)
        if command == "test":
            return _cmd_test(rest, client)
        return _cmd_schema(rest)
    args = build_parser().parse_args(argv)
    on_status = make_status_printer() if args.verbose else None
    cfg = SheathConfig(model=args.model,
                        root_dir=Path(args.root) if args.root else None)
    result = Sheath(cfg, client=client).solve(args.problem, on_status=on_status, keep=True)
    return _print_result(result)


def main() -> None:
    """Console-script entry. Exit 2 on an unusable sandbox or workspace folder, with the message, not a traceback.

    ``SandboxRuntimeUnavailable`` is a configuration problem with a remedy spelled out in
    its message (install a runtime, or opt into the local tier). A stack trace buries that
    and reads like a crash in the harness.
    """
    try:
        code = run_cli()
    except (SandboxRuntimeUnavailable, UnsafeRootError) as e:
        print(str(e), file=sys.stderr)
        code = 2
    raise SystemExit(code)
