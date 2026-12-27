"""Thin CLI over Sheath.solve()."""

from __future__ import annotations

import argparse
import json
import sys
from importlib import resources
from pathlib import Path
from typing import Callable

from .api import Sheath
from .config import SheathConfig
from .sandbox import SandboxRuntimeUnavailable
from .profile_schema import profile_schema, role_schema
from .profiles import ProfileError, load_profile
from .prompts import FRAGMENTS
from .status import StatusEvent

SUBCOMMANDS = ("init", "validate", "run", "schema")

_EPILOG = """\
profile commands (a folder holding sheath.toml):
  sheath init <dir> [--name NAME] [--export-instructions]   create a starter profile
  sheath validate <dir>                                     check a profile offline
  sheath run <dir> "<task>" [-v] [--root R]                 run a task with a profile
  sheath schema [--role]                                    print the JSON Schema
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


def _print_result(result) -> int:
    if result.final_text:
        print(result.final_text)
    if result.error:
        print(f"\n[run did not complete: {result.error}]")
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
    print(f"ok: {args.dir}")
    return 0


def _cmd_run(argv: list[str], client) -> int:
    p = argparse.ArgumentParser(prog="sheath run", description="Run a task with a profile.")
    p.add_argument("dir")
    p.add_argument("problem", help="The task to solve.")
    p.add_argument("--root", default=None, help="Workspace root dir.")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="Print live tool status to stderr as the task runs.")
    args = p.parse_args(argv)
    on_status = make_status_printer() if args.verbose else None
    try:
        profile = load_profile(args.dir)
        for notice in profile.notices:
            print(f"notice: {notice}", file=sys.stderr)
        # An injected client (tests) replaces the profile's; otherwise the profile's [model]
        # builds it.
        extra = {} if client is None else {"client": client}
        agent = Sheath.from_profile(profile, root_dir=args.root, **extra)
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


def _cmd_schema(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="sheath schema", description="Print a JSON Schema.")
    p.add_argument("--role", action="store_true", help="The role-file schema.")
    args = p.parse_args(argv)
    print(json.dumps(role_schema() if args.role else profile_schema(), indent=2))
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
        return _cmd_schema(rest)
    args = build_parser().parse_args(argv)
    on_status = make_status_printer() if args.verbose else None
    cfg = SheathConfig(model=args.model,
                        root_dir=Path(args.root) if args.root else None)
    result = Sheath(cfg, client=client).solve(args.problem, on_status=on_status, keep=True)
    return _print_result(result)


def main() -> None:
    """Console-script entry. Exit 2 on an unusable sandbox, with the message, not a traceback.

    ``SandboxRuntimeUnavailable`` is a configuration problem with a remedy spelled out in
    its message (install a runtime, or opt into the local tier). A stack trace buries that
    and reads like a crash in the harness.
    """
    try:
        code = run_cli()
    except SandboxRuntimeUnavailable as e:
        print(str(e), file=sys.stderr)
        code = 2
    raise SystemExit(code)
