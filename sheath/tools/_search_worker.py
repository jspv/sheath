"""Child-process half of the Python search fallback.

The pattern is model-supplied and the files are model-written, so a catastrophic regex can
backtrack for longer than the universe has existed -- inside one C call that holds the GIL.
Run in-process that would freeze the whole host; here it runs in a child that
``procio.run_bounded`` kills on timeout.

Invoked as ``python -I -m sheath.tools._search_worker <request.json>``; the request names
the root, base, pattern, flags, glob and match cap. Prints one JSON object on stdout:
``{"hits": [...]}`` or ``{"error": "..."}``.
"""

from __future__ import annotations

import fnmatch
import json
import os
import re
import sys
from collections.abc import Callable
from pathlib import Path

from sheath import workspace
from sheath.nofollow import open_file, walk_files
from sheath.tools.search import (_MAX_LINE_CHARS as MAX_LINE_CHARS,
                                 _MAX_SEARCH_FILE_BYTES as MAX_SEARCH_FILE_BYTES,
                                 _STATE_DIR as STATE_DIR,
                                 _snippet as snippet)


def scan(root: Path, base: Path, pattern: str, ignore_case: bool, max_matches: int,
         glob: str | None = None, output: str = "hits") -> list[dict]:
    """The confined scan: never reads outside the root, skips links, special files and
    files over 50 MiB, and bounds every line. Raises ValueError for an invalid pattern.

    ``output`` is as for ``search``: hits are capped at ``max_matches`` lines, while
    ``files`` and ``count`` cap the number of files instead."""
    flags = re.IGNORECASE if ignore_case else 0
    try:
        rx = re.compile(pattern, flags)
    except re.error as e:  # match the rg path: invalid regex -> ValueError
        raise ValueError(f"invalid search pattern: {e}") from e
    # As Path.rglob has it, but matched on the paths found: globbing opens folders by name.
    tests = [None, *_compile_glob(glob or "*")]
    hits: list[dict] = []
    unreached = 0
    state = workspace.ProtectedFiles(root, (STATE_DIR,))

    def beyond(path: Path) -> None:
        nonlocal unreached
        unreached += state.holding(path) is None

    for f in walk_files(root, base, beyond):
        if f != base and not _matches(f.relative_to(base).parts, tests):
            continue
        rel = f.relative_to(root).as_posix()
        try:
            fd = open_file(root, f, os.O_RDONLY, rel)
        except (OSError, ValueError):          # gone, unreadable, or a link by now
            continue
        try:
            found = 0
            with open(fd, encoding="utf-8", newline="") as fh:
                st = os.fstat(fd)
                if state.holding(f, st) is not None or st.st_size > MAX_SEARCH_FILE_BYTES:
                    continue                   # harness state under any name, or too large
                for lineno, line in enumerate(
                        workspace.iter_bounded_lines(fh, MAX_LINE_CHARS), start=1):
                    m = rx.search(line)
                    if not m:
                        continue
                    found += 1
                    if output == "files":
                        break
                    if output == "hits":
                        hits.append({"file": rel, "line": lineno, "col": m.start(),
                                     "text": snippet(line, m.start())})
                        if len(hits) >= max_matches:
                            return hits
        except (UnicodeDecodeError, OSError):
            continue
        if found and output != "hits":
            hits.append({"file": rel} if output == "files" else {"file": rel, "count": found})
            if len(hits) >= max_matches:
                return hits
    if unreached:
        hits.append({"note": f"{unreached} folders or files not searched. If they are too deep, "
                             "search a folder further down; if their path is too long, first move "
                             "them nearer to the workspace root with run_python"})
    return hits


def _compile_glob(glob: str) -> list[Callable[[str], object] | None]:
    """A test for each part of the path that ``glob`` describes, ``None`` for ``**``."""
    parts = [part for part in re.sub("/+", "/", glob).split("/") if part != "."]
    return [None if part == "**" else re.compile(fnmatch.translate(part)).match for part in parts]


def _matches(path: tuple[str, ...], tests: list[Callable[[str], object] | None]) -> bool:
    if not tests:
        return not path
    if tests[0] is None:
        return any(_matches(path[i:], tests[1:]) for i in range(len(path) + 1))
    return bool(path) and bool(tests[0](path[0])) and _matches(path[1:], tests[1:])


def main(argv: list[str]) -> int:
    req = json.loads(Path(argv[1]).read_text(encoding="utf-8"))
    try:
        hits = scan(Path(req["root"]), Path(req["base"]), req["pattern"],
                    bool(req["ignore_case"]), int(req["max_matches"]), req.get("glob"),
                    req.get("output", "hits"))
    except ValueError as e:
        out = {"error": str(e)}
    else:
        out = {"hits": hits}
    sys.stdout.write(json.dumps(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
