"""Text search over the session root: ripgrep when available, else a Python regex scan in
a bounded child process."""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from .. import workspace
from ..handles import (HandleFileCheck, HandleTamperedError, HandleUncheckedError,
                       file_signature)
from ..nofollow import open_file, stat_at
from ..paths import safe_path
from ..procio import run_bounded
from ..root_lock import scripts_kept_out
from ..session import Session
from ..trust import DERIVED, claim_only_handles, note_handle, note_label

_MAX_MATCHES = 1000
_MAX_SEARCH_FILE_BYTES = 50 * 1024 * 1024
_MAX_LINE_CHARS = 1_000_000
_RG_TIMEOUT_S = 30.0
_PY_TIMEOUT_S = _RG_TIMEOUT_S
_PY_OUTPUT_CAP = 16 * 1024 * 1024   # 1000 hits of bounded snippets fit with room to spare

_MAX_SEARCH_RESULT_CHARS = 60_000

_SNIPPET_WIDTH = 240  # cap each hit's text so a single huge line can't flood context
_MAX_CONTEXT = 10     # neighbouring lines per side a hit may carry
_OUTPUTS = ("hits", "files", "count")
_CHANGED = "changed on disk after it was created"
_UNCHECKED = "could not be checked"
_STATE_DIR = workspace.STATE_DIR  # never searched, as list_files never lists it


def _snippet(line: str, col: int) -> str:
    """A bounded window of ``line`` centered on ``col`` (minified one-line files can be
    hundreds of KB; returning the whole matching line would blow the model's context)."""
    line = line.rstrip("\n")
    if len(line) <= _SNIPPET_WIDTH:
        return line
    start = max(0, col - _SNIPPET_WIDTH // 2)
    end = start + _SNIPPET_WIDTH
    return ("…" if start > 0 else "") + line[start:end] + ("…" if end < len(line) else "")


def _fit(hits: list[dict]) -> list[dict]:
    """Keep the longest prefix of ``hits`` whose JSON stays under the result budget. Error
    entries lead the list and are never cut."""
    size = 0
    for i, hit in enumerate(hits):
        size += len(json.dumps(hit)) + 2
        if size > _MAX_SEARCH_RESULT_CHARS and "error" not in hit:
            return hits[:i] + [{"note": f"{len(hits) - i} more matches omitted; narrow the "
                                        "pattern or the path"}]
    return hits


def _check_glob(glob: str | None) -> None:
    if glob and (glob.startswith(("/", "\\")) or ".." in re.split(r"[/\\]", glob)
                 or re.match(r"^[A-Za-z]:", glob)):
        raise ValueError(f"invalid glob {glob!r}: must be relative and contain no '..'")


def _rg_bytes(obj: dict) -> bytes:
    """rg --json gives {"text": ...} for valid UTF-8, else {"bytes": <base64>}."""
    if "text" in obj:
        return obj["text"].encode("utf-8")
    return base64.b64decode(obj.get("bytes", ""))


def search(session: Session, pattern: str, path: str = ".", glob: str | None = None,
           ignore_case: bool = False, max_matches: int = 100, context: int = 0,
           output: str = "hits") -> list[dict]:
    """Search for ``pattern`` (a regex) in files under ``path`` (a file or folder).

    ``output`` picks the shape, with ``file`` always relative to the session root:

    - ``"hits"``: up to ``max_matches`` (at most 1000) matching lines as
      ``{"file", "line", "col", "text"}``, ``line`` 1-based. With ``context`` > 0 (at most
      10), each hit also has ``before`` and ``after``: the bounded text of up to that many
      neighbouring lines.
    - ``"files"``: up to ``max_matches`` files with a match, as ``{"file"}``.
    - ``"count"``: up to ``max_matches`` files with a match, as ``{"file", "count"}``, where
      ``count`` is the number of matching lines.

    Both backends see what ``list_files`` lists: every regular file under ``path``, hidden
    and ignore-listed paths included (a ``.git/`` directory too), except the root's
    ``.sheath/`` and hard links to files in it. Uses ripgrep if installed, else a Python scan
    (also if a file in ``.sheath/`` has another name, or while a script of another session may
    be running in the root). Links, special files and files over 50 MiB are skipped. The Python
    scan ends with a ``note`` if some files lie too deep to reach.

    A handle's file altered after the handle was created yields only ``{"file", "error"}``,
    as does a file with matches that could not then be checked; these are listed first. A
    name that is not valid UTF-8 is shown with replacement characters.
    """
    if output not in _OUTPUTS:
        raise ValueError(f"output must be one of {', '.join(map(repr, _OUTPUTS))}")
    max_matches = max(1, min(int(max_matches), _MAX_MATCHES))
    context = max(0, min(int(context), _MAX_CONTEXT))
    if context and output != "hits":
        raise ValueError("context applies only to output='hits'")
    _check_glob(glob)
    rg = shutil.which("rg")
    with session.file_io():
        check = session.store.file_check()   # before the scan, to see changes during it
        hits = None
        if rg:
            # ripgrep opens folders by name, so a script could lead it out of the root through a
            # link. The path is checked in here too: none can change it any more.
            with scripts_kept_out(session.root) as alone:
                if alone:
                    base, state = _search_base(session, path)
                    if base is None:
                        hits = []
                    # It also goes by name only. Withholding its hits afterwards would still tell
                    # whether a file matched, so state files under other names need the scan that
                    # skips them.
                    elif state.names_suffice():
                        hits = _search_rg(rg, session.root, base, pattern, glob, ignore_case,
                                          max_matches, output)
        if hits is None:
            base, _ = _search_base(session, path)
            hits = [] if base is None else _search_python(
                session.root, base, pattern, ignore_case, max_matches, glob, output)
        notes = [hit for hit in hits if "note" in hit]
        hits, checked = _withhold_altered([hit for hit in hits if "note" not in hit], check)
        if context:
            _add_context(session.root, hits, context, checked)
        names = [hit["file"] for hit in hits]
        for hit in hits:   # until here "file" is the name as the filesystem has it
            hit["file"] = os.fsencode(hit["file"]).decode("utf-8", errors="replace")
        fitted = _fit(hits)   # the first of them, and maybe a note
        _note_files(session, {name: output == "hits" and "error" not in hit
                              for name, hit in zip(names, fitted) if "note" not in hit})
        return fitted + notes


def _note_files(session: Session, files: dict[str, bool]) -> None:
    """Note the trust label of each file named in a result, and the handles whose text is in it.
    The value says if the file is quoted, not just named."""
    alone = bool(files)
    for rel, quoted in files.items():
        label, handle_id = session.label_at(rel)
        note_label(label)
        handle = session.store.find(handle_id) if quoted and handle_id is not None else None
        if handle is not None:
            note_handle(handle.id, label)
        alone = alone and handle is not None and handle.shows_only_itself and handle.has_auto_id
    if not files:
        note_label(DERIVED)
    claim_only_handles(alone)


def _search_base(session: Session, path: str) -> tuple[Path | None, workspace.ProtectedFiles]:
    """The file or folder to search, or ``None`` for one in sheath's own state."""
    base = safe_path(session.root, path or ".")  # "" / None -> the root
    st = stat_at(session.root, base)
    if not (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)):
        raise ValueError(f"not a regular file or directory: {path!r}")
    state = workspace.ProtectedFiles(session.root, (_STATE_DIR,))
    # ripgrep searches an explicit path even when a glob excludes it.
    return (None if state.holding(base, st) is not None else base), state


def _withhold_altered(hits: list[dict], check: HandleFileCheck) -> tuple[list[dict], dict]:
    """Replace everything found in an altered handle file, or in a file that cannot be
    checked, with one error entry, ahead of the other results. Also returns the signatures of
    the handle files that passed."""
    seen: dict = {}   # file -> what the check returned, or False if refused
    errors: list[dict] = []
    kept: list[dict] = []
    for hit in hits:
        rel = hit["file"]
        if rel not in seen:
            try:
                seen[rel] = check.check(rel)
            except (HandleTamperedError, HandleUncheckedError) as e:
                seen[rel] = False
                changed = isinstance(e, HandleTamperedError)
                errors.append({"file": rel, "error": _CHANGED if changed else _UNCHECKED})
        if seen[rel] is not False:
            kept.append(hit)
    return errors + kept, {rel: signature for rel, signature in seen.items() if signature}


def _add_context(root: Path, hits: list[dict], context: int, checked: dict) -> None:
    """Attach ``before``/``after`` lines to each hit, in place.

    Done here rather than per backend so rg and the Python scan give identical context. Each
    file with hits is read once, line by line with a per-line bound, and only up to the last
    line any of its hits needs. Called under ``file_io``, so no tool or script run changes the
    file between the scan and this read; a file that can no longer be opened just gets no
    context, and so does a handle file that no longer has the signature in ``checked``.
    """
    by_file: dict[str, list[dict]] = {}
    for hit in hits:
        if "error" not in hit:
            by_file.setdefault(hit["file"], []).append(hit)
    for rel, file_hits in by_file.items():
        wanted: dict[int, str] = {}
        need = {n for h in file_hits for n in range(h["line"] - context, h["line"] + context + 1)}
        last = max(need)
        try:
            fd = open_file(root, root / rel, os.O_RDONLY, rel)
        except (OSError, ValueError):
            continue
        with open(fd, encoding="utf-8", errors="replace", newline="") as fh:
            for lineno, line in enumerate(workspace.iter_bounded_lines(fh, _MAX_LINE_CHARS),
                                          start=1):
                if lineno > last:
                    break
                if lineno in need:
                    wanted[lineno] = _snippet(line, 0)
            if rel in checked and file_signature(os.fstat(fh.fileno())) != checked[rel]:
                continue
        for hit in file_hits:
            n = hit["line"]
            hit["before"] = [wanted[i] for i in range(n - context, n) if i in wanted]
            hit["after"] = [wanted[i] for i in range(n + 1, n + context + 1) if i in wanted]


def _search_rg(rg: str, root: Path, base: Path, pattern: str, glob: str | None,
               ignore_case: bool, max_matches: int, output: str = "hits") -> list[dict]:
    # ripgrep does not follow symlinks and skips non-regular files when walking a directory.
    # --hidden and --no-ignore: see what list_files lists, not what a .gitignore in a checked-
    # out project would hide. --no-config: the host's own settings file could say --follow.
    cmd = [rg, "--no-config", "--json", "--no-heading", "--hidden", "--no-ignore",
           "--max-filesize", str(_MAX_SEARCH_FILE_BYTES)]
    if ignore_case:
        cmd.append("-i")
    if output == "files":
        cmd += ["--max-count", "1"]   # one match proves the file; skip the rest of it
    if glob:
        cmd += ["-g", glob]
    # After the caller's glob, so it wins over an include. The leading "/" anchors it to the
    # directory rg runs in (the root), so a project's own nested .sheath/ is still searched.
    cmd += ["-g", f"!/{_STATE_DIR}/"]
    # Run in the root with a root-relative base, so neither rg's error text nor its result
    # paths ever contain the absolute host path of the session root.
    rel_base = base.relative_to(root).as_posix() if base != root else "."
    cmd += ["--", pattern, rel_base]
    hits: list[dict] = []
    counts: dict[str, int] = {}   # files/count outputs; rg emits each file's events together
    stopped_early = False
    # stderr goes to a file so a noisy rg can never fill a pipe and deadlock the read loop.
    with tempfile.TemporaryFile() as errf:
        proc = subprocess.Popen(cmd, cwd=root, stdout=subprocess.PIPE, stderr=errf, text=True)
        timer = threading.Timer(_RG_TIMEOUT_S, proc.kill)
        timer.start()
        try:
            for line in proc.stdout:           # streamed: stop reading once we have enough
                try:
                    evt = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if evt.get("type") != "match":
                    continue
                data = evt["data"]
                abs_path = Path(os.fsdecode(_rg_bytes(data["path"])))   # the real name
                rel = (abs_path.relative_to(root).as_posix() if abs_path.is_absolute()
                       else abs_path.as_posix())
                if output != "hits":
                    if rel not in counts and len(counts) >= max_matches:
                        stopped_early = True     # every earlier file is already complete
                        proc.kill()
                        break
                    counts[rel] = counts.get(rel, 0) + 1
                    continue
                # One hit per matching line (first submatch), with a CHARACTER column, to
                # match the Python fallback exactly. rg reports a byte offset, so convert it.
                raw = _rg_bytes(data["lines"])
                line_text = raw.decode("utf-8", errors="replace")
                sub = data["submatches"][0]
                char_col = len(raw[:sub["start"]].decode("utf-8", errors="replace"))
                hits.append({"file": rel, "line": data["line_number"], "col": char_col,
                             "text": _snippet(line_text, char_col)})
                if len(hits) >= max_matches:
                    stopped_early = True
                    proc.kill()
                    break
        finally:
            timer.cancel()
            proc.stdout.close()
            proc.wait()
        # rg exit codes: 0 = match, 1 = no match, 2 = error (e.g. invalid regex).
        if not stopped_early and proc.returncode == 2:
            errf.seek(0)
            message = errf.read(4096).decode("utf-8", errors="replace").strip()
            if not hits and not counts:
                raise ValueError(message or "ripgrep search failed")
        if not stopped_early and proc.returncode < 0:
            raise ValueError(f"search timed out after {_RG_TIMEOUT_S:.0f}s; narrow the path "
                             "or the pattern")
    if output == "files":
        return [{"file": f} for f in counts]
    if output == "count":
        return [{"file": f, "count": n} for f, n in counts.items()]
    return hits


def _search_python(root: Path, base: Path, pattern: str, ignore_case: bool,
                   max_matches: int, glob: str | None = None,
                   output: str = "hits") -> list[dict]:
    """The fallback scan, run in a bounded child process (``_search_worker``).

    A model-supplied catastrophic regex against a model-written file backtracks inside one
    C call holding the GIL; in-process that freezes the whole host. The child is killed
    after ``_PY_TIMEOUT_S`` and its output is capped. The request travels in a private temp
    file (argv has a length limit; stdin is closed).
    """
    request = {"root": str(root), "base": str(base), "pattern": pattern,
               "ignore_case": ignore_case, "max_matches": max_matches, "glob": glob,
               "output": output}
    # Outside the root (the host's private temp dir, mode 0600): inside it, the scan would
    # find the request file -- which contains the pattern -- and report it as a hit.
    fd, req_path = tempfile.mkstemp(prefix="sheath-search-", suffix=".json")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(request, f)
        run = run_bounded([sys.executable, "-I", "-m", "sheath.tools._search_worker",
                           req_path], timeout=_PY_TIMEOUT_S, cap=_PY_OUTPUT_CAP,
                          cwd=tempfile.gettempdir())
    finally:
        os.unlink(req_path)
    if run.timed_out:
        raise ValueError(f"search timed out after {_PY_TIMEOUT_S:.0f}s; narrow the path "
                         "or the pattern")
    try:
        out = json.loads(run.stdout)
    except json.JSONDecodeError:
        out = None
    if run.returncode != 0 or not isinstance(out, dict):
        tail = run.stderr.strip().splitlines()[-1:] or [f"exit {run.returncode}"]
        raise ValueError(f"search failed: {tail[0]}")
    if "error" in out:
        raise ValueError(str(out["error"]))
    return list(out.get("hits", []))[:max_matches]
