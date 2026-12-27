"""The profile lock: a TOML record of what a profile turns into.

This module holds the document: the dataclasses, and reading/writing
``sheath.lock``. Capture and comparison live elsewhere.
"""

from __future__ import annotations

import os
import tempfile
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from sheath.tomlwrite import Multiline, dumps

__all__ = [
    "AgentLock",
    "CodeLock",
    "Lock",
    "LockError",
    "McpLock",
    "ToolLock",
    "LOCK_FILE",
    "LOCK_FORMAT",
    "lock_from_toml",
    "lock_to_toml",
    "read_lock",
    "write_lock",
]

LOCK_FILE = "sheath.lock"
LOCK_FORMAT = 1
_HEADER = (
    "# sheath.lock: written by `sheath lock`. Do not edit by hand; "
    "run `sheath lock <dir>` to accept changes."
)


class LockError(ValueError):
    """A lock document is malformed or of an unsupported format."""


@dataclass(frozen=True)
class ToolLock:
    name: str
    source: str  # "builtin" | "host:<module:attr>" | "mcp:<server>"
    description: str
    parameters: str | None


@dataclass(frozen=True)
class AgentLock:
    path: str  # "" is the top agent, otherwise the role name
    fragments: Mapping[str, str]
    instructions: str | None
    tools: tuple[ToolLock, ...]
    write_to: tuple[str, ...]


@dataclass(frozen=True)
class McpLock:
    name: str
    server: str | None
    version: str | None


@dataclass(frozen=True)
class CodeLock:
    path: str
    sha256: str


@dataclass(frozen=True)
class Lock:
    capture: Literal["static", "full"]
    versions: Mapping[str, str]
    config: Mapping[str, Any]
    models: Mapping[str, str]
    snapshots: Mapping[str, str]
    agents: tuple[AgentLock, ...]
    mcp: tuple[McpLock, ...]
    code: tuple[CodeLock, ...]

    def __post_init__(self) -> None:
        # TOML has no tuples; normalize so a lock equals its own round trip.
        object.__setattr__(self, "config", _listify(self.config))


def _listify(v: Any) -> Any:
    if isinstance(v, Mapping):
        return {k: _listify(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_listify(x) for x in v]
    return v


def _sorted(m: Mapping[str, Any]) -> dict[str, Any]:
    return {k: m[k] for k in sorted(m)}


def lock_to_toml(lock: Lock) -> str:
    """Render ``lock`` in the pinned layout, sorted so the text is stable."""
    doc: dict[str, Any] = {
        "lock_format": LOCK_FORMAT,
        "capture": lock.capture,
        "versions": _sorted(lock.versions),
        "config": _sorted(lock.config),
        "models": _sorted(lock.models),
    }
    if lock.snapshots:
        doc["snapshots"] = _sorted(lock.snapshots)
    agents = []
    for a in sorted(lock.agents, key=lambda x: x.path):
        # A sub-table of multi-line strings: a fragment edit diffs as that fragment's lines.
        entry: dict[str, Any] = {"path": a.path, "fragments": {
            k: Multiline(v) for k, v in _sorted(a.fragments).items()}}
        if a.instructions is not None:
            entry["instructions"] = a.instructions
        entry["write_to"] = list(a.write_to)
        tools = []
        for t in sorted(a.tools, key=lambda x: x.name):
            te: dict[str, Any] = {
                "name": t.name,
                "source": t.source,
                "description": t.description,
            }
            if t.parameters is not None:
                te["parameters"] = t.parameters
            tools.append(te)
        if tools:
            entry["tool"] = tools
        agents.append(entry)
    if agents:
        doc["agent"] = agents
    mcp = []
    for m in sorted(lock.mcp, key=lambda x: x.name):
        me: dict[str, Any] = {"name": m.name}
        if m.server is not None:
            me["server"] = m.server
        if m.version is not None:
            me["version"] = m.version
        mcp.append(me)
    if mcp:
        doc["mcp"] = mcp
    code = [
        {"path": c.path, "sha256": c.sha256}
        for c in sorted(lock.code, key=lambda x: x.path)
    ]
    if code:
        doc["code"] = code
    return _HEADER + "\n" + dumps(doc)


_REGEN = "Regenerate it with `sheath lock <dir>`."


def _bad(where: str, what: str) -> LockError:
    return LockError(f"sheath.lock: {where}: {what}. {_REGEN}")


def _need(table: Mapping[str, Any], key: str, typ: type, where: str) -> Any:
    if key not in table:
        raise _bad(f"{where} '{key}'", "missing")
    v = table[key]
    if not isinstance(v, typ):
        raise _bad(f"{where} '{key}'", f"expected {typ.__name__}")
    return v


def _opt(table: Mapping[str, Any], key: str, typ: type, where: str) -> Any:
    return _need(table, key, typ, where) if key in table else None


def _str_map(v: Any, where: str) -> dict[str, str]:
    if not isinstance(v, dict) or not all(isinstance(x, str) for x in v.values()):
        raise _bad(where, "expected a table of strings")
    return dict(v)


def _tables(doc: Mapping[str, Any], key: str, where: str) -> list[dict[str, Any]]:
    v = doc.get(key, [])
    if not isinstance(v, list) or not all(isinstance(x, dict) for x in v):
        raise _bad(where, "expected an array of tables")
    return v


def _sub(doc: Mapping[str, Any], key: str) -> dict[str, Any]:
    v = doc.get(key, {})
    if not isinstance(v, dict):
        raise _bad(f"[{key}]", "expected a table")
    return v


def lock_from_toml(text: str) -> Lock:
    """Parse lock text; raise :class:`LockError` naming the problem."""
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise LockError(f"sheath.lock is not valid TOML: {e}. {_REGEN}") from e
    fmt = doc.get("lock_format")
    if fmt != LOCK_FORMAT or isinstance(fmt, bool):
        raise LockError(
            f"sheath.lock has lock_format {fmt!r}; this sheath supports "
            f"lock_format {LOCK_FORMAT}. {_REGEN}"
        )
    capture = _need(doc, "capture", str, "")
    if capture not in ("static", "full"):
        raise _bad("'capture'", f"must be 'static' or 'full', not {capture!r}")
    versions = _str_map(doc.get("versions", {}), "[versions]")
    config = _sub(doc, "config")
    models = _str_map(_sub(doc, "models"), "[models]")
    snapshots = _str_map(doc.get("snapshots", {}), "[snapshots]")
    agents = []
    for i, a in enumerate(_tables(doc, "agent", "[[agent]]")):
        where = f"[[agent]] #{i + 1}"
        tools = []
        for j, t in enumerate(_tables(a, "tool", f"{where} 'tool'")):
            tw = f"{where} tool #{j + 1}"
            tools.append(
                ToolLock(
                    _need(t, "name", str, tw),
                    _need(t, "source", str, tw),
                    _need(t, "description", str, tw),
                    _opt(t, "parameters", str, tw),
                )
            )
        write_to = _need(a, "write_to", list, where)
        if not all(isinstance(w, str) for w in write_to):
            raise _bad(f"{where} 'write_to'", "expected a list of strings")
        agents.append(
            AgentLock(
                _need(a, "path", str, where),
                _str_map(a.get("fragments", {}), f"{where} 'fragments'"),
                _opt(a, "instructions", str, where),
                tuple(tools),
                tuple(write_to),
            )
        )
    mcp = tuple(
        McpLock(
            _need(m, "name", str, "[[mcp]]"),
            _opt(m, "server", str, "[[mcp]]"),
            _opt(m, "version", str, "[[mcp]]"),
        )
        for m in _tables(doc, "mcp", "[[mcp]]")
    )
    code = tuple(
        CodeLock(
            _need(c, "path", str, "[[code]]"),
            _need(c, "sha256", str, "[[code]]"),
        )
        for c in _tables(doc, "code", "[[code]]")
    )
    return Lock(
        capture,  # type: ignore[arg-type]
        versions,
        dict(config),
        models,
        snapshots,
        tuple(agents),
        mcp,
        code,
    )


def read_lock(folder: str | Path) -> Lock | None:
    """Read ``<folder>/sheath.lock``; ``None`` when it does not exist."""
    p = Path(folder) / LOCK_FILE
    if not p.is_file():
        return None
    return lock_from_toml(p.read_text(encoding="utf-8"))


def _umask() -> int:
    """The process umask (read by setting it and putting it back)."""
    mask = os.umask(0o022)
    os.umask(mask)
    return mask


def write_lock(folder: str | Path, lock: Lock) -> Path:
    """Write ``lock`` to ``<folder>/sheath.lock`` and return the path."""
    p = Path(folder) / LOCK_FILE
    fd, tmp = tempfile.mkstemp(dir=p.parent, prefix=".sheath.lock.", suffix=".tmp")
    try:
        # mkstemp creates the file 0600; give it the mode a plain write would (0666 & ~umask).
        if hasattr(os, "fchmod"):   # POSIX; Windows has no such mode bits to fix
            os.fchmod(fd, 0o666 & ~_umask())
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(lock_to_toml(lock))
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return p
