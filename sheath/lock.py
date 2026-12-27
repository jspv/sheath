"""The profile lock: a TOML record of what a profile turns into.

This module holds the document: the dataclasses, and reading/writing
``sheath.lock``. Capture and comparison live elsewhere.
"""

from __future__ import annotations

import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from sheath.tomlwrite import Inline, dumps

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


def _sorted(m: Mapping[str, Any]) -> dict[str, Any]:
    return {k: m[k] for k in sorted(m)}


def lock_to_toml(lock: Lock) -> str:
    """Render ``lock`` in the pinned layout, sorted so the text is stable."""
    if "snapshots" in lock.models:
        raise LockError(
            "an agent named 'snapshots' collides with the [models.snapshots] table"
        )
    models: dict[str, Any] = _sorted(lock.models)
    if lock.snapshots:
        models["snapshots"] = _sorted(lock.snapshots)
    doc: dict[str, Any] = {
        "lock_format": LOCK_FORMAT,
        "capture": lock.capture,
        "versions": _sorted(lock.versions),
        "config": _sorted(lock.config),
        "models": models,
    }
    agents = []
    for a in sorted(lock.agents, key=lambda x: x.path):
        entry: dict[str, Any] = {"path": a.path, "fragments": Inline(_sorted(a.fragments))}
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


def _need(table: Mapping[str, Any], key: str, typ: type | tuple[type, ...], where: str) -> Any:
    if key not in table:
        raise LockError(f"{where}: missing '{key}'")
    v = table[key]
    if not isinstance(v, typ) or (typ is int and isinstance(v, bool)):
        raise LockError(f"{where}: '{key}' has the wrong type")
    return v


def _opt(table: Mapping[str, Any], key: str, typ: type, where: str) -> Any:
    if key not in table:
        return None
    return _need(table, key, typ, where)


def _str_map(v: Any, where: str) -> dict[str, str]:
    if not isinstance(v, dict) or not all(isinstance(x, str) for x in v.values()):
        raise LockError(f"{where}: expected a table of strings")
    return dict(v)


def lock_from_toml(text: str) -> Lock:
    """Parse lock text; raise :class:`LockError` naming the problem."""
    try:
        doc = tomllib.loads(text)
    except tomllib.TOMLDecodeError as e:
        raise LockError(f"sheath.lock is not valid TOML: {e}") from e
    fmt = doc.get("lock_format")
    if fmt != LOCK_FORMAT or isinstance(fmt, bool):
        raise LockError(
            f"sheath.lock has lock_format {fmt!r}; this sheath supports "
            f"lock_format {LOCK_FORMAT}. Regenerate it with `sheath lock <dir>`."
        )
    capture = _need(doc, "capture", str, "sheath.lock")
    if capture not in ("static", "full"):
        raise LockError(f"sheath.lock: capture must be 'static' or 'full', not {capture!r}")
    versions = _str_map(doc.get("versions", {}), "[versions]")
    config = doc.get("config", {})
    if not isinstance(config, dict):
        raise LockError("[config]: expected a table")
    models_raw = doc.get("models", {})
    if not isinstance(models_raw, dict):
        raise LockError("[models]: expected a table")
    snapshots = _str_map(models_raw.get("snapshots", {}), "[models.snapshots]")
    models = _str_map(
        {k: v for k, v in models_raw.items() if k != "snapshots"}, "[models]"
    )
    agents = []
    for i, a in enumerate(doc.get("agent", [])):
        where = f"[[agent]] #{i + 1}"
        tools = []
        for j, t in enumerate(a.get("tool", [])):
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
            raise LockError(f"{where}: 'write_to' must be a list of strings")
        agents.append(
            AgentLock(
                _need(a, "path", str, where),
                _str_map(a.get("fragments", {}), f"{where} fragments"),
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
        for m in doc.get("mcp", [])
    )
    code = tuple(
        CodeLock(
            _need(c, "path", str, "[[code]]"),
            _need(c, "sha256", str, "[[code]]"),
        )
        for c in doc.get("code", [])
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


def write_lock(folder: str | Path, lock: Lock) -> Path:
    """Write ``lock`` to ``<folder>/sheath.lock`` and return the path."""
    p = Path(folder) / LOCK_FILE
    p.write_text(lock_to_toml(lock), encoding="utf-8", newline="\n")
    return p
