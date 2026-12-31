"""The profile lock: a TOML record of what a profile turns into.

This module holds the document (the dataclasses, and reading/writing ``sheath.lock``) and
the comparison of a lock with a fresh capture. Capture lives in ``lock_capture``.
"""

from __future__ import annotations

import dataclasses
import difflib
import json
import os
import re
import secrets
import shlex
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from sheath.tomlwrite import Multiline, dumps

if TYPE_CHECKING:
    from .profile_tables import Problem

__all__ = [
    "AgentLock",
    "CodeLock",
    "Drift",
    "DriftReport",
    "Lock",
    "LockError",
    "McpLock",
    "SheathDriftWarning",
    "ToolLock",
    "LOCK_FILE",
    "LOCK_FORMAT",
    "SECURITY_KEYS",
    "compare",
    "diff",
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


class SheathDriftWarning(UserWarning):
    """A run differs from its profile's ``sheath.lock``. The run goes on; the message is the
    drift report. A host may escalate it (``warnings.simplefilter("error",
    SheathDriftWarning)``) to abort the run instead: the top agent's drift raises out of the
    run before its request reaches the model; a sub-agent's stops that sub-agent before its
    request is sent (its task fails with a short notice that holds no report text) and is
    raised out of the run once the turn ends. Under Python's default filter an identical
    report from the same place is shown once per process; the status event is given every
    time."""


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
    # The agent's own instructions as the profile gives them (instructions.md, a role's file;
    # "" for none): compared when the instructions as sent are not. None: not recorded.
    agent_instructions: str | None = None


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
    # Where some of what a capture recorded came from, for the report's sources only: never
    # written to the lock, never compared. ``"sandbox.backend": "env:SHEATH_SANDBOX_BACKEND"``
    # when that variable set it; ``"agents[<path>].agent_instructions": "<file>"``, the file
    # each agent's own instructions are read from. Empty for a lock read from TOML.
    provenance: Mapping[str, str] = field(default_factory=dict, compare=False)
    # What a full capture found wrong in the profile that is no error: trusted names no tool has.
    # Not written or compared either.
    notices: tuple[Problem, ...] = field(default=(), compare=False)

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
        if a.agent_instructions is not None:
            entry["agent_instructions"] = Multiline(a.agent_instructions)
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
                _opt(a, "agent_instructions", str, where),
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
    """Read ``<folder>/sheath.lock``; ``None`` when it does not exist. A lock that cannot be
    read (not UTF-8, no permission) or parsed raises ``LockError``."""
    p = Path(folder) / LOCK_FILE
    if not p.is_file():
        return None
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        reason = (e.strerror or str(e)) if isinstance(e, OSError) else str(e)
        raise LockError(f"{LOCK_FILE} cannot be read: {reason}. {_REGEN}") from e
    return lock_from_toml(text)


def write_lock(folder: str | Path, lock: Lock) -> Path:
    """Write ``lock`` to ``<folder>/sheath.lock`` (atomically: a temporary file beside it,
    then a rename) and return the path. The file gets the mode a plain write would, 0666 less
    the umask, applied by the kernel when it is created."""
    p = Path(folder) / LOCK_FILE
    text = lock_to_toml(lock)
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0)
    for _ in range(100):
        tmp = p.parent / f".sheath.lock.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(tmp, flags, 0o666)
        except FileExistsError:
            continue
        break
    else:
        raise FileExistsError(f"could not create a temporary file beside {p}")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return p


# --- comparison -------------------------------------------------------------------------------

# Config keys whose every change is security-relevant. Spawn and a role's write_to count only
# when they widen, a protective fragment when its text changes; compare() checks those itself.
# The spec's list, extended: how and where the model is reached (and with which key's
# variable), and what the sandbox installs.
SECURITY_KEYS: frozenset[str] = frozenset({
    "sandbox.backend", "sandbox.network", "sandbox.require_isolation", "sandbox.pip_packages",
    "fetch.allow_private_hosts", "fetch.allowed_schemes",
    "model.store", "model.provider", "model.base_url", "model.azure_endpoint",
    "model.client_factory", "model.api_key", "sandbox.preinstalled",
    # What the content screen does and with what, and what is not scanned.
    "screen.enabled", "screen.on_flag", "screen.on_error", "screen.trust_inputs",
    "screen.judge_model", "screen.classifier", "tools.trusted", "tools.trust_rules",
    "fetch.trusted_hosts",
})

DriftKind = Literal["config", "prompt", "tool", "mcp", "code", "model", "version"]
_KIND_ORDER: tuple[str, ...] = ("config", "prompt", "tool", "mcp", "code", "model", "version")
# Config keys that only the profile can change: they have no sheath default behind them, or are
# recorded only where the profile sets another value.
_PROFILE_ONLY = ("model.", "agent.", "role.", "behaviors.", "mcp.", "screen.", "tools.",
                 "fetch.trusted_hosts")
_TOP_FRAGMENTS = "sheath.toml or instructions/"
_MISSING = object()
_UNKNOWN = "source unknown"
_NOT_A_FILE = ("not from a profile file; sheath and agent-framework-core versions "
               "unchanged")
# Config keys the environment can set when the profile does not: the variable, and the value
# the key has with neither.
_ENV_SET = {"sandbox.backend": ("SHEATH_SANDBOX_BACKEND", "container")}
# The background-agent list a delegating agent's instructions carry (delegation._listing).
_LISTING = "Available background agents:"


@dataclass(frozen=True)
class Drift:
    """One difference between a lock and the current capture. ``detail`` is the report line
    after its label (the ``see: ...`` hint of a prompt drift is added by ``format``)."""

    kind: DriftKind
    mark: Literal["!", "~", "+", "-"]
    where: str
    detail: str
    source: str | None
    security: bool


@dataclass(frozen=True)
class DriftReport:
    drifts: tuple[Drift, ...]
    context: tuple[str, ...]        # version changes: never drift by themselves
    not_checked: tuple[str, ...]
    not_locked: tuple[str, ...]
    notices: tuple[Problem, ...] = ()   # the current capture's (``Lock.notices``): never drift

    @property
    def has_drift(self) -> bool:
        return any(d.kind != "version" for d in self.drifts)

    def format(self, folder: str) -> str:
        """The report in the spec's layout. Every security drift comes first, as
        ``  ! security: ...``; then the rest, each by kind (config, prompt, tool, mcp, code,
        model). The spec's sample is illustrative: it shows an added tool as ``+ tool:``
        among the others, but the security rule wins, so an added tool is in the first block.

        ``not checked:`` and ``not locked:`` lines are given whether or not anything drifted;
        the header and the closing ``To accept these changes: ...`` only with drift. With
        neither, ``""``."""
        extra = []
        if self.not_checked:
            extra.append("not checked: " + _printable(", ".join(self.not_checked)))
        if self.not_locked:
            extra.append("not locked: " + _printable(", ".join(self.not_locked)))
        if not self.has_drift:
            return "".join(line + "\n" for line in extra)
        quoted = shlex.quote(folder)
        base = folder if folder.endswith("/") else folder + "/"
        lines = [f"sheath: this run differs from {base}{LOCK_FILE}"]
        lines.extend(self.drift_lines(folder))
        lines.extend("  " + line for line in extra)
        lines.append(f"To accept these changes: sheath lock {quoted}")
        return "\n".join(lines) + "\n"

    def drift_lines(self, folder: str, *, hints: bool = True) -> list[str]:
        """The report's drift lines, in its order (security first, then by kind), each
        indented two spaces. With ``hints=False`` a prompt drift has no
        ``; see: sheath lock --diff ...`` (for a report about a lock just written)."""
        quoted = shlex.quote(folder)
        shown = [d for d in self.drifts if d.kind != "version"]
        ordered = sorted(shown, key=lambda d: (not d.security, _KIND_ORDER.index(d.kind)))
        lines = []
        for d in ordered:
            mark, label = ("!", "security") if d.security else (d.mark, d.kind)
            hint = hints and d.kind == "prompt"
            text = d.detail + (f"; see: sheath lock --diff {quoted}" if hint else "")
            lines.append(f"  {mark} {label}: {_printable(text)}")
        return lines

    @staticmethod
    def diff(locked: Lock, current: Lock) -> str:
        return diff(locked, current)


def diff(locked: Lock, current: Lock) -> str:
    """A unified diff of the two locks' TOML text (``""`` when they render the same)."""
    return "".join(difflib.unified_diff(
        lock_to_toml(locked).splitlines(keepends=True),
        lock_to_toml(current).splitlines(keepends=True),
        fromfile=LOCK_FILE, tofile="current"))


def _printable(text: str) -> str:
    """``text`` with every non-printable character escaped, so text a server or model chose
    (a tool name, a model id) cannot start a report line of its own."""
    return "".join(c if c.isprintable() else c.encode("unicode_escape").decode("ascii")
                   for c in text)


def compare(locked: Lock, current: Lock, *, static: bool = False) -> DriftReport:
    """Compare ``locked`` with ``current`` (a fresh capture by the running sheath).

    With ``static=True`` (also implied when either lock is a static capture) the parts only a
    full capture records are skipped: each agent's ``instructions``, MCP tools and MCP
    entries. Each agent's ``agent_instructions`` (its own text, as the profile gives it) is
    compared there instead, and wherever either side lacks the instructions as sent; host
    tools are compared by their ``source`` only, since a static capture names them by
    reference and a full one by the tool's own name.

    Version differences are never drift: they are listed in ``context`` and become the
    ``source`` of the drifts they could explain.

    A config change's source is the profile file (``sheath.toml``, or
    ``agents/<name>.toml`` for ``role.<name>.*``). When the ``sheath`` version also changed, a
    moved default could explain it too, which the locks alone cannot tell apart; the source
    is then ``"sheath.toml or sheath <old> -> <new>"``, unless the key has no sheath default
    (``model.*``, ``agent.*``, ``role.*``, ``behaviors.*``), is recorded only when it is not the
    default (``screen.*``, ``tools.*``, ``fetch.trusted_hosts``) or its current value is not the
    running sheath's default (so the profile must set it): those stay the profile file.

    A protective fragment (``prompts.FRAGMENTS[...].protective``) that changed or appeared is
    security-relevant only when its current text is not the running sheath's own default for
    it, whatever the versions say: the default text is never an override.

    Security-relevant, beyond ``SECURITY_KEYS``: an added tool (tools are told apart by source
    and name, so a same-named tool from another source is a new one), and so a bundle added to
    ``agent.bundles`` or a role's ``bundles``, or ``behaviors.todos`` turned on (the top
    agent's or a role's); a code file changed or added; spawn enabled, widened, or any of its
    keys removed (spawn disabled as a whole is not); a role added, or its ``can_spawn`` turned
    on, or its ``write_to`` / ``message_to`` widened, or its time limit made longer, or any change
    to what it trusts; an MCP server declared, dropped, or any key of its declaration changed.

    Each drift's ``source`` is honest: a profile file, an environment variable
    (``current.provenance``), a version that changed, ``"not from a profile file"`` for
    instructions-as-sent text no profile file accounts for, or ``"source unknown"``.
    """
    static = static or "static" in (locked.capture, current.capture)
    c = _Comparer(locked, current, static)
    c.run()
    return DriftReport(drifts=tuple(dict.fromkeys(c.drifts)), context=tuple(c.context),
                       not_checked=(), not_locked=())


def _fmt(v: Any, nested: bool = False) -> str:
    """A config value, TOML-ish: lowercase booleans, lists in brackets, strings quoted only
    inside a list."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False) if nested else v
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_fmt(x, True) for x in v) + "]"
    if isinstance(v, Mapping):
        return "{" + ", ".join(f"{k} = {_fmt(x, True)}" for k, x in v.items()) + "}"
    return str(v)


def _lines_changed(old: str, new: str) -> int:
    ops = difflib.SequenceMatcher(None, old.splitlines(), new.splitlines(),
                                  autojunk=False).get_opcodes()
    return sum(max(i2 - i1, j2 - j1) for tag, i1, i2, j1, j2 in ops if tag != "equal")


def _n_lines(n: int) -> str:
    return f"{n} line" if n == 1 else f"{n} lines"


def _role_of(key: str) -> str | None:
    if not key.startswith("role."):
        return None
    name, dot, _ = key[len("role."):].partition(".")
    return name if dot else None


_SERVER = re.compile(r"^((?:role\.[^.]+\.)?mcp\.[^.]+)\.")


def _server_of(key: str) -> str | None:
    """``mcp.<s>`` or ``role.<r>.mcp.<s>`` for a key of an MCP server's declaration."""
    m = _SERVER.match(key)
    return m.group(1) if m else None


def _widened(old: Any, new: Any) -> bool:
    """``new`` allows more than ``old``: a list with an entry ``old`` lacks, or a larger
    number. Values that are neither are treated as widened when they differ."""
    if isinstance(old, list) and isinstance(new, list):
        return bool(set(map(_fmt, new)) - set(map(_fmt, old)))
    if (isinstance(old, (int, float)) and isinstance(new, (int, float))
            and not isinstance(old, bool) and not isinstance(new, bool)):
        return new > old
    return old != new


def _default_tool_description(name: str) -> str | None:
    from .lock_capture import default_tool_descriptions

    return default_tool_descriptions().get(name)


def _running_defaults() -> dict[str, Any]:
    """The running sheath's default for each config key that has one, keyed as the capture
    keys them."""
    from .config import SheathConfig
    from .lock_capture import _NOT_LIMITS, _flat, _value
    from .subagents import SpawnPolicy

    cfg = SheathConfig()
    out: dict[str, Any] = {}
    out.update(_flat("limits", cfg, exclude=_NOT_LIMITS))
    out["agent.transcript"] = cfg.transcript
    for name in ("sandbox", "fetch", "search", "documents"):
        out.update(_flat(name, getattr(cfg, name)))
    for f in dataclasses.fields(SpawnPolicy):
        if f.default is not dataclasses.MISSING:
            out[f"spawn.{f.name}"] = _value(f.default)
    return _listify(out)


class _Comparer:
    def __init__(self, locked: Lock, current: Lock, static: bool) -> None:
        self.old, self.new, self.static = locked, current, static
        self.drifts: list[Drift] = []
        self.context: list[str] = []
        self._defaults: dict[str, Any] | None = None

    # -- helpers --
    def add(self, kind: DriftKind, mark: str, where: str, detail: str, source: str | None,
            security: bool) -> None:
        self.drifts.append(Drift(kind, mark, where, detail, source, security))  # type: ignore[arg-type]

    def version(self, dist: str) -> str | None:
        """``"<dist> <old> -> <new>"`` when the two locks record different versions."""
        a, b = self.old.versions.get(dist), self.new.versions.get(dist)
        if a is None or b is None or a == b:
            return None
        return f"{dist} {a} -> {b}"

    def defaults(self) -> dict[str, Any]:
        if self._defaults is None:
            self._defaults = _running_defaults()
        return self._defaults

    def run(self) -> None:
        self.versions()
        self.config()
        self.agents()
        if not self.static:
            self.mcp()
        self.code()
        self.models()

    # -- versions --
    def versions(self) -> None:
        old, new = self.old.versions, self.new.versions
        for dist in sorted(set(old) | set(new)):
            a, b = old.get(dist, "none"), new.get(dist, "none")
            if a != b:
                self.context.append(f"{dist} {a} -> {b}")
        if self.static:
            return
        for name in sorted({m.name for m in (*self.old.mcp, *self.new.mcp)}):
            change = self.mcp_version(name)
            if change:
                self.context.append(change)

    def mcp_versions(self, lock: Lock, name: str) -> list[str]:
        return sorted({m.version or "unknown" for m in lock.mcp if m.name == name})

    def mcp_version(self, name: str) -> str | None:
        a, b = self.mcp_versions(self.old, name), self.mcp_versions(self.new, name)
        if not a or not b or a == b:
            return None
        return f'MCP server "{name}" {"/".join(a)} -> {"/".join(b)}'

    # -- config --
    def config_source(self, key: str, present: bool = True) -> str:
        role = _role_of(key)
        if role is not None:
            return f"agents/{role}.toml"
        origin = self.new.provenance.get(key, "")
        if origin.startswith("env:"):
            return origin[len("env:"):]         # the variable set it, the file does not
        sheath = self.version("sheath")
        if key in _ENV_SET:
            var, unset = _ENV_SET[key]
            if self.new.config.get(key) == unset and self.old.config.get(key) != unset:
                # Back to the value neither sets: the file, or the variable, set the old one.
                return " or ".join(["sheath.toml", var, *([sheath] if sheath else [])])
        if sheath is None or key.startswith(_PROFILE_ONLY):
            return "sheath.toml"
        if not present:     # a key the capture always records came or went: sheath did it
            return sheath
        default = self.defaults().get(key, _MISSING)
        if default is not _MISSING and self.new.config.get(key) != default:
            return "sheath.toml"     # not the default: the profile sets it
        return f"sheath.toml or {sheath}"

    def config_security(self, key: str, old: Any, new: Any) -> bool:
        if key in SECURITY_KEYS or _server_of(key):
            return True
        # More bundles, or the todo tools turned on: tools added, as any added tool is.
        if key == "agent.bundles" or (_role_of(key) and key.endswith(".bundles")):
            return _widened(old if isinstance(old, list) else [], new)
        if key == "behaviors.todos" or (_role_of(key) and key.endswith(".behaviors.todos")):
            return new is True and old is not True
        if key.startswith("spawn.") and key != "spawn.default_model":
            return _widened(old, new)
        if _role_of(key) and key.endswith((".tools.trusted", ".tools.trust_rules")):
            return True
        role_key = key.rpartition(".")[2] if _role_of(key) else None
        if role_key == "timeout_s":
            return self.longer_timeout(key)
        if role_key == "can_spawn":
            return new is True and old is not True
        if role_key in ("write_to", "message_to"):
            return _widened(old, new)
        return False

    def longer_timeout(self, key: str) -> bool:
        """Whether a role's time limit got longer. A role without ``key`` runs under its
        lock's session limit; ``"none"`` is no bound."""
        a, b = (lock.config.get(key, lock.config.get("limits.subagent_task_timeout_s", "none"))
                for lock in (self.old, self.new))
        if a == "none":
            return False
        return b == "none" or _widened(a, b)

    def config(self) -> None:
        old, new = self.old.config, self.new.config
        keys = set(old) | set(new)
        done: set[str] = set()
        # spawn turned on or off, and a role added or removed, are one line each
        spawn = {k for k in keys if k.startswith("spawn.")}
        if spawn and (not spawn & set(old) or not spawn & set(new)):
            done |= spawn
            if spawn & set(new):
                models = _fmt(new.get("spawn.models", []))
                self.add("config", "!", "spawn", f"spawn enabled, models {models} (sheath.toml)",
                         "sheath.toml", True)
            else:
                self.add("config", "-", "spawn", "spawn disabled (sheath.toml)",
                         "sheath.toml", False)
        for role in sorted(self.role_names()):
            rkeys = {k for k in keys if _role_of(k) == role}
            in_old = bool(rkeys & set(old)) or any(a.path == role for a in self.old.agents)
            in_new = bool(rkeys & set(new)) or any(a.path == role for a in self.new.agents)
            if in_old == in_new:
                continue
            done |= rkeys
            src = f"agents/{role}.toml"
            if in_new:
                self.add("config", "!", f"role.{role}", f"role {role} added ({src})", src, True)
            else:
                self.add("config", "-", f"role.{role}", f"role {role} removed ({src})", src,
                         False)
        # an MCP server declared or dropped is one line too (an added role's are in its line);
        # trust alone, for a server the profile does not declare, is not
        for server in sorted({s for k in keys - done if (s := _server_of(k))}):
            skeys = {k for k in keys - done if _server_of(k) == server}
            in_old, in_new = bool(skeys & set(old)), bool(skeys & set(new))
            if in_old == in_new or f"{server}.transport" not in skeys:
                continue
            done |= skeys
            role = _role_of(server)
            name = server.rpartition(".")[2]
            src = f"agents/{role}.toml" if role else "sheath.toml"
            where = f" in role {role}" if role else ""
            verb = "added" if in_new else "removed"
            self.add("config", "!", server, f"MCP server {name} {verb}{where} ({src})", src, True)
        for key in sorted(keys - done):
            if key in old and key in new:
                a, b = old[key], new[key]
                if a == b:
                    continue
                sec = self.config_security(key, a, b)
                src = self.config_source(key)
                self.add("config", "!" if sec else "~", key,
                         f"{key} {_fmt(a)} -> {_fmt(b)} ({src})", src, sec)
            elif key in new:
                sec = key in SECURITY_KEYS or self.config_security(key, None, new[key])
                src = self.config_source(key, present=False)
                self.add("config", "!" if sec else "+", key,
                         f"{key} = {_fmt(new[key])} added ({src})", src, sec)
            else:
                # a limit dropped may mean no limit: removing any spawn key is security too
                sec = (key in SECURITY_KEYS or key.startswith("spawn.")
                       or self.config_security(key, old[key], None))
                src = self.config_source(key, present=False)
                self.add("config", "!" if sec else "-", key,
                         f"{key} = {_fmt(old[key])} removed ({src})", src, sec)

    def role_names(self) -> set[str]:
        names = {r for k in (*self.old.config, *self.new.config) if (r := _role_of(k))}
        return names | {a.path for a in (*self.old.agents, *self.new.agents) if a.path}

    # -- agents --
    def agents(self) -> None:
        old = {a.path: a for a in self.old.agents}
        new = {a.path: a for a in self.new.agents}
        for path in sorted(set(old) & set(new)):   # an added or removed role is one config line
            self.agent(old[path], new[path])

    def profile_file(self, path: str) -> str:
        return f"agents/{path}.toml" if path else "sheath.toml"

    def agent(self, a: AgentLock, b: AgentLock) -> None:
        path = a.path
        where = f"agents[{path}]"
        in_role = f" in role {path}" if path else ""
        sheath = self.version("sheath")
        frag_src = self.profile_file(path) if path else _TOP_FRAGMENTS
        from .prompts import FRAGMENTS

        for name in sorted(set(a.fragments) | set(b.fragments)):
            old, new = a.fragments.get(name), b.fragments.get(name)
            if old == new:
                continue
            frag = FRAGMENTS.get(name)
            is_default = new is not None and new == self.default_fragment(path, name, b)
            if old is None or new is None:
                src = self.selection_source(path)    # added or removed: what selects it
            elif sheath is None:
                src = frag_src
            elif is_default:
                src = sheath
            else:
                src = f"{frag_src} or {sheath}"
            protective = frag is not None and frag.protective and new is not None
            sec = protective and not is_default
            if old is not None and new is not None:
                verb, mark, n = "changed", "~", _lines_changed(old, new)
            elif new is not None:
                verb, mark, n = "added", "+", len(new.splitlines())
            else:
                verb, mark, n = "removed", "-", len(old.splitlines() if old else [])
            self.add("prompt", "!" if sec else mark, f"{where}.fragments.{name}",
                     f"{name} {verb}{in_role} ({src}), {_n_lines(n)}", src, sec)
        if not self.static:
            self.instructions(a, b, where, in_role)
        if self.static or a.instructions is None or b.instructions is None:
            self.agent_instructions(a, b, where, in_role)
        self.tools(a, b, where, in_role)
        if a.write_to != b.write_to and path:
            key = f"role.{path}.write_to"
            if self.old.config.get(key) == self.new.config.get(key):   # else reported there
                sec = _widened(list(a.write_to), list(b.write_to))
                src = sheath or self.profile_file(path)
                self.add("config", "!" if sec else "~", f"{where}.write_to",
                         f"write_to{in_role} {_fmt(list(a.write_to))} -> "
                         f"{_fmt(list(b.write_to))} ({src})", src, sec)

    def selection_source(self, path: str) -> str:
        """Where an added or removed fragment of the agent at ``path`` came from: the profile
        file whose keys that select fragments changed (bundles, behaviors, spawn, the content
        screen, the roles declared); else the sheath version that changed; else it cannot be
        told."""
        old, new = self.old.config, self.new.config

        def changed(prefixes: tuple[str, ...]) -> bool:
            return any(k.startswith(prefixes) and old.get(k, _MISSING) != new.get(k, _MISSING)
                       for k in set(old) | set(new))

        files: list[str] = []
        if path:
            if changed((f"role.{path}.bundles", f"role.{path}.behaviors.",
                        f"role.{path}.can_spawn")):
                files.append(f"agents/{path}.toml")
            if changed(("spawn.", "screen.enabled")):
                files.append("sheath.toml")
        else:
            if changed(("agent.bundles", "behaviors.", "spawn.", "screen.enabled")):
                files.append("sheath.toml")
            if self.role_names_of(self.old) != self.role_names_of(self.new):
                files.append("agents/")
        if files:
            return " or ".join(files)
        return self.version("sheath") or _UNKNOWN

    def role_names_of(self, lock: Lock) -> set[str]:
        return ({r for k in lock.config if (r := _role_of(k))}
                | {a.path for a in lock.agents if a.path})

    def instructions_file(self, path: str) -> str:
        """The file the agent's own instructions are read from, as the current capture
        recorded it; for a lock with no record, the loader's default."""
        recorded = self.new.provenance.get(f"agents[{path}].agent_instructions")
        return recorded or (f"agents/{path}.md" if path else "instructions.md")

    def default_fragment(self, path: str, name: str, agent: AgentLock) -> str | None:
        """The running sheath's text of fragment ``name`` for this agent, unoverridden, as the
        capture records it (templates with their placeholders left in)."""
        from .bundles import subagent_instructions
        from .prompts import FRAGMENTS

        frag = FRAGMENTS.get(name)
        if frag is None:
            return None
        if name == "subagent" and path:
            return subagent_instructions(path, list(agent.write_to))
        return frag.default

    def remainder(self, agent: AgentLock, lock: Lock) -> str:
        """``agent``'s instructions as sent without what other lines account for: each of its
        fragments' text, its own instructions and the list of roles (each one's description and
        grants are config), longest first, blank lines dropped."""
        from .delegation import write_line

        text = agent.instructions or ""
        parts = [t for t in agent.fragments.values() if t]
        if agent.agent_instructions:
            parts.append(agent.agent_instructions)
        for role in self.role_names_of(lock):
            desc = lock.config.get(f"role.{role}.description")
            parts.append(f"- {role}: {desc}" if isinstance(desc, str) and desc else f"- {role}")
        parts += [write_line(f"agents/{a.path}", a.write_to) for a in lock.agents if a.path]
        parts.append(_LISTING)
        for part in sorted(set(parts), key=len, reverse=True):
            text = text.replace(part, "")
        return "\n".join(line.rstrip() for line in text.splitlines() if line.strip())

    def instructions(self, a: AgentLock, b: AgentLock, where: str, in_role: str) -> None:
        """The instructions as sent. A change the fragment lines and the config explain is
        not reported again; what is left is named by where it came from: the agent's own
        instructions file, or (for text in no profile file) the versions that changed."""
        old, new = a.instructions, b.instructions
        if old == new or old is None or new is None:
            return
        own = (a.agent_instructions != b.agent_instructions
               and None not in (a.agent_instructions, b.agent_instructions))
        rest = self.remainder(a, self.old) != self.remainder(b, self.new)
        if not own and not rest:
            return
        sources = [self.instructions_file(a.path)] if own else []
        if rest:
            changed = [v for v in (self.version("agent-framework-core"),
                                   self.version("sheath")) if v]
            if changed:
                sources.append(", ".join(changed))
            elif None in (a.agent_instructions, b.agent_instructions):
                sources.append(_UNKNOWN)   # its own text is not recorded: it could be either
            else:
                sources.append(_NOT_A_FILE)
        src = "; ".join(sources)
        n = _lines_changed(old, new)
        self.add("prompt", "~", f"{where}.instructions",
                 f"instructions as sent changed{in_role} ({src}), {_n_lines(n)}", src, False)

    def agent_instructions(self, a: AgentLock, b: AgentLock, where: str, in_role: str) -> None:
        """The agent's own instructions, as the profile gives them: compared only where the
        instructions as sent are not (a static compare, or a side without them), which
        otherwise report the same edit."""
        old, new = a.agent_instructions, b.agent_instructions
        if old is None or new is None or old == new:
            return
        src = self.instructions_file(a.path)
        if old and new:
            verb, mark, n = "changed", "~", _lines_changed(old, new)
        elif new:
            verb, mark, n = "added", "+", len(new.splitlines())
        else:
            verb, mark, n = "removed", "-", len(old.splitlines())
        self.add("prompt", mark, f"{where}.agent_instructions",
                 f"agent instructions {verb}{in_role} ({src}), {_n_lines(n)}", src, False)

    def tool_key(self, t: ToolLock) -> tuple[str, ...]:
        """A tool's identity: where it comes from and its name, so the same name from another
        source is another tool. A static capture names a host tool by reference only."""
        if self.static and t.source.startswith("host:"):
            return (t.source,)
        return (t.source, t.name)

    def tool_source(self, t: ToolLock, path: str, *, description: bool = False) -> str:
        """Where a tool's change came from. ``description``: its description changed, which
        for a built-in tool the profile may override (``[tool_descriptions]``): under a sheath
        upgrade either could, unless the text is the running sheath's own."""
        from .prompts import _known_tool_names

        if t.source.startswith("mcp:"):
            return self.mcp_version(t.source[4:]) or self.profile_file(path)
        if t.source == "builtin":
            if t.name in _known_tool_names():
                sheath = self.version("sheath")
                if sheath is None:
                    return self.profile_file(path)
                if description and t.description != _default_tool_description(t.name):
                    return f"{self.profile_file(path)} or {sheath}"
                return sheath
            changed = [v for v in (self.version("agent-framework-core"),
                                   self.version("sheath")) if v]
            return ", ".join(changed) or self.profile_file(path)
        return self.profile_file(path)

    def tools(self, a: AgentLock, b: AgentLock, where: str, in_role: str) -> None:
        def keep(t: ToolLock) -> bool:
            return not (self.static and t.source.startswith("mcp:"))

        old = {self.tool_key(t): t for t in a.tools if keep(t)}
        new = {self.tool_key(t): t for t in b.tools if keep(t)}
        if self.static and "full" in (self.old.capture, self.new.capture):
            # Tools sheath's bundles do not name (the framework's todos and background tasks,
            # the spawn and messaging tools) are listed by a full capture only; config records
            # what turns them on.
            from .prompts import _known_tool_names

            known = set(_known_tool_names())
            for side in (old, new):
                for k in [k for k, t in side.items()
                          if t.source == "builtin" and t.name not in known]:
                    del side[k]
        for key in sorted(set(old) | set(new)):
            t, u = old.get(key), new.get(key)
            at = f"{where}.tools[{key[0]}]" + (f".{key[1]}" if len(key) > 1 else "")
            if t is not None and u is not None:
                if self.static and t.source.startswith("host:"):
                    continue
                what = [w for w, x, y in (("description", t.description, u.description),
                                          ("schema", t.parameters, u.parameters)) if x != y]
                if not what:
                    continue
                src = self.tool_source(u, a.path, description="description" in what)
                self.add("tool", "~", at,
                         f"{self.tool_name(u)}{in_role} {' and '.join(what)} changed ({src})",
                         src, False)
            elif u is not None:
                src = self.tool_source(u, a.path)
                self.add("tool", "!", at, f"tool {self.tool_name(u)}{in_role} added "
                         f"({self.tool_origin(u, src)})", src, True)
            else:
                assert t is not None
                src = self.tool_source(t, a.path)
                self.add("tool", "-", at,
                         f"{self.tool_name(t)}{in_role} removed ({src})", src, False)

    def tool_name(self, t: ToolLock) -> str:
        if t.source.startswith("mcp:"):
            return f"{t.source[4:]}.{t.name}"
        if self.static and t.source.startswith("host:"):
            return t.source[5:]
        return t.name

    def tool_origin(self, t: ToolLock, src: str) -> str:
        if t.source.startswith("mcp:"):
            server = t.source[4:]
            versions = [v for v in self.mcp_versions(self.new, server) if v != "unknown"]
            return f'new on MCP server "{server}"' + (f" {'/'.join(versions)}" if versions
                                                       else "")
        if t.source.startswith("host:"):
            return f"new host tool {t.source[5:]}; {src}"
        return f"new built-in tool; {src}"

    # -- mcp entries, compared as a multiset of (name, server, version) --
    def mcp(self) -> None:
        def entries(lock: Lock, name: str) -> list[McpLock]:
            return [m for m in lock.mcp if m.name == name]

        def declared(lock: Lock, name: str) -> int:
            return sum(1 for k in lock.config if _server_of(k) is not None
                       and k == f"{_server_of(k)}.transport"
                       and _server_of(k).rpartition(".")[2] == name)  # type: ignore[union-attr]

        for name in sorted({m.name for m in (*self.old.mcp, *self.new.mcp)}):
            a, b = entries(self.old, name), entries(self.new, name)
            src = "sheath.toml or agents/"   # the declaring agent is not recorded
            if len(a) != len(b):
                if (declared(self.old, name), declared(self.new, name)) == (len(a), len(b)):
                    continue   # the declarations' own lines say it
                if not a or not b:
                    verb = "added" if b else "removed"
                    detail = f'server "{name}" {verb}'
                else:
                    detail = f'server "{name}" declared by {len(b)} agents (locked: {len(a)})'
                self.add("mcp", "+" if len(b) > len(a) else "-", f"mcp[{name}]",
                         f"{detail} ({src})", src, False)
                continue
            ra = sorted(m.server or "unknown" for m in a)
            rb = sorted(m.server or "unknown" for m in b)
            if ra != rb:
                self.add("mcp", "~", f"mcp[{name}]",
                         f'server "{name}" reports as {"/".join(rb)} (locked: {"/".join(ra)})',
                         None, False)

    # -- code --
    def code(self) -> None:
        old = {c.path: c.sha256 for c in self.old.code}
        new = {c.path: c.sha256 for c in self.new.code}
        for path in sorted(set(old) | set(new)):
            a, b = old.get(path), new.get(path)
            if a == b:
                continue
            if a is not None and b is not None:
                self.add("code", "!", path, f"code {path} changed", None, True)
            elif b is not None:
                self.add("code", "!", path, f"code {path} added", None, True)
            else:
                self.add("code", "-", path, f"code {path} removed", None, False)

    # -- models --
    def models(self) -> None:
        a, b = self.old.models, self.new.models
        for path in sorted(set(a) & set(b)):
            if a[path] == b[path] or (path and f"role.{path}.model" in self.new.config):
                continue    # a role's model is its config key's line
            label = f"model of role {path}" if path else "model"
            src = self.profile_file(path)
            self.add("model", "~", f"models.{path}", f"{label} {a[path]} -> {b[path]} ({src})",
                     src, False)
        sa, sb = self.old.snapshots, self.new.snapshots
        for path in sorted(set(sa) & set(sb)):
            if sa[path] == sb[path]:
                continue
            model = b.get(path) or a.get(path) or path
            self.add("model", "~", f"snapshots.{path}",
                     f"{model} answered as {sb[path]} (locked: {sa[path]})", None, False)
