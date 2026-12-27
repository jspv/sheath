"""Capture a profile's lock: what the profile folder turns into, recorded as a ``Lock``.

``capture_static`` reads the loaded ``Profile`` only: it imports none of the profile's code,
starts no process and opens no network connection. The instruction fragments and built-in tool
descriptions come from sheath's own rendering (``Session.harness_fragments``, ``render``,
``subagent_instructions``, ``Session.tools``), run over a throwaway workspace with no sandbox,
so a change to a fragment in sheath shows up in the lock.

The parts (``capture_versions``, ``capture_config``, ``capture_models``, ``capture_code``,
``static_agents``) are public so a fuller capture can reuse them.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.metadata as md
import json
import os
import platform
import re
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit, urlunsplit

from .behaviors import Behaviors
from .bundles import subagent_instructions
from .handles import HandleStore
from .lock import AgentLock, CodeLock, Lock, LockError, ToolLock
from .paths import PathEscapesRootError, safe_path
from .profile_tools import _name_is_credential
from .profiles import Profile
from .prompts import PromptOverrides, render
from .session import Session

__all__ = [
    "REVIEWED_CONFIG_KEYS",
    "WORKSPACE",
    "capture_code",
    "capture_config",
    "capture_models",
    "capture_static",
    "capture_versions",
    "static_agents",
]

WORKSPACE = "<workspace>"   # stands in for the workspace path in any captured text

# SheathConfig fields that are not limits: per-run or not locked, or a table of their own.
_NOT_LIMITS = ("model", "root_dir", "cleanup", "sandbox", "fetch", "search", "documents")
_MODEL_KEYS = ("provider", "base_url", "azure_endpoint", "api_version", "client_factory",
               "store")
_URL_KEYS = ("base_url", "azure_endpoint")

# A captured key whose name suggests a secret stops the capture unless it is listed here, so a
# secret-bearing config field added later cannot reach a lock before someone decides how to
# record it. Each entry was reviewed: model.api_key holds "env:NAME", the two token keys are
# counts. A role's own name is not checked (role.<name>.* keys are matched with it replaced).
REVIEWED_CONFIG_KEYS = ("model.api_key", "limits.max_output_tokens",
                        "limits.max_context_window_tokens")
_SECRETISH = re.compile(r"key|token|secret|password", re.IGNORECASE)
_ROLE_PREFIX = re.compile(r"^role\.[^.]+\.")


def capture_static(profile: Profile) -> Lock:
    """The static lock of ``profile``: versions, the effective configuration, models, each
    agent's fragments and built-in tools (host tools by reference), and code digests."""
    return Lock(
        capture="static",
        versions=capture_versions(profile),
        config=capture_config(profile),
        models=capture_models(profile),
        snapshots={},
        agents=static_agents(profile),
        mcp=(),
        code=capture_code(profile),
    )


# --- versions ---------------------------------------------------------------------------------

def _version(dist: str) -> str:
    try:
        return md.version(dist)
    except md.PackageNotFoundError:
        return "unknown"


def _is_local(module: str) -> bool:
    return module == "tools" or module.startswith("tools.")


def capture_versions(profile: Profile) -> dict[str, str]:
    """Python, sheath, the framework, each connector in use, and the distribution of every
    package a non-local reference imports from (``"<module>" = "unknown"`` when unmapped)."""
    out = {"python": platform.python_version(), "sheath": _version("sheath"),
           "agent-framework-core": _version("agent-framework-core")}
    if profile.model.provider in ("openai", "azure_openai"):
        out["agent-framework-openai"] = _version("agent-framework-openai")
    roles = list(profile.subagents.values())
    if profile.mcp or any(r.mcp for r in roles):
        out["mcp"] = _version("mcp")
    refs = [*profile.tools, *(ref for r in roles for ref in r.tools)]
    if profile.model.provider == "factory" and profile.model.client_factory:
        refs.append(profile.model.client_factory)
    owners: Mapping[str, list[str]] | None = None
    for ref in refs:
        module = ref.partition(":")[0]
        if _is_local(module):
            continue
        top = module.split(".")[0]
        if top in sys.stdlib_module_names:
            continue
        if owners is None:
            owners = md.packages_distributions()
        dists = owners.get(top)
        if not dists:
            out[top] = "unknown"
        for dist in dists or ():
            out[dist] = _version(dist)
    return out


# --- config -----------------------------------------------------------------------------------

def _value(v: Any) -> Any:
    """A config value as TOML can hold it: ``None`` is ``"none"``, tuples are lists."""
    if v is None:
        return "none"
    if isinstance(v, (list, tuple)):
        return [_value(x) for x in v]
    return v


def _flat(prefix: str, obj: Any, *, exclude: tuple[str, ...] = ()) -> dict[str, Any]:
    return {f"{prefix}.{f.name}": _value(getattr(obj, f.name))
            for f in dataclasses.fields(obj) if f.name not in exclude}


def capture_config(profile: Profile) -> dict[str, Any]:
    """The effective configuration, defaults included, as flat dotted keys. Secrets never
    enter it: ``search.api_key`` is left out and the model's key is recorded by its variable's
    name."""
    cfg = profile.config
    out: dict[str, Any] = {}
    out.update(_flat("limits", cfg, exclude=_NOT_LIMITS))
    out.update(_flat("sandbox", cfg.sandbox))
    out.update(_flat("fetch", cfg.fetch))
    out.update(_flat("search", cfg.search, exclude=("api_key",)))
    out.update(_flat("documents", cfg.documents))
    out["agent.bundles"] = _value(profile.bundles)
    out.update(_flat("behaviors", profile.behaviors))
    if profile.spawn is not None:
        out.update(_flat("spawn", profile.spawn))
    model = profile.model
    for key in _MODEL_KEYS:
        value = getattr(model, key)
        if key in _URL_KEYS and value is not None:
            value = _redact_url(value)
        out[f"model.{key}"] = _value(value)
    out["model.api_key"] = "none" if model.api_key is None else f"env:{model.api_key.name}"
    for name, role in profile.subagents.items():
        p = f"role.{name}"
        out[f"{p}.bundles"] = _value(role.bundles or profile.bundles)
        out[f"{p}.model"] = role.model or model.name
        out[f"{p}.max_round_trips"] = _value(role.max_round_trips)
        out[f"{p}.can_spawn"] = role.can_spawn
        out[f"{p}.message_to"] = _value(role.message_to)
        out[f"{p}.write_to"] = _value(role.write_to)
        out.update(_flat(f"{p}.behaviors", role.behaviors or Behaviors()))
    _refuse_secretish(out)
    return out


def _refuse_secretish(config: Mapping[str, Any]) -> None:
    for key in config:
        named = _ROLE_PREFIX.sub("role.<name>.", key)
        if _SECRETISH.search(named) and key not in REVIEWED_CONFIG_KEYS:
            raise LockError(f"config key {key!r} looks like it holds a secret and has not been "
                            "reviewed for the lock; record it by reference (as model.api_key "
                            "is) or leave it out, then add it to REVIEWED_CONFIG_KEYS.")


def _redact_url(url: str) -> str:
    """``url`` with its user info shown as ``***`` and the value of each query parameter that
    names a credential replaced by ``***``; anything else as written."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return "***"
    netloc = parts.netloc
    if "@" in netloc:
        netloc = "***@" + netloc.rpartition("@")[2]
    query = parts.query
    if query:
        pairs = [p.partition("=") for p in query.split("&")]
        if any(_name_is_credential(unquote(k)) for k, _, _ in pairs):
            query = "&".join(
                k + (sep and "=" + ("***" if _name_is_credential(unquote(k)) else v))
                for k, sep, v in pairs)
    if (netloc, query) == (parts.netloc, parts.query):
        return url
    return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))


def capture_models(profile: Profile) -> dict[str, str]:
    """Agent path -> configured model name (``""`` is the top agent)."""
    out = {"": profile.model.name}
    for name, role in profile.subagents.items():
        out[name] = role.model or profile.model.name
    return out


# --- code -------------------------------------------------------------------------------------

def capture_code(profile: Profile) -> tuple[CodeLock, ...]:
    """A sha256 of every file under the profile's ``tools/`` folder (``__pycache__`` and
    ``*.pyc`` excluded), by path relative to the folder. A linked folder that stays inside the
    profile folder is walked like any other; a link out of the folder (file or folder) is never
    read, nor is a link back to a folder being walked: its digest is of the link's target."""
    root = profile.root
    folder = root / "tools"
    if not folder.is_dir():
        return ()
    out: list[CodeLock] = []
    _walk(root, folder, "tools", {folder.resolve()}, out)
    return tuple(sorted(out, key=lambda c: c.path))


def _link_digest(path: Path) -> str:
    target = os.fsencode(os.readlink(path))
    return hashlib.sha256(b"link: " + target).hexdigest()


def _walk(root: Path, here: Path, rel_here: str, walking: set[Path],
          out: list[CodeLock]) -> None:
    """Digest the files under ``here`` (reached as ``rel_here``); ``walking`` holds the
    resolved folders on the way down, so a link loop ends."""
    for entry in sorted(os.scandir(here), key=lambda e: e.name):
        rel = f"{rel_here}/{entry.name}"
        path = Path(entry.path)
        if entry.is_symlink():
            try:
                target = safe_path(root, rel)
            except (PathEscapesRootError, OSError):
                out.append(CodeLock(rel, _link_digest(path)))
                continue
            if target.is_dir():
                if target in walking:
                    out.append(CodeLock(rel, _link_digest(path)))
                else:
                    _walk(root, path, rel, walking | {target}, out)
                continue
            if target.is_file() and not entry.name.endswith(".pyc"):
                out.append(CodeLock(rel, hashlib.sha256(target.read_bytes()).hexdigest()))
            continue
        if entry.is_dir(follow_symlinks=False):
            if entry.name != "__pycache__":
                _walk(root, path, rel, walking | {path.resolve()}, out)
        elif entry.is_file(follow_symlinks=False) and not entry.name.endswith(".pyc"):
            out.append(CodeLock(rel, hashlib.sha256(path.read_bytes()).hexdigest()))


# --- agents -----------------------------------------------------------------------------------

class _NoSandbox:
    """The capture's workspace runs no code; a tool never gets this far."""


@contextmanager
def _offline_session(profile: Profile) -> Iterator[Session]:
    """A ``Session`` over a throwaway workspace with no sandbox, deleted on exit. It exists
    only so sheath's own builders render the texts a run would; nothing is run in it."""
    with tempfile.TemporaryDirectory(prefix="sheath-lock-") as tmp:
        root = Path(tmp)
        yield Session(root=root, store=HandleStore(root), sandbox=_NoSandbox(),  # type: ignore[arg-type]
                      config=profile.config)


def _scrub(text: str, roots: tuple[str, ...]) -> str:
    for r in roots:
        text = text.replace(r, WORKSPACE)
    return text


def _builtin_tools(session: Session, bundles: tuple[str, ...],
                   overrides: PromptOverrides | None, roots: tuple[str, ...]
                   ) -> list[ToolLock]:
    """The built-in tools as the framework turns them into function tools: name,
    model-facing description and the JSON Schema of their parameters."""
    from agent_framework import normalize_tools   # local: heavy import

    out = []
    for t in normalize_tools(session.tools(*bundles, overrides=overrides)):
        params = json.dumps(t.parameters(), sort_keys=True, indent=1)
        out.append(ToolLock(t.name, "builtin", _scrub(t.description or "", roots),
                            _scrub(params, roots)))
    return out


def _host_tools(refs: tuple[str, ...]) -> list[ToolLock]:
    return [ToolLock(ref, f"host:{ref}", "", None) for ref in refs]


def _by_name(tools: list[ToolLock]) -> tuple[ToolLock, ...]:
    return tuple(sorted(tools, key=lambda t: t.name))


def _fragments(session: Session, bundles: tuple[str, ...], behaviors: Behaviors | None,
               overrides: PromptOverrides | None) -> dict[str, str]:
    """The fragments every agent has: its harness fragments, the todos wording when todos
    are on, and the input-tree template (its ``<trees>`` left unfilled: it is filled per run)."""
    out = dict(session.harness_fragments(*bundles, behaviors=behaviors, overrides=overrides))
    if behaviors is not None and behaviors.todos:
        out["behavior.todos"] = render("behavior.todos", overrides)
    out["input_trees"] = render("input_trees", overrides, trees="<trees>")
    return out


def static_agents(profile: Profile) -> tuple[AgentLock, ...]:
    """The top agent and each declared role, with their rendered fragments (after overrides)
    and their tools: built-in ones in full, host tools by reference, MCP servers not listed."""
    spawn = profile.spawn
    with _offline_session(profile) as session:
        roots = tuple(sorted({str(session.root), str(session.root.resolve())}, key=len,
                             reverse=True))
        ov = profile.prompt_overrides
        frags = _fragments(session, profile.bundles, profile.behaviors, ov)
        if profile.subagents or spawn is not None:
            frags["delegation.provider"] = render("delegation.provider", ov)
        if spawn is not None:
            frags["delegation.top_messaging"] = render("delegation.top_messaging", ov)
            # Every child it spawns gets its overrides, this preamble among them: locked as the
            # template, since each child's path and grants are filled in when it is spawned.
            frags["subagent"] = render("subagent", ov, path="<path>", grants="<grants>")
        agents = [AgentLock(
            path="", fragments={k: _scrub(v, roots) for k, v in frags.items()},
            instructions=None,
            tools=_by_name(_builtin_tools(session, profile.bundles, ov, roots)
                           + _host_tools(profile.tools)),
            write_to=())]
        top = session.delegation.top(profile.name)
        for name, role in profile.subagents.items():
            bundles = role.bundles or profile.bundles
            rov = role.prompt_overrides
            grants = session.delegation.write_grants(top, list(role.write_to))
            if isinstance(grants, str):
                raise LockError(f"role {name!r}: {grants.removeprefix('Error: ')}")
            frags = _fragments(session, bundles, role.behaviors, rov)
            frags["subagent"] = subagent_instructions(name, grants, rov)
            # As Session._build_subagents decides it: a level must be left beneath it.
            if role.can_spawn and spawn is not None and spawn.max_depth - 1 >= 1:
                frags["delegation.provider"] = render("delegation.provider", rov)
            agents.append(AgentLock(
                path=name, fragments={k: _scrub(v, roots) for k, v in frags.items()},
                instructions=None,
                tools=_by_name(_builtin_tools(session, bundles, rov, roots)
                               + _host_tools(role.tools)),
                write_to=tuple(grants)))
    return tuple(sorted(agents, key=lambda a: a.path))
