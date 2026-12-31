"""Capture a profile's lock: what the profile folder turns into, recorded as a ``Lock``.

``capture_static`` reads the loaded ``Profile`` only: it imports none of the profile's code,
starts no process and opens no network connection. The instruction fragments and built-in tool
descriptions come from sheath's own rendering (``Session.harness_fragments``, ``render``,
``subagent_instructions``, ``Session.tools``), run over a throwaway workspace with no sandbox,
so a change to a fragment in sheath shows up in the lock.

``capture_full`` adds what the model is actually sent: it builds the agents from the profile
(importing its tools and connecting its MCP servers, for this capture only) with recording
clients in place of any model client, sends each one task, and records the instructions and
tools of its first request. No model client is built and no code runs: the recording client
answers at once, with no tool call, and the workspace has no sandbox.

The parts (``capture_versions``, ``capture_config``, ``capture_models``, ``capture_code``,
``static_agents``) are public so a fuller capture can reuse them.
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import inspect
import importlib.metadata as md
import json
import logging
import os
import platform
import re
import shutil
import sys
import tempfile
import tomllib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from .behaviors import Behaviors
from .bundles import subagent_instructions
from .config import ScreenConfig, SheathConfig
from .handles import HandleStore
from .lock import AgentLock, CodeLock, Lock, LockError, McpLock, ToolLock, lock_to_toml
from .paths import PathEscapesRootError, safe_path
from .profile_tools import (EnvRef, McpSpec, _looks_like_credential, _param_is_credential,
                            _redact_url, _redacted_args, added_later)
from .profile_tables import Problem, _join
from .profiles import PROFILE_FILE, Profile
from .prompts import PromptOverrides, render
from .screen import ScreenState
from .session import Session
from .trust import ToolTrust

__all__ = [
    "CAPTURE_TASK",
    "PROBE_MAX_TOKENS",
    "PROBE_PROMPT",
    "REVIEWED_CONFIG_KEYS",
    "WORKSPACE",
    "capture_code",
    "capture_config",
    "capture_full",
    "capture_models",
    "capture_reachable",
    "capture_static",
    "capture_versions",
    "capture_provenance",
    "configured_models",
    "declared_servers",
    "default_tool_descriptions",
    "probe_models",
    "profile_secrets",
    "redact_declared",
    "static_agents",
]

_log = logging.getLogger(__name__)

WORKSPACE = "<workspace>"   # stands in for the workspace path in any captured text
CAPTURE_TASK = "sheath lock capture"   # the one task each agent is sent by capture_full
PROBE_PROMPT = "Reply with OK."        # the one message probe_models sends each model
# The smallest output budget the OpenAI Responses API accepts (its max_output_tokens floor);
# the probe needs only the response's model id, not its text.
PROBE_MAX_TOKENS = 16

# SheathConfig fields that are not limits: per-run or not locked, a table of their own, or
# recorded as agent.*.
_NOT_LIMITS = ("model", "root_dir", "allow_importable_root", "cleanup", "sandbox", "fetch",
               "search", "documents", "screen",
               "transcript")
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
_MCP_PREFIX = re.compile(r"^(role\.<name>\.)?mcp\.[^.]+\.")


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
        provenance=capture_provenance(profile),
    )


# --- provenance -------------------------------------------------------------------------------

def _raw_toml(path: Path) -> dict[str, Any]:
    """A profile file's own text as TOML (``{}`` when it cannot be read): only to tell which
    keys it sets. The loader has already checked it."""
    try:
        with path.open("rb") as f:
            return tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def capture_provenance(profile: Profile) -> dict[str, str]:
    """Where some captured values came from, for the drift report's sources (never written to
    the lock): ``SHEATH_SANDBOX_BACKEND`` when it set ``sandbox.backend`` (the file does not),
    and the file each agent's own instructions are read from."""
    from .profiles import DEFAULT_INSTRUCTIONS, PROFILE_FILE

    out: dict[str, str] = {}
    doc = _raw_toml(profile.root / PROFILE_FILE)
    sandbox = doc.get("sandbox") if isinstance(doc.get("sandbox"), dict) else {}
    if ("backend" not in sandbox and "SHEATH_SANDBOX_BACKEND" in os.environ
            and profile.config.sandbox.backend == os.environ["SHEATH_SANDBOX_BACKEND"]):
        out["sandbox.backend"] = "env:SHEATH_SANDBOX_BACKEND"
    agent = doc.get("agent") if isinstance(doc.get("agent"), dict) else {}
    top = agent.get("instructions", DEFAULT_INSTRUCTIONS)
    out["agents[].agent_instructions"] = top if isinstance(top, str) else DEFAULT_INSTRUCTIONS
    for name in profile.subagents:
        prompt = _raw_toml(profile.root / "agents" / f"{name}.toml").get("prompt")
        out[f"agents[{name}].agent_instructions"] = (
            prompt if isinstance(prompt, str) else f"agents/{name}.md")
    return out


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
    for agent in (profile, *roles):
        refs += agent.trust_rules.values()
        refs += (ref for s in agent.mcp.values() for ref in s.trust_rules.values())
    if profile.classifier is not None:
        refs.append(profile.classifier)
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
    if not cfg.fetch.trusted_hosts:   # recorded only when set, so existing locks do not drift
        del out["fetch.trusted_hosts"]
    out.update(_flat("search", cfg.search, exclude=("api_key",)))
    out.update(_flat("documents", cfg.documents))
    screen = profile.screen_config()
    out.update(_screen_config(profile, screen))
    out.update(_trust_config("tools", "trusted", screen.trusted_tools, profile.trust_rules))
    out["agent.bundles"] = _value(profile.bundles)
    out["agent.transcript"] = cfg.transcript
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
    for server in profile.mcp.values():
        out.update(_mcp_config("mcp", server, screen.trusted_mcp_tools.get(server.name, ())))
    declared = {server.name for server in profile.mcp.values()}
    for name, trusted in screen.trusted_mcp_tools.items():
        if name not in declared:    # a server from tools.python, or that the host adds
            out.update(_trust_config(f"mcp.{name}", "trusted_tools", trusted, {}))
    for name, role in profile.subagents.items():
        p = f"role.{name}"
        for server in role.mcp.values():
            out.update(_mcp_config(f"{p}.mcp", server, server.trusted_tools))
        out.update(_trust_config(f"{p}.tools", "trusted", role.trusted, role.trust_rules))
        out[f"{p}.description"] = role.description
        out[f"{p}.bundles"] = _value(role.bundles or profile.bundles)
        out[f"{p}.model"] = role.model or model.name
        out[f"{p}.max_round_trips"] = _value(role.max_round_trips)
        if role.timeout_s is not None:   # only when set: older locks have no key to differ
            out[f"{p}.timeout_s"] = role.timeout_s
        out[f"{p}.can_spawn"] = role.can_spawn
        out[f"{p}.message_to"] = _value(role.message_to)
        out[f"{p}.write_to"] = _value(role.write_to)
        out.update(_flat(f"{p}.behaviors", role.behaviors or Behaviors()))
    _refuse_secretish(out)
    return out


def _screen_config(profile: Profile, screen: ScreenConfig) -> dict[str, Any]:
    """The content screen's settings that differ from the default. Only those, so that the lock of
    a profile that uses none does not change."""
    default = _flat("screen", ScreenConfig())
    out = {**_flat("screen", screen), "screen.judge_model": _value(profile.judge_model),
           "screen.classifier": _value(profile.classifier)}
    return {k: v for k, v in out.items() if v != default.get(k, "none")
            and k not in ("screen.trusted_tools", "screen.trusted_mcp_tools")}


def _trust_config(prefix: str, name: str, trusted: tuple[str, ...],
                  rules: Mapping[str, str]) -> dict[str, Any]:
    """The tools an agent trusts of one source, and its rules by reference; only what is set."""
    out = {name: _value(trusted), "trust_rules": {tool: rules[tool] for tool in sorted(rules)}}
    return {f"{prefix}.{k}": v for k, v in out.items() if v}


def _mcp_config(prefix: str, server: McpSpec, trusted: tuple[str, ...]) -> dict[str, Any]:
    """An MCP server's declaration: how it is started or reached. The values of ``env`` and
    ``headers`` are never recorded (only their names), nor the user info or a credential
    query value of ``url``, nor an ``args`` item the loader flags as a credential."""
    p = f"{prefix}.{server.name}"
    return {
        f"{p}.transport": server.transport,
        f"{p}.command": _value(server.command),
        f"{p}.args": _redact_args(server.args),
        f"{p}.url": "none" if server.url is None else _redact_url(server.url),
        f"{p}.env": sorted(server.env),
        f"{p}.headers": sorted(server.headers),
        f"{p}.allowed_tools": _value(server.allowed_tools),
        f"{p}.tool_name_prefix": _value(server.tool_name_prefix),
        **_trust_config(p, "trusted_tools", trusted, server.trust_rules),
    }


def _redact_args(args: tuple[str, ...] | list[str]) -> list[str]:
    """``args`` as the loader's credential notice sees them: each flagged value is ``***``."""
    return _redacted_args(list(args))


def _refuse_secretish(config: Mapping[str, Any]) -> None:
    for key in config:
        # A role's and an MCP server's own names are not checked: only the keys under them.
        named = _MCP_PREFIX.sub("mcp.<name>.", _ROLE_PREFIX.sub("role.<name>.", key))
        if _SECRETISH.search(named) and key not in REVIEWED_CONFIG_KEYS:
            raise LockError(f"config key {key!r} looks like it holds a secret and has not been "
                            "reviewed for the lock; record it by reference (as model.api_key "
                            "is) or leave it out, then add it to REVIEWED_CONFIG_KEYS.")


def declared_servers(profile: Profile) -> list[McpSpec]:
    """Every MCP server the profile declares: the top agent's, then each role's."""
    return [*profile.mcp.values(), *(s for r in profile.subagents.values() for s in r.mcp.values())]


def redact_declared(text: str, servers: Iterable[McpSpec]) -> str:
    """``text`` (an error a framework or server wrote) with each secret the ``servers``
    declare replaced: a URL by its redacted form, then each credential in it (user info, a
    credential parameter's value, raw and decoded), each ``args`` item the loader flags, each
    literal header value, a literal ``env`` value that looks like a credential, and the value
    each ``{ env }`` reference holds in this environment (or ``./.env``). Longest first, so no
    part of one is left behind."""
    pairs, secrets = _declared(servers)
    for raw in sorted(pairs, key=len, reverse=True):
        text = text.replace(raw, pairs[raw])
    for secret in sorted((x for x in secrets if x and x != "***"), key=len, reverse=True):
        text = text.replace(secret, "***")
    return text


def _secret_reader() -> Callable[[str], str | None]:
    """Reads a variable as a server's own values are read, from the environment, then ``./.env``.
    A file that cannot be read gave the server no secret either: ``None``."""
    from .profile_build import _EnvReader

    read = _EnvReader()

    def get(name: str) -> str | None:
        try:
            return read(name)
        except (OSError, ValueError):
            return None

    return get


def _declared(servers: Iterable[McpSpec]) -> tuple[dict[str, str], set[str]]:
    """What ``redact_declared`` replaces: whole URLs and ``args`` items, each with its redacted
    form, and the other secrets."""
    read = _secret_reader()
    pairs: dict[str, str] = {}
    secrets: set[str] = set()
    for server in servers:
        if server.url:
            safe = _redact_url(server.url)
            if safe != server.url:
                pairs[server.url] = safe
            secrets.update(_url_secrets(server.url))
        for item, red in zip(server.args, _redacted_args(list(server.args))):
            if item != red:
                pairs[item] = red
        for table in (server.headers, server.env):
            for name, value in table.items():
                if isinstance(value, EnvRef):
                    found = read(value.name)
                    if found:
                        secrets.add(found)
                elif table is server.headers or _looks_like_credential(name, value):
                    secrets.add(value)
    return pairs, secrets


def profile_secrets(profile: Profile) -> set[str]:
    """The secrets ``profile`` declares, on their own, for a transcript, where one may turn up
    without the text it was declared in: those of its MCP servers (see ``redact_declared``) and
    the model's API key. One under 4 characters is left out: taking it out of every text would
    make the transcript unreadable."""
    pairs, secrets = _declared(declared_servers(profile))
    for raw, red in pairs.items():   # "--token=x" and "--token=***": x
        parts = re.fullmatch("(.+?)".join(map(re.escape, red.split("***"))), raw, re.DOTALL)
        secrets.update(parts.groups() if parts else [raw])
    secrets |= {s.split(None, 1)[1] for s in secrets
                if re.match(r"(?i)(bearer|basic|token)\s+\S", s)}
    if profile.model.api_key is not None:
        secrets.add(_secret_reader()(profile.model.api_key.name) or "")
    return {s for s in secrets if len(s) >= 4}


def _url_secrets(url: str) -> set[str]:
    """The credentials in ``url``: its user info and password, and the value of each
    parameter ``_redact_url`` redacts, as written and decoded."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return {url}
    out: set[str] = set()
    if "@" in parts.netloc:
        userinfo = parts.netloc.rpartition("@")[0]
        out.add(userinfo)
        if parts.password:
            out.update({parts.password, unquote(parts.password)})
    for text in (parts.query, parts.fragment):
        for k, _, v in (p.partition("=") for p in text.split("&") if p):
            if v and _param_is_credential(unquote(k.replace("+", " ")),
                                          unquote(v.replace("+", " "))):
                out.update({v, unquote(v), unquote(v.replace("+", " "))})
    return out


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


class _NoScreen:
    """The capture's content screen. It loads nothing, and calls no text checked."""

    name = "none"

    def screen(self, texts: Sequence[str]) -> list[None]:
        return [None] * len(texts)


def _no_sandbox_session(root: Path, config: SheathConfig) -> Session:
    """A ``Session`` over ``root`` with no sandbox: no code can run in it. If the content screen
    is on, agents are built as in a run, but there is nothing to scan with."""
    session = Session(root=root, store=HandleStore(root),
                      sandbox=_NoSandbox(), config=config)  # type: ignore[arg-type]
    if config.screen.enabled:
        session.screen_state = ScreenState(session, _NoScreen(), config.screen)
    return session


@contextmanager
def _offline_session(profile: Profile) -> Iterator[Session]:
    """A ``Session`` over a throwaway workspace with no sandbox, deleted on exit. It exists
    only so sheath's own builders render the texts a run would; nothing is run in it."""
    with tempfile.TemporaryDirectory(prefix="sheath-lock-") as tmp:
        yield _no_sandbox_session(Path(tmp), profile.config)


def _roots(root: Path) -> tuple[str, ...]:
    """The spellings of a workspace path to scrub, longest first (``/private/var/...`` before
    ``/var/...``), so no part of one is left behind."""
    return tuple(sorted({str(root), str(root.resolve())}, key=len, reverse=True))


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


@functools.cache
def default_tool_descriptions() -> dict[str, str]:
    """Each built-in tool's description as the running sheath gives it, with no override and
    the default configuration (the deliver bundle's included), by name."""
    from .bundles import BUNDLE_TOOL_NAMES

    with tempfile.TemporaryDirectory(prefix="sheath-lock-") as tmp:
        root = Path(tmp)
        session = _no_sandbox_session(root, SheathConfig())
        session.on_publish = lambda published: None    # so the deliver bundle is offered
        tools = _builtin_tools(session, tuple(BUNDLE_TOOL_NAMES), None, _roots(root))
    return {t.name: t.description for t in tools}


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
    """The top agent and each declared role, with their rendered fragments (after overrides),
    their own instructions (``""`` for none) and their tools: built-in ones in full, host
    tools by reference, MCP servers not listed."""
    spawn = profile.spawn
    with _offline_session(profile) as session:
        roots = _roots(session.root)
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
            write_to=(), agent_instructions=profile.agent_instructions or "")]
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
                write_to=tuple(grants), agent_instructions=role.instructions or ""))
    return tuple(sorted(agents, key=lambda a: a.path))


# --- full capture -----------------------------------------------------------------------------

@dataclass
class _Sent:
    """What one agent's first request carried, before the workspace path is scrubbed."""
    instructions: str
    tools: list[ToolLock]


@dataclass
class _Run:
    agents: dict[str, _Sent]     # by agent path
    mcp: list[McpLock]
    unknown: list[tuple[str | None, str | None, tuple[str, ...]]]   # Session.on_unknown_trust


async def capture_full(profile: Profile) -> Lock:
    """The full lock of ``profile``: ``capture_static``'s parts, plus each agent's instructions
    and tools as its first request carries them, and each MCP server's reported name and
    version. Raises ``LockError`` naming a server that cannot be connected."""
    try:
        return await _capture_full(profile, profile)
    except _Unreachable as e:
        raise e.error from e.__cause__


async def capture_reachable(profile: Profile) -> tuple[Lock, tuple[str, ...]]:
    """``capture_full``, leaving out each declared MCP server (top agent's or a role's) that
    cannot be connected, and the names left out, sorted. A server left out is left out of
    every agent that declares one of that name: its tools and its ``[[mcp]]`` entries are
    missing from the lock returned, while its declaration (``mcp.<name>.*`` in ``config``,
    which needs no connection) is captured as usual. Any other failure raises, as
    ``capture_full`` does."""
    declared = set(profile.mcp).union(*(r.mcp for r in profile.subagents.values()))
    unreachable: list[str] = []
    run_profile = profile
    while True:
        try:
            lock = await _capture_full(profile, run_profile)
        except _Unreachable as e:
            if e.name not in declared or e.name in unreachable:
                raise e.error from e.__cause__
            unreachable.append(e.name)
            run_profile = _without_mcp(profile, set(unreachable))
            continue
        return lock, tuple(sorted(unreachable))


class _Unreachable(Exception):
    """An MCP server (or a host tool's MCP object, by its reference) failed to connect;
    ``error`` is the ``LockError`` ``capture_full`` raises for it, ``__cause__`` the
    framework's error."""

    def __init__(self, name: str, error: LockError) -> None:
        super().__init__(name)
        self.name, self.error = name, error


def _without_mcp(profile: Profile, names: set[str]) -> Profile:
    """``profile`` with no MCP server named in ``names``, in the top agent or any role."""
    def keep(servers: Mapping[str, McpSpec]) -> dict[str, McpSpec]:
        return {n: s for n, s in servers.items() if n not in names}

    roles = {n: dataclasses.replace(r, mcp=keep(r.mcp)) for n, r in profile.subagents.items()}
    return dataclasses.replace(profile, mcp=keep(profile.mcp), subagents=roles)


async def _capture_full(profile: Profile, run_profile: Profile) -> Lock:
    """The full lock: the static parts from ``profile``, what was sent from a run of
    ``run_profile`` (``profile``, or it with unreachable servers left out)."""
    static = capture_static(profile)
    root = Path(tempfile.mkdtemp(prefix="sheath-lock-"))
    try:
        roots = _roots(root)
        run = await _run_capture(run_profile, root.resolve())
    finally:
        shutil.rmtree(root, ignore_errors=True)
    agents = [_agent_lock(agent, run.agents[agent.path], roots) for agent in static.agents]
    lock = Lock(capture="full", versions=static.versions, config=static.config,
                models=static.models, snapshots={}, agents=tuple(agents),
                provenance=static.provenance,
                # One entry per declaring agent, never merged: a top agent and a role that
                # both declare a server run two of it.
                mcp=tuple(sorted(run.mcp, key=lambda m: (m.name, m.server or "",
                                                         m.version or ""))),
                code=static.code, notices=tuple(_unknown_trust(profile, run.unknown)))
    text = lock_to_toml(lock)
    if any(r in text for r in roots):
        raise LockError("the capture recorded the path of its temporary workspace; "
                        "it cannot be locked reproducibly")
    return lock


def _unknown_trust(profile: Profile, found: Iterable[tuple[str | None, str | None,
                                                            tuple[str, ...]]]) -> Iterator[Problem]:
    """A notice for each trusted name that no tool has, at the key that says it, and for each
    server that is trusted and not there. One that could not be connected is there."""
    for agent, server, names in found:
        spec = profile.subagents[agent] if agent else profile
        file = f"agents/{agent}.toml" if agent else PROFILE_FILE
        if server is None:
            base, key, trusted, rules = "tools", "trusted", spec.trusted, spec.trust_rules
            message = "no tool in this file's tools.python has this name; "
            fix = "write the tool's own name, which can differ from its reference, or remove it."
        else:
            base, key = _join("mcp", server), "trusted_tools"
            trusted, rules = ((spec.mcp[server].trusted_tools, spec.mcp[server].trust_rules)
                              if server in spec.mcp else
                              (profile.config.screen.trusted_mcp_tools.get(server, ()), {}))
            message = "the server has no tool of this name, so this does nothing."
            fix = "write the server's own name of the tool, without tool_name_prefix, or remove it."
        if not names and server is not None and server not in spec.mcp:
            yield Problem(file, _join(base, key), f"no MCP server of the profile is named "
                          f"{json.dumps(server)}; a server the host adds under it would be "
                          "trusted.", "correct the server's name, or remove it.")
        for name in names:
            at = [f"{_join(base, key)}[{trusted.index(name)}]"] if name in trusted else []
            if name in rules:
                at.append(_join(_join(base, "trust_rules"), name))
            for where in at or [_join(base, key)]:
                says = message + (added_later(where) if server is None else "")
                yield Problem(file, where, f"{json.dumps(name)}: {says}", fix)


def _agent_lock(static: AgentLock, sent: _Sent, roots: tuple[str, ...]) -> AgentLock:
    """The full ``AgentLock`` of one agent: its static entry (fragments, ``write_to``) with the
    instructions and tools its first request carried, the workspace path (each of ``roots``)
    written as ``WORKSPACE``. The run-time check builds its entries the same way."""
    tools = [ToolLock(t.name, t.source, _scrub(t.description, roots),
                      None if t.parameters is None else _scrub(t.parameters, roots))
             for t in sent.tools]
    return AgentLock(path=static.path, fragments=static.fragments,
                     instructions=_scrub(sent.instructions, roots),
                     tools=_by_name(tools), write_to=static.write_to,
                     agent_instructions=static.agent_instructions)


async def _run_capture(profile: Profile, root: Path) -> _Run:
    """Build the profile's agents over ``root`` with recording clients, send the top agent and
    then each declared role ``CAPTURE_TASK`` (each role run directly, not delegated), and
    return what each first request carried. MCP servers are connected for the run only."""
    guards = _ConnectGuards()
    try:
        return await _run(profile, root, guards)
    finally:
        guards.restore()   # a module-level MCP tool object gets its own connect back


async def _run(profile: Profile, root: Path, guards: _ConnectGuards) -> _Run:
    from .api import Sheath
    from .conversation import Conversation
    from .profile_build import _build
    from .testing import RecordingChatClient, text

    def recorder() -> RecordingChatClient:
        return RecordingChatClient([text("ok")])

    owners: dict[str, list[tuple[str, Any]]] = {}
    failed = guards.failed

    def owner(path: str) -> Callable[[str, Any], None]:
        owned = owners.setdefault(path, [])

        def own(source: str, obj: Any) -> None:
            owned.append((source, obj))
            guards.guard(source, obj)
        return own

    # The profile's own tools and roles, each tagged with the source the lock names it by;
    # the profile's client, client factory and content screen are never built (recorders and
    # _NoScreen replace them).
    built = _build(profile, skip=frozenset({"client", "client_factory", "screen"}))
    tools, subagents = tag_profile_tools(profile, built, owner)
    top = recorder()
    # No run-time lock check: this capture is what that check compares with.
    sheath = Sheath.from_profile(profile, client=top, client_factory=lambda model: recorder(),
                                 root_dir=root, tools=tools, subagents=subagents or None,
                                 screen=_NoScreen(), _lock_check=False)
    session = _no_sandbox_session(root, sheath.config)
    # With tools=, the Sheath has none of the trust the profile sets for the top agent.
    screen = built["config"].screen
    session.tool_trust = ToolTrust(tools=screen.trusted_tools, mcp_tools=screen.trusted_mcp_tools,
                                   rules=built.get("trust_rules") or {})
    unknown: list[tuple[str | None, str | None, tuple[str, ...]]] = []
    session.on_unknown_trust = lambda *found: unknown.append(found)
    try:
        conv = await Conversation.acreate(**sheath._oneshot_kwargs(), _session=session)
    except Exception as e:
        if failed:
            # The framework's own error, not sheath's wrapper (which names the tool object).
            cause = e.__cause__ or e
            reason = redact_declared(str(cause), declared_servers(profile))
            error = LockError(f"MCP server {failed[0]!r} could not be connected: {reason}")
            raise _Unreachable(failed[0], error) from e
        raise
    try:
        result = await conv.aask(CAPTURE_TASK)
        if result.error is not None or not top.requests:
            raise LockError(f"the capture run failed: {result.error or 'no request was sent'}")
        sent = {"": _sent(top.requests[0], owners[""])}
        for name in profile.subagents:
            node = conv.session.delegation.node(name)
            client = node.client
            before = len(client.requests)
            await node.agent.run(CAPTURE_TASK)
            sent[name] = _sent(client.requests[before], owners[name])
        mcp = [_server(source, obj) for path_owners in owners.values()
               for source, obj in path_owners if source.startswith("mcp:")]
    finally:
        await conv.aclose()
    return _Run(agents=sent, mcp=mcp, unknown=unknown)


def _sources(refs: tuple[str, ...], servers: Mapping[str, Any]) -> list[str]:
    """The source of each tool entry ``_build`` makes, in its order: references, then MCP
    servers."""
    return [f"host:{ref}" for ref in refs] + [f"mcp:{name}" for name in servers]


def tag_profile_tools(profile: Profile, built: Mapping[str, Any],
                      owner: Callable[[str], Callable[[str, Any], None]]
                      ) -> tuple[list[Any], dict[str, Any]]:
    """The ``tools`` and ``subagents`` of ``built`` (``_build``'s keywords for ``profile``)
    with each tool entry tagged: ``owner(path)`` gives the callback that is told
    ``(source, obj)`` for each tool object of the agent at ``path`` once it is built (a
    ``tool_factory`` when a conversation expands it). A keyword ``built`` lacks is empty."""
    tools = _tagged(built.get("tools") or [], _sources(profile.tools, profile.mcp), owner(""))
    subagents = {name: dataclasses.replace(spec, tools=tuple(_tagged(
        spec.tools, _sources(profile.subagents[name].tools, profile.subagents[name].mcp),
        owner(name))))
        for name, spec in (built.get("subagents") or {}).items()}
    return tools, subagents


def _tagged(entries: list[Any] | tuple[Any, ...], sources: list[str],
            own: Callable[[str, Any], None]) -> list[Any]:
    """``entries`` with each one reported to ``own`` with its source once it is built (a
    ``tool_factory`` when the conversation expands it)."""
    from .api import ToolFactory

    if len(entries) != len(sources):
        raise LockError("internal: the profile's tools and their references do not line up")

    def owned(source: str, obj: Any) -> Any:
        own(source, obj)
        return obj

    out: list[Any] = []
    for source, entry in zip(sources, entries):
        if isinstance(entry, ToolFactory):
            out.append(ToolFactory(lambda s=source, e=entry: owned(s, e.build())))
        else:
            out.append(owned(source, entry))
    return out


class _ConnectGuards:
    """Wraps each MCP tool's ``connect`` so a failure notes the server's name (or a host
    tool's reference) in ``failed``, for the error to name it; ``restore`` puts every wrapped
    ``connect`` back as it was."""

    def __init__(self) -> None:
        self.failed: list[str] = []
        self._patched: list[tuple[Any, bool, Any]] = []   # (tool, had its own, its own)

    def guard(self, source: str, obj: Any) -> None:
        from .spill import looks_like_mcp

        if not looks_like_mcp(obj):
            return
        connect = obj.connect
        label = source.partition(":")[2]
        failed = self.failed

        async def guarded(*args: Any, **kwargs: Any) -> Any:
            try:
                return await connect(*args, **kwargs)
            except BaseException:
                failed.append(label)
                raise

        own = vars(obj).get("connect", _MISSING) if hasattr(obj, "__dict__") else _MISSING
        self._patched.append((obj, own is not _MISSING, own))
        obj.connect = guarded

    def restore(self) -> None:
        for obj, had, own in reversed(self._patched):
            if had:
                obj.connect = own
            else:
                try:
                    del obj.connect
                except AttributeError:
                    pass
        self._patched.clear()


_MISSING = object()


def _sent(request: Any, owned: list[tuple[str, Any]],
          external: Callable[[Any], bool] | None = None) -> _Sent:
    """The request's instructions and its tools, each with its source: the profile tool or MCP
    server it came from, otherwise ``builtin``. A tool no profile entry owns for which
    ``external(tool)`` is true (one a host supplied) is left out. Fails if a profile tool is
    not found in it."""
    from .session import _every_mcp_function
    from .spill import looks_like_mcp

    by_tool: dict[int, str] = {}     # the tool object sent
    by_func: dict[int, str] = {}     # the callable a function tool wraps
    plain: set[str] = set()
    for source, obj in owned:
        if looks_like_mcp(obj):
            for f in _every_mcp_function(obj, list(obj.functions)):
                by_tool[id(f)] = source
        else:
            by_tool[id(obj)] = source
            by_func[id(obj)] = source
            plain.add(source)
    tools, found = [], set()
    for t in request.tool_list:
        # A profile function tool is sent as sheath's spilling copy, which names it.
        source = (by_tool.get(id(t.tool))
                  or by_tool.get(id(getattr(t.tool, "sheath_origin", None)))
                  or by_func.get(id(getattr(t.tool, "func", None)), "builtin"))
        if source == "builtin" and external is not None and external(t.tool):
            continue
        found.add(source)
        # A framework-owned tool's docstring reads differently on 3.12 and 3.13; the lock
        # records it as cleandoc leaves it, so it checks the same on both.
        tools.append(ToolLock(t.name, source, inspect.cleandoc(t.description or ""),
                              t.parameters))
    missing = sorted(plain - found)
    if missing:
        raise LockError(f"internal: {', '.join(missing)} not found among the tools sent")
    return _Sent(instructions=request.instructions, tools=tools)


def _server(source: str, tool: Any) -> McpLock:
    """The MCP server's entry: its name in the profile, and the name and version it reported
    when it connected (``None`` for one it did not report)."""
    connection = getattr(tool, "_connection", None)
    peer = getattr(connection, "client", None) or getattr(connection, "session", None)
    info = getattr(peer, "server_info", None)
    name = getattr(info, "name", None)
    version = getattr(info, "version", None)
    return McpLock(name=source.partition(":")[2],
                   server=name if isinstance(name, str) and name else None,
                   version=version if isinstance(version, str) and version else None)


# --- probe ------------------------------------------------------------------------------------

def configured_models(profile: Profile) -> set[str]:
    """Every model the profile can run on: the top agent's, each role's, and each one
    ``[spawn]`` allows."""
    out = set(capture_models(profile).values())
    if profile.spawn is not None:
        out.update(profile.spawn.models)
    return out


async def probe_models(profile: Profile) -> dict[str, str]:
    """``{model name: model id the provider answered as}`` for each of
    ``configured_models``: one minimal call each (``PROBE_PROMPT``, at most
    ``PROBE_MAX_TOKENS`` tokens), through the clients the profile's ``[model]`` builds
    (``client_factory`` for ``provider = "factory"``), each closed after its call. A model
    whose response carries no model id (or not a string) is left out. A response cut short
    by the token budget still carries the id the provider answered as, and is recorded.
    This is the only part of the lock that calls a model."""
    from agent_framework import Message

    from .api import _default_openai_client
    from .profile_build import _client_factory, _first_client
    from .session import _lacks_store_option

    factory = _client_factory(profile.root, profile.model)
    out: dict[str, str] = {}
    for name in sorted(configured_models(profile)):
        if factory is not None:
            # A user factory's error becomes a ProfileError naming model.client_factory.
            client = _first_client(factory, dataclasses.replace(profile.model, name=name))
        options: dict[str, Any] = {"max_tokens": PROBE_MAX_TOKENS}
        try:
            if factory is None:
                client = _default_openai_client(name)
            try:
                if not _lacks_store_option(client):
                    options["store"] = profile.model.store   # as a run sends it
                response = await client.get_response(
                    [Message(role="user", contents=[PROBE_PROMPT])], options=options)
            finally:
                try:
                    await _close(client)
                except Exception:  # noqa: BLE001 - the answer is in; a close error loses nothing
                    _log.warning("the probe's client for model %r did not close cleanly", name,
                                 exc_info=True)
        except Exception as e:
            raise LockError(f"the probe of model {name!r} failed: {type(e).__name__}: {e}") from e
        model_id = getattr(response, "model", None)
        if isinstance(model_id, str) and model_id:
            out[name] = model_id
    return out


async def _close(client: Any) -> None:
    """``client.close()``, awaited when it is a coroutine; nothing for a client without it."""
    close = getattr(client, "close", None)
    if callable(close):
        result = close()
        if inspect.isawaitable(result):
            await result
