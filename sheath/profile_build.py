"""Turn a loaded ``Profile`` into the keyword arguments of ``Sheath``.

This is the only place a profile's code runs: the tool references and the client factory it
names are imported here, and nothing else. MCP servers become ``tool_factory`` builds, so each
conversation gets its own server, and their ``{ env = "NAME" }`` values are read only when a
server is built (from ``os.environ``, then ``./.env``, which is never exported). No
``ProfileError`` raised here contains a resolved value.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import sys
from collections.abc import Collection, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any, Callable

from .api import ToolFactory, tool_factory
from .paths import PathEscapesRootError, safe_path
from .profile_roles import RoleSpec
from .profile_tables import Problem, _join
from .profile_tools import EnvRef, McpSpec
from .profiles import PROFILE_FILE, ModelSpec, Profile, ProfileError
from .subagents import SubagentSpec

_PACKAGE_PREFIX = "_sheath_profile_"


def build_sheath_kwargs(profile: Profile) -> dict[str, Any]:
    """The keyword arguments for ``Sheath(...)`` that ``profile`` describes. Imports the tool
    and client-factory references the profile names; raises ``ProfileError`` when one fails."""
    return _build(profile, skip=frozenset())


def _build(profile: Profile, *, skip: Collection[str]) -> dict[str, Any]:
    """``build_sheath_kwargs``, leaving out (and so never importing or calling) the keywords in
    ``skip``, which the caller supplies itself."""
    kwargs: dict[str, Any] = {
        "config": profile.config,
        "bundles": profile.bundles,
        "agent_instructions": profile.agent_instructions,
        "behaviors": profile.behaviors,
        "prompt_overrides": profile.prompt_overrides,
        "spawn": profile.spawn,
    }
    if "tools" not in skip:
        kwargs["tools"] = _tools(profile.root, profile.tools, profile.mcp, file=PROFILE_FILE)
    if profile.subagents and "subagents" not in skip:
        kwargs["subagents"] = {name: _subagent(profile.root, name, role)
                               for name, role in profile.subagents.items()}
    if profile.model.store:
        kwargs["agent_kwargs"] = {"default_options": {"store": True}}
    factory = None if "client_factory" in skip and "client" in skip else _client_factory(
        profile.root, profile.model)
    if factory is not None:
        if "client_factory" not in skip:
            kwargs["client_factory"] = factory
        if "client" not in skip:
            kwargs["client"] = factory(profile.model.name)
    return {k: v for k, v in kwargs.items() if k not in skip}


# --- tools ------------------------------------------------------------------------------------

def _tools(root: Path, refs: tuple[str, ...], servers: Mapping[str, McpSpec], *,
           file: str) -> list[Any]:
    tools = [_import_tool(root, ref, file=file, key=f"tools.python[{i}]")
             for i, ref in enumerate(refs)]
    tools += [_mcp_factory(spec, file=file) for spec in servers.values()]
    return tools


def _subagent(root: Path, name: str, role: RoleSpec) -> SubagentSpec:
    return SubagentSpec(
        description=role.description, instructions=role.instructions, bundles=role.bundles,
        tools=tuple(_tools(root, role.tools, role.mcp, file=f"agents/{name}.toml")),
        model=role.model, max_round_trips=role.max_round_trips, can_spawn=role.can_spawn,
        message_to=role.message_to, write_to=role.write_to, behaviors=role.behaviors,
        prompt_overrides=role.prompt_overrides)


def _is_tool(obj: Any) -> bool:
    from agent_framework import FunctionTool

    from .spill import looks_like_mcp
    return (callable(obj) or isinstance(obj, (ToolFactory, FunctionTool))
            or looks_like_mcp(obj))


def _import_tool(root: Path, ref: str, *, file: str, key: str) -> Any:
    obj = _resolve(root, ref, file=file, key=key)
    if not _is_tool(obj):
        raise ProfileError([Problem(
            file, key, f"{json.dumps(ref)} is a {type(obj).__name__}, not a tool.",
            "name a function, a tool_factory(...) or an agent-framework tool object.")])
    return obj


def _resolve(root: Path, ref: str, *, file: str, key: str) -> Any:
    """The object a ``module:attr`` reference names. ``tools.*`` is the profile's own package,
    loaded under a private name; anything else is imported normally."""
    module_name, _, attr = ref.partition(":")
    try:
        if module_name == "tools" or module_name.startswith("tools."):
            package = _tools_package(root, file=file, key=key)
            rest = module_name[len("tools"):]
            module = package if not rest else importlib.import_module(package.__name__ + rest)
        else:
            module = importlib.import_module(module_name)
    except ProfileError:
        raise
    except Exception as e:
        raise ProfileError([Problem(
            file, key, f"{json.dumps(ref)} failed to import: {type(e).__name__}: {e}",
            "fix the error in the module, or remove the reference.")]) from e
    try:
        return getattr(module, attr)
    except AttributeError:
        raise ProfileError([Problem(
            file, key, f"{json.dumps(ref)}: the module has no attribute {attr!r}.",
            "correct the name after the colon.")]) from None


def _tools_package(root: Path, *, file: str, key: str) -> ModuleType:
    """The profile's ``tools/`` package, under a name private to this profile folder.
    ``sys.path`` is not changed; modules inside it import each other relatively."""
    name = _PACKAGE_PREFIX + hashlib.sha256(str(root).encode()).hexdigest()[:12]
    if name in sys.modules:
        return sys.modules[name]
    try:
        init = safe_path(root, "tools/__init__.py")
    except PathEscapesRootError:
        raise ProfileError([Problem(file, key, "the tools package resolves outside the profile "
                                    "folder.", "keep tools/ inside the profile folder (no links "
                                    "out of it).")]) from None
    spec = importlib.util.spec_from_file_location(
        name, init, submodule_search_locations=[str(init.parent)])
    if spec is None or spec.loader is None:
        raise ProfileError([Problem(file, key, "the tools package cannot be loaded.",
                                    "create tools/__init__.py (it may be empty).")])
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        del sys.modules[name]
        raise
    return module


# --- MCP servers ------------------------------------------------------------------------------

def _mcp_factory(spec: McpSpec, *, file: str) -> ToolFactory:
    """A ``tool_factory`` building a fresh tool for the server per conversation; its secrets
    are read at build time."""
    def build() -> Any:
        from agent_framework import MCPStdioTool, MCPStreamableHTTPTool

        missing: list[Problem] = []
        dotenv: dict[str, str | None] | None = None

        def resolve(table: str, entries: Mapping[str, str | EnvRef]) -> dict[str, str]:
            nonlocal dotenv
            out: dict[str, str] = {}
            for entry, value in entries.items():
                if isinstance(value, EnvRef):
                    found = os.environ.get(value.name)
                    if found is None:
                        if dotenv is None:
                            from dotenv import dotenv_values
                            dotenv = dotenv_values(".env")
                        found = dotenv.get(value.name)
                    if found is None:
                        missing.append(Problem(
                            file, _join(_join(_join("mcp", spec.name), table), entry),
                            f"{value.name} is not set; the server cannot start.",
                            f"export {value.name}, or add it to ./.env."))
                        continue
                    value = found
                out[entry] = value
            return out

        env = resolve("env", spec.env)
        headers = resolve("headers", spec.headers)
        if missing:
            raise ProfileError(missing)
        options: dict[str, Any] = {
            k: v for k, v in (("allowed_tools", spec.allowed_tools),
                              ("tool_name_prefix", spec.tool_name_prefix),
                              ("request_timeout", spec.request_timeout),
                              ("description", spec.description)) if v is not None}
        if spec.transport == "stdio":
            if spec.args:
                options["args"] = list(spec.args)
            if spec.env:
                options["env"] = env
            return MCPStdioTool(name=spec.name, command=spec.command, **options)
        if spec.headers:
            options["static_headers"] = headers
        return MCPStreamableHTTPTool(name=spec.name, url=spec.url, **options)

    return tool_factory(build)


# --- the chat client --------------------------------------------------------------------------

def _client_factory(root: Path, model: ModelSpec) -> Callable[[str], Any] | None:
    """The function building a chat client for a model name, or ``None`` for the default
    (OpenAI, configured from the environment). API keys always come from the environment."""
    if model.provider == "factory":
        assert model.client_factory is not None   # the loader requires it
        factory = _resolve(root, model.client_factory, file=PROFILE_FILE,
                           key="model.client_factory")
        if not callable(factory):
            raise ProfileError([Problem(
                PROFILE_FILE, "model.client_factory",
                f"{json.dumps(model.client_factory)} is a {type(factory).__name__}, not a "
                "function.", "name a function that takes a model name and returns a chat "
                "client.")])
        return factory
    if model.provider == "openai" and model.base_url is None:
        return None
    if model.provider == "openai":
        options: dict[str, Any] = {"base_url": model.base_url}
    else:
        options = {"azure_endpoint": model.azure_endpoint}
        if model.api_version is not None:
            options["api_version"] = model.api_version

    def factory(name: str) -> Any:
        from agent_framework.openai import OpenAIChatClient
        return OpenAIChatClient(model=name, env_file_path=".env", **options)
    return factory
