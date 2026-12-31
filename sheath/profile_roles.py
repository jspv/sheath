"""Sub-agent roles: ``agents/<name>.toml`` files (each with an optional ``<name>.md``
prompt), checked like ``sheath.toml``. A role inherits nothing from the top agent."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from .behaviors import Behaviors
from .bundles import BUNDLE_TOOL_NAMES
from .paths import PathEscapesRootError, safe_path
from .profile_overrides import (BEHAVIORS_KEY, INSTRUCTIONS_KEY, TOOL_DESCRIPTIONS_KEY,
                                parse_overrides)
from .profile_tables import Key, Problem, Table, _Checker, _sentence
from .profile_tools import MCP_KEY, TOOLS_KEY, McpSpec, _frozen_map, parse_tools_and_mcp
from .prompts import PromptOverrides


@dataclass(frozen=True)
class RoleSpec:
    """One sub-agent role from ``agents/<name>.toml``. It inherits nothing from the top agent:
    an absent ``[behaviors]`` or override table is ``None``."""

    description: str
    instructions: str | None = None
    bundles: tuple[str, ...] | None = None
    tools: tuple[str, ...] = ()
    mcp: Mapping[str, McpSpec] = field(default_factory=lambda: MappingProxyType({}))
    model: str | None = None
    max_round_trips: int | None = None
    timeout_s: float | None = None
    can_spawn: bool = False
    message_to: tuple[str, ...] = ()
    write_to: tuple[str, ...] = ()
    behaviors: Behaviors | None = None
    prompt_overrides: PromptOverrides | None = None
    trusted: tuple[str, ...] = ()       # of ``tools``, by name; a server's are in its McpSpec
    trust_rules: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "mcp", _frozen_map(self.mcp))
        object.__setattr__(self, "trust_rules", _frozen_map(self.trust_rules))


_ROLE_NAME = r"[A-Za-z][A-Za-z0-9_-]{0,63}"
_ROLE_NAME_HINT = "a letter, then up to 63 letters, digits, _ or -"

ROLE_DOCUMENT = Table(doc="A sub-agent role (agents/<name>.toml).", keys={
    "description": Key(str, required=True,
                       doc="What the role is for; the parent model sees this when choosing."),
    "prompt": Key(str, doc="The role's prompt: a Markdown file, relative to the profile folder "
                           "(default agents/<name>.md when it exists)."),
    "bundles": Key(tuple[Literal[tuple(BUNDLE_TOOL_NAMES)], ...], nonempty=True,
                   doc="The tool bundles the role gets; omit to use the parent's."),
    "model": Key(str, doc="The model the role runs on; omit to use the profile's."),
    "max_round_trips": Key(int, doc="Tool-loop budget per task."),
    "timeout_s": Key(float, doc="Seconds of working time per task, above 0; omit to use "
                                "[limits] subagent_task_timeout_s."),
    "can_spawn": Key(bool, default=False,
                     doc="Give the role spawn_subagent (needs a [spawn] table in sheath.toml)."),
    "message_to": Key(tuple[str, ...], pattern=_ROLE_NAME, pattern_hint=_ROLE_NAME_HINT,
                      doc="Other roles it may message."),
    "write_to": Key(tuple[str, ...], doc="Workspace paths it may write besides its folder."),
    "behaviors": BEHAVIORS_KEY,
    "instructions": INSTRUCTIONS_KEY,
    "tool_descriptions": TOOL_DESCRIPTIONS_KEY,
    "tools": TOOLS_KEY,
    "mcp": MCP_KEY,
})


class _RoleLoader(_Checker):
    """The role half of the profile loader. The concrete loader provides ``root``, ``raw``
    (the parsed sheath.toml), ``values`` (what of it passed), ``notices``, ``rel``,
    ``read_toml`` and ``markdown``."""

    root: Path
    raw: dict[str, Any]
    values: dict[str, Any]
    notices: list[Problem]

    @property
    def screened(self) -> bool:
        """Whether the profile turns the content screen on."""
        return self.values.get("screen", {}).get("enabled", False)

    def folder_inside(self, name: str) -> bool:
        """Whether the folder ``name`` (which may not exist) resolves inside the profile
        folder. One that links out is a single problem, and nothing in it is listed."""
        try:
            safe_path(self.root, name)
        except PathEscapesRootError:
            self.problem("", "resolves outside the profile folder; nothing in it was read.",
                         f"replace the link with a real {name}/ folder inside the profile "
                         "folder.", file=name)
            return False
        return True

    def scan_roles(self) -> dict[str, tuple[str, Path]]:
        """The role files in ``agents/``: ``{name: (relative path, path)}``. Anything that is
        not ``<name>.toml`` (or the ``<name>.md`` of one) is a problem."""
        folder = self.root / "agents"
        if not self.folder_inside("agents"):
            return {}
        if folder.exists() and not folder.is_dir():
            self.problem("", "is not a folder.", "make agents a folder of role files, or "
                         "remove it.", file="agents")
            return {}
        if not folder.is_dir():
            return {}
        entries = sorted(folder.iterdir(), key=lambda e: e.name)
        stems = {e.name[:-len(".toml")] for e in entries if e.name.endswith(".toml")}
        roles: dict[str, tuple[str, Path]] = {}
        folded: dict[str, str] = {}
        for entry in entries:
            rel = self.rel(entry)
            if entry.is_dir():
                self.problem("", "is a folder; agents/ holds only role files.",
                             "remove it, or move its files up into agents/.", file=rel)
            elif entry.suffix == ".toml":
                name = entry.name[:-len(".toml")]
                if not re.fullmatch(_ROLE_NAME, name):
                    self.problem("", f"{json.dumps(name)} is not a valid role name.",
                                 f"rename the file: the name is {_ROLE_NAME_HINT}.", file=rel)
                elif name.lower() in folded:
                    self.problem("", f"has the same name as agents/{folded[name.lower()]}.toml "
                                 "ignoring case.", "rename one of them.", file=rel)
                else:
                    folded[name.lower()] = name
                    roles[name] = (rel, entry)
            elif entry.suffix == ".md" and entry.name[:-len(".md")] in stems:
                continue   # the prompt of a role
            elif entry.suffix == ".md":
                self.problem("", "is a prompt with no role: there is no agents/"
                             f"{entry.name[:-len('.md')]}.toml.",
                             "create the .toml, or remove the file.", file=rel)
            else:
                self.problem("", "is not a role file.",
                             "name roles <name>.toml, with an optional <name>.md prompt, or "
                             "remove the file.", file=rel)
        return roles

    def load_role(self, name: str, rel: str, path: Path, names: set[str]
                  ) -> RoleSpec | None:
        before = len(self.problems)
        doc = self.read_toml(path, rel)
        if doc is None:
            return None
        values = self.check_document(doc, ROLE_DOCUMENT, file=rel)

        def problem(key: str, message: str, fix: str) -> None:
            self.problem(key, message, fix, file=rel)

        instructions = None
        if "prompt" in values or "prompt" not in doc:
            instructions = self.markdown(values.get("prompt", f"agents/{name}.md"),
                                         key="prompt", explicit="prompt" in doc, file=rel)
        for i, target in enumerate(values.get("message_to", ())):
            if target == name:
                problem(f"message_to[{i}]", "is the role itself.", "name another role.")
            elif target not in names:
                known = ", ".join(sorted(names - {name})) or "none"
                problem(f"message_to[{i}]", f"{json.dumps(target)} is not a role of this "
                        f"profile.", f"name a role defined in agents/ (others here: {known}).")
        if values.get("can_spawn") and "spawn" not in self.raw:
            problem("can_spawn", "is true, but sheath.toml has no [spawn] table.",
                    "add a [spawn] table to sheath.toml, or set can_spawn = false.")
        if values.get("message_to") and "spawn" not in self.raw:
            problem("message_to", "is set, but sheath.toml has no [spawn] table; messaging "
                    "between agents needs one.",
                    "add a [spawn] table to sheath.toml, or remove message_to.")
        if "description" in values and not values["description"].strip():
            problem("description", "is blank; the parent model chooses by it.",
                    "say what the role is for.")
        if values.get("max_round_trips", 1) < 1:
            problem("max_round_trips", "must be at least 1.", "set a positive number.")
        if values.get("timeout_s", 1.0) <= 0:
            problem("timeout_s", "must be positive.", "set a number of seconds above 0.")

        ov = values.get("instructions", {}).get("override")
        overrides, found, notices = parse_overrides(ov, values.get("tool_descriptions"),
                                                    file=rel, screened=self.screened)
        self.problems.extend(found)
        self.notices.extend(notices)
        refs, servers, found, notices = parse_tools_and_mcp(
            values.get("tools"), values.get("mcp"), root=self.root, file=rel)
        self.problems.extend(found)
        self.notices.extend(notices)

        behaviors = None
        if "behaviors" in values and (rel, "behaviors") not in self.bad:
            try:
                behaviors = Behaviors(**values["behaviors"])
            except (TypeError, ValueError) as e:
                problem("behaviors", _sentence(str(e)), "correct the values in [behaviors].")
        if len(self.problems) > before or "description" not in values:
            return None
        tools = values.get("tools", {})
        return RoleSpec(
            description=values["description"], instructions=instructions,
            bundles=values.get("bundles"), tools=refs, mcp=servers, model=values.get("model"),
            max_round_trips=values.get("max_round_trips"), timeout_s=values.get("timeout_s"),
            can_spawn=values.get("can_spawn", False),
            message_to=values.get("message_to", ()), write_to=values.get("write_to", ()),
            behaviors=behaviors, prompt_overrides=overrides,
            trusted=tools.get("trusted", ()), trust_rules=tools.get("trust_rules", {}))

    def load_roles(self) -> dict[str, RoleSpec]:
        found = self.scan_roles()
        names = set(found)
        roles = {}
        for name in sorted(found):
            role = self.load_role(name, *found[name], names)
            if role is not None:
                roles[name] = role
        return roles
