"""Load and validate a profile folder: a ``sheath.toml`` plus Markdown that describe one agent.

``load_profile`` parses and checks a folder offline: it imports nothing the profile names and
opens no network connection. It returns a frozen ``Profile``, or raises ``ProfileError`` listing
every problem it found, each naming the file, the dotted key and the fix.

``PROFILE_DOCUMENT`` is the one description of what ``sheath.toml`` may contain. The loader checks against it and the JSON Schema is generated from it, so the two cannot
disagree. The config tables are derived from the config dataclasses, so a field added to one is
accepted without editing this module.
"""

from __future__ import annotations

import json
import os
import tomllib
import unicodedata
import typing
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from .behaviors import Behaviors
from .bundles import BUNDLE_TOOL_NAMES
from .config import DocumentConfig, FetchConfig, SandboxConfig, SearchConfig, SheathConfig
from .paths import PathEscapesRootError, safe_path
from .profile_tables import (NO_DEFAULT, Choice, Key, MapOf, Problem, Table, _Checker,  # noqa: F401
                             _coerce, _dataclass_keys, _describe, _join, _kind, _sentence,
                             _where, check_document)
from .prompts import FRAGMENTS, Override, PromptOverrides, _known_tool_names
from .subagents import SpawnPolicy, validate_spawn_policy

PROFILE_FILE = "sheath.toml"
SUPPORTED_FORMAT = 1
DEFAULT_INSTRUCTIONS = "instructions.md"
DEFAULT_BUNDLES = ("code", "files", "web")
RESERVED_FOLDERS = ("skills",)


class ProfileError(ValueError):
    """A profile that cannot be loaded. ``problems`` holds every problem found."""

    def __init__(self, problems: typing.Iterable[Problem]) -> None:
        self.problems: tuple[Problem, ...] = tuple(problems)
        super().__init__("\n".join(str(p) for p in self.problems))


# --- what a profile produces -----------------------------------------------------------------

@dataclass(frozen=True)
class ModelSpec:
    """The ``[model]`` table: which model, and how its chat client is built."""

    name: str
    provider: Literal["openai", "azure_openai", "factory"] = "openai"
    base_url: str | None = None
    azure_endpoint: str | None = None
    api_version: str | None = None
    client_factory: str | None = None   # "module:attr", with provider = "factory"
    store: bool = False                 # provider-side storage of responses


@dataclass(frozen=True)
class Profile:
    """A loaded profile folder. Inspect or adjust it (``dataclasses.replace``) before building."""

    root: Path
    name: str
    description: str
    model: ModelSpec
    bundles: tuple[str, ...]
    behaviors: Behaviors
    config: SheathConfig
    agent_instructions: str | None
    prompt_overrides: PromptOverrides | None
    tools: tuple[str, ...]
    mcp: Mapping[str, McpSpec]           # noqa: F821  (defined with MCP support)
    subagents: Mapping[str, RoleSpec]    # noqa: F821  (defined with sub-agent roles)
    spawn: SpawnPolicy | None
    notices: tuple[Problem, ...]



_REF_PATTERN = r"[A-Za-z_][A-Za-z0-9_]*(\.[A-Za-z_][A-Za-z0-9_]*)*:[A-Za-z_][A-Za-z0-9_]*"
_REF_HINT = 'a "module:attr" reference, such as "mypkg.clients:make_client"'

PROFILE_DOCUMENT = Table(doc="A sheath profile (sheath.toml).", keys={
    "format": Key(Literal[SUPPORTED_FORMAT], required=True,
                  doc=f"The profile format; this version of sheath reads {SUPPORTED_FORMAT}.",
                  fix=f"set `format = {SUPPORTED_FORMAT}` at the top of sheath.toml, the format "
                      "this version of sheath reads (upgrade sheath for a newer one)."),
    "agent": Key(required=True, type=Table(doc="The agent this profile describes.", keys={
        "name": Key(str, required=True, doc="The agent's name."),
        "description": Key(str, default="", doc="What the agent is for."),
        "instructions": Key(str, default=DEFAULT_INSTRUCTIONS,
                            doc="The domain prompt: a Markdown file, relative to the folder."),
        "bundles": Key(tuple[Literal[tuple(BUNDLE_TOOL_NAMES)], ...], default=DEFAULT_BUNDLES,
                       nonempty=True, doc="The tool bundles the agent gets."),
    })),
    "model": Key(required=True, type=Table(
        target=ModelSpec, doc="The model, and how its chat client is built.",
        keys=_dataclass_keys(ModelSpec, changes={
            "client_factory": {"pattern": _REF_PATTERN, "pattern_hint": _REF_HINT}}))),
    "behaviors": Key(Table(target=Behaviors, doc="Opt-in agent behaviors.",
                           keys=_dataclass_keys(Behaviors))),
    "limits": Key(Table(target=SheathConfig, doc="SheathConfig fields.",
                        keys=_dataclass_keys(SheathConfig, exclude=(
                            "model", "root_dir", "cleanup", "sandbox", "fetch", "search",
                            "documents")))),
    "sandbox": Key(Table(target=SandboxConfig, doc="SandboxConfig fields: how run_python runs.",
                         keys=_dataclass_keys(SandboxConfig))),
    "fetch": Key(Table(target=FetchConfig, doc="FetchConfig fields.",
                       keys=_dataclass_keys(FetchConfig))),
    "search": Key(Table(target=SearchConfig, doc="SearchConfig fields.",
                        keys=_dataclass_keys(SearchConfig, exclude=("api_key",)),
                        forbidden={"api_key": "remove it and set TAVILY_API_KEY in the "
                                              "environment or in .env instead."})),
    "documents": Key(Table(target=DocumentConfig, doc="DocumentConfig fields.",
                           keys=_dataclass_keys(DocumentConfig))),
    "instructions": Key(Table(doc="Overrides of the built-in instruction texts.", keys={
        "override": Key(MapOf(
            Key(Table(keys={
                "replace": Key(str, doc="Replace the fragment's text."),
                "append": Key(str, doc="Add a paragraph after the fragment's text."),
            }), doc="Set exactly one of replace or append."),
            doc="Fragment overrides, by fragment name (see `sheath instructions`)."),
            doc="Overrides by fragment name; instructions/<fragment>.md files do the same."),
    })),
    "tool_descriptions": Key(MapOf(
        Key(str, doc="The new description."),
        doc="Replacement descriptions of built-in tools, by tool name.")),
    "spawn": Key(Table(target=SpawnPolicy,
                       doc="SpawnPolicy fields: bounds on sub-agents the model creates; omit the "
                           "table for no spawning.",
                       keys=_dataclass_keys(SpawnPolicy))),
})

# The top-level tables of sheath.toml, by name (a view of PROFILE_DOCUMENT).
PROFILE_TABLES: Mapping[str, Table] = MappingProxyType(
    {name: key.type for name, key in PROFILE_DOCUMENT.keys.items()
     if isinstance(key.type, Table)})

# The tables whose values become SheathConfig's nested configs (field name == table name).
_CONFIG_PARTS = ("sandbox", "fetch", "search", "documents")



# --- instruction overrides ---------------------------------------------------------------------

def parse_overrides(table: Mapping[str, Any] | None, tool_table: Mapping[str, Any] | None, *,
                    file: str, override_key: str = "instructions.override",
                    tools_key: str = "tool_descriptions",
                    folder_files: Sequence[tuple[str, str, Override]] | None = None,
                    ) -> tuple[PromptOverrides | None, list[Problem], list[Problem]]:
    """Merge the overrides one file declares into a ``PromptOverrides``.

    ``table`` and ``tool_table`` are the checked values of the file's override table (fragment
    name -> ``{replace}`` or ``{append}``) and tool-description table (tool name -> text), found
    at ``override_key`` and ``tools_key``. ``folder_files`` holds ``(fragment, path, Override)``
    read from ``instructions/``. Returns ``(overrides or None when nothing is overridden,
    problems, notices)``; problems name ``file`` (or the folder file) and a key relative to it.
    """
    problems: list[Problem] = []
    notices: list[Problem] = []
    # fragment -> [(where it came from, file, key, override)]
    found: dict[str, list[tuple[str, str, str, Override]]] = {}
    known = ", ".join(FRAGMENTS)

    for name, rel, ov in folder_files or ():
        if name not in FRAGMENTS:
            problems.append(Problem(rel, "", f"{name!r} is not a known instruction fragment.",
                                    f"rename the file to one of: {known}."))
            continue
        found.setdefault(name, []).append((rel, rel, "", ov))
    for name, raw in (table or {}).items():
        key = _join(override_key, name)
        if name not in FRAGMENTS:
            problems.append(Problem(file, key, "is not a known instruction fragment.",
                                    f"use one of: {known}."))
            continue
        if len(raw) != 1:
            problems.append(Problem(file, key, "must set exactly one of replace or append.",
                                    'write `{ replace = "..." }` or `{ append = "..." }`.'))
            continue
        found.setdefault(name, []).append((f"{file} {key}", file, key, Override(**raw)))

    fragments: dict[str, Override] = {}
    for name, sources in found.items():
        if len(sources) > 1:
            _, last_file, last_key, _ = sources[-1]
            problems.append(Problem(
                last_file, last_key,
                "is set by more than one source: " + " and ".join(s[0] for s in sources) + ".",
                "keep one of them."))
            continue
        where, src_file, src_key, ov = sources[0]
        try:
            PromptOverrides(fragments={name: ov})
        except (TypeError, ValueError) as e:
            problems.append(Problem(src_file, src_key, _sentence(str(e)),
                                    "keep every <placeholder> of the default in the text; "
                                    "it is filled in when the prompt is built."))
            continue
        fragments[name] = ov
        if FRAGMENTS[name].protective:
            notices.append(Problem(
                src_file, src_key,
                "overrides a fragment that carries a safety statement; the code still enforces "
                "confinement, but the model is no longer told about it.",
                "keep the safety statement in your text, or remove the override."))

    descriptions: dict[str, str] = {}
    known_tools = _known_tool_names()
    tools = ", ".join(known_tools)
    for tool, text in (tool_table or {}).items():
        key = _join(tools_key, tool)
        if tool not in known_tools:
            problems.append(Problem(file, key, "is not a built-in tool.", f"use one of: {tools}."))
            continue
        try:
            PromptOverrides(tool_descriptions={tool: text})
        except (TypeError, ValueError) as e:
            problems.append(Problem(file, key, _sentence(str(e)), "write a non-empty description."))
            continue
        descriptions[tool] = text

    overrides = (PromptOverrides(fragments=fragments, tool_descriptions=descriptions)
                 if fragments or descriptions else None)
    return overrides, problems, notices


# --- the loader ------------------------------------------------------------------------------

def load_profile(path: str | os.PathLike) -> Profile:
    """Parse and check the profile folder at ``path``. Runs no code and opens no network
    connection. Raises ``ProfileError`` with every problem found."""
    given = os.fspath(path)
    root = Path(given).resolve()
    if not root.is_dir():
        raise ProfileError([Problem(given, "", "is not a folder.",
                                    "pass the profile folder (the one holding sheath.toml), or "
                                    "create one with `sheath init <dir>`.")])
    return _Loader(root).load()


class _Loader(_Checker):
    def __init__(self, root: Path) -> None:
        super().__init__()
        self.root = root
        self.notices: list[Problem] = []
        self.raw: dict[str, Any] = {}
        self.values: dict[str, Any] = {}

    def problem(self, key: str, message: str, fix: str, *, file: str = PROFILE_FILE) -> None:
        super().problem(key, message, fix, file=file)

    def notice(self, key: str, message: str, fix: str, *, file: str = PROFILE_FILE) -> None:
        self.notices.append(Problem(file, key, message, fix))

    def fail(self) -> ProfileError:
        return ProfileError(self.problems)

    # -- reading files --

    def rel(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix()

    def read_text(self, path: Path) -> str | None:
        """Read a file already confirmed to be inside the folder, as UTF-8."""
        try:
            return path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            self.problem("", "is not valid UTF-8 text.", "save it as UTF-8.", file=self.rel(path))
        except OSError as e:
            self.problem("", f"cannot be read ({e.strerror or e}).",
                         "check the file's permissions.", file=self.rel(path))
        return None

    def read_document(self) -> dict[str, Any] | None:
        path = self.root / PROFILE_FILE
        if not path.exists() and not path.is_symlink():
            self.problem("", "not found in the profile folder.",
                         "create it, or start from a template with `sheath init <dir>`.")
            return None
        try:
            resolved = safe_path(self.root, PROFILE_FILE)
        except PathEscapesRootError:
            self.problem("", "resolves outside the profile folder; it was not read.",
                         "replace the link with the file itself.")
            return None
        if not resolved.is_file():
            self.problem("", "is not a file.", "make sheath.toml a regular file.")
            return None
        text = self.read_text(resolved)
        if text is None:
            return None
        try:
            return tomllib.loads(text)
        except tomllib.TOMLDecodeError as e:
            self.problem("", f"is not valid TOML: {_sentence(str(e))}",
                         "correct the syntax at that line and column.")
            return None

    def markdown(self, rel: str, *, key: str, explicit: bool,
                 file: str = PROFILE_FILE) -> str | None:
        """The text of the Markdown file ``rel`` (from the folder), trailing newlines stripped.
        ``None`` when an implicit default is absent. A path that leaves the folder, through
        ``..``, an absolute path or a symlink, is an error and is never read."""
        def problem(key: str, message: str, fix: str) -> None:
            self.problem(key, message, fix, file=file)

        if not rel.strip():
            problem(key, "is empty.",
                         "name a Markdown file in the profile folder, or remove the key.")
            return None
        if any(unicodedata.category(c).startswith("C") for c in rel):
            problem(key, "contains a control character.", "name a plain file path.")
            return None
        try:
            target = safe_path(self.root, rel)
            exists, is_file = target.exists(), target.is_file()
        except PathEscapesRootError:
            problem(key, f"{json.dumps(rel)} resolves outside the profile folder; it was "
                              "not read.",
                         "name a file inside the profile folder (paths are relative to it).")
            return None
        except (OSError, ValueError) as e:
            problem(key, f"is not a usable path ({getattr(e, 'strerror', None) or e}).",
                         "name a file inside the profile folder (paths are relative to it).")
            return None
        if not exists:
            if explicit:
                problem(key, f"{json.dumps(rel)} does not exist.",
                             "create it, or correct the path (relative to the profile folder).")
            return None
        if not is_file:
            problem(key, f"{json.dumps(rel)} is not a file.", "name a Markdown file.")
            return None
        text = self.read_text(target)
        return None if text is None else text.rstrip("\n")

    def scan_instructions(self) -> list[tuple[str, str, Override]]:
        """The overrides in ``instructions/``: ``<fragment>.md`` replaces and
        ``<fragment>.append.md`` appends. Anything else in the folder is a problem."""
        folder = self.root / "instructions"
        if folder.exists() and not folder.is_dir():
            self.problem("", "is not a folder.", "make instructions a folder of Markdown "
                         "files, or remove it.", file="instructions")
            return []
        if not folder.is_dir():
            return []
        found: list[tuple[str, str, Override]] = []
        for entry in sorted(folder.iterdir(), key=lambda e: e.name):
            rel = self.rel(entry)
            if entry.is_dir():
                self.problem("", "is a folder; instructions/ holds only Markdown files.",
                             "remove it, or move its files up into instructions/.", file=rel)
                continue
            if entry.suffix != ".md":
                self.problem("", "is not a Markdown file.",
                             "name overrides <fragment>.md or <fragment>.append.md, or remove "
                             "the file.", file=rel)
                continue
            stem = entry.name[:-len(".md")]
            append = stem.endswith(".append")
            name = stem[:-len(".append")] if append else stem
            text = self.markdown(rel, key="", explicit=True, file=rel)
            if text is None:
                continue
            if append and not text.strip():
                self.problem("", "is empty; appending nothing does nothing.",
                             "write the text, or delete the file.", file=rel)
                continue
            if not append and not text.strip():
                text = ""   # an empty replacement blanks the fragment
            found.append((name, rel, Override(append=text) if append else Override(replace=text)))
        return found

    # -- rules across keys --

    def check_model(self) -> None:
        present = set(self.raw.get("model") or ())
        values = self.values.get("model", {})
        if "provider" in present and "provider" not in values:
            return   # the provider itself is wrong; the rules below would only add noise
        provider = values.get("provider", "openai")
        if provider == "factory" and "client_factory" not in present:
            self.problem("model.client_factory", 'missing; provider = "factory" requires it.',
                         f"add client_factory, {_REF_HINT}, naming a function that takes a "
                         "model name and returns a chat client.")
        only = {"client_factory": "factory", "azure_endpoint": "azure_openai",
                "api_version": "azure_openai", "base_url": "openai"}
        for key, needs in only.items():
            if key in present and provider != needs:
                self.problem(f"model.{key}",
                             f'applies only with provider = "{needs}"; provider is '
                             f'"{provider}".',
                             f'set provider = "{needs}", or remove {key}.')

    # -- building --

    def construct(self, name: str, cls: type, values: Mapping[str, Any]) -> Any:
        """``cls(**values)``; a constructor's error becomes a problem on the table."""
        if (PROFILE_FILE, name) in self.bad:
            return None
        try:
            return cls(**values)
        except (TypeError, ValueError) as e:
            self.problem(name, _sentence(str(e)), f"correct the values in [{name}].")
            return None

    def build_config(self, model_name: str | None) -> SheathConfig | None:
        parts = {t: self.construct(t, PROFILE_TABLES[t].target, self.values.get(t, {}))
                 for t in _CONFIG_PARTS}
        if model_name is None or any(v is None for v in parts.values()):
            return None
        return self.construct("limits", SheathConfig,
                              {**self.values.get("limits", {}), **parts,
                               "model": model_name, "root_dir": None})

    def build_spawn(self) -> SpawnPolicy | None:
        if "spawn" not in self.raw:
            return None
        policy = self.construct("spawn", SpawnPolicy, self.values.get("spawn", {}))
        if policy is None:
            return None
        try:
            # The client factory is built with the Sheath; only the policy is checked here.
            validate_spawn_policy(policy, client_factory=lambda model: None)
        except (TypeError, ValueError) as e:
            self.problem("spawn", _sentence(str(e)), "correct the values in [spawn].")
            return None
        return policy

    def collect_notices(self) -> None:
        sandbox = self.values.get("sandbox", {})
        if sandbox.get("backend") == "local":
            self.notice("sandbox.backend", "code runs on the host without isolation.",
                        'remove it (or set backend = "container") to run code in an isolated '
                        "container.")
        if sandbox.get("network") is True:
            self.notice("sandbox.network", "sandbox code can reach the network.",
                        "set network = false unless the code must reach the network.")
        hosts = self.values.get("fetch", {}).get("allow_private_hosts", ())
        if hosts:
            self.notice("fetch.allow_private_hosts",
                        f"fetch_url may reach these internal hosts: {', '.join(hosts)}.",
                        "list only the internal hosts the agent needs.")
        for folder in RESERVED_FOLDERS:
            if (self.root / folder).is_dir():
                self.notice("", "reserved; not loaded by this version.",
                            "remove the folder, or keep it for a later version of sheath.",
                            file=f"{folder}/")

    def load(self) -> Profile:
        doc = self.read_document()
        if doc is None:
            raise self.fail()
        self.raw = doc
        self.values = self.check_document(doc, PROFILE_DOCUMENT, file=PROFILE_FILE)
        self.check_model()

        agent = self.values.get("agent", {})
        raw_agent = doc.get("agent") if isinstance(doc.get("agent"), dict) else {}
        instructions = None
        if "instructions" not in raw_agent or "instructions" in agent:
            instructions = self.markdown(agent.get("instructions", DEFAULT_INSTRUCTIONS),
                                         key="agent.instructions",
                                         explicit="instructions" in raw_agent)

        folder_files = self.scan_instructions()
        overrides, found, notices = parse_overrides(
            self.values.get("instructions", {}).get("override"),
            self.values.get("tool_descriptions"), file=PROFILE_FILE, folder_files=folder_files)
        self.problems.extend(found)
        self.notices.extend(notices)

        model = self.construct("model", ModelSpec, self.values.get("model", {}))
        behaviors = self.construct("behaviors", Behaviors, self.values.get("behaviors", {}))
        config = self.build_config(model.name if model is not None else None)
        spawn = self.build_spawn()
        if self.problems:
            raise self.fail()
        self.collect_notices()
        return Profile(
            root=self.root,
            name=agent["name"],
            description=agent.get("description", ""),
            model=model,
            bundles=agent.get("bundles", DEFAULT_BUNDLES),
            behaviors=behaviors,
            config=config,
            agent_instructions=instructions,
            prompt_overrides=overrides,
            tools=(),
            mcp=MappingProxyType({}),
            subagents=MappingProxyType({}),
            spawn=spawn,
            notices=tuple(self.notices),
        )
