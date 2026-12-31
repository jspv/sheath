"""How a profile shapes the built-in prompt: behaviors, fragment overrides and tool
descriptions. ``sheath.toml`` and role files share these keys."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from .behaviors import Behaviors
from .profile_tables import Key, MapOf, Problem, Table, _dataclass_keys, _join, _sentence
from .prompts import FRAGMENTS, Override, PromptOverrides, _known_tool_names

BEHAVIORS_KEY = Key(Table(target=Behaviors, doc="Opt-in agent behaviors.",
                          keys=_dataclass_keys(Behaviors)))
INSTRUCTIONS_KEY = Key(Table(doc="Overrides of the built-in instruction texts.", keys={
    "override": Key(MapOf(
        Key(Table(keys={
            "replace": Key(str, doc="Replace the fragment's text."),
            "append": Key(str, doc="Add a paragraph after the fragment's text."),
        }), doc="Set exactly one of replace or append."),
        doc="Fragment overrides, by fragment name (`sheath init <scratch> "
            "--export-instructions` writes each fragment to a file named for it)."),
        doc="Overrides by fragment name; instructions/<fragment>.md files do the same."),
}))
TOOL_DESCRIPTIONS_KEY = Key(MapOf(
    Key(str, doc="The new description."),
    doc="Replacement descriptions of built-in tools, by tool name."))


def drops_screen_text(override: Override | None) -> bool:
    """Whether ``override``, of the ``screen`` fragment, leaves out some of the default text."""
    return (override is not None and override.replace is not None
            and FRAGMENTS["screen"].default not in override.replace)


def screen_text_dropped(file: str, key: str) -> Problem:
    """The problem with such an override while the content screen is on."""
    return Problem(
        file, key, "cannot be replaced while the content screen is on: it tells the model what "
        "the notices of the screen mean. If this is an exported file, it may hold the default "
        "of an older version.",
        "add to it with append, or remove the override. Delete an exported file that you did "
        "not change, or export it again.")


def parse_overrides(table: Mapping[str, Any] | None, tool_table: Mapping[str, Any] | None, *,
                    file: str, override_key: str = "instructions.override",
                    tools_key: str = "tool_descriptions",
                    folder_files: Sequence[tuple[str, str, Override]] | None = None,
                    screened: bool = False,
                    ) -> tuple[PromptOverrides | None, list[Problem], list[Problem]]:
    """Merge the overrides one file declares into a ``PromptOverrides``.

    ``table`` and ``tool_table`` are the checked values of the file's override table (fragment
    name -> ``{replace}`` or ``{append}``) and tool-description table (tool name -> text), found
    at ``override_key`` and ``tools_key``. ``folder_files`` holds ``(fragment, path, Override)``
    read from ``instructions/``. While the content screen is on (``screened``) its fragment can be
    added to but not replaced. Returns ``(overrides or None when nothing is overridden,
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
        if name == "screen" and ov.replace is not None and not ov.replace.strip():
            problems.append(Problem(
                src_file, src_key, "cannot be empty: it tells the model what the notices of the "
                "content screen mean.", "write your own wording, or remove the override."))
            continue
        if name == "screen" and screened and drops_screen_text(ov):
            problems.append(screen_text_dropped(src_file, src_key))
            continue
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
