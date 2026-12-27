"""Capability bundles: which tools each exposes and how to operate them.

The data substrate (handle store + spill + inspect_handle) is always-on CORE.
``code`` / ``files`` / ``web`` / ``deliver`` are opt-in layers (``deliver`` is only exposed when
the host configured an ``on_publish`` callback). Each contributes (a) tool names
and (b) a ``sheath_instructions`` fragment the model reads to operate the tools.
"""

from __future__ import annotations

from collections.abc import Sequence

from .prompts import FRAGMENTS, PromptOverrides, render

CORE_TOOL_NAMES: tuple[str, ...] = ("inspect_handle",)

BUNDLE_TOOL_NAMES: dict[str, tuple[str, ...]] = {
    "code": ("run_python",),
    "files": ("read_file", "write_file", "edit_file", "list_files", "search"),
    "web": ("fetch_url", "web_search", "web_extract", "read_document"),
    "deliver": ("publish_file", "publish_handle"),
}

CORE_INSTRUCTIONS = FRAGMENTS["core"].default

BUNDLE_INSTRUCTIONS: dict[str, str] = {
    b: FRAGMENTS[f"bundle.{b}"].default for b in BUNDLE_TOOL_NAMES
}


def selected_bundles(bundles: tuple[str, ...]) -> tuple[str, ...]:
    """Empty selection means all optional bundles; validate names."""
    chosen = bundles or tuple(BUNDLE_TOOL_NAMES.keys())
    for b in chosen:
        if b not in BUNDLE_TOOL_NAMES:
            raise ValueError(f"unknown bundle {b!r}; choose from {sorted(BUNDLE_TOOL_NAMES)}")
    return chosen


def tool_names_for(bundles: tuple[str, ...], *, exclude: tuple[str, ...] = ()) -> set[str]:
    """Tool names for the selected bundles, minus any ``exclude``d (unavailable) bundles."""
    names = set(CORE_TOOL_NAMES)
    for b in selected_bundles(bundles):
        if b not in exclude:
            names |= set(BUNDLE_TOOL_NAMES[b])
    return names


def instruction_fragments(bundles: tuple[str, ...], *, exclude: tuple[str, ...] = (),
                          overrides: PromptOverrides | None = None) -> list[tuple[str, str]]:
    """``(fragment name, rendered text)`` for core and each selected bundle, in order; a
    blanked-out fragment is kept with its empty text."""
    names = ["core"] + [f"bundle.{b}" for b in selected_bundles(bundles) if b not in exclude]
    return [(name, render(name, overrides)) for name in names]


def instructions_for(bundles: tuple[str, ...], *, exclude: tuple[str, ...] = (),
                     overrides: PromptOverrides | None = None) -> str:
    parts = instruction_fragments(bundles, exclude=exclude, overrides=overrides)
    return "\n\n".join(text for _, text in parts if text)

SUBAGENT_INSTRUCTIONS = FRAGMENTS["subagent"].default


def subagent_instructions(path: str, write_to: Sequence[str] = (),
                          overrides: PromptOverrides | None = None) -> str:
    """``SUBAGENT_INSTRUCTIONS`` with this sub-agent's folder path and write grants filled
    in."""
    grants = (", and in these paths you were granted: " + ", ".join(write_to)) if write_to else ""
    return render("subagent", overrides, path=path, grants=grants)
