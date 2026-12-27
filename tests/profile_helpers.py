"""Build profile folders for the profile tests."""

from __future__ import annotations

import textwrap
from pathlib import Path


def write_profile(tmp_path: Path, toml: str, files: dict[str, str] | None = None) -> Path:
    """Write ``<tmp_path>/profile/sheath.toml`` (dedented) plus each ``files`` entry, creating
    parent folders, and return the profile folder. The folder sits one level below
    ``tmp_path`` so a test can place files outside it."""
    folder = tmp_path / "profile"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sheath.toml").write_text(textwrap.dedent(toml), encoding="utf-8")
    for rel, text in (files or {}).items():
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return folder


def fake_client_factory(model: str):
    """A ``client_factory`` for profile tests: a ``StubChatClient`` tagged with its model."""
    from sheath.testing import StubChatClient, text

    client = StubChatClient([text("ok")])
    client.built_for = model
    return client
