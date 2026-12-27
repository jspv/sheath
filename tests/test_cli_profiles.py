"""The init / validate / run / schema subcommands."""

from __future__ import annotations

import json
from pathlib import Path

from sheath.cli import run_cli
from sheath.profile_schema import profile_schema, role_schema
from sheath.profiles import load_profile
from sheath.prompts import FRAGMENTS, render
from sheath.testing import RecordingChatClient, StubChatClient, text


def _init(tmp_path: Path, *extra: str) -> Path:
    d = tmp_path / "prof"
    assert run_cli(["init", str(d), *extra]) == 0
    return d


def test_init_writes_a_valid_profile(tmp_path, capsys):
    d = _init(tmp_path)
    out = capsys.readouterr().out
    for name in ("sheath.toml", "instructions.md", "AGENTS.md", ".gitignore",
                 "sheath.schema.json"):
        assert (d / name).is_file()
    assert "sheath validate" in out and "sheath run" in out
    assert load_profile(d).notices == ()
    assert ".sheath/" in (d / ".gitignore").read_text()
    assert (d / "sheath.toml").read_text().startswith("#:schema ./sheath.schema.json")
    assert json.loads((d / "sheath.schema.json").read_text()) == profile_schema()


def test_init_name_flag(tmp_path):
    d = _init(tmp_path, "--name", "sales")
    assert load_profile(d).name == "sales"


def test_init_defaults_name_to_the_folder(tmp_path):
    assert load_profile(_init(tmp_path)).name == "prof"


def test_init_refuses_non_empty(tmp_path, capsys):
    d = tmp_path / "prof"
    d.mkdir()
    (d / "keep.txt").write_text("mine")
    assert run_cli(["init", str(d)]) == 1
    assert (d / "keep.txt").read_text() == "mine"
    assert [p.name for p in d.iterdir()] == ["keep.txt"]


def test_init_accepts_an_existing_empty_folder(tmp_path):
    d = tmp_path / "prof"
    d.mkdir()
    assert run_cli(["init", str(d)]) == 0


def test_init_export_instructions(tmp_path):
    d = _init(tmp_path, "--export-instructions")
    for name in FRAGMENTS:
        assert (d / "instructions" / f"{name}.md").is_file()
    p = load_profile(d)
    for name, frag in FRAGMENTS.items():
        values = {ph.strip("<>"): f"V-{ph.strip('<>')}" for ph in frag.placeholders}
        assert render(name, p.prompt_overrides, **values) == render(name, None, **values)
    assert p.notices


def test_validate_ok_and_errors(tmp_path, capsys):
    d = _init(tmp_path)
    capsys.readouterr()
    assert run_cli(["validate", str(d)]) == 0
    assert f"ok: {d}" in capsys.readouterr().out
    toml = d / "sheath.toml"
    toml.write_text(toml.read_text().replace("[behaviors]", "[behaviours]"))
    assert run_cli(["validate", str(d)]) == 1
    out = capsys.readouterr().out
    assert "error: sheath.toml: " in out and "behaviors" in out and "1 error" in out


def test_validate_prints_notices_and_passes(tmp_path, capsys):
    d = _init(tmp_path)
    with (d / "sheath.toml").open("a") as f:
        f.write('\n[sandbox]\nbackend = "local"\n')
    capsys.readouterr()
    assert run_cli(["validate", str(d)]) == 0
    out = capsys.readouterr().out
    assert "notice: " in out and "ok:" in out


def test_run_uses_the_profile(tmp_path, capsys):
    d = _init(tmp_path)
    (d / "instructions.md").write_text("Domain rules.")
    capsys.readouterr()
    client = RecordingChatClient([text("done")])
    assert run_cli(["run", str(d), "go", "--root", str(tmp_path / "r")], client=client) == 0
    out = capsys.readouterr().out
    assert "done" in out and "[session:" in out
    assert "Domain rules." in client.requests[0].instructions
    session = out.split("[session: ", 1)[1].split("]", 1)[0]
    assert Path(session).exists()


def test_run_profile_error_exits_1(tmp_path, capsys):
    d = _init(tmp_path)
    (d / "sheath.toml").write_text("format = 2\n")
    capsys.readouterr()
    client = RecordingChatClient([text("never")])
    assert run_cli(["run", str(d), "go"], client=client) == 1
    assert "error:" in capsys.readouterr().out
    assert client.requests == []


def test_schema_prints_json(tmp_path, capsys):
    assert run_cli(["schema"]) == 0
    assert json.loads(capsys.readouterr().out) == profile_schema()
    assert run_cli(["schema", "--role"]) == 0
    assert json.loads(capsys.readouterr().out) == role_schema()


def test_bare_form_with_subcommand_word(tmp_path, capsys):
    code = run_cli(["run the numbers", "--root", str(tmp_path / "r")],
                   client=StubChatClient([text("ok")]))
    assert code == 0
    assert "ok" in capsys.readouterr().out


def test_help_lists_subcommands(capsys):
    import pytest
    with pytest.raises(SystemExit):
        run_cli(["--help"])
    out = capsys.readouterr().out
    for word in ("init", "validate", "run", "schema"):
        assert word in out
