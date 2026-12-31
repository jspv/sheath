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
    from sheath.profile_schema import case_schema
    assert run_cli(["schema", "--test"]) == 0
    assert json.loads(capsys.readouterr().out) == case_schema()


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


def test_init_name_with_non_bmp_and_quotes(tmp_path):
    name = 'bot \U0001F600 "q" \\x'
    d = tmp_path / "prof"
    assert run_cli(["init", str(d), "--name", name]) == 0
    assert "\\ud83d" not in (d / "sheath.toml").read_text().lower()
    assert load_profile(d).name == name


def test_run_notices_go_to_stderr(tmp_path, capsys):
    d = _init(tmp_path)
    with (d / "sheath.toml").open("a") as f:
        f.write('\n[sandbox]\nbackend = "local"\n')
    capsys.readouterr()
    run_cli(["run", str(d), "go", "--root", str(tmp_path / "r")],
            client=StubChatClient([text("ok")]))
    cap = capsys.readouterr()
    assert "notice: " in cap.err and "notice: " not in cap.out


def test_validate_missing_directory(tmp_path, capsys):
    assert run_cli(["validate", str(tmp_path / "nope")]) == 1
    assert "error: " in capsys.readouterr().out


def test_export_instructions_notice_for_core(tmp_path):
    p = load_profile(_init(tmp_path, "--export-instructions"))
    assert any("instructions/core.md" in n.file and "safety statement" in n.message
               for n in p.notices)


def test_agents_md_names_exactly_the_protective_fragments(tmp_path):
    import re
    body = (_init(tmp_path) / "AGENTS.md").read_text()
    named = set(re.findall(r"`([a-z_.]+)`", body)) & set(FRAGMENTS)
    assert named == {n for n, f in FRAGMENTS.items() if f.protective}


def test_agents_md_covers_the_guidance(tmp_path):
    body = (_init(tmp_path) / "AGENTS.md").read_text()
    for phrase in ("offline", "notice:", "scratch", "sheath schema >", "costs money",
                   "container runtime", ".sheath/"):
        assert phrase in body


_EXAMPLE_LINE = __import__("re").compile(r'^# (\[|[A-Za-z_"][\w."-]* = )')


def _template_lines() -> list[str]:
    from importlib import resources
    return (resources.files("sheath") / "templates" / "profile" / "sheath.toml"
            ).read_text(encoding="utf-8").splitlines()


def _template_blocks() -> list[tuple[int, int]]:
    """Line ranges (start, end exclusive) of each run of commented-out TOML in the template."""
    blocks: list[tuple[int, int]] = []
    start = None
    for n, line in enumerate(_template_lines() + [""]):
        if _EXAMPLE_LINE.match(line):
            start = n if start is None else start
        elif start is not None:
            blocks.append((start, n))
            start = None
    return blocks


def test_template_has_every_example_block():
    lines = _template_lines()
    blocks = _template_blocks()
    heads = {lines[a][2:].split()[0] for a, _ in blocks if lines[a].startswith("# [")}
    assert {"[limits]", "[sandbox]", "[fetch]", "[search]", "[documents]", "[screen]",
            "[tools]", "[mcp.example]", "[spawn]", "[instructions.override]", "[tool_descriptions]"} <= heads
    # The eleven tables plus the [model] endpoint example: a new block must update this.
    assert len(blocks) == 12


def _load_with(tmp_path, blocks):
    d = _init(tmp_path)
    (d / "tools").mkdir()
    (d / "tools" / "__init__.py").write_text("")
    (d / "tools" / "my_tools.py").write_text("def lookup(q: str) -> str:\n    return q\n")
    lines = _template_lines()
    for a, b in blocks:
        for n in range(a, b):
            lines[n] = lines[n][2:]
    (d / "sheath.toml").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return d


def test_each_template_example_loads(tmp_path_factory):
    for block in _template_blocks():
        load_profile(_load_with(tmp_path_factory.mktemp("one"), [block]))


def test_endpoint_example_loads_with_its_notice(tmp_path):
    lines = _template_lines()
    block = next(b for b in _template_blocks() if "base_url" in lines[b[0]])
    p = load_profile(_load_with(tmp_path, [block]))
    assert any("base_url" in n.key or "endpoint" in n.message for n in p.notices)


def test_all_template_examples_together_load(tmp_path):
    load_profile(_load_with(tmp_path, _template_blocks()))


def test_run_unset_mcp_variable_is_an_error_line(tmp_path, capsys, monkeypatch):
    """A ProfileError raised while the run builds its tools prints as error lines, exit 1."""
    monkeypatch.delenv("SHEATH_TEST_UNSET_VAR", raising=False)
    monkeypatch.chdir(tmp_path)
    d = _init(tmp_path)
    with (d / "sheath.toml").open("a") as f:
        f.write('\n[mcp.db]\ncommand = "x"\nenv = { TOKEN = { env = "SHEATH_TEST_UNSET_VAR" } }\n')
    capsys.readouterr()
    client = RecordingChatClient([text("never")])
    code = run_cli(["run", str(d), "go", "--root", str(tmp_path / "r")], client=client)
    cap = capsys.readouterr()
    assert code == 1
    assert "error: sheath.toml: mcp.db.env.TOKEN: SHEATH_TEST_UNSET_VAR is not set" in cap.out
    assert "Traceback" not in cap.out + cap.err
    assert client.requests == []


def test_run_build_value_error_is_an_error_line(tmp_path, capsys):
    """A ValueError sheath raises while building the agent prints as an error line, exit 1."""
    d = _init(tmp_path)
    with (d / "sheath.toml").open("a") as f:
        f.write("\n[limits]\nsubagent_max_concurrent = 0\n")
    (d / "agents").mkdir()
    (d / "agents" / "helper.toml").write_text('description = "helps"\n')
    capsys.readouterr()
    client = RecordingChatClient([text("never")])
    code = run_cli(["run", str(d), "go", "--root", str(tmp_path / "r")], client=client,)
    out = capsys.readouterr().out
    assert code == 1
    assert "error: " in out and "subagent_max_concurrent" in out
    assert client.requests == []


def _with_model(d: Path, model: str) -> None:
    toml = d / "sheath.toml"
    body = toml.read_text()
    assert '[model]\nname = "gpt-6.1-sol"\n' in body
    toml.write_text(body.replace('[model]\nname = "gpt-6.1-sol"\n', model))


def test_run_without_a_client_uses_the_profile_endpoint(tmp_path, capsys, monkeypatch):
    """No injected client: the top agent's request goes to the profile's base_url with the
    profile's key, never to the default endpoint with OPENAI_API_KEY."""
    from profile_helpers import ENDPOINT_MODEL, stub_http
    seen = stub_http(monkeypatch)
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-default-openai-key")
    monkeypatch.setenv("SHEATH_TEST_PROFILE_KEY", "sk-profile-key")
    d = _init(tmp_path)
    _with_model(d, ENDPOINT_MODEL)
    run_cli(["run", str(d), "go", "--root", str(tmp_path / "r")])
    assert seen, "the run sent no model request"
    assert {r.url.host for r in seen} == {"models.example.test"}
    assert {r.headers.get("authorization") for r in seen} == {"Bearer sk-profile-key"}


def test_run_without_a_client_calls_the_profile_factory(tmp_path, capsys, monkeypatch):
    from profile_helpers import FACTORY_MODEL, FACTORY_MODULE, stub_http
    seen = stub_http(monkeypatch)
    work = tmp_path / "cwd"
    work.mkdir()
    monkeypatch.chdir(work)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-default-openai-key")
    d = _init(tmp_path)
    _with_model(d, FACTORY_MODEL)
    (d / "tools").mkdir()
    (d / "tools" / "__init__.py").write_text("")
    (d / "tools" / "client.py").write_text(FACTORY_MODULE)
    capsys.readouterr()
    assert run_cli(["run", str(d), "go", "--root", str(tmp_path / "r")]) == 0
    assert "from-factory-m1" in capsys.readouterr().out
    assert seen == []


def test_init_turns_the_behaviors_on(tmp_path):
    from sheath import Behaviors
    p = load_profile(_init(tmp_path))
    assert p.behaviors == Behaviors(plan=True, todos=True, verify=True)
    assert p.notices == ()
