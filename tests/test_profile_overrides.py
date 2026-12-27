"""Instruction and tool-description overrides read from a profile folder."""

from __future__ import annotations

from pathlib import Path

import pytest
from profile_helpers import write_profile

from sheath.profiles import Problem, ProfileError, load_profile
from sheath.prompts import FRAGMENTS, Override, render

BASE = 'format = 1\n[agent]\nname = "a"\n[model]\nname = "gpt-6.1-sol"\n'


def _load(tmp_path: Path, extra: str = "", files: dict[str, str] | None = None):
    return load_profile(write_profile(tmp_path, BASE + extra, files))


def _errors(tmp_path: Path, extra: str = "", files: dict[str, str] | None = None
            ) -> list[Problem]:
    with pytest.raises(ProfileError) as info:
        _load(tmp_path, extra, files)
    return list(info.value.problems)


def test_replace_and_append_files(tmp_path):
    p = _load(tmp_path, files={"instructions/bundle.web.md": "Web rules.\n",
                               "instructions/core.append.md": "Extra.\n"})
    assert dict(p.prompt_overrides.fragments) == {
        "bundle.web": Override(replace="Web rules."), "core": Override(append="Extra.")}


def test_table_overrides(tmp_path):
    p = _load(tmp_path, '[instructions.override]\n"bundle.files" = { append = "Prefer edit_file." }\n'
                        '[tool_descriptions]\nfetch_url = "Fetch only named hosts."\n')
    assert dict(p.prompt_overrides.fragments) == {
        "bundle.files": Override(append="Prefer edit_file.")}
    assert dict(p.prompt_overrides.tool_descriptions) == {
        "fetch_url": "Fetch only named hosts."}


def test_all_sources_merge(tmp_path):
    p = _load(tmp_path, '[instructions.override]\n"bundle.files" = { append = "A." }\n'
                        '[tool_descriptions]\nfetch_url = "F."\n',
              {"instructions/bundle.web.md": "W.\n"})
    assert set(p.prompt_overrides.fragments) == {"bundle.files", "bundle.web"}
    assert set(p.prompt_overrides.tool_descriptions) == {"fetch_url"}


def test_no_overrides_is_none(tmp_path):
    assert _load(tmp_path).prompt_overrides is None


def test_empty_instructions_folder_is_none(tmp_path):
    folder = write_profile(tmp_path, BASE)
    (folder / "instructions").mkdir()
    assert load_profile(folder).prompt_overrides is None


@pytest.mark.parametrize("where", ["file", "table"])
def test_unknown_fragment(tmp_path, where):
    if where == "file":
        problems = _errors(tmp_path, files={"instructions/bundle.shell.md": "x\n"})
        assert [p.file for p in problems] == ["instructions/bundle.shell.md"]
    else:
        problems = _errors(tmp_path, '[instructions.override]\nnope = { append = "x" }\n')
        assert [(p.file, p.key) for p in problems] == [
            ("sheath.toml", "instructions.override.nope")]
    assert "core" in problems[0].fix and "bundle.web" in problems[0].fix


@pytest.mark.parametrize("files, extra, names", [
    ({"instructions/core.md": "a\n"}, '[instructions.override]\ncore = { append = "b" }\n',
     ("instructions/core.md", "instructions.override.core")),
    ({"instructions/core.md": "a\n", "instructions/core.append.md": "b\n"}, "",
     ("instructions/core.md", "instructions/core.append.md")),
])
def test_duplicate_sources(tmp_path, files, extra, names):
    problems = _errors(tmp_path, extra, files)
    assert len(problems) == 1
    for name in names:
        assert name in str(problems[0])


def test_non_md_file(tmp_path):
    problems = _errors(tmp_path, files={"instructions/notes.txt": "x"})
    assert [(p.file, p.key) for p in problems] == [("instructions/notes.txt", "")]
    assert ".md" in problems[0].message + problems[0].fix


def test_subfolder_is_an_error(tmp_path):
    folder = write_profile(tmp_path, BASE)
    (folder / "instructions" / "extra").mkdir(parents=True)
    with pytest.raises(ProfileError) as info:
        load_profile(folder)
    assert [p.file for p in info.value.problems] == ["instructions/extra"]


def test_empty_replace_file_blanks_the_fragment(tmp_path):
    p = _load(tmp_path, files={"instructions/bundle.web.md": "\n"})
    assert p.prompt_overrides.fragments["bundle.web"] == Override(replace="")
    assert render("bundle.web", p.prompt_overrides) == ""


def test_empty_append_file_is_an_error(tmp_path):
    problems = _errors(tmp_path, files={"instructions/bundle.web.append.md": "  \n"})
    assert [p.file for p in problems] == ["instructions/bundle.web.append.md"]
    assert "delete the file" in problems[0].fix


def test_instructions_that_is_a_file_is_an_error(tmp_path):
    problems = _errors(tmp_path, files={"instructions": "oops"})
    assert [(p.file, p.key) for p in problems] == [("instructions", "")]


def test_table_and_file_problems_are_reported_together(tmp_path):
    problems = _errors(tmp_path, '[instructions.override]\nnope = { append = "x" }\n'
                       '[tool_descriptions]\nshell = "x"\n',
                       {"instructions/bundle.shell.md": "x\n", "instructions/subagent.md": "y\n"})
    assert {(p.file, p.key) for p in problems} == {
        ("sheath.toml", "instructions.override.nope"), ("sheath.toml", "tool_descriptions.shell"),
        ("instructions/bundle.shell.md", ""), ("instructions/subagent.md", "")}


def test_bad_table_entry_does_not_hide_file_problems(tmp_path):
    problems = _errors(tmp_path, '[instructions.override]\ncore = { replace = 3 }\n',
                       {"instructions/bundle.shell.md": "x\n"})
    assert {p.file for p in problems} == {"sheath.toml", "instructions/bundle.shell.md"}


def test_placeholder_dropped(tmp_path):
    problems = _errors(tmp_path, files={"instructions/subagent.md": "You are a sub-agent.\n"})
    assert [(p.file, p.key) for p in problems] == [("instructions/subagent.md", "")]
    assert "<path>" in str(problems[0])


def test_placeholder_dropped_in_table(tmp_path):
    problems = _errors(tmp_path, '[instructions.override]\nsubagent = { replace = "x" }\n')
    assert [p.key for p in problems] == ["instructions.override.subagent"]
    assert "<path>" in str(problems[0])


@pytest.mark.parametrize("value, key", [
    ('{ replace = "a", append = "b" }', "instructions.override.core"),
    ("{}", "instructions.override.core"),
    ("{ replace = 3 }", "instructions.override.core.replace"),
    ('{ text = "a" }', "instructions.override.core.text"),
    ('"a bare string"', "instructions.override.core"),
])
def test_override_table_shape(tmp_path, value, key):
    problems = _errors(tmp_path, f"[instructions.override]\ncore = {value}\n")
    assert [p.key for p in problems] == [key]


def test_unknown_tool_description(tmp_path):
    problems = _errors(tmp_path, '[tool_descriptions]\nshell = "x"\n')
    assert [(p.file, p.key) for p in problems] == [("sheath.toml", "tool_descriptions.shell")]
    assert "fetch_url" in str(problems[0])


@pytest.mark.parametrize("value", ['""', "3"])
def test_bad_tool_description_value(tmp_path, value):
    problems = _errors(tmp_path, f"[tool_descriptions]\nfetch_url = {value}\n")
    assert [p.key for p in problems] == ["tool_descriptions.fetch_url"]


def test_protective_notice(tmp_path):
    p = _load(tmp_path, files={"instructions/core.md": "My core.\n"})
    assert [(n.file, n.key) for n in p.notices] == [("instructions/core.md", "")]
    assert "safety statement" in p.notices[0].message
    assert "the model is no longer told about it" in p.notices[0].message


def test_protective_notice_from_table(tmp_path):
    p = _load(tmp_path, '[instructions.override]\ncore = { append = "More." }\n')
    assert [(n.file, n.key) for n in p.notices] == [("sheath.toml", "instructions.override.core")]


def test_unprotective_override_has_no_notice(tmp_path):
    p = _load(tmp_path, files={"instructions/bundle.web.md": "Web.\n"})
    assert p.notices == ()


def test_symlink_outside_is_rejected(tmp_path):
    folder = write_profile(tmp_path, BASE)
    outside = tmp_path / "secret.md"
    outside.write_text("secret", encoding="utf-8")
    (folder / "instructions").mkdir()
    (folder / "instructions" / "core.md").symlink_to(outside)
    with pytest.raises(ProfileError) as info:
        load_profile(folder)
    assert [p.file for p in info.value.problems] == ["instructions/core.md"]
    assert "outside" in str(info.value)


def test_symlink_inside_is_allowed(tmp_path):
    folder = write_profile(tmp_path, BASE, {"shared/web.md": "Web.\n"})
    (folder / "instructions").mkdir()
    (folder / "instructions" / "bundle.web.md").symlink_to(folder / "shared" / "web.md")
    assert load_profile(folder).prompt_overrides.fragments["bundle.web"] == Override(
        replace="Web.")


def test_problems_in_the_table_do_not_stop_the_file_scan(tmp_path):
    problems = _errors(tmp_path, '[instructions.override]\nnope = { append = "x" }\n',
                       {"instructions/notes.txt": "x"})
    assert {p.file for p in problems} == {"sheath.toml", "instructions/notes.txt"}


def test_exported_defaults_render_identically(tmp_path):
    files = {f"instructions/{name}.md": frag.default + "\n" for name, frag in FRAGMENTS.items()}
    p = _load(tmp_path, files=files)
    for name, frag in FRAGMENTS.items():
        assert p.prompt_overrides.fragments[name].replace == frag.default
        values = {ph.strip("<>"): f"VALUE-{ph.strip('<>')}" for ph in frag.placeholders}
        assert render(name, p.prompt_overrides, **values) == render(name, None, **values)


def test_parse_overrides_names_the_given_file():
    """Role files reuse the parser: problems name the role file, keys are relative to it."""
    from sheath.profiles import parse_overrides

    overrides, problems, notices = parse_overrides(
        {"nope": {"append": "x"}, "core": {"append": "y"}}, {"shell": "x"},
        file="agents/scout.toml")
    assert {(p.file, p.key) for p in problems} == {
        ("agents/scout.toml", "instructions.override.nope"),
        ("agents/scout.toml", "tool_descriptions.shell")}
    assert [(n.file, n.key) for n in notices] == [("agents/scout.toml",
                                                   "instructions.override.core")]
    assert overrides.fragments["core"] == Override(append="y")
    assert parse_overrides(None, None, file="x.toml") == (None, [], [])


@pytest.mark.parametrize("text", ["  \n", "\t\n", " \n\n"])
def test_whitespace_only_replace_file_blanks_the_fragment(tmp_path, text):
    p = _load(tmp_path, files={"instructions/bundle.web.md": text})
    assert p.prompt_overrides.fragments["bundle.web"] == Override(replace="")


@pytest.mark.parametrize("top, tail, key", [
    ('instructions = "x"\n', "", "instructions"),
    ("tool_descriptions = 3\n", "", "tool_descriptions"),
    ("", "[instructions]\noverride = 5\n", "instructions.override"),
])
def test_malformed_top_level_shapes_report_once_with_file_problems(tmp_path, top, tail, key):
    toml = f"format = 1\n{top}" + BASE.removeprefix("format = 1\n") + tail
    folder = write_profile(tmp_path, toml, {"instructions/bundle.shell.md": "x\n"})
    with pytest.raises(ProfileError) as info:
        load_profile(folder)
    assert sorted((p.file, p.key) for p in info.value.problems) == sorted([
        ("sheath.toml", key), ("instructions/bundle.shell.md", "")])
