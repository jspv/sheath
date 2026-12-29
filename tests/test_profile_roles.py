"""Sub-agent roles in a profile's agents/ folder."""

from __future__ import annotations

from pathlib import Path

import pytest
from profile_helpers import write_profile

from sheath.behaviors import Behaviors
from sheath.profiles import McpSpec, Problem, ProfileError, RoleSpec, load_profile
from sheath.prompts import Override

BASE = 'format = 1\n[agent]\nname = "a"\n[model]\nname = "gpt-6.1-sol"\n'
CHECKER = 'description = "Checks numbers"\n'


def _load(tmp_path: Path, files: dict[str, str], extra: str = ""):
    return load_profile(write_profile(tmp_path, BASE + extra, files))


def _errors(tmp_path: Path, files: dict[str, str], extra: str = "") -> list[Problem]:
    with pytest.raises(ProfileError) as info:
        _load(tmp_path, files, extra)
    return list(info.value.problems)


def test_no_agents_folder_means_no_roles(tmp_path):
    assert dict(_load(tmp_path, {}).subagents) == {}


def test_role_loads(tmp_path):
    p = _load(tmp_path, {
        "agents/checker.toml": CHECKER + 'bundles = ["code"]\nmodel = "gpt-5-mini"\n'
                               "max_round_trips = 12\n[behaviors]\nverify = true\ntodos = true\n",
        "agents/checker.md": "You check numbers.\n",
    })
    assert p.subagents["checker"] == RoleSpec(
        description="Checks numbers", instructions="You check numbers.", bundles=("code",),
        model="gpt-5-mini", max_round_trips=12, behaviors=Behaviors(verify=True, todos=True))


def test_roles_sorted_by_name_and_defaults(tmp_path):
    p = _load(tmp_path, {"agents/zed.toml": CHECKER, "agents/alpha.toml": CHECKER})
    assert list(p.subagents) == ["alpha", "zed"]
    r = p.subagents["alpha"]
    assert (r.instructions, r.bundles, r.tools, dict(r.mcp), r.model, r.max_round_trips,
            r.can_spawn, r.message_to, r.write_to, r.behaviors, r.prompt_overrides) == (
        None, None, (), {}, None, None, False, (), (), None, None)


def test_role_prompt_path_from_folder(tmp_path):
    p = _load(tmp_path, {"agents/checker.toml": CHECKER + 'prompt = "prompts/check.md"\n',
                         "prompts/check.md": "From the folder.\n",
                         "agents/checker.md": "Not this one.\n"})
    assert p.subagents["checker"].instructions == "From the folder."


def test_role_prompt_missing_is_an_error(tmp_path):
    problems = _errors(tmp_path, {"agents/checker.toml": CHECKER + 'prompt = "nope.md"\n'})
    assert [(p.file, p.key) for p in problems] == [("agents/checker.toml", "prompt")]


def test_role_prompt_outside_folder(tmp_path):
    problems = _errors(tmp_path, {"agents/checker.toml": CHECKER + 'prompt = "../x.md"\n'})
    assert [(p.file, p.key) for p in problems] == [("agents/checker.toml", "prompt")]


@pytest.mark.parametrize("files, extra, file, key", [
    ({"agents/checker.toml": ""}, "", "agents/checker.toml", "description"),
    ({"agents/9bad.toml": CHECKER}, "", "agents/9bad.toml", ""),
    ({"agents/notes.txt": "x"}, "", "agents/notes.txt", ""),
    ({"agents/orphan.md": "x"}, "", "agents/orphan.md", ""),
    ({"agents/checker.toml": CHECKER + 'message_to = ["ghost"]\n'}, "",
     "agents/checker.toml", "message_to[0]"),
    ({"agents/checker.toml": CHECKER + 'message_to = ["checker"]\n'}, "",
     "agents/checker.toml", "message_to[0]"),
    ({"agents/checker.toml": CHECKER + "can_spawn = true\n"}, "",
     "agents/checker.toml", "can_spawn"),
    ({"agents/checker.toml": CHECKER + 'bundles = ["shell"]\n'}, "",
     "agents/checker.toml", "bundles[0]"),
    ({"agents/checker.toml": CHECKER.replace("description", "descripton")}, "",
     "agents/checker.toml", "descripton"),
    ({"agents/checker.toml": CHECKER + "max_round_trips = 0\n"}, "",
     "agents/checker.toml", "max_round_trips"),
])
def test_role_errors(tmp_path, files, extra, file, key):
    problems = _errors(tmp_path, files, extra)
    assert any((p.file, p.key) == (file, key) for p in problems), [str(p) for p in problems]


def test_typo_suggests_the_key(tmp_path):
    problems = _errors(tmp_path, {"agents/c.toml": CHECKER.replace("description", "descripton")})
    assert any("description" in p.fix for p in problems if p.key == "descripton")


def test_role_with_a_toml_error_is_reported(tmp_path):
    problems = _errors(tmp_path, {"agents/c.toml": "description = \n"})
    assert [p.file for p in problems] == ["agents/c.toml"]


def test_agents_subfolder_is_an_error(tmp_path):
    problems = _errors(tmp_path, {"agents/sub/x.toml": CHECKER})
    assert [p.file for p in problems] == ["agents/sub"]


def test_can_spawn_with_spawn_table(tmp_path):
    p = _load(tmp_path, {"agents/c.toml": CHECKER + "can_spawn = true\n"},
              '[spawn]\nmodels = ["gpt-5-mini"]\n')
    assert p.subagents["c"].can_spawn is True


def test_message_to_other_roles(tmp_path):
    p = _load(tmp_path, {"agents/a.toml": CHECKER + 'message_to = ["b"]\nwrite_to = ["out"]\n',
                         "agents/b.toml": CHECKER},
              '[spawn]\nmodels = ["gpt-5-mini"]\n')
    assert p.subagents["a"].message_to == ("b",)
    assert p.subagents["a"].write_to == ("out",)


def test_role_tools_and_mcp(tmp_path):
    p = _load(tmp_path, {"agents/c.toml": CHECKER + '[tools]\npython = ["json:dumps"]\n'
                                                     '[mcp.db]\ncommand = "x"\n'})
    role = p.subagents["c"]
    assert role.tools == ("json:dumps",)
    assert role.mcp["db"] == McpSpec(name="db", transport="stdio", command="x")
    assert any((n.file, n.key) == ("agents/c.toml", "mcp.db") for n in p.notices)


def test_role_tool_ref_problem_names_role_file(tmp_path):
    problems = _errors(tmp_path, {"agents/c.toml": CHECKER + '[tools]\npython = ["nopkg_zz:f"]\n'})
    assert [(p.file, p.key) for p in problems] == [("agents/c.toml", "tools.python[0]")]


def test_role_overrides(tmp_path):
    p = _load(tmp_path, {"agents/c.toml": CHECKER + '[instructions.override]\n'
                                                     'subagent = { append = "Report in a table." }\n'})
    assert p.subagents["c"].prompt_overrides.fragments["subagent"] == Override(
        append="Report in a table.")


def test_role_override_problem_names_role_file(tmp_path):
    problems = _errors(tmp_path, {"agents/c.toml": CHECKER + '[tool_descriptions]\nnope = "x"\n'})
    assert [(p.file, p.key) for p in problems] == [("agents/c.toml", "tool_descriptions.nope")]


def test_role_does_not_inherit(tmp_path):
    p = _load(tmp_path, {"agents/c.toml": CHECKER},
              "[behaviors]\ntodos = true\n[instructions.override]\n"
              'subagent = { append = "x" }\n')
    assert p.behaviors.todos is True
    assert p.subagents["c"].behaviors is None
    assert p.subagents["c"].prompt_overrides is None


def test_role_problems_do_not_hide_top_level_ones(tmp_path):
    problems = _errors(tmp_path, {"agents/c.toml": ""}, "[bogus]\n")
    assert {p.file for p in problems} == {"sheath.toml", "agents/c.toml"}


def test_names_equal_ignoring_case_are_an_error(tmp_path):
    folder = write_profile(tmp_path, BASE, {"agents/Checker.toml": CHECKER})
    (folder / "agents" / "checker.toml").write_text(CHECKER, encoding="utf-8")
    if len(list((folder / "agents").iterdir())) < 2:
        pytest.skip("case-insensitive filesystem")
    with pytest.raises(ProfileError) as info:
        load_profile(folder)
    assert [p.file for p in info.value.problems] == ["agents/checker.toml"]


def test_role_file_linking_out_is_not_read(tmp_path):
    outside = tmp_path / "outside.toml"
    outside.write_text(CHECKER, encoding="utf-8")
    folder = write_profile(tmp_path, BASE, {"agents/keep.toml": CHECKER})
    (folder / "agents" / "evil.toml").symlink_to(outside)
    with pytest.raises(ProfileError) as info:
        load_profile(folder)
    assert [(p.file, "outside" in p.message) for p in info.value.problems] == [
        ("agents/evil.toml", True)]


def test_role_bundles_outside_the_top_agents_are_an_error(tmp_path):
    folder = write_profile(tmp_path, 'format = 1\n[agent]\nname = "a"\nbundles = ["files"]\n'
                           '[model]\nname = "gpt-6.1-sol"\n',
                           {"agents/c.toml": CHECKER + 'bundles = ["files", "code"]\n'})
    with pytest.raises(ProfileError) as info:
        load_profile(folder)
    (problem,) = info.value.problems
    assert (problem.file, problem.key) == ("agents/c.toml", "bundles")
    assert "code" in problem.message and "files" in problem.fix


def test_role_bundles_within_the_top_agents_load(tmp_path):
    folder = write_profile(tmp_path, 'format = 1\n[agent]\nname = "a"\nbundles = ["files", '
                           '"code"]\n[model]\nname = "gpt-6.1-sol"\n',
                           {"agents/c.toml": CHECKER + 'bundles = ["code"]\n'})
    assert load_profile(folder).subagents["c"].bundles == ("code",)


def test_role_bundles_outside_the_default_selection(tmp_path):
    # The top agent's default is code, files and web; deliver is outside it.
    problems = _errors(tmp_path, {"agents/c.toml": CHECKER + 'bundles = ["deliver"]\n'})
    assert [(p.file, p.key) for p in problems] == [("agents/c.toml", "bundles")]


def test_message_to_without_spawn_is_an_error(tmp_path):
    problems = _errors(tmp_path, {"agents/a.toml": CHECKER + 'message_to = ["b"]\n',
                                  "agents/b.toml": CHECKER})
    (problem,) = problems
    assert (problem.file, problem.key) == ("agents/a.toml", "message_to")
    assert "[spawn]" in problem.message and "[spawn]" in problem.fix


def test_empty_message_to_needs_no_spawn(tmp_path):
    assert _load(tmp_path, {"agents/a.toml": CHECKER + "message_to = []\n"}).subagents["a"]


@pytest.mark.parametrize("folder_name, outside_files", [
    ("agents", {"secret-plans.toml": CHECKER, "payroll.md": "x"}),
    ("instructions", {"secret-plans.md": "x", "payroll.append.md": "y"}),
])
def test_folder_linking_out_is_one_problem_and_not_listed(tmp_path, folder_name, outside_files):
    """An ``agents/`` or ``instructions/`` that is itself a link out of the folder is one
    problem on that folder; nothing in the outside folder is listed or read."""
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    for name, text in outside_files.items():
        (outside / name).write_text(text, encoding="utf-8")
    folder = write_profile(tmp_path, BASE + '[spawn]\nmodels = ["m"]\n')
    (folder / folder_name).symlink_to(outside, target_is_directory=True)
    with pytest.raises(ProfileError) as info:
        load_profile(folder)
    [problem] = info.value.problems
    assert (problem.file, problem.key) == (folder_name, "")
    assert "outside the profile folder" in problem.message
    text = str(info.value)
    for name in (*outside_files, "elsewhere", str(outside)):
        assert name not in text


# --- time limit and bad values ------------------------------------------------------------------

def test_role_timeout_loads(tmp_path):
    p = _load(tmp_path, {"agents/c.toml": CHECKER + "timeout_s = 90\n",
                         "agents/d.toml": CHECKER})
    assert p.subagents["c"].timeout_s == 90.0
    assert p.subagents["d"].timeout_s is None


@pytest.mark.parametrize("line", ["timeout_s = 0", "timeout_s = -1", "timeout_s = inf",
                                  "timeout_s = nan", "timeout_s = true", 'timeout_s = "5"',
                                  "max_round_trips = 0", "max_round_trips = 2.5",
                                  "max_round_trips = true"])
def test_role_bad_number_is_a_problem(tmp_path, line):
    problems = _errors(tmp_path, {"agents/c.toml": CHECKER + line + "\n"})
    assert [(p.file, p.key) for p in problems] == [("agents/c.toml", line.split()[0])]


@pytest.mark.parametrize("value", ['""', '"   "'])
def test_role_blank_description_is_a_problem(tmp_path, value):
    problems = _errors(tmp_path, {"agents/c.toml": f"description = {value}\n"})
    assert [(p.file, p.key) for p in problems] == [("agents/c.toml", "description")]
