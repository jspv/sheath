"""The profile loader core: format, sections, types, paths, errors and notices."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest
from profile_helpers import write_profile

from sheath.behaviors import Behaviors
from sheath.config import (DocumentConfig, FetchConfig, SandboxConfig, SearchConfig,
                           SheathConfig)
from sheath.profiles import (PROFILE_TABLES, ModelSpec, Problem, ProfileError,
                             load_profile)
from sheath.subagents import SpawnPolicy


def _toml(agent: str = "", model: str = "", extra: str = "", top: str = "") -> str:
    """A minimal valid sheath.toml, with lines added to [agent], [model], the top level
    (before any table) and after the last table."""
    return (f'format = 1\n{top}\n[agent]\nname = "a"\n{agent}\n'
            f'[model]\nname = "gpt-6.1-sol"\n{model}\n{extra}\n')


def _errors(tmp_path: Path, toml: str, files: dict[str, str] | None = None) -> ProfileError:
    folder = write_profile(tmp_path, toml, files)
    with pytest.raises(ProfileError) as info:
        load_profile(folder)
    return info.value


def _on(err: ProfileError, key: str) -> list[Problem]:
    return [p for p in err.problems if p.key == key]


def test_minimal_profile_loads(tmp_path):
    p = load_profile(write_profile(tmp_path, _toml()))
    assert p.name == "a"
    assert p.description == ""
    assert p.root == (tmp_path / "profile").resolve()
    assert p.model == ModelSpec(name="gpt-6.1-sol")
    assert p.config.model == "gpt-6.1-sol"
    assert p.config.root_dir is None
    assert p.bundles == ("code", "files", "web")
    assert p.behaviors == Behaviors()
    assert p.agent_instructions is None
    assert p.prompt_overrides is None
    assert p.tools == ()
    assert p.mcp == {}
    assert p.subagents == {}
    assert p.spawn is None
    assert p.notices == ()


def test_load_profile_accepts_a_string_path(tmp_path):
    assert load_profile(str(write_profile(tmp_path, _toml()))).name == "a"


def test_instructions_md_is_read(tmp_path):
    folder = write_profile(tmp_path, _toml(), {"instructions.md": "Be terse.\n\n"})
    assert load_profile(folder).agent_instructions == "Be terse."


def test_named_instructions_are_read(tmp_path):
    folder = write_profile(tmp_path, _toml(agent='instructions = "prompts/main.md"'),
                           {"prompts/main.md": "Domain rules.\n"})
    assert load_profile(folder).agent_instructions == "Domain rules."


def test_agent_keys_apply(tmp_path):
    folder = write_profile(tmp_path, _toml(
        agent='description = "Reconciles exports"\nbundles = ["files", "deliver"]'))
    p = load_profile(folder)
    assert p.description == "Reconciles exports"
    assert p.bundles == ("files", "deliver")


@pytest.mark.parametrize("toml", [
    _toml().replace("format = 1\n", ""),
    _toml().replace("format = 1", "format = 2"),
    _toml().replace("format = 1", 'format = "1"'),
], ids=["missing", "two", "string"])
def test_format_missing_or_wrong(tmp_path, toml):
    err = _errors(tmp_path, toml)
    problems = _on(err, "format")
    assert problems
    assert "format = 1" in str(problems[0])


@pytest.mark.parametrize(("toml", "key", "suggestion"), [
    (_toml(extra="[sandbox]\nnetwrok = true"), "sandbox.netwrok", '"network"'),
    (_toml(agent='nmae = "b"'), "agent.nmae", '"name"'),
    (_toml(top='bundle = ["code"]'), "bundle", '"bundles"'),
    (_toml(model='bundles = ["code"]'), "model.bundles", '"bundles" belongs in [agent]'),
], ids=["sandbox", "agent", "top-level", "other-table"])
def test_unknown_key_suggests(tmp_path, toml, key, suggestion):
    problems = _on(_errors(tmp_path, toml), key)
    assert len(problems) == 1
    assert "unknown key" in problems[0].message
    assert suggestion in problems[0].fix
    assert problems[0].file == "sheath.toml"


def test_unknown_key_lists_known_keys(tmp_path):
    [problem] = _on(_errors(tmp_path, _toml(extra="[documents]\nzzz = 1")), "documents.zzz")
    assert "did you mean" not in problem.fix
    assert "ocr" in problem.fix


def test_unknown_table(tmp_path):
    [problem] = _on(_errors(tmp_path, _toml(extra="[sandboxx]\nnetwork = true")), "sandboxx")
    assert '"sandbox"' in problem.fix


def test_all_problems_reported(tmp_path):
    err = _errors(tmp_path, _toml(
        extra='[sandbox]\nnetwrok = true\n[limits]\nmax_output_tokens = "x"\n'
              '[behaviors]\nplan = 1'))
    assert len(err.problems) == 3
    assert len(str(err).splitlines()) == 3


@pytest.mark.parametrize(("toml", "key"), [
    (_toml(extra='[limits]\nmax_output_tokens = "4096"'), "limits.max_output_tokens"),
    (_toml(extra="[limits]\nmax_output_tokens = true"), "limits.max_output_tokens"),
    (_toml(extra='[sandbox]\nnetwork = "yes"'), "sandbox.network"),
    (_toml(agent='bundles = "code"'), "agent.bundles"),
    (_toml(extra="[sandbox]\npip_packages = [1]"), "sandbox.pip_packages"),
    (_toml(extra="[sandbox]\ntimeout_s = true"), "sandbox.timeout_s"),
    (_toml(model="name = 3").replace('name = "gpt-6.1-sol"\n', ""), "model.name"),
    (_toml(top="sandbox = 3"), "sandbox"),
], ids=["str-for-int", "bool-for-int", "str-for-bool", "str-for-list", "int-in-list",
        "bool-for-float", "int-for-str", "value-for-table"])
def test_wrong_type(tmp_path, toml, key):
    problems = _on(_errors(tmp_path, toml), key)
    assert len(problems) == 1
    assert "expected" in problems[0].message


@pytest.mark.parametrize(("toml", "key"), [
    (_toml().replace('[agent]\nname = "a"\n', "[agent]\n"), "agent.name"),
    (_toml().replace('[model]\nname = "gpt-6.1-sol"\n', '[model]\nprovider = "openai"\n'),
     "model.name"),
    (_toml().replace('[model]\nname = "gpt-6.1-sol"\n', ""), "model"),
    (_toml().replace('[agent]\nname = "a"\n', ""), "agent"),
], ids=["agent-name", "model-name", "model-table", "agent-table"])
def test_required_missing(tmp_path, toml, key):
    problems = _on(_errors(tmp_path, toml), key)
    assert len(problems) == 1
    assert "missing" in problems[0].message


def test_float_field_accepts_int(tmp_path):
    p = load_profile(write_profile(tmp_path, _toml(extra="[sandbox]\ntimeout_s = 60")))
    assert p.config.sandbox.timeout_s == 60
    assert isinstance(p.config.sandbox.timeout_s, float)


def test_config_sections_apply(tmp_path):
    p = load_profile(write_profile(tmp_path, _toml(extra="""
[limits]
max_output_tokens = 2048
tool_loop_max_iterations = 60
keep_conversation_workspaces = true
[sandbox]
pip_packages = ["rich"]
max_memory_mb = 2048
[fetch]
max_redirects = 2
[search]
max_results = 3
[documents]
ocr = true
""")))
    c = p.config
    assert (c.max_output_tokens, c.tool_loop_max_iterations) == (2048, 60)
    assert c.keep_conversation_workspaces is True
    assert c.sandbox.pip_packages == ("rich",)
    assert c.sandbox.max_memory_mb == 2048
    assert c.fetch.max_redirects == 2
    assert c.search.max_results == 3
    assert c.documents.ocr is True
    assert c.root_dir is None
    # untouched values keep their defaults
    assert c.spill_threshold_bytes == SheathConfig().spill_threshold_bytes
    assert c.fetch.max_bytes == FetchConfig().max_bytes


@pytest.mark.parametrize(("table", "cls", "excluded"), [
    ("limits", SheathConfig,
     {"model", "root_dir", "cleanup", "sandbox", "fetch", "search", "documents"}),
    ("sandbox", SandboxConfig, set()),
    ("fetch", FetchConfig, set()),
    ("search", SearchConfig, {"api_key"}),
    ("documents", DocumentConfig, set()),
    ("spawn", SpawnPolicy, set()),
    ("behaviors", Behaviors, set()),
])
def test_config_tables_follow_the_dataclasses(table, cls, excluded):
    assert set(PROFILE_TABLES[table].keys) == {f.name for f in fields(cls)} - excluded


@pytest.mark.parametrize("key", ["model", "root_dir", "cleanup", "sandbox"])
def test_excluded_limits_are_unknown(tmp_path, key):
    assert _on(_errors(tmp_path, _toml(extra=f"[limits]\n{key} = 1")), f"limits.{key}")


def test_search_api_key_rejected(tmp_path):
    [problem] = _on(_errors(tmp_path, _toml(extra='[search]\napi_key = "x"')),
                    "search.api_key")
    assert "x" not in problem.message
    assert '"x"' not in str(problem)
    assert "TAVILY_API_KEY" in problem.fix


def test_behaviors_apply(tmp_path):
    p = load_profile(write_profile(tmp_path, _toml(extra="[behaviors]\nplan = true\nverify = true")))
    assert p.behaviors == Behaviors(plan=True, verify=True)


def test_spawn_policy(tmp_path):
    p = load_profile(write_profile(tmp_path, _toml(extra='[spawn]\nmodels = ["gpt-5-mini"]')))
    assert p.spawn == SpawnPolicy(models=("gpt-5-mini",))


@pytest.mark.parametrize("body", [
    "models = []",
    'models = ["a"]\ndefault_model = "b"',
    'models = ["a"]\nmax_depth = 0',
], ids=["empty-models", "default-not-listed", "zero-depth"])
def test_spawn_policy_invalid(tmp_path, body):
    [problem] = _on(_errors(tmp_path, _toml(extra=f"[spawn]\n{body}")), "spawn")
    assert "SpawnPolicy" in problem.message


def test_spawn_models_required(tmp_path):
    assert _on(_errors(tmp_path, _toml(extra="[spawn]\nmax_depth = 2")), "spawn.models")


@pytest.mark.parametrize(("model", "key"), [
    ('provider = "factory"', "model.client_factory"),
    ('client_factory = "mypkg.clients:make"', "model.client_factory"),
    ('azure_endpoint = "https://x.openai.azure.com"', "model.azure_endpoint"),
    ('api_version = "2024-10-21"', "model.api_version"),
    ('provider = "azure_openai"\nbase_url = "https://x"', "model.base_url"),
    ('provider = "factory"\nclient_factory = "not a ref"', "model.client_factory"),
    ('provider = "anthropic"', "model.provider"),
], ids=["factory-without-ref", "ref-without-factory", "endpoint-without-azure",
        "version-without-azure", "base-url-with-azure", "malformed-ref", "unknown-provider"])
def test_provider_rules(tmp_path, model, key):
    assert len(_on(_errors(tmp_path, _toml(model=model)), key)) == 1


@pytest.mark.parametrize(("model", "expected"), [
    ('base_url = "http://localhost:8000/v1"\nstore = true',
     ModelSpec(name="gpt-6.1-sol", base_url="http://localhost:8000/v1", store=True)),
    ('provider = "azure_openai"\nazure_endpoint = "https://x"\napi_version = "2024-10-21"',
     ModelSpec(name="gpt-6.1-sol", provider="azure_openai", azure_endpoint="https://x",
               api_version="2024-10-21")),
    ('provider = "factory"\nclient_factory = "mypkg.clients:make_client"',
     ModelSpec(name="gpt-6.1-sol", provider="factory",
               client_factory="mypkg.clients:make_client")),
], ids=["openai", "azure", "factory"])
def test_provider_valid(tmp_path, model, expected):
    assert load_profile(write_profile(tmp_path, _toml(model=model))).model == expected


def _forbid_reading(monkeypatch, target: Path) -> None:
    target = target.resolve()
    for name in ("read_text", "read_bytes"):
        real = getattr(Path, name)

        def guarded(self, *a, _real=real, **k):
            if Path(self).resolve() == target:
                raise AssertionError(f"read outside the profile folder: {target}")
            return _real(self, *a, **k)

        monkeypatch.setattr(Path, name, guarded)


@pytest.mark.parametrize("case", ["parent", "absolute", "symlink-default", "symlink-named"])
def test_path_escape(tmp_path, monkeypatch, case):
    outside = tmp_path / "out.md"
    outside.write_text("secret", encoding="utf-8")
    agent = {"parent": 'instructions = "../out.md"',
             "absolute": f'instructions = "{outside}"',
             "symlink-default": "",
             "symlink-named": 'instructions = "link.md"'}[case]
    folder = write_profile(tmp_path, _toml(agent=agent))
    if case == "symlink-default":
        (folder / "instructions.md").symlink_to(outside)
    if case == "symlink-named":
        (folder / "link.md").symlink_to(outside)
    _forbid_reading(monkeypatch, outside)
    with pytest.raises(ProfileError) as info:
        load_profile(folder)
    [problem] = _on(info.value, "agent.instructions")
    assert "outside the profile folder" in problem.message


def test_path_escape_to_etc_hosts(tmp_path, monkeypatch):
    _forbid_reading(monkeypatch, Path("/etc/hosts"))
    assert _on(_errors(tmp_path, _toml(agent='instructions = "/etc/hosts"')),
               "agent.instructions")


def test_absolute_path_inside_the_folder_is_allowed(tmp_path):
    folder = tmp_path / "profile"
    folder = write_profile(tmp_path, _toml(agent=f'instructions = "{folder / "p.md"}"'),
                           {"p.md": "Inside."})
    assert load_profile(folder).agent_instructions == "Inside."


def test_named_instructions_missing(tmp_path):
    [problem] = _on(_errors(tmp_path, _toml(agent='instructions = "prompt.md"')),
                    "agent.instructions")
    assert "prompt.md" in problem.message


@pytest.mark.parametrize(("agent", "files"), [
    ('instructions = "prompts"', {"prompts/a.md": "x"}),
    ('instructions = ""', {}),
], ids=["directory", "empty"])
def test_instructions_not_a_file(tmp_path, agent, files):
    assert _on(_errors(tmp_path, _toml(agent=agent), files), "agent.instructions")


@pytest.mark.parametrize("value", ["a\\u0000b.md", "a\\nb.md", "x" * 5000 + ".md"],
                         ids=["nul", "newline", "too-long"])
def test_instructions_unusable_path(tmp_path, value):
    [problem] = _on(_errors(tmp_path, _toml(agent=f'instructions = "{value}"')),
                    "agent.instructions")
    assert problem.file == "sheath.toml"


def test_instructions_not_utf8(tmp_path):
    folder = write_profile(tmp_path, _toml())
    (folder / "instructions.md").write_bytes(b"\xff\xfe bad")
    with pytest.raises(ProfileError) as info:
        load_profile(folder)
    [problem] = info.value.problems
    assert problem.file == "instructions.md"
    assert "UTF-8" in problem.message


def test_unknown_bundle(tmp_path):
    [problem] = _on(_errors(tmp_path, _toml(agent='bundles = ["code", "shell"]')),
                    "agent.bundles")
    assert "shell" in problem.message
    for name in ("code", "files", "web", "deliver"):
        assert name in problem.fix


def test_notices(tmp_path):
    folder = write_profile(tmp_path, _toml(extra="""
[sandbox]
backend = "local"
network = true
[fetch]
allow_private_hosts = ["10.0.0.5"]
"""), {"skills/x.md": "later"})
    p = load_profile(folder)
    assert [(n.file, n.key) for n in p.notices] == [
        ("sheath.toml", "sandbox.backend"),
        ("sheath.toml", "sandbox.network"),
        ("sheath.toml", "fetch.allow_private_hosts"),
        ("skills/", ""),
    ]
    assert "without isolation" in p.notices[0].message
    assert "10.0.0.5" in p.notices[2].message
    assert "reserved; not loaded by this version" in p.notices[3].message
    assert p.config.sandbox.network is True


def test_no_notice_for_safe_values(tmp_path):
    folder = write_profile(tmp_path, _toml(extra="""
[sandbox]
backend = "container"
network = false
[fetch]
allow_private_hosts = []
"""))
    assert load_profile(folder).notices == ()


def test_toml_syntax_error(tmp_path):
    err = _errors(tmp_path, "format = 1\n[agent\n")
    [problem] = err.problems
    assert problem.file == "sheath.toml"
    assert problem.key == ""
    assert "line 2" in problem.message


def test_sheath_toml_not_utf8(tmp_path):
    folder = write_profile(tmp_path, "")
    (folder / "sheath.toml").write_bytes(b'format = 1\nname = "\xff"\n')
    with pytest.raises(ProfileError) as info:
        load_profile(folder)
    [problem] = info.value.problems
    assert "UTF-8" in problem.message


def test_missing_sheath_toml(tmp_path):
    (tmp_path / "empty").mkdir()
    with pytest.raises(ProfileError) as info:
        load_profile(tmp_path / "empty")
    [problem] = info.value.problems
    assert problem.file == "sheath.toml"
    assert "sheath init" in problem.fix


def test_folder_missing(tmp_path):
    with pytest.raises(ProfileError) as info:
        load_profile(tmp_path / "nope")
    [problem] = info.value.problems
    assert "not a folder" in problem.message


def test_sheath_toml_symlink_outside_is_never_read(tmp_path, monkeypatch):
    outside = tmp_path / "elsewhere.toml"
    outside.write_text(_toml(), encoding="utf-8")
    folder = tmp_path / "profile"
    folder.mkdir()
    (folder / "sheath.toml").symlink_to(outside)
    _forbid_reading(monkeypatch, outside)
    with pytest.raises(ProfileError) as info:
        load_profile(folder)
    [problem] = info.value.problems
    assert "outside the profile folder" in problem.message


def test_problem_str():
    problem = Problem("sheath.toml", "sandbox.netwrok", "unknown key.", 'did you mean "network"?')
    assert str(problem) == 'sheath.toml: sandbox.netwrok: unknown key. Fix: did you mean "network"?'


def test_profile_error_is_a_value_error():
    problems = (Problem("sheath.toml", "a", "one.", "x"), Problem("sheath.toml", "b", "two.", "y"))
    err = ProfileError(problems)
    assert isinstance(err, ValueError)
    assert err.problems == problems
    assert str(err) == "\n".join(str(p) for p in problems)


def test_profile_is_frozen(tmp_path):
    p = load_profile(write_profile(tmp_path, _toml()))
    with pytest.raises(AttributeError):
        p.name = "b"
