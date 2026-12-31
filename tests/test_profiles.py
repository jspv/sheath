"""The profile loader core: format, sections, types, paths, errors and notices."""

from __future__ import annotations

from dataclasses import fields
from pathlib import Path

import pytest
from profile_helpers import write_profile

from sheath.behaviors import Behaviors
from sheath.config import (DocumentConfig, FetchConfig, SandboxConfig, SearchConfig,
                           SheathConfig)
from sheath.profiles import (EnvRef, PROFILE_DOCUMENT, PROFILE_TABLES, Choice, Key, MapOf,
                             ModelSpec, Problem, ProfileError, Table, check_document,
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
    (_toml(extra="[sandbox]\npip_packages = [1]"), "sandbox.pip_packages[0]"),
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
     {"model", "root_dir", "allow_importable_root", "cleanup", "sandbox", "fetch", "search",
      "documents", "screen", "transcript"}),
    ("sandbox", SandboxConfig, set()),
    ("fetch", FetchConfig, set()),
    ("search", SearchConfig, {"api_key"}),
    ("documents", DocumentConfig, set()),
    ("spawn", SpawnPolicy, set()),
    ("behaviors", Behaviors, set()),
])
def test_config_tables_follow_the_dataclasses(table, cls, excluded):
    assert set(PROFILE_TABLES[table].keys) == {f.name for f in fields(cls)} - excluded


@pytest.mark.parametrize("key", ["model", "root_dir", "allow_importable_root", "cleanup",
                                 "sandbox"])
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
    ('base_url = "http://localhost:8000/v1"\nstore = true\napi_key = { env = "LOCAL_KEY" }',
     ModelSpec(name="gpt-6.1-sol", base_url="http://localhost:8000/v1", store=True,
               api_key=EnvRef("LOCAL_KEY"))),
    ('provider = "azure_openai"\nazure_endpoint = "https://x"\napi_version = "2024-10-21"\n'
     'api_key = { env = "AZ_KEY" }',
     ModelSpec(name="gpt-6.1-sol", provider="azure_openai", azure_endpoint="https://x",
               api_version="2024-10-21", api_key=EnvRef("AZ_KEY"))),
    ('api_key = { env = "MY_OPENAI_KEY" }',
     ModelSpec(name="gpt-6.1-sol", api_key=EnvRef("MY_OPENAI_KEY"))),
    ('provider = "factory"\nclient_factory = "mypkg.clients:make_client"',
     ModelSpec(name="gpt-6.1-sol", provider="factory",
               client_factory="mypkg.clients:make_client")),
], ids=["openai", "azure", "factory", "openai-own-key"])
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
                    "agent.bundles[1]")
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


def test_problem_str_without_key():
    problem = Problem("sheath.toml", "", "is not valid TOML.", "correct the syntax.")
    assert str(problem) == "sheath.toml: is not valid TOML. Fix: correct the syntax."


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


def test_empty_bundles_rejected(tmp_path):
    [problem] = _on(_errors(tmp_path, _toml(agent="bundles = []")), "agent.bundles")
    assert problem.fix == "omit the key for the default, or list the bundles you want."


@pytest.mark.parametrize("value", ["inf", "-inf", "nan", "+inf"])
def test_non_finite_float_rejected(tmp_path, value):
    [problem] = _on(_errors(tmp_path, _toml(extra=f"[sandbox]\ntimeout_s = {value}")),
                    "sandbox.timeout_s")
    assert "finite" in problem.message


@pytest.mark.parametrize("key", ["model", "sandbox"])
def test_table_name_in_wrong_table(tmp_path, key):
    [problem] = _on(_errors(tmp_path, _toml(extra=f"[limits]\n{key} = 1")), f"limits.{key}")
    assert f'"{key}" is a table: put it under [{key}]' in problem.fix
    assert "top level" not in problem.fix


def test_top_level_is_table_driven():
    """The top level is checked like any table: every key of PROFILE_DOCUMENT is accepted."""
    assert set(PROFILE_DOCUMENT.keys) == {"format", "tool_descriptions", "mcp", *PROFILE_TABLES}
    doc = {"format": 1, "agent": {"name": "a"}, "model": {"name": "m"}}
    values, problems = check_document(doc, PROFILE_DOCUMENT, file="sheath.toml")
    assert problems == []
    assert values["format"] == 1


# --- the table forms, on a small test-only document --------------------------------------

_REF = Table(keys={"env": Key(str, required=True)})
_SERVER = Table(keys={
    "command": Key(str),
    "args": Key(tuple[str, ...]),
    "env": Key(MapOf(Key(Choice((str, _REF))))),
})
_ROLE = Table(keys={
    "description": Key(str, required=True),
    "refs": Key(tuple[str, ...], pattern=r"[a-z]+:[a-z]+", pattern_hint='a "mod:attr" reference'),
    "level": Key(str, pattern=r"[a-z]+", pattern_hint="lower-case letters"),
    "behaviors": Key(Table(keys={"plan": Key(bool)})),
    "mcp": Key(MapOf(Key(_SERVER), name_pattern=r"[A-Za-z][A-Za-z0-9_-]{0,63}",
                     name_hint="a letter, then letters, digits, _ or -")),
})


def _check(doc, root=_ROLE, file="agents/x.toml"):
    return check_document(doc, root, file=file)


def test_forms_accept_a_valid_document():
    values, problems = _check({
        "description": "d", "refs": ["a:b"], "level": "x", "behaviors": {"plan": True},
        "mcp": {"db": {"command": "uv", "args": ["run"],
                       "env": {"REGION": "eu", "TOKEN": {"env": "DB_TOKEN"}}}},
    })
    assert problems == []
    assert values["refs"] == ("a:b",)
    assert values["mcp"]["db"]["args"] == ("run",)
    assert values["mcp"]["db"]["env"] == {"REGION": "eu", "TOKEN": {"env": "DB_TOKEN"}}


def test_problems_name_the_given_file():
    _, problems = _check({"descripton": "d"})
    assert {p.file for p in problems} == {"agents/x.toml"}
    assert {p.key for p in problems} == {"descripton", "description"}
    [typo] = [p for p in problems if p.key == "descripton"]
    assert 'did you mean "description"?' in typo.fix


def test_pattern_applies_per_array_item():
    _, problems = _check({"description": "d", "refs": ["a:b", "nope", "c:d"]})
    [problem] = problems
    assert problem.key == "refs[1]"
    assert "item" not in problem.message
    assert "mod:attr" in problem.fix


def test_pattern_applies_to_a_string():
    [problem] = _check({"description": "d", "level": "UP"})[1]
    assert problem.key == "level"


@pytest.mark.parametrize(("mcp", "key"), [
    ({"bad name": {"command": "x"}}, 'mcp."bad name"'),
    ({"9x": {"command": "x"}}, "mcp.9x"),
    ({"db": {"comand": "x"}}, "mcp.db.comand"),
    ({"db": "x"}, "mcp.db"),
    ({"db": {"env": {"A": 3}}}, "mcp.db.env.A"),
    ({"db": {"env": {"A": {"name": "X"}}}}, ["mcp.db.env.A.name", "mcp.db.env.A.env"]),
    ({"db": {"env": {"A": {}}}}, "mcp.db.env.A.env"),
    ({"db": {"env": "x"}}, "mcp.db.env"),
], ids=["space-in-name", "leading-digit", "typo", "not-a-table", "env-int", "env-ref-key",
        "env-ref-missing", "env-not-a-table"])
def test_named_and_inline_table_errors(mcp, key):
    _, problems = _check({"description": "d", "mcp": mcp})
    assert [p.key for p in problems] == (key if isinstance(key, list) else [key])


def test_named_table_typo_suggests_its_own_key():
    [problem] = _check({"description": "d", "mcp": {"db": {"comand": "x"}}})[1]
    assert 'did you mean "command"?' in problem.fix


def test_inline_table_values_never_echoed():
    secret = "sk-live-abcdef0123456789"
    _, problems = _check({"description": "d",
                          "mcp": {"db": {"env": {"A": [secret], "B": {"env": 3},
                                                 "C": {"x": secret}}}}})
    assert problems
    assert all(secret not in str(p) for p in problems)


def test_inline_table_suggests_only_its_own_keys():
    """``plan`` is a key of [behaviors], but an inline { env = ... } table is not a place to
    move it: the fix only lists the inline table's own keys."""
    [problem] = _check({"description": "d", "mcp": {"db": {"env": {"A": {"env": "X",
                                                                          "plan": 1}}}}})[1]
    assert problem.key == "mcp.db.env.A.plan"
    assert problem.fix == "remove it. Known keys: env."


def test_named_table_in_the_set_gets_cross_table_suggestions():
    [problem] = _check({"description": "d", "mcp": {"db": {"plan": True}}})[1]
    assert '"plan" belongs in [behaviors]' in problem.fix
    assert "in [mcp.<name>]" in problem.fix


def test_named_table_with_a_problem_is_dropped_whole():
    root = Table(keys={"items": Key(MapOf(Key(Table(keys={"a": Key(str), "b": Key(str)}))))})
    values, problems = check_document(
        {"items": {"good": {"a": "x"}, "bad": {"a": "x", "b": 3}}}, root, file="f.toml")
    assert values == {"items": {"good": {"a": "x"}}}
    assert [p.key for p in problems] == ["items.bad.b"]


# --- the model endpoint and its key ----------------------------------------------------------

SENTINEL = "sk-SENTINEL-0123456789abcdef0123456789"


@pytest.mark.parametrize(("model", "key"), [
    ('base_url = "https://api.example.com/v1"', "model.api_key"),
    ('provider = "azure_openai"\nazure_endpoint = "https://x.openai.azure.com"', "model.api_key"),
    ('provider = "azure_openai"\napi_key = { env = "AZ_KEY" }', "model.azure_endpoint"),
    (f'api_key = "{SENTINEL}"', "model.api_key"),
    (f'base_url = "https://api.example.com/v1"\napi_key = "{SENTINEL}"', "model.api_key"),
    ('provider = "factory"\nclient_factory = "json:loads"\napi_key = { env = "K" }',
     "model.api_key"),
    ('base_url = "ftp://api.example.com/v1"\napi_key = { env = "K" }', "model.base_url"),
    ('base_url = "http://[::1"\napi_key = { env = "K" }', "model.base_url"),
], ids=["base-url-without-key", "azure-without-key", "azure-without-endpoint", "literal-key",
        "literal-key-with-base-url", "key-with-factory", "base-url-scheme", "base-url-malformed"])
def test_endpoint_rules(tmp_path, model, key):
    err = _errors(tmp_path, _toml(model=model))
    assert len(_on(err, key)) == 1
    assert SENTINEL not in str(err) and "[::1" not in str(err)


def _endpoint_notices(tmp_path, model: str) -> list[Problem]:
    p = load_profile(write_profile(tmp_path, _toml(model=model)))
    return [n for n in p.notices if n.key in ("model.base_url", "model.azure_endpoint")]


def test_endpoint_notice_names_the_host_only(tmp_path):
    credential, notice = _endpoint_notices(
        tmp_path, 'base_url = "https://u:pw@api.example.com:8443/v1'
                  '?token=abc"\napi_key = { env = "EX_KEY" }')
    assert credential.key == notice.key == "model.base_url"
    assert "credential" in credential.message
    assert "the key in EX_KEY is sent to https://api.example.com" in notice.message
    for leaked in ("pw", "u:", "8443", "/v1", "token", "abc"):
        assert leaked not in str(notice) and leaked not in str(credential)


def test_azure_endpoint_notice(tmp_path):
    (notice,) = _endpoint_notices(
        tmp_path, 'provider = "azure_openai"\nazure_endpoint = "https://res.openai.azure.com/"\n'
                  'api_key = { env = "AZ_KEY" }')
    assert notice.key == "model.azure_endpoint"
    assert "the key in AZ_KEY is sent to https://res.openai.azure.com" in notice.message


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_local_http_endpoint_is_not_unencrypted(tmp_path, host):
    notices = _endpoint_notices(tmp_path, f'base_url = "http://{host}:8000/v1"\n'
                                          'api_key = { env = "K" }')
    assert len(notices) == 1 and "unencrypted" not in str(notices[0])


def test_remote_http_endpoint_is_unencrypted(tmp_path):
    notices = _endpoint_notices(tmp_path, 'base_url = "http://gpu-box.lan:8000/v1"\n'
                                          'api_key = { env = "K" }')
    assert [n.key for n in notices] == ["model.base_url", "model.base_url"]
    assert "sent unencrypted" in notices[1].message and "gpu-box.lan" in notices[1].message


def test_default_endpoint_has_no_notice(tmp_path, monkeypatch):
    monkeypatch.setenv("K", "set")
    p = load_profile(write_profile(tmp_path, _toml(model='api_key = { env = "K" }')))
    assert [n for n in p.notices if n.key.startswith("model.")] == []


def _api_key_notices(tmp_path, model: str) -> list[Problem]:
    p = load_profile(write_profile(tmp_path, _toml(model=model)))
    return [n for n in p.notices if n.key == "model.api_key"]


@pytest.mark.parametrize("model", [
    'api_key = { env = "SHEATH_TEST_UNSET_KEY" }',
    'base_url = "https://api.example.com/v1"\napi_key = { env = "SHEATH_TEST_UNSET_KEY" }',
], ids=["default-endpoint", "base-url"])
def test_unset_api_key_variable_is_noticed(tmp_path, monkeypatch, model):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SHEATH_TEST_UNSET_KEY", raising=False)
    (notice,) = _api_key_notices(tmp_path, model)
    assert notice.file == "sheath.toml"
    assert notice.message == ("SHEATH_TEST_UNSET_KEY is not set in this environment; the model "
                              "client cannot be built.")
    assert notice.fix == "export SHEATH_TEST_UNSET_KEY, or add it to ./.env."


def test_api_key_variable_set_in_the_environment_is_not_noticed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("SHEATH_TEST_SET_KEY", "value")
    assert _api_key_notices(tmp_path, 'api_key = { env = "SHEATH_TEST_SET_KEY" }') == []


def test_api_key_variable_set_in_dotenv_is_not_noticed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SHEATH_TEST_DOTENV_KEY", raising=False)
    (tmp_path / ".env").write_text("SHEATH_TEST_DOTENV_KEY=value\n")
    assert _api_key_notices(tmp_path, 'api_key = { env = "SHEATH_TEST_DOTENV_KEY" }') == []


def test_api_key_is_in_the_model_table():
    assert "api_key" in PROFILE_TABLES["model"].keys


def test_malformed_api_key_table_is_a_problem_not_a_crash(tmp_path):
    folder = write_profile(tmp_path, """
        format = 1
        [agent]
        name = "a"
        [model]
        name = "m"
        api_key = { name = "X" }
        """)
    with pytest.raises(ProfileError) as exc:
        load_profile(folder)
    assert any(p.key == "model.api_key.name" for p in exc.value.problems)


@pytest.mark.parametrize("runtime", ["/bin/sh", "nerdctl", "/usr/local/bin/podman", ""])
def test_container_runtime_is_podman_or_docker(tmp_path, runtime):
    """Whatever executable this names runs every run_python call, so a profile may only pick
    one of the two runtimes sheath knows how to harden."""
    err = _errors(tmp_path, _toml(extra=f'[sandbox]\ncontainer_runtime = "{runtime}"\n'))
    [problem] = _on(err, "sandbox.container_runtime")
    assert '"podman"' in problem.fix and '"docker"' in problem.fix


@pytest.mark.parametrize("runtime", ["podman", "docker"])
def test_container_runtime_podman_or_docker_loads(tmp_path, runtime):
    p = load_profile(write_profile(
        tmp_path, _toml(extra=f'[sandbox]\ncontainer_runtime = "{runtime}"\n')))
    assert p.config.sandbox.container_runtime == runtime
    assert p.notices == ()


@pytest.mark.parametrize("url", ["https://user:pw0rd@models.example/v1",
                                 "https://models.example/v1?api_key=abc123"])
def test_model_base_url_credentials_are_noticed(tmp_path, url):
    p = load_profile(write_profile(tmp_path, _toml(
        model=f'base_url = "{url}"\napi_key = {{ env = "SHEATH_T_KEY" }}\n')))
    [notice] = [n for n in p.notices if n.key == "model.base_url" and "credential" in n.message]
    text = "\n".join(str(n) for n in p.notices)
    assert url not in text and "pw0rd" not in text and "abc123" not in text
    assert "api_key" in notice.fix


def test_model_azure_endpoint_credentials_are_noticed(tmp_path):
    p = load_profile(write_profile(tmp_path, _toml(
        model='provider = "azure_openai"\nazure_endpoint = "https://u:pw0rd@r.example/"\n'
              'api_key = { env = "SHEATH_T_KEY" }\n')))
    assert [n for n in p.notices if n.key == "model.azure_endpoint" and "credential" in n.message]
    assert "pw0rd" not in "\n".join(str(n) for n in p.notices)


def test_model_plain_base_url_has_no_credential_notice(tmp_path):
    p = load_profile(write_profile(tmp_path, _toml(
        model='base_url = "https://models.example/v1"\napi_key = { env = "SHEATH_T_KEY" }\n')))
    assert not [n for n in p.notices if "credential" in n.message]


def test_profile_docstring_says_it_is_shallowly_frozen():
    from sheath.profiles import Profile
    doc = " ".join(Profile.__doc__.split())
    assert "shallowly frozen" in doc and "SheathConfig" in doc and "dataclasses.replace" in doc


def test_varying_a_profiles_config_with_replace_leaves_it_untouched(tmp_path):
    import dataclasses

    from sheath import Sheath
    p = load_profile(write_profile(tmp_path, _toml()))
    before = p.config.spill_threshold_bytes
    varied = dataclasses.replace(p, config=dataclasses.replace(p.config,
                                                               spill_threshold_bytes=123))
    assert Sheath.from_profile(varied).config.spill_threshold_bytes == 123
    assert p.config.spill_threshold_bytes == before
    assert Sheath.from_profile(p).config.spill_threshold_bytes == before
