"""The JSON Schema generated from the key table agrees with the loader."""

from __future__ import annotations

import json
import textwrap
import tomllib

import jsonschema
import pytest

from sheath.profile_roles import ROLE_DOCUMENT
from sheath.profile_schema import profile_schema, role_schema
from sheath.profile_tables import Choice, MapOf, Table
from sheath.profiles import PROFILE_DOCUMENT, ProfileError, load_profile

from profile_helpers import write_profile

BASE = """
    format = 1
    [agent]
    name = "a"
    [model]
    name = "m"
"""


def _validator(schema):
    return jsonschema.Draft202012Validator(schema)


def _accepts(schema, text: str) -> bool:
    return _validator(schema).is_valid(tomllib.loads(textwrap.dedent(text)))


def test_schema_is_valid_draft_2020_12():
    for schema in (profile_schema(), role_schema()):
        jsonschema.Draft202012Validator.check_schema(schema)
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"


VALID = [
    BASE,
    BASE + '[limits]\nspill_threshold_bytes = 100\nsubagent_task_timeout_s = 5\n',
    BASE + '[sandbox]\nbackend = "local"\npip_packages = ["x"]\nmax_cpus = 1\n',
    BASE + '[sandbox]\ncontainer_runtime = "podman"\n',
    BASE + '[sandbox]\ncontainer_runtime = "docker"\n',
    BASE + '[fetch]\nmax_bytes = 5\nallowed_schemes = ["https"]\n',
    BASE + '[search]\nmax_results = 3\n[documents]\nocr = true\n[behaviors]\nplan = true\n',
    BASE + '[spawn]\nmodels = ["m"]\nmax_depth = 2\n',
    BASE + '[tools]\npython = ["sheath.testing:text"]\n',
    BASE + '[instructions.override.core]\nappend = "x"\n[tool_descriptions]\nfetch_url = "d"\n',
    BASE + '[mcp.local]\ncommand = "srv"\nargs = ["a"]\nenv = { A = "x", B = { env = "B" } }\n',
    BASE + '[mcp.remote]\nurl = "https://h/mcp"\nheaders = { Authorization = { env = "T" } }\n'
           'allowed_tools = ["t"]\nrequest_timeout = 5\n',
    BASE + '[screen]\nenabled = true\non_flag = "withhold"\non_error = "pass"\ntimeout_s = 2\n'
           'scan_whole_bytes = 5\ntrust_inputs = true\njudge_model = "small"\n',
    BASE + '[screen]\nclassifier = "json:loads"\n[tools]\ntrusted = ["q"]\n'
           '[tools.trust_rules]\n"a.b" = "json:loads"\n[mcp.s]\ncommand = "x"\n'
           'trusted_tools = ["t"]\n[mcp.s.trust_rules]\nu = "json:loads"\n',
    """
    format = 1
    [agent]
    name = "a"
    bundles = ["code", "files"]
    instructions = "x.md"
    [model]
    name = "m"
    provider = "openai"
    base_url = "https://h/v1"
    api_key = { env = "KEY" }
    store = true
    """,
]

INVALID = [
    BASE.replace("format = 1", "format = 2"),
    BASE.replace("format = 1\n", ""),
    BASE.replace('name = "m"', ""),
    BASE.replace('name = "a"', "").replace("[agent]", "[agent]\nx = 1"),
    BASE.replace('name = "m"', 'name = "m"\nprovider = "nope"'),
    BASE + "[unknown]\nx = 1\n",
    BASE + "[model2]\nx = 1\n",
    BASE.replace('name = "m"', 'name = "m"\nbogus = 1'),
    BASE.replace('name = "a"', 'name = "a"\nbundles = []'),
    BASE.replace('name = "a"', 'name = "a"\nbundles = ["nope"]'),
    BASE.replace('name = "a"', "name = 3"),
    BASE + '[limits]\nspill_threshold_bytes = "big"\n',
    BASE + "[limits]\nnope = 1\n",
    BASE + "[limits]\nspill_threshold_bytes = true\n",
    BASE + '[sandbox]\nbackend = "vm"\n',
    BASE + '[sandbox]\ncontainer_runtime = "/bin/sh"\n',
    BASE + '[sandbox]\ncontainer_runtime = "nerdctl"\n',
    BASE + "[sandbox]\nnope = 1\n",
    BASE + '[fetch]\nmax_bytes = "x"\n',
    BASE + "[fetch]\nnope = 1\n",
    BASE + "[search]\nmax_results = []\n",
    BASE + '[search]\napi_key = "k"\n',
    BASE + '[documents]\nocr = "yes"\n',
    BASE + "[documents]\nnope = 1\n",
    BASE + "[behaviors]\nplan = 1\n",
    BASE + "[behaviors]\nnope = true\n",
    BASE + "[spawn]\nmax_depth = 2\n",
    BASE + '[spawn]\nmodels = "m"\n',
    BASE + '[tools]\npython = ["nocolon"]\n',
    BASE + "[tools]\nnope = 1\n",
    BASE + '[instructions.override.core]\nreplace = 5\n',
    BASE + "[instructions.override.core]\nnope = 'x'\n",
    BASE + "[tool_descriptions]\nfetch_url = 5\n",
    BASE + '[mcp."bad name"]\ncommand = "x"\n',
    BASE + "[mcp.s]\nnope = 1\n",
    BASE + '[mcp.s]\ncommand = "x"\nenv = { A = { name = "X" } }\n',
    BASE + '[mcp.s]\nurl = "http://h"\nheaders = { A = { env = "X", extra = "y" } }\n',
    BASE + '[mcp.s]\ncommand = "x"\nallowed_tools = []\n',
    BASE + '[screen]\non_flag = "ignore"\n',
    BASE + '[screen]\njudge_model = " "\n',
    BASE + '[screen]\ntrusted_tools = ["q"]\n',
    BASE + '[tools]\ntrusted = ["q*"]\n',
    BASE + '[tools.trust_rules]\n"q*" = "json:loads"\n',
    BASE + '[tools.trust_rules]\nq = "nocolon"\n',
    BASE + '[mcp.s]\ncommand = "x"\ntrusted_tools = "t"\n',
    BASE.replace('name = "m"', 'name = "m"\napi_key = { name = "X" }'),
    BASE.replace('name = "m"', 'name = "m"\napi_key = "literal"'),
    BASE.replace('name = "m"', 'name = "m"\nclient_factory = "nocolon"'),
]


@pytest.mark.parametrize("text", VALID)
def test_valid_profiles_agree(tmp_path, text):
    load_profile(write_profile(tmp_path, text, {"x.md": "domain"}))
    assert _accepts(profile_schema(), text)


@pytest.mark.parametrize("text", INVALID)
def test_invalid_profiles_agree(tmp_path, text):
    with pytest.raises(ProfileError):
        load_profile(write_profile(tmp_path, text))
    assert not _accepts(profile_schema(), text)


ROLE_VALID = [
    'description = "d"\n',
    'description = "d"\nbundles = ["code"]\nmodel = "m"\nmax_round_trips = 3\ncan_spawn = true\n'
    'message_to = ["other"]\nwrite_to = ["out"]\n[behaviors]\nverify = true\n'
    '[tools]\npython = ["sheath.testing:text"]\n[mcp.s]\ncommand = "x"\n',
]
ROLE_INVALID = [
    "",
    'description = 3\n',
    'description = "d"\nnope = 1\n',
    'description = "d"\nbundles = []\n',
    'description = "d"\nmessage_to = ["bad name"]\n',
    'description = "d"\nmax_round_trips = "x"\n',
    'description = "d"\n[mcp.s]\nenv = { A = { name = "X" } }\n',
]


def _role_profile(tmp_path, role: str):
    return load_profile(write_profile(
        tmp_path, BASE + "[spawn]\nmodels = ['m']\n", {"agents/r.toml": role, "agents/other.toml":
                                                       'description = "o"\n'}))


@pytest.mark.parametrize("text", ROLE_VALID)
def test_role_schema_agrees_valid(tmp_path, text):
    _role_profile(tmp_path, text)
    assert _accepts(role_schema(), text)


@pytest.mark.parametrize("text", ROLE_INVALID)
def test_role_schema_agrees_invalid(tmp_path, text):
    with pytest.raises(ProfileError):
        _role_profile(tmp_path, text)
    assert not _accepts(role_schema(), text)


def _table_paths(table: Table, prefix=()) -> set[tuple[str, ...]]:
    out = set()
    for name, key in table.keys.items():
        out.add(prefix + (name,))
        out |= _form_paths(key.type, prefix + (name,))
    return out


def _form_paths(form, prefix) -> set[tuple[str, ...]]:
    if isinstance(form, Table):
        return _table_paths(form, prefix)
    if isinstance(form, MapOf):
        return _form_paths(form.value.type, prefix + ("*",))
    if isinstance(form, Choice):
        return set().union(*(_form_paths(f, prefix) for f in form.forms))
    return set()


def _schema_paths(schema: dict, prefix=()) -> set[tuple[str, ...]]:
    out = set()
    for option in schema.get("anyOf", ()):
        out |= _schema_paths(option, prefix)
    for name, sub in schema.get("properties", {}).items():
        out.add(prefix + (name,))
        out |= _schema_paths(sub, prefix + (name,))
    for sub in schema.get("patternProperties", {}).values():
        out |= _schema_paths(sub, prefix + ("*",))
    return out


@pytest.mark.parametrize("document, schema", [(PROFILE_DOCUMENT, profile_schema),
                                              (ROLE_DOCUMENT, role_schema)])
def test_every_loader_key_in_schema(document, schema):
    paths = _table_paths(document)
    assert len(paths) > 40 or document is ROLE_DOCUMENT
    assert _schema_paths(schema()) == paths


def _walk_properties(schema: dict, path=()):
    for option in schema.get("anyOf", ()):
        yield from _walk_properties(option, path)
    for name, sub in schema.get("properties", {}).items():
        yield path + (name,), sub
        yield from _walk_properties(sub, path + (name,))
    for sub in schema.get("patternProperties", {}).values():
        yield from _walk_properties(sub, path + ("*",))


@pytest.mark.parametrize("schema", [profile_schema, role_schema])
def test_every_property_has_a_description(schema):
    missing = [".".join(p) for p, sub in _walk_properties(schema())
               if not sub.get("description")]
    assert missing == []


@pytest.mark.parametrize("schema", [profile_schema, role_schema])
def test_every_object_is_closed(schema):
    def objects(node):
        if isinstance(node, dict):
            if node.get("type") == "object":
                yield node
            for v in node.values():
                yield from objects(v)
        elif isinstance(node, list):
            for v in node:
                yield from objects(v)
    found = list(objects(schema()))
    assert found and all(o["additionalProperties"] is False for o in found)


def test_top_level_description_states_it_is_a_subset():
    for schema in (profile_schema(), role_schema()):
        text = schema["description"]
        assert "subset" in text and "numeric bounds" in text and "path confinement" in text
    assert "subset" in (profile_schema.__doc__ or "")


def test_required_and_enums():
    schema = profile_schema()
    assert schema["required"] == ["format", "agent", "model"]
    assert schema["properties"]["model"]["properties"]["provider"]["enum"] == [
        "openai", "azure_openai", "factory"]
    assert schema["properties"]["agent"]["properties"]["bundles"]["items"]["enum"]
    assert "^(?:" in next(iter(schema["properties"]["mcp"]["patternProperties"]))


def test_schema_is_json_serializable():
    import json
    json.dumps(profile_schema())
    json.dumps(role_schema())


def test_jsonschema_not_imported_by_sheath():
    import subprocess
    import sys
    code = "import sys, sheath.profile_schema; print('jsonschema' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.stdout.strip() == "False"


def test_schemas_are_deterministic_and_independent():
    import json
    for fn in (profile_schema, role_schema):
        assert fn() == fn()
        assert json.dumps(fn()) == json.dumps(fn())
        first = fn()
        first["title"] = "mutated"
        first.setdefault("properties", {}).clear()
        assert fn() != first
        assert fn()["properties"]


def test_field_docs_name_real_config_fields():
    import dataclasses

    from sheath import profile_schema as module
    from sheath.behaviors import Behaviors
    from sheath.config import (DocumentConfig, FetchConfig, SandboxConfig, ScreenConfig,
                               SearchConfig, SheathConfig)
    from sheath.profiles import ModelSpec
    from sheath.subagents import SpawnPolicy

    classes = {c.__name__: c for c in (
        Behaviors, DocumentConfig, FetchConfig, ModelSpec, SandboxConfig, ScreenConfig,
        SearchConfig, SheathConfig, SpawnPolicy)}
    for key in module._FIELD_DOCS:
        cls, _, name = key.partition(".")
        assert cls in classes, key
        assert name in {f.name for f in dataclasses.fields(classes[cls])}, key


def _docs(form) -> list[str]:
    """Every doc string in a key-table form, whether or not the schema shows it."""
    from sheath.profile_tables import Key
    if isinstance(form, Key):
        return [form.doc, *_docs(form.type)]
    if isinstance(form, Table):
        return [form.doc, *(d for k in form.keys.values() for d in _docs(k))]
    if isinstance(form, MapOf):
        return [form.doc, *_docs(form.value)]
    if isinstance(form, Choice):
        return [d for f in form.forms for d in _docs(f)]
    return []


def test_docs_name_only_real_commands():
    """A ``sheath <command>`` in a key's doc names a real subcommand (docs can reach the
    generated sheath.schema.json)."""
    import re

    from sheath.cli import SUBCOMMANDS

    text = json.dumps([profile_schema(), role_schema(),
                       _docs(PROFILE_DOCUMENT), _docs(ROLE_DOCUMENT)])
    named = set(re.findall(r"`sheath ([a-z][a-z-]*)", text))
    assert named <= set(SUBCOMMANDS), named - set(SUBCOMMANDS)


CASE_VALID = [
    'task = "t"\n[[check]]\nanswer_contains = "x"\n',
    'task = "t"\ninputs = ["a.csv"]\ntimeout_s = 5\n[[check]]\nhandle_kind = "json"\n'
    '[[check]]\ntool_called = "run_python"\n',
]
CASE_INVALID = [
    "",
    'task = "t"\n',
    'task = "t"\n[[check]]\nnope = "x"\n',
    'task = "t"\n[[check]]\n',
    'task = "t"\n[[check]]\nanswer_contains = "x"\ntool_called = "y"\n',
    'task = ""\n[[check]]\nanswer_contains = "x"\n',
    'task = "t"\nextra = 1\n[[check]]\nanswer_contains = "x"\n',
    'task = "t"\n[[check]]\nhandle_kind = "xml"\n',
    'task = "t"\ntimeout_s = "x"\n[[check]]\nanswer_contains = "x"\n',
]


def _case_loads(tmp_path, text: str):
    from sheath.profile_tests import load_cases
    root = write_profile(tmp_path, BASE, {"tests/c.toml": text, "a.csv": "x"})
    return load_cases(root)


@pytest.mark.parametrize("text", CASE_VALID)
def test_case_schema_agrees_valid(tmp_path, text):
    from sheath.profile_schema import case_schema
    _case_loads(tmp_path, text)
    assert _accepts(case_schema(), text)


@pytest.mark.parametrize("text", CASE_INVALID)
def test_case_schema_agrees_invalid(tmp_path, text):
    from sheath.profile_schema import case_schema
    with pytest.raises(ProfileError):
        _case_loads(tmp_path, text)
    assert not _accepts(case_schema(), text)


def test_case_schema_is_valid_and_documented():
    from sheath.profile_schema import case_schema
    schema = case_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    assert set(schema["properties"]) == {"task", "inputs", "timeout_s", "check"}
    assert set(schema["properties"]["check"]["items"]["properties"]) == {
        "answer_contains", "answer_not_contains", "answer_matches", "tool_called",
        "tool_not_called", "file_exists", "handle_kind"}
    assert all(sub.get("description") for sub in schema["properties"].values())


def test_transcript_is_an_agent_setting():
    schema = profile_schema()
    agent, limits = (schema["properties"][t]["properties"] for t in ("agent", "limits"))
    assert agent["transcript"]["enum"] == ["full", "metadata", "off"]
    assert agent["transcript"]["default"] == "full" and agent["transcript"]["description"]
    assert "transcript" not in limits
    assert _accepts(schema, BASE.replace('name = "a"', 'name = "a"\n    transcript = "off"'))
    assert not _accepts(schema, BASE.replace('name = "a"', 'name = "a"\n    transcript = "loud"'))
