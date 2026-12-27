import tomllib

import pytest

from sheath.lock import (
    AgentLock,
    CodeLock,
    Lock,
    LockError,
    McpLock,
    ToolLock,
    lock_from_toml,
    lock_to_toml,
    read_lock,
    write_lock,
)


def _lock(reverse: bool = False) -> Lock:
    top_tools = [
        ToolLock("read_file", "builtin", "Read a file.\nSecond \"line\" \\ end", None),
        ToolLock("stats", "host:tools.stats:stats", "Stats.", '{\n "type": "object"\n}'),
        ToolLock("query", "mcp:sales", "Query sales.", '{\n "a": 1\n}'),
    ]
    top_tools.sort(key=lambda t: t.name)
    checker_tools = [ToolLock("grep", "builtin", "Search.", None)]
    agents = [
        AgentLock("", {"core": "Core\ntext \"\"\"", "bundle.files": "Files"}, "System\ntext", tuple(top_tools), ()),
        AgentLock("checker", {"core": "C"}, None, tuple(checker_tools), ("out", "notes")),
    ]
    versions = {"sheath": "0.5.0", "python": "3.12.13", "agent-framework-core": "1.29.0"}
    config = {
        "agent.bundles": ["code", "files"],
        "behaviors.plan": True,
        "sandbox.network": False,
        "fetch.timeout": 2.5,
        "sandbox.memory_mb": 512,
        "model.name": "gpt-6.1-sol",
    }
    models = {"": "gpt-6.1-sol", "checker": "gpt-5-mini"}
    snaps = {"gpt-6.1-sol": "gpt-6.1-sol-2026-12-01"}
    mcp = [McpLock("sales", "sales-mcp", "1.3.0"), McpLock("alpha", None, None)]
    code = [CodeLock("tools/stats.py", "ab" * 32), CodeLock("a.py", "cd" * 32)]
    if reverse:
        agents.reverse()
        versions = dict(reversed(list(versions.items())))
        config = dict(reversed(list(config.items())))
        models = dict(reversed(list(models.items())))
        mcp.reverse()
        code.reverse()
        agents = [
            AgentLock(a.path, dict(reversed(list(a.fragments.items()))), a.instructions, a.tools, a.write_to)
            for a in agents
        ]
    return Lock("full", versions, config, models, snaps, tuple(agents), tuple(mcp), tuple(code))


def test_lock_round_trip():
    lock = _lock()
    text = lock_to_toml(lock)
    back = lock_from_toml(text)
    assert back.capture == "full"
    assert dict(back.versions) == dict(lock.versions)
    assert dict(back.config) == dict(lock.config)
    assert dict(back.models) == dict(lock.models)
    assert dict(back.snapshots) == dict(lock.snapshots)
    assert {a.path for a in back.agents} == {"", "checker"}
    by_path = {a.path: a for a in back.agents}
    assert by_path["checker"].instructions is None
    assert by_path["checker"].write_to == ("out", "notes")
    assert by_path[""].instructions == "System\ntext"
    assert by_path[""].fragments["core"] == 'Core\ntext """'
    assert {t.source for t in by_path[""].tools} == {"builtin", "host:tools.stats:stats", "mcp:sales"}
    assert {m.name for m in back.mcp} == {"sales", "alpha"}
    assert {m.name: (m.server, m.version) for m in back.mcp}["alpha"] == (None, None)
    # canonical form: parsing the text of the parsed lock gives equal data
    assert lock_from_toml(lock_to_toml(back)) == back
    assert lock_to_toml(back) == text


def test_lock_equality_is_value_based_after_round_trip():
    lock = lock_from_toml(lock_to_toml(_lock()))
    assert lock == lock_from_toml(lock_to_toml(_lock(reverse=True)))


def test_lock_text_is_sorted_and_stable():
    a = lock_to_toml(_lock())
    b = lock_to_toml(_lock(reverse=True))
    assert a == b
    lines = a.splitlines()
    assert lines[0].startswith("# sheath.lock: written by `sheath lock`")
    assert "sheath lock <dir>" in lines[0]
    assert lines[1] == "lock_format = 1"
    assert lines[2] == 'capture = "full"'
    assert a.index('path = ""') < a.index('path = "checker"')
    assert a.index('name = "alpha"') < a.index('name = "sales"')
    assert a.index('path = "a.py"') < a.index('path = "tools/stats.py"')
    assert a.index("agent-framework-core") < a.index("python =") < a.index("sheath =")
    assert tomllib.loads(a)["lock_format"] == 1


def test_snapshots_table_absent_when_empty():
    lock = _lock()
    lock = Lock(lock.capture, lock.versions, lock.config, lock.models, {}, lock.agents, (), ())
    text = lock_to_toml(lock)
    assert "snapshots" not in text
    assert lock_from_toml(text).snapshots == {}
    assert "[[mcp]]" not in text and "[[code]]" not in text


def test_role_named_snapshots_refused():
    lock = _lock()
    lock = Lock("static", lock.versions, lock.config, {"": "m", "snapshots": "m"}, {}, (), (), ())
    with pytest.raises(LockError, match="snapshots"):
        lock_to_toml(lock)


def test_unsupported_lock_format():
    with pytest.raises(LockError) as e:
        lock_from_toml("lock_format = 2\n")
    assert "1" in str(e.value) and "sheath lock <dir>" in str(e.value)


@pytest.mark.parametrize("text", ["lock_format = [", "capture = 'full'\n", 'lock_format = 1\ncapture = "weird"\n', "lock_format = 1\ncapture = \"full\"\n[[agent]]\npath = 3\n"])
def test_malformed_document(text):
    with pytest.raises(LockError):
        lock_from_toml(text)


def test_lock_error_is_value_error():
    assert issubclass(LockError, ValueError)


def test_read_lock_absent(tmp_path):
    assert read_lock(tmp_path) is None


def test_write_then_read(tmp_path):
    lock = lock_from_toml(lock_to_toml(_lock()))
    p = write_lock(tmp_path, lock)
    assert p == tmp_path / "sheath.lock"
    assert read_lock(tmp_path) == lock
    assert p.read_text(encoding="utf-8") == lock_to_toml(lock)
