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


def test_role_named_snapshots_round_trips():
    base = _lock()
    lock = Lock(
        "static", base.versions, base.config, {"": "m", "snapshots": "m2"},
        {"m": "m-2026"}, (), (), (),
    )
    back = lock_from_toml(lock_to_toml(lock))
    assert back.models == {"": "m", "snapshots": "m2"}
    assert back.snapshots == {"m": "m-2026"}
    assert "\n[snapshots]\n" in lock_to_toml(lock)


def test_tuple_config_round_trips():
    base = _lock()
    lock = Lock("static", base.versions, {"a": ("x", "y"), "b": {"c": (1,)}}, {}, {}, (), (), ())
    assert lock.config["a"] == ["x", "y"]
    assert lock_from_toml(lock_to_toml(lock)) == lock


def test_write_lock_leaves_no_temp_file(tmp_path):
    write_lock(tmp_path, _lock())
    write_lock(tmp_path, _lock())
    assert [p.name for p in tmp_path.iterdir()] == ["sheath.lock"]


@pytest.mark.skipif(not hasattr(__import__("os"), "fchmod"), reason="POSIX file modes")
@pytest.mark.parametrize("umask", [0o022, 0o077, 0o002])
def test_write_lock_gets_the_umask_default_mode(tmp_path, umask):
    import os as _os
    import stat

    old = _os.umask(umask)
    try:
        p = write_lock(tmp_path, _lock())
    finally:
        _os.umask(old)
    assert stat.S_IMODE(p.stat().st_mode) == 0o666 & ~umask


def test_write_lock_failure_keeps_old_file(tmp_path, monkeypatch):
    write_lock(tmp_path, _lock())
    before = (tmp_path / "sheath.lock").read_text(encoding="utf-8")
    import os as _os
    monkeypatch.setattr(_os, "replace", lambda *a: (_ for _ in ()).throw(OSError("boom")))
    with pytest.raises(OSError):
        write_lock(tmp_path, _lock())
    assert (tmp_path / "sheath.lock").read_text(encoding="utf-8") == before
    assert [p.name for p in tmp_path.iterdir()] == ["sheath.lock"]


_H = 'lock_format = 1\ncapture = "full"\n'


@pytest.mark.parametrize(
    "body, names",
    [
        ("[agent]\npath = ''\n", "agent"),
        ("mcp = [1]\n", "mcp"),
        ("code = [{path = 1}]\n", "path"),
        ("code = [{path = 'a'}]\n", "sha256"),
        ("versions = 3\n", "versions"),
        ("config = 3\n", "config"),
        ("models = 3\n", "models"),
        ("snapshots = 3\n", "snapshots"),
        ("[[agent]]\npath = ''\nwrite_to = []\ntool = [1]\n", "tool"),
        ("[[agent]]\npath = ''\nwrite_to = []\nfragments = 5\n", "fragments"),
        ("[[agent]]\npath = ''\n", "write_to"),
        ("[[agent]]\nwrite_to = []\n", "path"),
        ("[[agent]]\npath = ''\nwrite_to = [1]\n", "write_to"),
        ("[[agent]]\npath = ''\nwrite_to = []\n[[agent.tool]]\nname = 'x'\n", "source"),
        ("[versions]\npython = 3\n", "versions"),
    ],
)
def test_structurally_wrong_documents_raise_lock_error(body, names):
    with pytest.raises(LockError) as e:
        lock_from_toml(_H + body)
    assert names in str(e.value)
    assert "sheath lock <dir>" in str(e.value)


def test_missing_capture():
    with pytest.raises(LockError, match="capture"):
        lock_from_toml("lock_format = 1\n")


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


def _fragment_lock(core: str) -> Lock:
    agent = AgentLock("", {"core": core, "bundle.files": "Files.\nSecond.", "input_trees": "T"},
                      None, (ToolLock("read_file", "builtin", "Read.", None),), ())
    return Lock("static", {"sheath": "0.5.0"}, {}, {"": "m"}, {}, (agent,), (), ())


def test_fragments_are_a_sub_table_of_multi_line_strings():
    out = lock_to_toml(_fragment_lock("One.\nTwo."))
    assert "[agent.fragments]" in out
    assert "fragments = {" not in out
    assert "core = '''\nOne.\nTwo.'''" in out         # a literal string: nothing to escape
    assert "input_trees = '''\nT'''" in out           # one-line fragments are multi-line too
    lines = out.splitlines()
    keys = [ln.split(" = ")[0] for ln in lines[lines.index("[agent.fragments]") + 1:]
            if " = " in ln and not ln.startswith(("name", "source", "description"))]
    assert keys[:3] == ['"bundle.files"', "core", "input_trees"]   # sorted
    assert lock_from_toml(out) == _fragment_lock("One.\nTwo.")


def test_a_fragment_edit_is_a_small_diff():
    import difflib

    body = "\n".join(f"Line {i} of the core fragment." for i in range(40))
    before = lock_to_toml(_fragment_lock(body))
    after = lock_to_toml(_fragment_lock(body.replace("Line 17 of", "Line 17 (edited) of")))
    changed = [ln for ln in difflib.unified_diff(before.splitlines(), after.splitlines(),
                                                 lineterm="", n=0)
               if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    assert 0 < len(changed) <= 2
    # A one-line fragment's edit touches its own line only, not its neighbours'.
    one = Lock("static", {}, {}, {}, {}, (AgentLock("", {"a": "Alpha.", "b": "Beta.",
                                                        "c": "Gamma."}, None, (), ()),), (), ())
    two = Lock("static", {}, {}, {}, {}, (AgentLock("", {"a": "Alpha.", "b": "Beta 2.",
                                                        "c": "Gamma."}, None, (), ()),), (), ())
    changed = [ln for ln in difflib.unified_diff(lock_to_toml(one).splitlines(),
                                                 lock_to_toml(two).splitlines(),
                                                 lineterm="", n=0)
               if ln[:1] in "+-" and not ln.startswith(("+++", "---"))]
    assert changed == ["-Beta.'''", "+Beta 2.'''"]


def test_an_empty_fragment_table_round_trips():
    agent = AgentLock("", {}, None, (), ())
    lock = Lock("static", {}, {}, {}, {}, (agent,), (), ())
    assert lock_from_toml(lock_to_toml(lock)) == lock


def test_write_lock_never_changes_the_process_umask(tmp_path, monkeypatch):
    """The umask is process-wide: setting it, even briefly, races other threads. The file is
    created with mode 0666 and the kernel applies the umask."""
    import os

    from sheath.lock import write_lock

    mask = os.umask(0o027)
    os.umask(mask)

    def no_umask(*args):
        raise AssertionError("write_lock set the umask")

    monkeypatch.setattr(os, "umask", no_umask)
    path = write_lock(tmp_path, _lock())
    assert path.stat().st_mode & 0o777 == 0o666 & ~mask
    assert not [p for p in tmp_path.iterdir() if p.name != "sheath.lock"]
