import subprocess

import pytest

from sheath import workspace
from sheath.config import SandboxConfig
from sheath.procio import BoundedRun
from sheath.sandbox import _RUNTIME_DIR, _RunContext
from sheath.sandbox_container import ContainerSandbox


def _ctx(tmp_path, config, publish_enabled=False, writable=None):
    return _RunContext(
        script_rel=".scripts/inline_x.py", argv=["EU", "2025"], root=tmp_path,
        run_dir=tmp_path / ".sheath" / "runs" / "tok", config=config,
        publish_enabled=publish_enabled, writable=writable,
    )


def _sandbox(tmp_path, config):
    # inject a fake runtime so construction needs no podman/docker installed
    return ContainerSandbox(root=tmp_path, store=None, config=config, runtime="podman")


def test_run_argv_maps_userns_for_podman_only(tmp_path):
    cfg = SandboxConfig(backend="container")
    # podman: rootless maps host user -> container-root, so keep-id is needed for the bind mount
    podman = ContainerSandbox(root=tmp_path, store=None, config=cfg, runtime="podman")
    assert "--userns=keep-id" in podman._build_run_argv(_ctx(tmp_path, cfg), "img:abc", layer=None)
    # docker rootless uses a different model and rejects keep-id
    docker = ContainerSandbox(root=tmp_path, store=None, config=cfg, runtime="docker")
    assert "--userns=keep-id" not in docker._build_run_argv(_ctx(tmp_path, cfg), "img:abc", layer=None)


@pytest.mark.parametrize("runtime", ["podman", "docker"])
def test_no_log_is_kept_of_what_a_script_prints(tmp_path, runtime):
    # By default both keep a copy after the container is gone, docker with no size limit.
    cfg = SandboxConfig(backend="container")
    sb = ContainerSandbox(root=tmp_path, store=None, config=cfg, runtime=runtime)
    argv = sb._build_run_argv(_ctx(tmp_path, cfg), "img:abc", layer=None)
    assert argv[argv.index("--log-driver") + 1] == "none"
    assert argv.index("--log-driver") < argv.index("img:abc")


def test_run_argv_blocks_network_by_default(tmp_path):
    cfg = SandboxConfig(backend="container")
    sb = _sandbox(tmp_path, cfg)
    argv = sb._build_run_argv(_ctx(tmp_path, cfg), "sheath-sandbox:abc", layer=None)
    assert argv[:2] == ["podman", "run"]
    assert "--network" in argv and argv[argv.index("--network") + 1] == "none"
    assert "--read-only" in argv and "--cap-drop" in argv
    assert "no-new-privileges" in " ".join(argv)


def test_run_argv_enables_network_when_configured(tmp_path):
    cfg = SandboxConfig(backend="container", network=True)
    sb = _sandbox(tmp_path, cfg)
    argv = sb._build_run_argv(_ctx(tmp_path, cfg), "sheath-sandbox:abc", layer=None)
    assert "--network" not in argv                          # network not blocked


def test_run_argv_mounts_root_and_runtime_and_translates_paths(tmp_path):
    cfg = SandboxConfig(backend="container")
    sb = _sandbox(tmp_path, cfg)
    argv = sb._build_run_argv(_ctx(tmp_path, cfg), "sheath-sandbox:abc", layer=None)
    joined = " ".join(argv)
    assert f"{tmp_path}:/workspace:rw" in joined            # root mount
    assert ":/runtime:ro" in joined                         # runtime mount (read-only)
    assert "SHEATH_ROOT=/workspace" in joined              # path translated into the container
    assert "SHEATH_RUN_DIR=/sheath-run" in joined
    assert "PYTHONPATH=/runtime" in joined
    # the command ends by running the runner with the relative script path + user args
    assert argv[-5:] == ["python", "/runtime/_runner.py", ".scripts/inline_x.py", "EU", "2025"]


def test_run_argv_mounts_layer_and_extends_pythonpath(tmp_path):
    cfg = SandboxConfig(backend="container", pip_packages=("rich",))
    sb = _sandbox(tmp_path, cfg)
    layer = tmp_path / "layer"
    argv = sb._build_run_argv(_ctx(tmp_path, cfg), "sheath-sandbox:abc", layer=layer)
    joined = " ".join(argv)
    assert f"{layer}:/pkgs:ro" in joined
    assert "PYTHONPATH=/runtime:/pkgs" in joined


def test_run_argv_applies_resource_limits(tmp_path):
    cfg = SandboxConfig(backend="container", max_memory_mb=512, max_cpus=1.5)
    sb = _sandbox(tmp_path, cfg)
    argv = sb._build_run_argv(_ctx(tmp_path, cfg), "sheath-sandbox:abc", layer=None)
    assert "--memory" in argv and argv[argv.index("--memory") + 1] == "512m"
    assert "--cpus" in argv and argv[argv.index("--cpus") + 1] == "1.5"
    assert "--pids-limit" in argv


def _mounts(argv):
    return [argv[i + 1] for i, a in enumerate(argv) if a == "-v"]


def test_run_argv_mounts_protected_dirs_read_only(tmp_path):
    cfg = SandboxConfig(backend="container")
    argv = _sandbox(tmp_path, cfg)._build_run_argv(_ctx(tmp_path, cfg), "img:abc", layer=None)
    mounts = _mounts(argv)
    assert f"{tmp_path}:/workspace:rw" in mounts
    for name in ("handles", "inputs", ".scripts", ".sheath"):
        assert f"{tmp_path / name}:/workspace/{name}:ro" in mounts
    assert f"{tmp_path / '.sheath' / 'runs' / 'tok'}:/sheath-run:rw" in mounts
    # the workspace mount comes first so the read-only mounts overlay it
    assert mounts.index(f"{tmp_path}:/workspace:rw") < mounts.index(
        f"{tmp_path / 'handles'}:/workspace/handles:ro")


def test_run_argv_with_a_write_scope_mounts_only_it_read_write(tmp_path):
    cfg = SandboxConfig(backend="container")
    sb = _sandbox(tmp_path, cfg)
    scoped = sb._build_run_argv(_ctx(tmp_path, cfg, writable=("agents/a", "outputs/r.csv")),
                                "img:abc", layer=None)
    mounts = _mounts(scoped)
    whole = mounts.index(f"{tmp_path}:/workspace:ro")
    for name in ("handles", "inputs", ".scripts", ".sheath"):
        assert mounts.index(f"{tmp_path / name}:/workspace/{name}:ro") > whole
    for rel in ("agents/a", "outputs/r.csv"):
        assert mounts.index(f"{tmp_path / rel}:/workspace/{rel}:rw") > whole
    assert [m for m in mounts if m.endswith(":rw")] == [
        f"{tmp_path / 'agents/a'}:/workspace/agents/a:rw",
        f"{tmp_path / 'outputs/r.csv'}:/workspace/outputs/r.csv:rw",
        f"{tmp_path / '.sheath/runs/tok'}:/sheath-run:rw"]
    assert "HOME=/tmp" in scoped and "HOME=/workspace" not in scoped
    assert scoped[scoped.index("-w") + 1] == "/workspace"


def test_run_argv_with_an_empty_write_scope_is_read_only(tmp_path):
    cfg = SandboxConfig(backend="container")
    argv = _sandbox(tmp_path, cfg)._build_run_argv(_ctx(tmp_path, cfg, writable=()), "img:abc",
                                                   layer=None)
    assert [m for m in _mounts(argv) if m.endswith(":rw")] == [
        f"{tmp_path / '.sheath/runs/tok'}:/sheath-run:rw"]


@pytest.mark.parametrize("writable", [None, ("agents/a",)])
def test_run_argv_hides_the_locks(tmp_path, writable):
    cfg = SandboxConfig(backend="container")
    mounts = _mounts(_sandbox(tmp_path, cfg)._build_run_argv(
        _ctx(tmp_path, cfg, writable=writable), "img:abc", layer=None))
    mask = f"{tmp_path / '.sheath/empty'}:/workspace/.sheath/locks:ro"
    assert mounts.index(mask) > mounts.index(f"{tmp_path / '.sheath'}:/workspace/.sheath:ro")


def test_run_argv_without_a_write_scope_is_unchanged(tmp_path):
    cfg = SandboxConfig(backend="container")
    argv = _sandbox(tmp_path, cfg)._build_run_argv(_ctx(tmp_path, cfg), "img:abc", layer=None)
    root = tmp_path
    assert _mounts(argv) == [
        f"{root}:/workspace:rw", f"{_RUNTIME_DIR}:/runtime:ro",
        *(f"{root / n}:/workspace/{n}:ro" for n in ("handles", "inputs", ".scripts", ".sheath")),
        f"{root / '.sheath/empty'}:/workspace/.sheath/locks:ro",
        f"{root / '.sheath/runs/tok'}:/sheath-run:rw"]
    assert "HOME=/workspace" in argv


def test_run_argv_passes_the_run_dir_protocol_env(tmp_path):
    cfg = SandboxConfig(backend="container")
    sb = _sandbox(tmp_path, cfg)
    argv = sb._build_run_argv(_ctx(tmp_path, cfg), "img:abc", layer=None)
    envs = [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]
    assert "SHEATH_ROOT=/workspace" in envs and "SHEATH_RUN_DIR=/sheath-run" in envs
    assert not any(e.startswith(("SHEATH_EMIT", "SHEATH_REGISTRY", "SHEATH_NEW_HANDLES",
                                 "SHEATH_PUBLISH")) for e in envs)
    argv = sb._build_run_argv(_ctx(tmp_path, cfg, publish_enabled=True), "img:abc", layer=None)
    assert "SHEATH_PUBLISH_ENABLED=1" in [argv[i + 1] for i, a in enumerate(argv) if a == "-e"]


def test_timed_out_container_that_cannot_be_removed_is_orphaned(tmp_path, monkeypatch):
    from sheath import sandbox_container
    from sheath.procio import BoundedRun

    cfg = SandboxConfig(backend="container")
    workspace.ensure_layout(tmp_path)
    sb = _sandbox(tmp_path, cfg)
    monkeypatch.setattr("sheath.container_runtime.ensure_image", lambda *a, **k: None)
    monkeypatch.setattr(sandbox_container, "run_bounded",
                        lambda *a, **k: BoundedRun("", "", -9, True))
    monkeypatch.setattr(sandbox_container.subprocess, "run",
                        lambda argv, **k: subprocess.CompletedProcess(argv, 0, "", ""))
    monkeypatch.setattr(sb, "_remove_container", lambda name: "\nsheath: WARNING: stuck")
    launched = sb._launch(_ctx(tmp_path, cfg))
    assert launched.orphaned and launched.killed_by == "timeout"

    monkeypatch.setattr(sb, "_remove_container", lambda name: "")
    assert not sb._launch(_ctx(tmp_path, cfg)).orphaned



# --- starting a container ----------------------------------------------------------------------

_NO_MAP = "Error: container uses ID mappings (...), but doesn't map GID 20\n"


class _Podman:
    """Answers the runtime's commands. ``fails`` lists the outcome of each create/init pair:
    the step that fails, or None."""

    def __init__(self, monkeypatch, fails=(), started=None):
        from sheath import container_runtime, sandbox_container

        self.fails, self.calls, self.failing = list(fails), [], None
        self.says = _NO_MAP
        self.started = started or BoundedRun("ok", "", 0, False)
        monkeypatch.setattr("sheath.container_runtime.ensure_image", lambda *a, **k: None)
        monkeypatch.setattr(container_runtime.time, "sleep", lambda s: None)
        monkeypatch.setattr(container_runtime.subprocess, "run", self.run)
        monkeypatch.setattr(sandbox_container, "run_bounded", self.bounded)

    def run(self, argv, **kwargs):
        self.calls.append(argv[1:])
        if argv[1] == "create":
            self.failing = self.fails.pop(0) if self.fails else None
        if argv[1] == self.failing:
            return subprocess.CompletedProcess(argv, 125, "", self.says)
        return subprocess.CompletedProcess(argv, 0, "", "")

    def bounded(self, argv, **kwargs):
        self.calls.append(argv[1:])
        return self.started

    def names(self, command):
        return [c[c.index("--name") + 1] if command == "create" else c[-1]
                for c in self.calls if c[0] == command]


def _launch(tmp_path, runtime="podman", writable=None):
    cfg = SandboxConfig(backend="container")
    workspace.ensure_layout(tmp_path)
    sb = ContainerSandbox(root=tmp_path, store=None, config=cfg, runtime=runtime)
    return sb._launch(_ctx(tmp_path, cfg, writable=writable))


@pytest.mark.parametrize("step", ["create", "init"])
def test_a_container_podman_could_not_prepare_is_made_again(tmp_path, monkeypatch, step):
    podman = _Podman(monkeypatch, [step, step])
    assert _launch(tmp_path).stdout == "ok"
    names = podman.names("create")
    assert len(set(names)) == 3
    assert podman.names("rm") == names[:2]           # the failed ones, by exact name
    assert podman.names("start") == names[2:]


def test_a_container_run_says_which_output_was_not_read_in_full(tmp_path, monkeypatch):
    _Podman(monkeypatch, started=BoundedRun("", "", 1, False, unread=("stderr",)))
    assert _launch(tmp_path).unread == ("stderr",)


def test_podman_kills_a_container_it_removes_at_once(tmp_path, monkeypatch):
    # By default it first waits 10 s for the script to stop when asked.
    podman = _Podman(monkeypatch)
    _launch(tmp_path)
    (create,) = [c for c in podman.calls if c[0] == "create"]
    assert create[create.index("--stop-timeout") + 1] == "0"


def test_a_container_that_cannot_be_prepared_is_given_up_on(tmp_path, monkeypatch):
    podman = _Podman(monkeypatch, ["init"] * 9)
    launched = _launch(tmp_path)
    assert (launched.exit_code, launched.stderr) == (125, _NO_MAP)
    assert podman.names("rm") == podman.names("create") and len(podman.names("rm")) == 4
    assert podman.names("start") == []


@pytest.mark.parametrize("code", [125, 126])
def test_a_script_is_started_once_whatever_it_prints(tmp_path, monkeypatch, code):
    said = "Error: preparing container " + "a1" * 32 + " for attach: doesn't map GID 20\n"
    podman = _Podman(monkeypatch, started=BoundedRun("", said, code, False))
    assert _launch(tmp_path).stderr == said
    assert len(podman.names("start")) == 1
    assert podman.names("rm") == podman.names("start")   # in case it did not start after all


def test_a_path_podman_does_not_see_yet_is_waited_for(tmp_path, monkeypatch):
    """Podman's machine on a Mac takes seconds to see a file replaced or made again."""
    podman = _Podman(monkeypatch, ["create"] * 9)
    podman.says = f"Error: statfs {tmp_path / 'r.csv'}: no such file or directory\n"
    assert _launch(tmp_path, writable=("r.csv",)).stdout == "ok"
    assert len(podman.names("create")) == 10 and len(podman.names("start")) == 1
    assert podman.names("rm") == podman.names("create")[:9]


def test_a_path_podman_never_sees_is_given_up_on(tmp_path, monkeypatch):
    monkeypatch.setattr("sheath.sandbox_container._STALE_PATH_S", 0.05)
    podman = _Podman(monkeypatch, ["create"] * 100_000)
    podman.says = f"Error: statfs {tmp_path / 'r.csv'}: no such file or directory\n"
    assert _launch(tmp_path, writable=("r.csv",)).exit_code == 125
    assert podman.names("start") == []
    podman.calls.clear()
    podman.says = "Error: dial unix /run/podman.sock: no such file or directory\n"
    assert _launch(tmp_path, writable=("r.csv",)).exit_code == 125
    assert len(podman.names("create")) == 4          # not about that path: not waited for


def test_docker_starts_in_one_step(tmp_path, monkeypatch):
    docker = _Podman(monkeypatch)
    assert _launch(tmp_path, runtime="docker").stdout == "ok"
    assert [c[0] for c in docker.calls] == ["run"]
