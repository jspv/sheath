import pytest

from sheath.config import FetchConfig, SandboxConfig, ScreenConfig, SheathConfig


def test_defaults_are_sensible():
    cfg = SheathConfig()
    assert cfg.model == "gpt-6.1-sol"
    assert cfg.spill_threshold_bytes == 8192
    assert cfg.max_spill_bytes == 100 * 1024 * 1024
    assert cfg.max_spill_bytes > cfg.spill_threshold_bytes  # a real spill-over zone
    assert isinstance(cfg.sandbox, SandboxConfig)
    assert isinstance(cfg.fetch, FetchConfig)
    assert cfg.sandbox.timeout_s == 30.0
    assert "pandas" in cfg.sandbox.preinstalled
    assert cfg.fetch.allowed_schemes == ("http", "https")
    assert cfg.documents.ocr is False        # OCR off by default (born-digital docs)


def test_sandbox_backend_defaults_and_container_fields():
    cfg = SheathConfig()
    assert cfg.sandbox.network is False              # network off by default
    assert cfg.sandbox.pip_packages == ()
    assert cfg.sandbox.container_runtime is None      # auto-detect
    assert cfg.sandbox.max_cpus == 2.0
    assert not hasattr(cfg.sandbox, "confine_os")     # removed


def test_nested_configs_are_independent_between_instances():
    a = SheathConfig()
    b = SheathConfig()
    assert a.sandbox is not b.sandbox  # field(default_factory=...) not shared


def test_control_plane_caps_have_defaults():
    cfg = SheathConfig()
    assert cfg.max_emit_bytes == 1024 * 1024
    assert cfg.max_control_bytes == 8 * 1024 * 1024
    assert cfg.max_new_handles == 256


def test_container_is_the_default_backend(monkeypatch):
    """Real isolation by default.

    The suite's autouse fixture pins ``local`` via SHEATH_SANDBOX_BACKEND, which would
    otherwise hide a regression in the shipped default -- so this test deletes the
    variable and asserts what a user actually gets.
    """
    monkeypatch.delenv("SHEATH_SANDBOX_BACKEND", raising=False)
    assert SandboxConfig().backend == "container"
    assert SheathConfig().sandbox.backend == "container"


def test_sandbox_backend_env_override(monkeypatch):
    monkeypatch.setenv("SHEATH_SANDBOX_BACKEND", "local")
    assert SandboxConfig().backend == "local"
    assert SandboxConfig(backend="container").backend == "container"   # explicit arg wins


def test_transcript_mode_is_checked_when_the_config_is_built():
    assert SheathConfig().transcript == "full"
    assert SheathConfig(transcript="off").transcript == "off"
    for bad in ("loud", "FULL", "", None, True, ["full"]):
        with pytest.raises(ValueError, match="SheathConfig.transcript"):
            SheathConfig(transcript=bad)


def test_screen_is_off_by_default():
    screen = SheathConfig().screen
    assert isinstance(screen, ScreenConfig)
    assert (screen.enabled, screen.on_flag, screen.on_error) == (False, "annotate", "withhold")
    assert (screen.scan_whole_bytes, screen.timeout_s) == (32768, 5.0)
    assert (screen.trusted_tools, screen.trusted_mcp_tools, screen.trust_inputs) == ((), {}, False)
    assert FetchConfig().trusted_hosts == ()
    other = SheathConfig().screen
    assert other is not screen and other.trusted_mcp_tools is not screen.trusted_mcp_tools


def test_screen_settings_at_their_limits_are_accepted():
    ScreenConfig(on_flag="withhold", on_error="pass", scan_whole_bytes=0)
    ScreenConfig(scan_whole_bytes=131072, timeout_s=0.1)


@pytest.mark.parametrize(("field", "value"), [
    ("on_flag", "drop"), ("on_error", "annotate"), ("timeout_s", 0), ("timeout_s", -1.0),
    ("timeout_s", float("nan")), ("scan_whole_bytes", -1), ("scan_whole_bytes", 131073),
])
def test_bad_screen_settings_are_refused(field, value):
    with pytest.raises(ValueError, match=f"ScreenConfig.{field}"):
        ScreenConfig(**{field: value})


@pytest.mark.parametrize("field", ["enabled", "trust_inputs"])
@pytest.mark.parametrize("value", ["false", "", 1, 0, None])
def test_screen_switches_must_be_bools(field, value):
    with pytest.raises(ValueError, match=f"ScreenConfig.{field}"):
        ScreenConfig(**{field: value})


@pytest.mark.parametrize("names", ["lookup", b"lookup", None, {"lookup": True}, ("a", 1), [None]])
def test_a_list_of_trusted_names_must_be_one(names):
    # A string would otherwise count as its letters, or trust every name it contains.
    with pytest.raises(ValueError, match="ScreenConfig.trusted_tools"):
        ScreenConfig(trusted_tools=names)
    with pytest.raises(ValueError, match="ScreenConfig.trusted_mcp_tools.*graph"):
        ScreenConfig(trusted_mcp_tools={"graph": names})
    with pytest.raises(ValueError, match="FetchConfig.trusted_hosts"):
        FetchConfig(trusted_hosts=names)


@pytest.mark.parametrize("servers", ["graph", ("graph",), None, {1: ("read",)}])
def test_trusted_mcp_tools_must_name_servers(servers):
    with pytest.raises(ValueError, match="ScreenConfig.trusted_mcp_tools"):
        ScreenConfig(trusted_mcp_tools=servers)


def test_trusted_names_may_be_any_plain_collection():
    ScreenConfig(trusted_tools=["a"], trusted_mcp_tools={"graph": {"read"}, "none": ()})
    FetchConfig(trusted_hosts=["data.example"])
