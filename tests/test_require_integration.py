"""A missing integration dependency skips its tests, except where they are required."""
import pytest

from integration import require

_HOW = "npm ci in tests/integration/mcp"


def _outcome(ready: bool) -> BaseException | None:
    """How ``require.integration`` ended: None, or the skip or failure it raised."""
    try:
        require.integration("the server", ready, _HOW)
    except (pytest.skip.Exception, pytest.fail.Exception) as ended:
        return ended
    return None


@pytest.mark.parametrize("required", [None, "1"])
def test_what_is_ready_runs(monkeypatch, required):
    monkeypatch.delenv("SHEATH_REQUIRE_INTEGRATION", raising=False)
    if required:
        monkeypatch.setenv("SHEATH_REQUIRE_INTEGRATION", required)
    assert _outcome(True) is None


def test_what_is_missing_is_skipped_with_how_to_get_it(monkeypatch):
    monkeypatch.delenv("SHEATH_REQUIRE_INTEGRATION", raising=False)
    ended = _outcome(False)
    assert isinstance(ended, pytest.skip.Exception)
    assert "the server" in ended.msg and _HOW in ended.msg


def test_what_is_missing_fails_where_it_is_required(monkeypatch):
    monkeypatch.setenv("SHEATH_REQUIRE_INTEGRATION", "1")
    ended = _outcome(False)
    assert isinstance(ended, pytest.fail.Exception)
    assert "the server" in ended.msg and _HOW in ended.msg
