"""Suite-wide defaults.

Tests must never touch the network. Wiring the egress guard into fetch_url means any
call now resolves hostnames for real unless something intervenes, so resolution is
stubbed here for the whole suite: no individual test can reach DNS by accident.

A test that needs a specific resolution result injects its own ``resolve=`` (the egress
tests do), and a test asserting denial can use a literal IP, which skips resolution
entirely.
"""

import importlib
import importlib.util
import os
import re
import zlib

import mcp.client.stdio  # noqa: F401  (imported here on purpose; see below)
import pytest

# mcp.client.stdio binds an MCP server's stderr to ``sys.stderr`` as it is when the module is
# first imported (a default argument). Imported here, at collection, that is pytest's
# session-wide stream. First imported inside a test that captures output (capsys, capfd), it
# would be that test's stream, closed when the test ends, and every later stdio MCP server
# would fail to start ("fileno", "I/O operation on closed file").

# So that a failed assert in the helpers shows its values, as one in a test does.
pytest.register_assert_rewrite("mcp_helpers")


def pytest_collection_modifyitems(config, items):
    """Run one part of the suite: SHEATH_TEST_PART="2/4" is the second of four (used by CI).

    A test's name alone decides its part, so separate runs agree without sharing anything.
    """
    part = os.environ.get("SHEATH_TEST_PART")
    if not part:
        return
    match = re.fullmatch(r"([1-9][0-9]*)/([1-9][0-9]*)", part)
    if not match or int(match[1]) > int(match[2]):
        raise pytest.UsageError(f"SHEATH_TEST_PART must be like 2/4, not {part!r}")
    number, count = int(match[1]) - 1, int(match[2])
    mine, others = [], []
    for item in items:
        (mine if zlib.crc32(item.nodeid.encode()) % count == number else others).append(item)
    items[:] = mine
    config.hook.pytest_deselected(items=others)


@pytest.fixture(autouse=True)
def _no_real_dns(monkeypatch):
    """WARNING: this makes **every** hostname resolve, to one public address.

    It is a blanket allow, not a neutral stub. Under it ``http://anything.internal/`` and
    ``http://localhost.evil.test/`` both resolve to 93.184.216.34 and sail through the
    egress guard. A test asserting that something is **denied** must therefore not rely on
    a hostname: use a literal IP (which skips resolution entirely) or inject its own
    ``resolve=``. Writing a denial test against a hostname here produces a test that passes
    for the wrong reason and would keep passing with the guard removed.
    """
    def _stub(host: str) -> list[str]:
        return ["93.184.216.34"]

    monkeypatch.setattr("sheath.egress._resolve", _stub)


@pytest.fixture(autouse=True)
def _no_proxy_for_loopback(monkeypatch):
    """The test servers are on loopback: a proxy in the environment must not come between."""
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.setenv(name, "127.0.0.1,localhost")


@pytest.fixture(autouse=True)
def _disabled_local_sandbox(monkeypatch):
    """Pin the sandbox backend to ``local`` for every test.

    The shipped default is ``container`` (real isolation). The suite must stay offline,
    fast, and runnable without podman or docker, so every test gets ``local`` unless it
    asks otherwise. Tests of the container tier build their own SandboxConfig and are
    gated on a usable runtime.

    This pins the backend through the environment variable the field's default_factory
    reads. Do NOT use ``monkeypatch.setattr(SandboxConfig, "backend", "local")`` -- that is
    a silent no-op, because a dataclass bakes its defaults into ``__init__.__defaults__``
    at class-creation time. ``test_config.py`` asserts the *shipped* default and therefore
    deletes the variable rather than relying on this fixture.
    """
    monkeypatch.setenv("SHEATH_SANDBOX_BACKEND", "local")


@pytest.fixture(autouse=True)
def _quiet_no_isolation_warning():
    """The suite deliberately runs the local tier; keep its warning out of the output.

    ``pytest.warns`` installs its own filter, so the test asserting the warning is emitted
    is unaffected by this.
    """
    import warnings

    from sheath.sandbox import NoSandboxIsolationWarning

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NoSandboxIsolationWarning)
        yield


@pytest.fixture(autouse=True)
def _clear_runtime_probe_cache():
    """``require_usable_runtime`` caches a successful probe for the life of the process.

    Tests stub the probe with different runners, so a cached answer from one would be
    served to the next -- and with random test ordering that is a flake, not a failure.
    """
    from sheath import container_runtime

    container_runtime._usable_runtime_cache.clear()
    yield
    container_runtime._usable_runtime_cache.clear()


_LIVE_FLAGS = ("SHEATH_LIVE", "SHEATH_LIVE_AGUI", "SHEATH_LIVE_DOCLING",
               "SHEATH_LIVE_SCREEN")
_LOOPBACK = {"127.0.0.1", "localhost", "::1", "[::1]"}


@pytest.fixture(autouse=True)
def _no_real_http(monkeypatch):
    """Fail any HTTP request that httpx or httpx2 would send over the network (the OpenAI client,
    which uses one of them, included).

    Tests answer requests with a ``MockTransport`` or a stub (``profile_helpers.stub_http``);
    a request that reaches the real transports means a code path built a client nobody
    stubbed -- once, the default OpenAI client, sent with OPENAI_API_KEY. Loopback stays
    allowed for local test servers; the opt-in live tests are exempt.
    """
    if any(os.environ.get(flag) == "1" for flag in _LIVE_FLAGS):
        return

    def check(request):
        if request.url.host not in _LOOPBACK:
            raise AssertionError(f"test sent a real HTTP request to {request.url.host}")

    def guard(library):
        real_async = library.AsyncHTTPTransport.handle_async_request
        real_sync = library.HTTPTransport.handle_request

        async def handle_async(self, request):
            check(request)
            return await real_async(self, request)

        def handle_sync(self, request):
            check(request)
            return real_sync(self, request)

        monkeypatch.setattr(library.AsyncHTTPTransport, "handle_async_request", handle_async)
        monkeypatch.setattr(library.HTTPTransport, "handle_request", handle_sync)

    for name in ("httpx", "httpx2"):
        if importlib.util.find_spec(name) is not None:
            guard(importlib.import_module(name))
