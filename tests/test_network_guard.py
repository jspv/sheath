"""The suite's own check that no test sends a request over the network (``_no_real_http``)."""

import asyncio
import importlib
import importlib.util
import os
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from conftest import _LIVE_FLAGS

pytestmark = pytest.mark.skipif(any(os.environ.get(flag) == "1" for flag in _LIVE_FLAGS),
                                reason="live tests may use the network")
LIBRARIES = [name for name in ("httpx", "httpx2") if importlib.util.find_spec(name)]


@pytest.fixture(params=LIBRARIES)
def library(request):
    return importlib.import_module(request.param)


@pytest.fixture(params=["sync", "async"])
def get(request, library):
    """Sends a GET request, straight to its host even where a proxy is configured."""
    def send(url):
        with library.Client(trust_env=False, timeout=2) as client:
            return client.get(url)

    async def send_async(url):
        async with library.AsyncClient(trust_env=False, timeout=2) as client:
            return await client.get(url)

    return send if request.param == "sync" else lambda url: asyncio.run(send_async(url))


@pytest.fixture
def server():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever)
        thread.start()
        yield f"http://127.0.0.1:{httpd.server_port}/"
        httpd.shutdown()
        thread.join()


def test_a_request_over_the_network_fails_the_test(get):
    with pytest.raises(AssertionError, match="real HTTP request"):
        get("http://192.0.2.1/")


def test_a_request_to_this_machine_passes(get, server):
    assert get(server).status_code == 204
