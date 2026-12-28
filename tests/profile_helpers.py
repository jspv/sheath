"""Build profile folders for the profile tests."""

from __future__ import annotations

import textwrap
from pathlib import Path


def write_profile(tmp_path: Path, toml: str, files: dict[str, str] | None = None) -> Path:
    """Write ``<tmp_path>/profile/sheath.toml`` (dedented) plus each ``files`` entry, creating
    parent folders, and return the profile folder. The folder sits one level below
    ``tmp_path`` so a test can place files outside it."""
    folder = tmp_path / "profile"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "sheath.toml").write_text(textwrap.dedent(toml), encoding="utf-8")
    for rel, text in (files or {}).items():
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return folder


def fake_client_factory(model: str):
    """A ``client_factory`` for profile tests: a ``StubChatClient`` tagged with its model."""
    from sheath.testing import StubChatClient, text

    client = StubChatClient([text("ok")])
    client.built_for = model
    return client


BUILT_CLIENTS: list = []   # every client recording_client_factory built, in order


def recording_client_factory(model: str):
    """A ``client_factory`` for profile tests: a ``RecordingChatClient`` answering "ok",
    tagged with its model and kept in ``BUILT_CLIENTS``."""
    from sheath.testing import RecordingChatClient, text

    client = RecordingChatClient([text("ok")])
    client.built_for = model
    BUILT_CLIENTS.append(client)
    return client


def stub_http(monkeypatch) -> list:
    """Replace the network transports of httpx, and of httpx2, which newer OpenAI clients use
    if it is there, for the rest of the test: every async request is
    recorded and answered with a 400 (so the OpenAI client neither retries nor reaches the
    network), and any sync request fails the test. Returns the list of recorded requests."""
    import importlib.util

    seen: list = []

    def handle_sync(self, request):
        raise AssertionError(f"unexpected sync HTTP request to {request.url}")

    def stub(library):
        async def handle_async(self, request):
            seen.append(request)
            return library.Response(400, request=request, json={
                "error": {"message": "stubbed", "type": "invalid_request_error"}})

        monkeypatch.setattr(library.AsyncHTTPTransport, "handle_async_request", handle_async)
        monkeypatch.setattr(library.HTTPTransport, "handle_request", handle_sync)

    for name in ("httpx", "httpx2"):
        if importlib.util.find_spec(name) is not None:
            stub(importlib.import_module(name))
    return seen


ENDPOINT_MODEL = """\
[model]
name = "m1"
base_url = "https://models.example.test/v1"
api_key = { env = "SHEATH_TEST_PROFILE_KEY" }
"""

FACTORY_MODEL = """\
[model]
name = "m1"
provider = "factory"
client_factory = "tools.client:make"
"""

FACTORY_MODULE = """\
from sheath.testing import StubChatClient, text


def make(model):
    return StubChatClient([text(f"from-factory-{model}")])
"""


PROBE_ANSWER: str | None = "m-2026-01-01"   # the model id the probe client's responses carry
PROBE_CALLS: list[dict] = []                 # one entry per probe call: model, text, options
PROBE_BUILDS: list[str] = []                 # the model of each client the factory built


def probe_client_factory(model: str):
    """A ``client_factory`` for the probe tests: a chat client whose responses carry the model
    id ``PROBE_ANSWER`` (none when it is ``None``), recording each call in ``PROBE_CALLS``."""
    from agent_framework import ChatResponse, Message

    from sheath.testing import StubChatClient, text

    PROBE_BUILDS.append(model)

    class ProbeClient(StubChatClient):
        def _inner_get_response(self, *, messages, stream, options, **kwargs):
            PROBE_CALLS.append({"model": model, "text": "".join(m.text for m in messages),
                                "options": dict(options or {})})

            async def respond() -> ChatResponse:
                return ChatResponse(messages=Message(role="assistant", contents=["OK"]),
                                    model=PROBE_ANSWER)

            return respond()

    return ProbeClient([text("OK")])
