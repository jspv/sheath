"""A tool's description is the same text on every Python version.

3.13 strips the common indentation of a docstring at compile time and 3.12 does not, so a
description taken from ``__doc__`` raw differs between them. Each path that turns a function
into a tool description normalises it with ``inspect.cleandoc``; these tests hold that on any
version by checking the description is already clean (``cleandoc`` changes nothing)."""

from __future__ import annotations

import asyncio
import inspect

from agent_framework import FunctionTool, SessionContext, normalize_tools

from sheath import SheathConfig, Session
from sheath.bundles import BUNDLE_TOOL_NAMES
from sheath.delegation import DelegationProvider, MessagingProvider
from sheath.spill import spill_tool
from sheath.testing import StubChatClient, text
from tests.test_subagents import spec


def _indented(a: int) -> str:
    """First line.

        Indented continuation line.
    Last line."""
    return str(a)


WANT = inspect.cleandoc(_indented.__doc__)


def _session(tmp_path):
    return Session.create(SheathConfig(root_dir=tmp_path / "r"))


def _assert_clean(tools):
    assert tools
    for t in tools:
        assert t.description == inspect.cleandoc(t.description), t.name


def test_spill_tool_description_is_cleandoc(tmp_path):
    assert spill_tool(_session(tmp_path), _indented).description == WANT


def test_spill_tool_keeps_a_host_function_tool_description(tmp_path):
    given = "  Host text.\n      kept   exactly.  "
    host = FunctionTool(func=_indented, name="h", description=given)
    assert spill_tool(_session(tmp_path), host).description == given


def test_builtin_tool_descriptions_are_clean(tmp_path):
    sess = _session(tmp_path)
    sess.on_publish = lambda p: None
    tools = normalize_tools(sess.tools(*BUNDLE_TOOL_NAMES))
    _assert_clean(tools)


def test_described_builtin_override_is_kept_exactly(tmp_path):
    from sheath.prompts import PromptOverrides

    sess = _session(tmp_path)
    given = "Override.\n    indented on purpose."
    tools = normalize_tools(sess.tools(overrides=PromptOverrides(
        tool_descriptions={"read_file": given})))
    assert {t.name: t.description for t in tools}["read_file"] == given


def test_delegation_and_messaging_descriptions_are_clean(tmp_path):
    async def main():
        async with Session.create(SheathConfig(root_dir=tmp_path / "r")) as sess:
            agent = await sess.create_agent(
                StubChatClient([text("x")]), bundles=("files",),
                subagents={"a": spec([text("r")])})
            ctx = SessionContext(input_messages=[])
            for p in agent.context_providers:
                if isinstance(p, (DelegationProvider, MessagingProvider)):
                    await p.before_run(agent=agent, session=agent.create_session(),
                                       context=ctx, state={})
            return ctx.tools

    tools = asyncio.run(main())
    assert any(t.name.startswith("background_agents_") for t in tools)
    _assert_clean(tools)
