import asyncio
import os

import pytest

from sheath import Behaviors, Sheath, SheathConfig

pytestmark = pytest.mark.skipif(
    os.environ.get("SHEATH_LIVE") != "1",
    reason="set SHEATH_LIVE=1 (and OPENAI_API_KEY in .env) to run the live behaviors test",
)


def test_live_todos_and_verify(tmp_path):
    """With plan, todos and verify on, the agent keeps a todo list and finishes it."""

    async def run():
        h = Sheath(
            SheathConfig(root_dir=tmp_path / "r"),
            bundles=("files",),
            behaviors=Behaviors(plan=True, todos=True, verify=True),
        )
        conv = await h.aopen("todos")
        try:
            result = await conv.aask(
                "Create a.txt containing 1, b.txt containing 2, and c.txt containing 3, "
                "then tell me the sum. Before you start, add each step to your todo list, and "
                "complete each one as you finish it."      # it may skip the list for a small task
            )
            # todo_lists[""] is the top agent's (items, next_id) tuple
            return result, list(conv.session.todo_lists.get("", ([],))[0])
        finally:
            await conv.aclose()

    result, items = asyncio.run(run())
    assert result.error is None
    assert "6" in result.final_text
    assert items, "the agent never used its todo list"
    assert all(i.is_complete for i in items)
