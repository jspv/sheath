"""Live: `sheath run` with the example csv-analyst profile against the real model."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from sheath.cli import run_cli

pytestmark = pytest.mark.skipif(
    os.environ.get("SHEATH_LIVE") != "1",
    reason="set SHEATH_LIVE=1 (and OPENAI_API_KEY in .env) to run the live profile test",
)

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "profiles" / "csv-analyst"

TASK = """\
Here is a CSV of revenue by region:

region,revenue_2024,revenue_2025
north,100,130
south,60,82

What is the percent change in total revenue from 2024 to 2025? Use the percent_change tool."""


def test_live_csv_analyst_run(tmp_path, monkeypatch, capsys):
    # The run must not depend on a container runtime; the profile itself keeps the default.
    monkeypatch.setenv("SHEATH_SANDBOX_BACKEND", "local")
    code = run_cli(["run", str(EXAMPLE), TASK, "--root", str(tmp_path / "r")])
    out = capsys.readouterr().out
    assert code == 0, out
    assert "32.5" in out, out   # 160 -> 212
    assert "[session: " in out
