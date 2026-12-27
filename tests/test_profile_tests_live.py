"""Live: `test_profile` runs the csv-analyst example's test cases against the real model."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

import pytest

from sheath import test_profile

pytestmark = pytest.mark.skipif(
    os.environ.get("SHEATH_LIVE") != "1",
    reason="set SHEATH_LIVE=1 (and OPENAI_API_KEY in .env) to run the live profile-test test",
)

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "profiles" / "csv-analyst"


def test_live_example_cases_pass(tmp_path, monkeypatch):
    # No container runtime needed. The lock was written with the container default, so the
    # report shows that as drift; drift is reported, never failed.
    monkeypatch.setenv("SHEATH_SANDBOX_BACKEND", "local")
    folder = tmp_path / "csv-analyst"
    shutil.copytree(EXAMPLE, folder, ignore=shutil.ignore_patterns("__pycache__", ".sheath"))
    report = test_profile(folder, root_dir=tmp_path / "r")
    print(report.format())
    assert [c.name for c in report.cases] == ["revenue-change", "top-region"]
    assert report.exit_code == 0, report.format()
