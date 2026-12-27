"""Live: lock a copy of the csv-analyst example with a real model probe, then run it."""

from __future__ import annotations

import os
import shutil
import warnings
from pathlib import Path

import pytest

from sheath import SheathDriftWarning, load_profile, lock_profile
from sheath.cli import run_cli
from sheath.lock import read_lock
from sheath.lock_runtime import DRIFT_HEADER, FAILED

pytestmark = pytest.mark.skipif(
    os.environ.get("SHEATH_LIVE") != "1",
    reason="set SHEATH_LIVE=1 (and OPENAI_API_KEY in .env) to run the live lock test",
)

EXAMPLE = Path(__file__).resolve().parent.parent / "examples" / "profiles" / "csv-analyst"

TASK = """\
Here is a CSV of revenue by region:

region,revenue_2024,revenue_2025
north,100,130
south,60,82

What is the percent change in total revenue from 2024 to 2025? Use the percent_change tool."""


def test_live_probe_then_run_has_no_drift(tmp_path, monkeypatch, capsys):
    # No container runtime needed; the lock is written and checked with the same backend.
    monkeypatch.setenv("SHEATH_SANDBOX_BACKEND", "local")
    folder = tmp_path / "csv-analyst"
    shutil.copytree(EXAMPLE, folder,
                    ignore=shutil.ignore_patterns("__pycache__", ".sheath", "sheath.lock"))

    lock = lock_profile(folder, probe=True)
    model = load_profile(folder).model.name
    assert lock.snapshots.get(model), lock.snapshots
    assert read_lock(folder).snapshots == lock.snapshots

    # `sheath run` turns each SheathDriftWarning into its report on stderr (it silences the
    # warning itself, so the report is not printed twice); the lock check's lines all start
    # with one of these prefixes.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        code = run_cli(["run", str(folder), TASK, "--root", str(tmp_path / "r")])
    out, err = capsys.readouterr()
    assert code == 0, out + err
    assert "32.5" in out, out
    assert [w for w in caught if issubclass(w.category, SheathDriftWarning)] == []
    for prefix in (DRIFT_HEADER, FAILED, "no sheath.lock in", "not locked: "):
        assert prefix not in err, err
