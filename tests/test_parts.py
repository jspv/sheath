"""CI splits the suite with SHEATH_TEST_PART: no test may be lost or run twice."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent


def _collect(part):
    env = {k: v for k, v in os.environ.items() if k != "SHEATH_TEST_PART"}
    if part is not None:
        env["SHEATH_TEST_PART"] = part
    # -qq would print counts per file: undo the -q in pyproject.toml, then ask for test ids
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-o", "addopts=", "--collect-only", "-q",
         "-p", "no:cacheprovider", "tests/test_paths.py", "tests/test_config.py"],
        cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)


def _ids(part):
    out = _collect(part)
    assert out.returncode == 0, out.stdout + out.stderr
    return [line for line in out.stdout.splitlines() if "::" in line]


def _workflow_parts():
    text = (ROOT / ".github" / "workflows" / "tests.yml").read_text()
    return re.findall(r'"(\d+/\d+)"', re.search(r"part: \[(.*)\]", text)[1])


def test_the_parts_ci_runs_make_up_the_whole_suite():
    parts = _workflow_parts()
    assert parts == [f"{i}/{len(parts)}" for i in range(1, len(parts) + 1)] and len(parts) > 1
    everything = _ids(None)
    split = [_ids(part) for part in parts]
    assert all(0 < len(ids) < len(everything) for ids in split)
    assert sorted(sum(split, [])) == sorted(everything)


@pytest.mark.parametrize("part", ["0/4", "5/4", "1/0", "2", "x/4", "1/4/4"])
def test_a_part_that_does_not_exist_is_an_error(part):
    out = _collect(part)
    assert out.returncode != 0 and "SHEATH_TEST_PART" in out.stdout + out.stderr
