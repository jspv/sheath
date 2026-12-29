"""Skip what needs something that is not installed, unless it is required."""
import os

import pytest


def integration(name: str, ready: bool, how: str) -> None:
    """Do nothing if ``ready``. Otherwise skip the test, saying ``how`` to get ``name``; with
    SHEATH_REQUIRE_INTEGRATION=1 (a CI job that installs it) fail instead."""
    if ready:
        return
    message = f"{name} is not set up: {how}"
    if os.environ.get("SHEATH_REQUIRE_INTEGRATION") == "1":
        pytest.fail(message, pytrace=False)
    pytest.skip(message)
