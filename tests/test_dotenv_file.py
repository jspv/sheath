"""./.env is read only when it is a regular file: reading a pipe can wait for ever."""
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


def _run(cwd, code):
    env = {"PATH": os.environ["PATH"], "HOME": str(cwd),
           "PYTHONPATH": str(Path(__file__).parents[1])}
    done = subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=20)
    assert done.returncode == 0, done.stderr
    return done


@pytest.mark.parametrize("make", [os.mkfifo, os.mkdir], ids=["pipe", "folder"])
def test_an_env_file_that_is_no_file_is_skipped_with_one_warning(tmp_path, make):
    make(tmp_path / ".env")
    done = _run(tmp_path, """
        from sheath import Sheath
        from sheath.profile_build import _EnvReader
        from sheath.testing import StubChatClient, text
        for _ in range(2):
            Sheath(client=StubChatClient([text("x")]))
            assert _EnvReader()("SOME_KEY") is None
    """)
    assert done.stderr.count(".env is not a regular file") == 1
    assert "environment variables" in done.stderr


def test_a_missing_env_file_is_no_warning(tmp_path):
    assert ".env" not in _run(tmp_path, """
        from sheath import Sheath
        from sheath.testing import StubChatClient, text
        Sheath(client=StubChatClient([text("x")]))
    """).stderr


def test_a_deleted_working_directory_is_no_error(tmp_path):
    _run(tmp_path, """
        import os
        from sheath import Sheath
        from sheath.testing import StubChatClient, text
        os.mkdir("gone"); os.chdir("gone"); os.rmdir("../gone")
        Sheath(client=StubChatClient([text("x")]))
    """)
