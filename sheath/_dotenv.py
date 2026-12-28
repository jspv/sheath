"""The one reader of ``./.env``."""

from __future__ import annotations

import logging
import os
from pathlib import Path

_log = logging.getLogger(__name__)
_warned: set[str] = set()   # files that were skipped, to say so once


def dotenv_values() -> dict[str, str | None]:
    """What ``./.env`` sets, without exporting it; nothing if there is no such file. Anything but
    a regular file is skipped with a warning: reading a named pipe can wait for ever."""
    path = Path(".env")
    if not path.is_file():
        if path.exists():
            here = os.path.abspath(path)
            if here not in _warned:
                _warned.add(here)
                _log.warning("%s is not a regular file and was not read; set its values as "
                             "environment variables", here)
        return {}
    from dotenv import dotenv_values as parse

    return dict(parse(path))
