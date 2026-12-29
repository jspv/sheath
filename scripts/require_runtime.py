"""Fails unless sheath would use the given container runtime, and it answers. CI runs this before
the container tests, which skip when there is no usable runtime.

    uv run python scripts/require_runtime.py podman
"""
import sys

from sheath.container_runtime import require_usable_runtime

wanted = sys.argv[1]
found = require_usable_runtime(None)
if found != wanted:
    sys.exit(f"sheath would use {found}, not {wanted}")
print(f"sheath uses {found}")
