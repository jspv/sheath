#!/usr/bin/env bash
# Runs the test suite with the newest package versions that pyproject.toml allows, which is what a
# new install gets, in a temporary environment. .venv and uv.lock are neither used nor changed.
#
#   bash scripts/test-newest.sh [pytest arguments]
#   SHEATH_TEST_PART=1/4 bash scripts/test-newest.sh     # one part of four, as in CI
#
# It installs from the package index. UV_PYTHON picks the Python version (default: 3.12).
set -euo pipefail
cd "$(dirname "$0")/.."

export UV_PYTHON="${UV_PYTHON:-3.12}"
# As pip does: a prerelease only where nothing else will do. pyproject.toml allows them all.
export UV_PRERELEASE=if-necessary
# Nothing of the caller's settings that could choose older versions (--no-config: nor uv.toml).
unset UV_RESOLUTION UV_FORK_STRATEGY UV_EXCLUDE_NEWER UV_EXCLUDE_NEWER_PACKAGE UV_CONSTRAINT \
    UV_OVERRIDE UV_OFFLINE UV_CONFIG_FILE

show_versions='
import sys
from importlib.metadata import PackageNotFoundError, version

print("python", sys.version.split()[0])
for name in ("openai", "httpx", "httpx2", "pandas", "pyarrow", "mcp", "agent-framework-core",
             "agent-framework-ag-ui", "onnxruntime", "tokenizers", "huggingface-hub"):
    try:
        print(name, version(name))
    except PackageNotFoundError:
        print(name, "not installed")
'

exec uv run --no-config --resolution highest --isolated --no-project --refresh \
    --with-editable '.[agui,screen]' --with pytest \
    bash -c 'python -c "$1" && shift && exec python -m pytest "$@"' bash "$show_versions" "$@"
