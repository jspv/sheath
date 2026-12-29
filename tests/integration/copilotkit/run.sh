#!/usr/bin/env bash
# Tests the CopilotKit example end to end: its frontend, built and served from a temporary copy,
# against its backend with a scripted model. Needs Node, npm and the network, but no API key.
#
#   bash tests/integration/copilotkit/run.sh locked   the versions in package-lock.json
#   bash tests/integration/copilotkit/run.sh latest   the newest CopilotKit and AG-UI client
set -euo pipefail

versions=${1:-}
if [[ $versions != locked && $versions != latest ]]; then
  echo "usage: $0 locked|latest" >&2
  exit 2
fi

source "$(dirname "$0")/common.sh"
build_frontend
serve "$python" "$here/scripted_backend.py"
cp "$here/run.mjs" "$app/"
node run.mjs "$frontend/api/copilotkit" "$backend"
