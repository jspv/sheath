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

here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
work=$(mktemp -d)
app=$work/frontend
servers=()

export NEXT_TELEMETRY_DISABLED=1 COPILOTKIT_TELEMETRY_DISABLED=true

finish() {
  status=$?
  trap - EXIT
  for pid in ${servers[@]+"${servers[@]}"}; do
    kill "$pid" 2>/dev/null || true
  done
  for pid in ${servers[@]+"${servers[@]}"}; do
    for _ in {1..50}; do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.1
    done
    kill -9 "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  if ((status != 0)); then
    for log in "$work"/*.log; do
      if [[ -s $log ]]; then
        echo "--- $(basename "$log")"
        tail -n 40 "$log"
      fi
    done
  fi
  command rm -rf "$work"
  exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# wait_for <url> <pid of its server>
wait_for() {
  for _ in {1..300}; do
    curl --silent --output /dev/null --max-time 2 "$1" 2>/dev/null && return
    kill -0 "$2" 2>/dev/null || break
    sleep 0.1
  done
  echo "nothing answers at $1" >&2
  return 1
}

mkdir "$app"
(cd "$repo/examples/copilotkit/frontend" &&
  tar cf - --exclude ./node_modules --exclude ./.next --exclude './.env*' .) | tar xf - -C "$app"
cp "$here/run.mjs" "$app/"

cd "$app"
{
  if [[ $versions == locked ]]; then
    npm ci --ignore-scripts --no-audit --no-fund
  else
    npm install --ignore-scripts --no-audit --no-fund @copilotkit/react-core@latest \
      @copilotkit/react-ui@latest @copilotkit/runtime@latest @ag-ui/client@latest
  fi
} >"$work/install.log" 2>&1
command rm -f "$work/install.log" # a later failure is not about this
node -p '["@copilotkit/core", "@copilotkit/runtime", "@ag-ui/client", "next"].map((name) =>
  `${name} ${require(`./node_modules/${name}/package.json`).version}`).join(", ")'

next=node_modules/next/dist/bin/next
node "$next" build >"$work/build.log" 2>&1
command rm -f "$work/build.log"

# Python and Next are started directly, not through uv or npx, so that $! is the server itself.
python=$(cd "$repo" && uv run --frozen --extra agui python -c 'import sys; print(sys.executable)')
# The ports are picked last, so that nothing else takes them during the build. The frontend reads
# SHEATH_AGENT_URL when it starts.
read -r backend_port frontend_port < <("$python" -c '
import socket
held = [socket.create_server(("127.0.0.1", 0)) for _ in range(2)]
print(*(s.getsockname()[1] for s in held))')
backend=http://127.0.0.1:$backend_port
frontend=http://127.0.0.1:$frontend_port
export SHEATH_AGENT_URL=$backend/agent

PORT=$backend_port "$python" "$here/scripted_backend.py" >"$work/backend.log" 2>&1 &
servers+=($!)
node "$next" start -H 127.0.0.1 -p "$frontend_port" >"$work/frontend.log" 2>&1 &
servers+=($!)
wait_for "$backend/ran" "${servers[0]}"
wait_for "$frontend" "${servers[1]}"

node run.mjs "$frontend/api/copilotkit" "$backend"
