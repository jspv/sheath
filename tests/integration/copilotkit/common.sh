# Shared by run.sh and browser.sh, which source it: builds the example's frontend in a temporary
# copy and serves it, against a backend of the caller's choice. The caller sets `versions` first.
# Everything started here is stopped, and the copy deleted, when the caller exits.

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
    for _ in {1..100}; do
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

# Python and Next are started directly, not through uv or npx, so that $! is the server itself.
python=$(cd "$repo" && uv run --frozen --extra agui python -c 'import sys; print(sys.executable)')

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

# Leaves the caller in the built copy, "$app".
build_frontend() {
  mkdir "$app"
  (cd "$repo/examples/copilotkit/frontend" &&
    tar cf - --exclude ./node_modules --exclude ./.next --exclude './.env*' .) | tar xf - -C "$app"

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
}

# serve <backend command...>
# Runs the command in the repository, with its port in PORT and UVICORN_PORT and its temporary
# files in "$work". Sets `backend` and `frontend` to the URLs.
serve() {
  # The ports are picked last, so that nothing else takes them during the build. The frontend
  # reads SHEATH_AGENT_URL when it starts.
  local backend_port frontend_port
  read -r backend_port frontend_port < <("$python" -c '
import socket
held = [socket.create_server(("127.0.0.1", 0)) for _ in range(2)]
print(*(s.getsockname()[1] for s in held))')
  backend=http://127.0.0.1:$backend_port
  frontend=http://127.0.0.1:$frontend_port

  (cd "$repo" && TMPDIR=$work PORT=$backend_port UVICORN_PORT=$backend_port exec "$@") \
    >"$work/backend.log" 2>&1 &
  servers+=($!)
  SHEATH_AGENT_URL=$backend/agent node "$next" start -H 127.0.0.1 -p "$frontend_port" \
    >"$work/frontend.log" 2>&1 &
  servers+=($!)
  wait_for "$backend" "${servers[0]}"
  wait_for "$frontend" "${servers[1]}"
}
