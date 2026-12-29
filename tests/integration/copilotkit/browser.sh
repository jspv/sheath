#!/usr/bin/env bash
# Uses the CopilotKit example in a real browser: the chat, the approval prompt and the notes file.
# Needs Node, npm and the network. Playwright's browser goes into Playwright's usual cache.
#
#   bash tests/integration/copilotkit/browser.sh scripted   a scripted model, no API key
#   bash tests/integration/copilotkit/browser.sh live       the example as it is, with the real
#       model: costs money, and needs OPENAI_API_KEY and a container runtime
#
# A second argument, `latest`, uses the newest CopilotKit instead of the one in package-lock.json.
set -euo pipefail

mode=${1:-}
versions=${2:-locked}
if [[ $mode != scripted && $mode != live ]] || [[ $versions != locked && $versions != latest ]]; then
  echo "usage: $0 scripted|live [locked|latest]" >&2
  exit 2
fi

source "$(dirname "$0")/common.sh"

if [[ $mode == live ]]; then
  # As the example's backend finds it. The value is never printed; one with a space or an odd
  # character is refused here, because the HTTP client's error would show it.
  (cd "$repo" && "$python" - "$repo/.env") <<'PYTHON'
import os, sys
from sheath._dotenv import dotenv_values

key = dotenv_values().get("OPENAI_API_KEY") or os.environ.get("OPENAI_API_KEY")
if not key:
    sys.exit(f"live needs OPENAI_API_KEY, in the environment or in {sys.argv[1]}")
if not all("!" <= c <= "~" for c in key):
    sys.exit("OPENAI_API_KEY has a character that no key has, such as a space")
PYTHON
fi
eu_revenue=$(cd "$repo/examples/copilotkit/backend" && "$python" -c '
from mcp_server import sales_rows
print(round(sum(row["revenue"] for row in sales_rows("EU") if row["valid"]), 2))')

mkdir "$work/browser"
cp "$here/browser.mjs" "$here/package.json" "$work/browser/"
(cd "$work/browser" &&
  npm install --ignore-scripts --no-audit --no-fund &&
  # Without this, Playwright deletes browsers it thinks no other project uses.
  PLAYWRIGHT_SKIP_BROWSER_GC=1 node node_modules/playwright/cli.js install --only-shell chromium
) >"$work/playwright.log" 2>&1
command rm -f "$work/playwright.log"

build_frontend
if [[ $mode == live ]]; then
  serve "$python" -m uvicorn examples.copilotkit.backend.server:app \
    --host 127.0.0.1 --log-level warning --timeout-graceful-shutdown 2
else
  serve "$python" "$here/scripted_backend.py"
fi
node "$work/browser/browser.mjs" "$mode" "$frontend" \
  "$work/sheath-copilotkit-sessions/notes.txt" "$eu_revenue"
