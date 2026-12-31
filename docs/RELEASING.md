# Releasing

MCP servers, AG-UI and CopilotKit are core to sheath, so they are tested before every release. If
something below was not tested, or failed, raise it **before publishing** and decide then whether
to wait. Don't leave it for the release notes to reveal.

## What CI covers

`.github/workflows/tests.yml` runs on every push and pull request, and again when a GitHub Release
is published. Nothing goes to PyPI unless every job passes. It needs no API key: a scripted model
stands in for the real one.

| Job | What it tests |
|---|---|
| `test` | Lint, and the suite without its live tests (real Docling is one of them), on Python 3.12 and 3.13, with the versions in `uv.lock`; the container sandbox with Podman |
| `copilotkit` | The CopilotKit example, built and driven by CopilotKit's own client: streaming, a second turn, a frontend tool, approvals, status, a dropped request. With the locked versions and the newest |
| `browser` | The example's page in a headless browser: approving and rejecting, two calls at once, hidden characters in the prompt. With the locked versions and the newest |
| `mcp` | The official MCP test server, over stdio and HTTP. With the packages in `uv.lock` and the newest |
| `newest` | The same suite with the newest packages `pyproject.toml` allows, on Python 3.13. Without the official MCP server, which `mcp` tests |
| `docker` | The container sandbox with Docker |

The `latest` runs of `copilotkit` and `browser`, the `newest` run of `mcp`, and `newest` install
what was published that day, so they can fail without a change in sheath. Find out why
before releasing: new users get those versions.

## What to run by hand

CI doesn't cover the real model (in the browser or without it), document parsing with Docling, the
content screen's real classifier, or a Mac. Run these on the commit
to be released, from the repository, with `OPENAI_API_KEY` and `TAVILY_API_KEY` in `.env` and a
container runtime running.

**1. The live tests.** Real model calls: **this costs money.** Only the Docling tests and the
content screen's are free. Docling downloads models the first time; the screen's classifier (about
142 MB) is fetched by the first command.

```bash
uv run --extra screen sheath-prefetch-screen
SHEATH_LIVE=1 SHEATH_LIVE_AGUI=1 SHEATH_LIVE_DOCLING=1 SHEATH_LIVE_SCREEN=1 \
  uv run --extra agui --extra docling --extra screen pytest -rs tests/test_*live*.py
```

`SHEATH_LIVE` covers the agent, web search, profiles and sub-agents, `SHEATH_LIVE_AGUI` the AG-UI
stream, `SHEATH_LIVE_DOCLING` document parsing, and `SHEATH_LIVE_SCREEN` the content screen's
default classifier with its real files. `-rs` lists what was skipped. A skipped test
was not tested.

**2. The CopilotKit example in a browser, with the real model.** It asks a question about data
from an MCP server, and approves and rejects a tool call. **This costs money.** It needs Node 24
and downloads a browser.

```bash
bash tests/integration/copilotkit/browser.sh live
```

**3. The full suite on a Mac,** if the sandbox or file handling changed. CI runs only on Linux.
This is free.

```bash
uv run --extra agui --extra docling --extra screen pytest -rs
```

**4. Whether the content screen's default classifier is still maintained.** Look at
[its repository](https://huggingface.co/patronus-studio/wolf-defender-prompt-injection-small): is it
still there, not archived, with a named maintainer and a release in the last six months, and under the
same licence? sheath pins a revision, so nothing changes for users by itself. If a newer revision
exists, measure it with `evals/screen_bench.py` before moving the pin. If the repository is
abandoned, raise it: choosing another default is a release task.

## Before publishing

1. CI is green on the commit to be released.
2. The checks above were run on that commit. Note each result: passed, failed or not run, with the
   model and the versions used.
3. Anything failed, skipped or not run has been raised and decided on.
4. The version in `sheath/__init__.py` is raised, and "Unreleased" in `CHANGELOG.md` has become
   that version with its date.
5. The release notes hold the changelog entry and the results from step 2. Leave out keys and
   personal data.

Then publish a GitHub Release with the tag `v<version>`. That starts
`.github/workflows/publish.yml`, which runs all the tests again and uploads to PyPI. A version on
PyPI can't be replaced.
