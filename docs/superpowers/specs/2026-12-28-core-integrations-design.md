# Core integrations tested before every release: design

Target: 0.6.1. Plan: [`2026-12-28-core-integrations.md`](../plans/2026-12-28-core-integrations.md).

**Goal:** AG-UI, CopilotKit and MCP are tested before every release, from this one on. Branch `fix/core-integrations` from `main`, one commit per part, failing test first. I stop before any push, merge or publish.

## 1. AG-UI tool approvals work
- **Cause, confirmed:** sheath builds a new AG-UI wrapper for each request, and the pending approval is lost with the old one. In a scratch test that kept the wrapper, "approve" ran the tool once and "reject" did not run it.
- **Fix:** keep one wrapper per conversation. If its options change between requests, carry the pending approvals over.
- **Tests:** approve, reject, edited arguments, the same reply sent twice (runs once), a reply on another thread (refused), two approvals at once, and a closed conversation.
- **Limit to document:** pending approvals are held in memory, so a restart loses them.

## 2. AG-UI and CopilotKit, end to end
- **Every push, no model cost:** start the example backend with a scripted model and send requests through the real CopilotKit runtime in Node. Cover streaming, a second turn, a frontend tool, an approval, status events and a disconnect.
- **Versions:** test the example's locked version and the latest one. The example asks for `^1.60.0`; the latest is 1.93.2.
- **Before a release:** one browser run of the example chat with a real model, including approving a tool. The example gets a small approval prompt if CopilotKit doesn't supply one.

## 3. Real MCP servers
- **Today:** tests start real servers over stdio, but only our own small ones. Nothing connects to a running HTTP server.
- **Add:** the official `server-everything` test server, pinned, over stdio and HTTP. Cover text, structured and image results, a large result becoming a handle, tool errors, and progress.
- **Also:** HTTP auth headers, a server that dies mid-call, a slow server, two conversations at once, and a server loaded from a profile.

## 4. Parquet reader gaps
- **Python's own folder, confirmed:** the reader accepts a workspace that contains the Python program it runs. Refuse it, checking both the link and its real location.
- **Hard links:** refuse if a file in the workspace is a hard link to one of the reader's package files. I won't refuse every hard-linked package, because `uv` can install packages that way.

## 5. Network check in the tests
- Cover `httpx2` as well as `httpx`, with a test that a real request is blocked through each.
- Add a GitHub job that runs the suite with the newest allowed packages. That setup found two release problems this week, and only because I ran it by hand.

## 6. Sub-agents: is "experimental" still right?
- **Verdict so far: keep it for now.** The original reason is gone, since sheath runs its own delegation code. Over 200 tests cover it, but there is only one real-model test each for declared and runtime sub-agents.
- **What blocks declared sub-agents:** they may write only to their own folder and granted paths, but `run_python` ignores that and can write across the shared workspace. The README lists this as a known issue; I left it out when I said they looked ready.
- **Do now:** enforce it in the container sandbox by mounting the workspace read-only, except the agent's folder and grants. The local sandbox can't enforce it, so say so.
- **Then check:** 5 real-model tasks for declared sub-agents (parallel work, a failure, a timeout, `continue_task`, MCP tools), and review `SubagentSpec` for names we'd regret.
- **Decide:** if all of that passes, I'll recommend dropping the label for declared sub-agents. Runtime sub-agents and messaging stay experimental.

## 7. Make it a release rule
- The tests in 2, 3 and 5 join the workflow that publishing already requires, as parallel jobs, so a failure blocks PyPI.
- Add a short release checklist to the repo for the paid and browser checks. Anything untested is raised before publishing, not after.

## Finish
- README, roadmap and changelog, then the full suite, the paid live tests and one independent review.
- **Order:** 1, 2, 3, then 4 and 5, then 6. If 6 grows, it moves to its own release and doesn't hold up 1 to 5.
- **Not included:** saving approvals across restarts, and per-agent limits in the local sandbox.
