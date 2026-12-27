"""Self-eval sheath: run the data-integration sheath on 10 diverse find-and-analyze
tasks, record the tool-call trace + final answer + any error per task, and write a JSON
result file each task completes so progress can be inspected live.

Run: uv run python evals/run_evals.py [task_id ...]   (no args = all)
Requires OPENAI_API_KEY in .env. SHEATH_EVAL_MODEL picks the model (default gpt-6.1-sol);
SHEATH_EVAL_OUT picks where results/ and runs/ go (default: next to this file), so runs for
different models do not overwrite or contaminate each other. SHEATH_EVAL_BEHAVIORS turns on
behaviors by name, comma-separated (e.g. "plan,todos,verify"); unset or empty means none.
"""

import asyncio
import json
import os
import sys
import traceback
from pathlib import Path

from sheath import Behaviors, SandboxConfig, Sheath, SheathConfig

OUT = Path(os.environ.get("SHEATH_EVAL_OUT") or Path(__file__).resolve().parent)
RESULTS = OUT / "results"
RUNS = OUT / "runs"
MODEL = os.environ.get("SHEATH_EVAL_MODEL", "gpt-6.1-sol")
_BEHAVIOR_NAMES = [b.strip() for b in os.environ.get("SHEATH_EVAL_BEHAVIORS", "").split(",")
                   if b.strip()]
BEHAVIORS = Behaviors(**{name: True for name in _BEHAVIOR_NAMES})


def _short(value, limit=400):
    text = value if isinstance(value, str) else repr(value)
    return text if len(text) <= limit else text[:limit] + f"… ({len(text)} chars)"


# Each task: id, prompt, optional seed(session) to pre-load handles.
TASKS = [
    {
        "id": "t01_github_json",
        "prompt": ("Fetch https://api.github.com/repos/python/cpython and report the star "
                   "count (stargazers_count), number of open issues (open_issues_count), "
                   "and the primary language."),
    },
    {
        "id": "t02_weather_json",
        "prompt": ("Fetch current London weather from https://wttr.in/London?format=j1 and "
                   "tell me the temperature in Celsius and the weather description right now."),
    },
    {
        "id": "t03_compute_fib",
        "prompt": "Compute the 15th through 20th Fibonacci numbers (F(1)=1) and their sum.",
    },
    {
        "id": "t04_data_integration",
        "prompt": ("Two handles are loaded: 'sales' (monthly sales) and 'targets' (monthly "
                   "targets), same 6 months in order. Tell me which months beat their target "
                   "and the total amount by which sales exceeded target across those months."),
        "seed": lambda s: (
            s.store.put([100, 120, 90, 150, 80, 200], source="seed", id="sales"),
            s.store.put([110, 100, 100, 140, 120, 150], source="seed", id="targets"),
        ),
    },
    {
        "id": "t05_csv_analysis",
        "prompt": ("Here is CSV data:\nname,score\nA,80\nB,95\nC,0\nD,88\nE,0\nF,72\n"
                   "Compute the average score excluding zero (invalid) rows, say how many "
                   "rows you excluded, and name the top scorer."),
    },
    {
        "id": "t06_readme_fetch",
        "prompt": ("Fetch https://raw.githubusercontent.com/psf/requests/main/README.md and "
                   "summarize in 3 bullets what the library is and its key selling points."),
    },
    {
        "id": "t07_openai_pricing",
        "prompt": "What are the current OpenAI API prices for their flagship model (input/output per million tokens)?",
    },
    {
        "id": "t08_current_events",
        "prompt": "Who is the current CEO of OpenAI, and what major product or model did they most recently release? Verify against a current source.",
    },
    {
        "id": "t09_multi_fetch_compare",
        "prompt": ("Compare the star counts of these two repos by fetching them: "
                   "https://api.github.com/repos/microsoft/vscode and "
                   "https://api.github.com/repos/microsoft/TypeScript . "
                   "Which has more stars and by how many?"),
    },
    {
        "id": "t10_transform_and_write",
        "prompt": ("Create a CSV of the first 10 squares with header 'n,n_squared' and write "
                   "it to squares.csv, then tell me the sum of the squares."),
    },
]


async def run_task(task: dict) -> dict:
    RUNS.mkdir(parents=True, exist_ok=True)
    # Evals measure model behavior and should not require a container runtime.
    cfg = SheathConfig(root_dir=RUNS, model=MODEL, sandbox=SandboxConfig(backend="local"))
    h = Sheath(cfg, behaviors=BEHAVIORS)

    # Status events carry the emitting tool and a message, not the call arguments or result.
    events: list[dict] = []
    record = {"id": task["id"], "prompt": task["prompt"], "model": MODEL,
              "behaviors": _BEHAVIOR_NAMES}
    conv = None
    try:
        conv = await h.aopen(task["id"])
        if task.get("seed"):
            task["seed"](conv.session)
        conv.session.subscribe(
            lambda ev: events.append({"tool": ev.tool, "message": _short(ev.message, 200)}))
        result = await conv.aask(task["prompt"])
        record.update({
            "final_text": result.final_text,
            "error": result.error,
            "n_status_events": len(events),
            "tools_used": sorted({e["tool"] for e in events} - {"sheath"}),
            "trace": events,
            "handles": list(result.handles),
            "files": result.files,
            # The top agent's todo list at the end of the run (empty unless todos are on).
            "todos": [{"title": t.title, "done": t.is_complete}
                      for t in conv.session.todo_lists.get("", ([], 1))[0]],
        })
    except Exception as e:  # noqa: BLE001
        record.update({"final_text": "", "error": f"SHEATH CRASH: {type(e).__name__}: {e}",
                       "n_status_events": len(events), "trace": events,
                       "traceback": traceback.format_exc()})
    finally:
        if conv is not None:
            await conv.aclose()
    return record


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    wanted = set(sys.argv[1:])
    tasks = [t for t in TASKS if not wanted or t["id"] in wanted]
    for task in tasks:
        print(f"=== running {task['id']} ===", flush=True)
        record = asyncio.run(run_task(task))
        (RESULTS / f"{task['id']}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        status = "ERROR" if record.get("error") else "ok"
        print(f"  {task['id']}: {status} | tools={record.get('tools_used')} | "
              f"events={record.get('n_status_events')}", flush=True)
        print(f"  answer: {_short(record.get('final_text', ''), 200)}", flush=True)
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
