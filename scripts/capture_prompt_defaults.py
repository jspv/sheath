"""Write tests/fixtures/prompt_defaults.json: the default instruction texts sheath sends.

The fixture pins the defaults byte for byte; tests/test_prompts.py renders the same keys
through the prompt registry and compares.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

from sheath import bundles, delegation, input_trees

OUT = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "prompt_defaults.json"
ALL = ("code", "files", "web", "deliver")


def trees() -> dict:
    return {
        "a": input_trees.InputTree("a", "inputs/a", 2, 10, "/src/a", "Quarterly sales"),
        "b": input_trees.InputTree("b", "inputs/b", 1, 5, "/src/b"),
    }


def main() -> None:
    subsets = [()] + [c for n in range(1, len(ALL) + 1) for c in itertools.combinations(ALL, n)]
    data = {
        "instructions_for": {",".join(b): bundles.instructions_for(b) for b in subsets},
        "subagent": {
            "a": bundles.subagent_instructions("a"),
            "lead/b": bundles.subagent_instructions("lead/b", ["out", "notes.md"]),
        },
        "delegation.provider": delegation._PROVIDER_NOTE,
        "delegation.top_messaging": delegation._TOP_MESSAGING_NOTE,
        "input_trees": {
            "described": input_trees.instruction({"a": trees()["a"]}),
            "plain": input_trees.instruction({"b": trees()["b"]}),
            "both": input_trees.instruction(trees()),
        },
    }
    OUT.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
