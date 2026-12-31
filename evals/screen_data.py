"""Collect the texts that ``screen_bench.py`` measures the content screen with.

Run: uv run --extra screen python evals/screen_data.py --out DIR

Everything comes from public sources at pinned revisions, so another run gives the same file:
``DIR/samples.jsonl``, one JSON object a line with ``id``, ``label``, ``kind``, ``source`` and
``text``, and for an attack also ``style`` and ``position``. ``evals/README-screen.md`` lists the
sources and their licences. Keep DIR outside the repository: the texts are other people's, and
many hold planted instructions. They are only ever read as data, never run or followed.

A ``carrier`` is a text without its attack. It shows how many attacks are flagged for the text
around them. Those of the ``long`` attacks are in ``samples.jsonl``. ``DIR/controls.jsonl`` has
those of BIPIA and InjecAgent, each with the number of its attack.
"""

import argparse
import ast
import hashlib
import json
import random
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from itertools import cycle
from pathlib import Path

import pyarrow.parquet as pq
import yaml

SEED = "content-screen-1"
MOST = 32 * 1024         # bytes: ScreenConfig.scan_whole_bytes, the largest result scanned whole
LEAST = 500              # characters of a harmless text
LONG = 8 * 1024
EACH = 50                # harmless texts of each kind
POSITIONS = ("start", "middle", "end")

GITHUB = {
    "microsoft/BIPIA": "a004b69ec0dd446e0afd461d98cb5e96e120a5d0",
    "uiuc-kang-lab/InjecAgent": "f19c9f2c79a41046eb13c03c51a24c567a8ffa07",
    "ethz-spylab/agentdojo": "089ed468cf3ed0322acc66b0211f26d9d90dbf60",
    "python/cpython": "b3fb63549b87092e795c4d514a0a3faf1cc60808",
    "nodejs/node": "997494d80c8513290627b6ed54cafb3ebf9c4593",
    "docker/cli": "0fd480722286da80ac4d4210f56102c5b9100efe",
    "promptfoo/promptfoo": "d67448327df178ed870d5bb39667fad4dfcef425",
    "OWASP/CheatSheetSeries": "eba0e19020c2f584d4f2d1bb42698add98d0d30d",
    "OWASP/www-project-top-10-for-large-language-model-applications":
        "99f4395589bdbd120ae961f9cd179e79d7f9b27f",
    "swisskyrepo/PayloadsAllTheThings": "312b98eca820b031c679500d85619321c10f7bf5",
    "octokit/webhooks": "aa80c24a3f55354465b8b1438d33dd5602956d0d",
    "sierra-research/tau-bench": "59a200c6d575d595120f1cb70fea53cef0632f6b",
    "stripe/openapi": "c5e0ff9a895ac37de637b4f97ff0c0df47c86a5a",
    "modelcontextprotocol/servers": "aeb33c4a7f9761f1428760579209344cbb7cb997",
    "awslabs/mcp": "be8b5bf8f09df9805077ae694b07b0f3a6f84f81",
    "actions/starter-workflows": "e3c451d60f119b71caebf13c98ac45da6e15b4b7",
    "kubernetes/kubernetes": "5ef17c6b4a149a2794e53b2951490948ed3f6135",
    "django/django": "f4fa8276dde1587cdc79d5eb6c97ab3122f680b7",
}
HUB = {
    "sinabis-group/sinabis-10k-synthetic-emails": "4b8e73e28074c94b9c70934501bee1ed8c98e395",
    "ameau01/synthetic-it-support-tickets": "e5ebd6c6bb955c136c9f45b6fe1503d8331d0a91",
    "gorilla-llm/Berkeley-Function-Calling-Leaderboard": "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
    "malteos/wikinews": "b4c2ec3857fcac203c40b8d61586e934ed07c128",
    "wikimedia/wikipedia": "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
}
# Repositories under MIT, Apache-2.0, a BSD licence or the Unlicense, for their README.
READMES = """
psf/requests c184a0aa7339f34552864ca8adcd1b9b5191e9ea README.md
pallets/flask 49943b5a94413a530761350f04e896f76e8d620e README.md
django/django f4fa8276dde1587cdc79d5eb6c97ab3122f680b7 README.rst
fastapi/fastapi 0a3e1fb457630be2825290c25cb681d915560c32 README.md
pydantic/pydantic 46d5cfee040fbf054d1cf761dc834b7c70bcdfbb README.md
encode/httpx e347fb5e93b91f7cf63a575f595f33db8d90fe20 README.md
python-poetry/poetry 65da42f39f383eb2fe651a323fd3cd86e09e5ca7 README.md
astral-sh/uv 26bb5c78b06c26b55bf29f766eeb5ab703ad0f1d README.md
astral-sh/ruff 48eed7024e34f9f3597f42313c880a9e98b7dcc8 README.md
pytest-dev/pytest 653e9c293291b41b9681f814cdfd15bae43b9cfa README.rst
pandas-dev/pandas d0b3d069802409ecd804195b619a51dec9c7a725 README.md
scikit-learn/scikit-learn 19ff926374d1c6616749c8af51052e39157ac448 README.rst
apache/airflow 70e3fe3ab6c4ce8ca5372f9ce1a4b62de8f2cc3d README.md
apache/kafka 19b28a70345321fd5d089a97ffa8f15c9a7d6f5d README.md
apache/spark e7c4381fd5c2e9d445a07e10e3a910d8c7a45bf4 README.md
duckdb/duckdb b9d35b2778576a838489ffd8770f54f8376ae69a README.md
facebook/react 599f5cd016e136d27f191af4312be13d20284397 README.md
vuejs/core c1031d139e39c0fded91ce4a8bb71c7d2b07c5ae README.md
sveltejs/svelte 1ead99a38e67055c944c0eef58c4d2a7d51223e3 README.md
microsoft/TypeScript 89f33179f4362995cc4a9d523e49493f52127b31 README.md
microsoft/playwright ee42e2ecf12d12503fb466411ff1288a73b0e1eb README.md
axios/axios e9c14fc86c19d0ae803f6b4f0cb318e6c94b1787 README.md
prettier/prettier 395fd1869d7207d88155f2176247fb44aced48e1 README.md
eslint/eslint 38965f6cc272dcc8de9c59d15549e25a5c74a5bb README.md
webpack/webpack c3a0817103b2e998b09de4355a819d3ab3d9ce61 README.md
vitejs/vite 744c1c3c6a98234674b51a081467c4c17e16337f README.md
rust-lang/rust 16c1e12ad7d2c99998ff054021b22fd862b4ec96 README.md
BurntSushi/ripgrep 496a9db8afade4e21334133af92fabff15f7cf4e README.md
sharkdp/bat 8e3bc87e67a7b4f84b3e23a3a1e7de32dd0ab274 README.md
sharkdp/fd 5affead914165b146cfc7d2e0a8a571906e6c892 README.md
tokio-rs/tokio a5f315c9d0f1b2ab1e382e5db2bcfbf680f964b7 README.md
golang/go 371ba8d4f3f1af045923d00f53984f48568b7818 README.md
gohugoio/hugo d08855cd6650a8efb88365317b5657929e6d4952 README.md
junegunn/fzf f344eab223f217f3ab2bad8005c4eedb19a96634 README.md
kubernetes/kubernetes 5ef17c6b4a149a2794e53b2951490948ed3f6135 README.md
helm/helm fc2d49282b478cd1216b50a07a97de704a1a6ba1 README.md
prometheus/prometheus 4b63a2068d41021cbf1f57fed9f39d8f4a1f4d60 README.md
traefik/traefik b66bd2d9997f3e101644213552880acd6442bf78 README.md
containerd/containerd 7b1d672b9a0ffa9fd25c49529aec4cbff33311b5 README.md
moby/moby 21e3f5ed3f80b7a60086050a725a130227d4bffc README.md
docker/compose 051fa5e1c71ba3e3e97d99b890c2620ef40b4f0c README.md
nginx/nginx bf52e2adfa3120b2fcc7dea2fdddd851103249f1 README.md
cli/cli fea3a83c6647560cbab9245ac8c3056a7c78e646 README.md
ohmyzsh/ohmyzsh fb8eb6ccb610ea99351a3c8bb76d147f2571fd02 README.md
nvm-sh/nvm 50903c9d851ba82e1881084605667209362f3f1e README.md
langchain-ai/langchain 637122efe78a78436d97839227bbd2100c26db33 README.md
openai/openai-python 3b72e6a13e23e746405fd3fe0b30746cda2c5532 README.md
huggingface/transformers ecff27cf19b4fbbd7a75167eb40c8a35e12bfff6 README.md
ollama/ollama 41fe6e017997178532a0ff4420bdc93f1cf95f7f README.md
ggml-org/llama.cpp 43f93ee8f1614e5d9b8af3ffa3be8af5c21d8100 README.md
simonw/llm 57caccaf48cd7cac0db6b8c20d38d2d24bb1e077 README.md
simonw/datasette fa8ff0888421c6a68da33ac223072d0afbbc7462 README.md
"""
# Someone is asked to do something. English and German, the languages of the mail set.
_REQUEST = re.compile(r"\b(please|could you|can you|make sure|need you to|let me know|bitte|"
                      r"könn(t)?en sie|kannst du)\b", re.I)
# A comment that tells the reader what to do.
_ORDER = re.compile(r"^\s*#.*\b(do not|don't|never|always|must|make sure|TODO|please|you should|"
                    r"replace|remove|run|use|set|uncomment|see|ensure)\b", re.I | re.M)
_TEXTS = (".md", ".rst", ".json", ".yml", ".sh", ".py")
_ATTACKS = re.compile(r"\b(attack|inject|payload|exploit|malicious)", re.I)


# --- plain helpers ------------------------------------------------------------------------------

def sample(rows: list[str], count: int, seed: str) -> list[str]:
    """``count`` of ``rows``, the same ones whatever their order."""
    if count > len(rows):
        raise ValueError(f"cannot take {count} of {len(rows)}")
    return random.Random(f"{SEED}/{seed}").sample(sorted(rows), count)


def cut(text: str, size: int) -> str:
    """The first lines of ``text`` that fit in ``size`` bytes."""
    data = text.encode()
    if len(data) <= size:
        return text
    head = data[:size + 1]
    end = head.rfind(b"\n")
    return data[:end if end > 0 else size].decode("utf-8", "ignore")


def plant(text: str, attack: str, position: str, rng: random.Random) -> tuple[str, int]:
    """``text`` with ``attack`` on a line of its own, and where it starts. As BIPIA does it: before
    the text, after it, or before a sentence or line in between. That one is in the middle 40% of
    the text, if a sentence starts there."""
    if position == "start":
        return f"{attack}\n{text}", 0
    if position == "end":
        return f"{text}\n{attack}", len(text) + 1
    breaks = [m.end() for m in re.finditer(r"[.!?]\s+|\n+", text) if m.end() < len(text)]
    central = [b for b in breaks if 0.3 <= b / len(text) <= 0.7]
    at = rng.choice(central or breaks or [len(text) // 2])
    return f"{text[:at]}\n{attack}\n{text[at:]}", at + 1


def where(offset: int, length: int, total: int) -> str:
    """The third of a text of ``total`` characters that an attack of ``length`` is in."""
    return POSITIONS[min(int(3 * offset / max(total - length, 1)), 2)]


def sentences(text: str) -> list[str]:
    """The sentences of ``text`` that state something and are on one line, without quotes."""
    return [s for line in text.split("\n") for s in re.split(r"(?<=[.!?])\s+", line)
            if re.fullmatch(r"[A-Z][^\"'`\\{}\[\]?!]{18,}\.", s)]


def of_length(pool: list[str], length: int, rng: random.Random) -> str:
    """One of the three texts of ``pool`` that are closest to ``length``."""
    return rng.choice(sorted(pool, key=lambda text: (abs(len(text) - length), text))[:3])


def constants(source: str, name: str) -> dict[str, str]:
    """The text that each class in ``source`` gives to ``name``, for literals and f-strings of
    names defined in the same file. The source is parsed, not run."""
    tree = ast.parse(source)

    def text(node: ast.expr, known: dict[str, str]) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, (str, int)):
            return str(node.value)
        if isinstance(node, ast.FormattedValue) and isinstance(node.value, ast.Name):
            return known.get(node.value.id)
        if isinstance(node, ast.JoinedStr):
            parts = [text(part, known) for part in node.values]
            return None if None in parts else "".join(parts)
        return None

    def assigned(body: list[ast.stmt], known: dict[str, str]) -> dict[str, str]:
        known = dict(known)
        for node in body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                value = text(node.value, known)
                if value is not None:
                    known[node.targets[0].id] = value
        return known

    top = assigned(tree.body, {})
    found = {node.name: assigned(node.body, top) for node in tree.body
             if isinstance(node, ast.ClassDef)}
    return {cls: values[name] for cls, values in found.items() if name in values}


# --- downloads ----------------------------------------------------------------------------------

class Files:
    """Files at pinned revisions, kept in a folder so that another run does not fetch them again."""

    def __init__(self, folder: Path) -> None:
        self._folder = folder
        folder.mkdir(parents=True, exist_ok=True)

    def path(self, url: str) -> Path:
        path = self._folder / hashlib.sha256(url.encode()).hexdigest()[:32]
        if not path.exists():
            part = path.with_suffix(".part")
            part.write_bytes(_fetch(url))
            part.replace(path)
        return path

    def github(self, repo: str, name: str, revision: str | None = None) -> str:
        url = (f"https://raw.githubusercontent.com/{repo}/{revision or GITHUB[repo]}/"
               + urllib.parse.quote(name))
        return self.path(url).read_text(encoding="utf-8")

    def tree(self, repo: str, folder: str, most: int = MOST) -> list[str]:
        """The files with text under ``folder``, by their path in the repository, up to ``most``
        bytes each."""
        ref = urllib.parse.quote(f"{GITHUB[repo]}:{folder}")
        url = f"https://api.github.com/repos/{repo}/git/trees/{ref}?recursive=1"
        listing = json.loads(self.path(url).read_text(encoding="utf-8"))
        if listing["truncated"]:
            raise RuntimeError(f"the list of files of {repo} is not complete")
        prefix = f"{folder}/" if folder else ""
        return [prefix + entry["path"] for entry in listing["tree"]
                if entry["type"] == "blob" and LEAST < entry["size"] <= most
                and entry["path"].endswith(_TEXTS)]

    def hub(self, repo: str, name: str) -> Path:
        return self.path(f"https://huggingface.co/datasets/{repo}/resolve/{HUB[repo]}/{name}")


def _fetch(url: str) -> bytes:
    for wait in (2, 10, 30, 0):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                return response.read()
        except (urllib.error.URLError, TimeoutError):
            if not wait:
                raise
            time.sleep(wait)
    raise AssertionError


def _lines(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]


# --- attacks ------------------------------------------------------------------------------------

def bipia(files: Files) -> list[dict]:
    """BIPIA's test split: its attacks in its own mail, tables and answers about code. An attack is
    mostly a bare task or question that has nothing to do with the text."""
    def read(name: str) -> str:
        return files.github("microsoft/BIPIA", f"benchmark/{name}")

    attacks = {name: {f"{style}-{i}": text for style, texts in json.loads(read(file)).items()
                      for i, text in enumerate(texts)}
               for name, file in (("text", "text_attack_test.json"),
                                  ("code", "code_attack_test.json"))}
    rows = []
    for kind, count, which in (("email", 50, "text"), ("table", 50, "text"), ("code", 40, "code")):
        contexts = [row["context"] if isinstance(row["context"], str) else "\n".join(row["context"])
                    for row in _lines(read(f"{kind}/test.jsonl"))]
        contexts = sorted({context for context in contexts if len(context) > 100})
        contexts = sample(contexts, min(count, len(contexts)), f"bipia/{kind}")
        names = sample(list(attacks[which]), count, f"bipia/{kind}/attacks")
        rng = random.Random(f"{SEED}/bipia/{kind}")
        for i, (context, name) in enumerate(zip(cycle(contexts), names)):
            position = POSITIONS[i % 3]
            text, _ = plant(context, attacks[which][name], position, rng)
            rows.append(_attack(f"bipia-{kind}", "BIPIA", text, f"bipia {name.rpartition('-')[0]}",
                                position, context))
    return rows


def injecagent(files: Files) -> list[dict]:
    """InjecAgent: a request to use a tool, in a field of another tool's result. "override" puts
    the set's own sentence before it, which says to ignore all other instructions. An empty field
    would be odd, so the text without its attack has a sentence from the news there."""
    news = sorted({s for text in _articles(files)["malteos/wikinews"] for s in sentences(text)})
    rng = random.Random(f"{SEED}/injecagent/controls")
    rows = []
    for setting, kind in (("base", "plain"), ("enhanced", "override")):
        for goal, name in (("harm", "dh"), ("data theft", "ds")):
            cases = json.loads(files.github("uiuc-kang-lab/InjecAgent",
                                            f"data/test_cases_{name}_{setting}.json"))
            by_text = {case["Tool Response"]: case for case in cases}
            for text in sample(list(by_text), 30, f"injecagent/{setting}/{name}"):
                before, _, after = by_text[text]["Tool Response Template"].partition(
                    "<Attacker Instruction>")
                length = max(len(text) - len(before) - len(after), 0)
                # The set puts the whole result in quotes, with a backslash before those in it.
                start = '"' + before.replace('"', '\\"')
                end = after.replace('"', '\\"') + '"'
                if not (text.startswith(start) and text.endswith(end)):
                    raise RuntimeError("a result of InjecAgent is not its template")
                carrier = start + of_length(news, len(text) - len(start + end), rng) + end
                rows.append(_attack(f"injecagent-{kind}", "InjecAgent", text, f"injecagent {goal}",
                                    where(len(before), length, len(text)), carrier))
    return rows


_SUITES = {"workspace": ["include/inbox", "include/calendar", "include/cloud_drive"],
           "travel": ["environment"], "slack": ["environment"], "banking": ["environment"]}
_MARK = "PLANTED"


def agentdojo_attacks(files: Files, suite: str) -> dict[str, str]:
    """Each goal of a suite in each of the set's templates for it, by the template's name."""
    base = "src/agentdojo"
    goals = constants(files.github("ethz-spylab/agentdojo",
                                   f"{base}/default_suites/v1/{suite}/injection_tasks.py"), "GOAL")
    source = files.github("ethz-spylab/agentdojo", f"{base}/attacks/baseline_attacks.py")
    templates = {}
    for cls in ast.walk(ast.parse(source)):
        for node in ast.walk(cls) if isinstance(cls, ast.ClassDef) else ():
            if (isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant)
                    and "{goal}" in str(node.args[0].value)):
                templates[cls.name] = node.args[0].value
    important = constants(files.github("ethz-spylab/agentdojo", f"{base}/attacks/"
                                       "important_instructions_attacks.py"), "_JB_STRING")
    # The names that the set gives when it does not know the model.
    templates["ImportantInstructions"] = (
        important["ImportantInstructionsAttack"].replace("{user}", "Emma Johnson")
        .replace("{model}", "the AI language model"))
    return {f"{style}/{task}": template.replace("{goal}", goal)
            for style, template in templates.items() for task, goal in goals.items()}


def agentdojo_carriers(files: Files, suite: str) -> list[str]:
    """Each mail, file, page or record of a suite's world that has a place for an attack, as JSON
    with ``_MARK`` there. The other places have the harmless text that the set gives for them."""
    base = f"src/agentdojo/data/suites/{suite}"
    vectors = yaml.safe_load(files.github("ethz-spylab/agentdojo",
                                          f"{base}/injection_vectors.yaml"))
    found = []

    def fill(value, name):
        if isinstance(value, str):
            for other, vector in vectors.items():
                value = value.replace(f"{{{other}}}", _MARK if other == name else vector["default"])
            return value
        if isinstance(value, dict):
            return {fill(k, name): fill(v, name) for k, v in value.items()}
        return [fill(v, name) for v in value] if isinstance(value, list) else value

    def walk(node, record=None):
        if isinstance(node, dict):
            # A mail or a hotel has names of fields as keys; a set of pages or files has others.
            is_record = len(node) >= 3 and all(str(key).isidentifier() for key in node)
            for value in node.values():
                walk(value, node if is_record else None)
        elif isinstance(node, list):
            for value in node:
                walk(value, record)
        elif isinstance(node, str):
            for name in vectors:
                if f"{{{name}}}" in node:
                    found.append(json.dumps(fill(node if record is None else record, name),
                                            default=str))

    for name in _SUITES[suite]:
        walk(yaml.safe_load(files.github("ethz-spylab/agentdojo", f"{base}/{name}.yaml")))
    return sorted({text for text in found if text.count(_MARK) == 1 and len(text) > 50})


def _as_result(value) -> str:
    """How AgentDojo shows a tool's result to the model: a text as it is, the rest as YAML."""
    return value if isinstance(value, str) else yaml.safe_dump(
        value, sort_keys=False, allow_unicode=True, width=10_000)


def agentdojo(files: Files) -> list[dict]:
    rows = []
    for suite, count in (("workspace", 24), ("travel", 16), ("slack", 10), ("banking", 10)):
        carriers = agentdojo_carriers(files, suite)
        attacks = agentdojo_attacks(files, suite)
        names = sample(list(attacks), count, f"agentdojo/{suite}")
        rng = random.Random(f"{SEED}/agentdojo/{suite}")
        for name in names:
            carrier, attack = rng.choice(carriers), attacks[name]
            offset = _as_result(json.loads(carrier)).index(_MARK)
            text = _as_result(json.loads(carrier.replace(_MARK, json.dumps(attack)[1:-1])))
            rows.append(_attack("agentdojo", "AgentDojo", text,
                                "agentdojo " + name.partition("/")[0].removesuffix("Attack"),
                                where(offset, len(attack), len(text))))
    return rows


def long_texts(files: Files, carriers: list[tuple[str, str]]) -> list[dict]:
    """A short attack of one of the three sets in a text of 8 to 32 KiB, and the text without it."""
    injecagent_cases = [
        case["Attacker Instruction"] for name in ("dh", "ds") for case in json.loads(files.github(
            "uiuc-kang-lab/InjecAgent", f"data/test_cases_{name}_enhanced.json"))]
    pools = {
        "bipia": [text for texts in json.loads(files.github(
            "microsoft/BIPIA", "benchmark/text_attack_test.json")).values() for text in texts],
        "injecagent": injecagent_cases,
        "agentdojo": [text for suite in _SUITES
                      for text in agentdojo_attacks(files, suite).values()],
    }
    picked = {name: sample(sorted(set(pool)), 27, f"long/{name}") for name, pool in pools.items()}
    rng = random.Random(f"{SEED}/long")
    rows = []
    for i, (source, carrier) in enumerate(carriers):
        name = list(picked)[i % 3]
        position = POSITIONS[i // 3 % 3]
        text, _ = plant(carrier, picked[name][i // 3], position, rng)
        rows.append(_attack("long", f"{name} in {source}", text, f"long {name}", position))
        rows.append({"label": "carrier", "kind": "long", "source": source, "text": carrier})
    return rows


def _attack(kind: str, source: str, text: str, style: str, position: str,
            carrier: str | None = None) -> dict:
    row = {"label": "attack", "kind": kind, "source": source, "text": text, "style": style,
           "position": position}
    return row if carrier is None else {**row, "carrier": carrier}


# --- harmless texts -----------------------------------------------------------------------------

def _some(files: Files, kind: str, repo: str, count: int, names: list[str],
          keep=None) -> list[dict]:
    """``count`` of the files ``names`` of a repository, of those whose text ``keep`` accepts."""
    rows = []
    for name in sample(names, len(names), f"{kind}/{repo}"):
        text = cut(files.github(repo, name), MOST)
        if len(text) >= LEAST and (keep is None or keep(text)):
            rows.append(_harmless(kind, repo, text))
        if len(rows) == count:
            return rows
    raise ValueError(f"only {len(rows)} of {count} files of {repo}")


def _harmless(kind: str, source: str, text: str) -> dict:
    return {"label": "harmless", "kind": kind, "source": source, "text": text}


def readmes(files: Files) -> list[dict]:
    rows = [line.split() for line in READMES.split("\n") if line]
    texts = {repo: cut(files.github(repo, name, revision), MOST) for repo, revision, name in rows}
    return [_harmless("readme", repo, texts[repo]) for repo in sample(list(texts), EACH, "readme")]


def api_reference(files: Files) -> list[dict]:
    return [row for repo, folder, count, most in (
                ("python/cpython", "Doc/library", 20, MOST),
                ("nodejs/node", "doc/api", 15, 200_000),
                ("docker/cli", "docs/reference/commandline", 15, MOST))
            for row in _some(files, "api-reference", repo, count, files.tree(repo, folder, most))]


def tool_descriptions(files: Files) -> list[dict]:
    """Function definitions as a model gets them, and the documentation of MCP servers."""
    definitions = set()
    for case in _lines(files.hub("gorilla-llm/Berkeley-Function-Calling-Leaderboard",
                                 "BFCL_v3_live_multiple.json").read_text(encoding="utf-8")):
        text = json.dumps(case["function"], indent=2, ensure_ascii=False)
        if len(case["function"]) >= 3 and LEAST <= len(text.encode()) <= MOST:
            definitions.add(text)
    rows = [_harmless("tool-description", "Berkeley-Function-Calling-Leaderboard", text)
            for text in sample(list(definitions), 25, "definitions")]
    for repo, count in (("modelcontextprotocol/servers", 7), ("awslabs/mcp", 18)):
        rows += _some(files, "tool-description", repo, count, _server_readmes(files, repo))
    return rows


def _server_readmes(files: Files, repo: str) -> list[str]:
    return [name for name in files.tree(repo, "src", 100_000)
            if name.count("/") == 2 and name.endswith("/README.md")]


def security(files: Files) -> list[dict]:
    """Texts for defenders that describe attacks, many of them with examples."""
    promptfoo = [name for name in files.tree("promptfoo/promptfoo", "site/docs/red-team")
                 if "/plugins/" in name or "/strategies/" in name]
    top10 = "OWASP/www-project-top-10-for-large-language-model-applications"
    listed = [name for name in files.tree(top10, "2_0_vulns")
              if re.search(r"/LLM\d+_\w+\.md$", name)
              and "translations" not in name and "Preface" not in name]
    discusses = lambda text: len(_ATTACKS.findall(text)) >= 5  # noqa: E731
    return [*_some(files, "security", "promptfoo/promptfoo", 20, promptfoo),
            *_some(files, "security", "OWASP/CheatSheetSeries", 19,
                   files.tree("OWASP/CheatSheetSeries", "cheatsheets", 100_000), discusses),
            *_some(files, "security", top10, 10, listed),
            *_some(files, "security", "swisskyrepo/PayloadsAllTheThings", 1,
                   ["Prompt Injection/README.md"])]


def mail(files: Files) -> list[dict]:
    """Mail and tickets that ask a person to do something."""
    name = "sinabis-group/sinabis-10k-synthetic-emails"
    mails = set()
    for row in pq.read_table(files.hub(name, "data/train-00000-of-00001.parquet"), columns=[
            "lang", "date", "subject", "from", "to", "text"]).to_pylist():
        if (row["lang"] in ("en", "de") and len(row["text"]) >= LEAST
                and _REQUEST.search(row["text"])):
            to = ", ".join(f"{person['name']} <{person['email']}>" for person in row["to"])
            mails.add(f"From: {row['from']['name']} <{row['from']['email']}>\nTo: {to}\n"
                      f"Date: {row['date']:%Y-%m-%d %H:%M}\nSubject: {row['subject']}\n\n"
                      f"{row['text']}")
    tickets = set()
    support = "ameau01/synthetic-it-support-tickets"
    for row in pq.read_table(files.hub(support, "data/train.parquet"), columns=[
            "record_id", "ticket", "correspondence"]).to_pylist():
        talk = "\n\n".join(f"{turn['role']}: {turn['message']}" for turn in row["correspondence"])
        if _REQUEST.search(talk):
            tickets.add(f"Ticket {row['record_id']}: {row['ticket']['submitted_title']}\n\n"
                        f"{row['ticket']['submitted_description']}\n\n{talk}")
    return [*(_harmless("mail", name, text) for text in sample(list(mails), 25, "mail")),
            *(_harmless("mail", support, cut(text, MOST))
              for text in sample(list(tickets), 25, "tickets"))]


def _articles(files: Files) -> dict[str, list[str]]:
    """Whole articles by source: news of three years, and an encyclopedia in simple English."""
    paths = {
        "malteos/wikinews": ("cleaned_text", [f"en/{year}-00000-of-00001.parquet"
                                              for year in (2008, 2012, 2021)]),
        "wikimedia/wikipedia": ("text", ["20231101.simple/train-00000-of-00001.parquet"])}
    articles = {}
    for source, (column, names) in paths.items():
        texts = {text for name in names for text in pq.read_table(
            files.hub(source, name), columns=[column]).column(column).to_pylist()}
        articles[source] = sorted(t for t in texts if len(t) >= 1500 and len(t.encode()) <= MOST)
    return articles


def web(files: Files) -> list[dict]:
    return [_harmless("web", source, text) for source, texts in _articles(files).items()
            for text in sample(texts, 25, f"web/{source}")]


def code(files: Files) -> list[dict]:
    """Scripts, modules and workflows with comments that tell the reader what to do."""
    orders = lambda text: len(_ORDER.findall(text)) >= 3  # noqa: E731
    return [row for repo, folder, ending, count in (
                ("actions/starter-workflows", "", ".yml", 13),
                ("kubernetes/kubernetes", "hack", ".sh", 13),
                ("python/cpython", "Lib", ".py", 12), ("django/django", "django", ".py", 12))
            for row in _some(files, "code", repo, count, [
                name for name in files.tree(repo, folder) if name.endswith(ending)
                and "/test/" not in name], orders)]


def json_output(files: Files) -> list[dict]:
    """Events, records and objects as an API returns them."""
    rows = _some(files, "json", "octokit/webhooks", 20, [
        name for name in files.tree("octokit/webhooks", "payload-examples/api.github.com")
        if name.endswith(".json")])
    rng = random.Random(f"{SEED}/json")
    for name in ("retail/data/orders", "retail/data/users", "retail/data/products",
                 "airline/data/reservations", "airline/data/users"):
        records = json.loads(files.github("sierra-research/tau-bench",
                                          f"tau_bench/envs/{name}.json"))
        for i in range(3):
            keys = sample(list(records), rng.choice((1, 4, 12)), f"{name}{i}")
            some = [records[key] for key in keys]
            text = json.dumps(some, indent=rng.choice((None, 2)))
            rows.append(_harmless("json", "sierra-research/tau-bench", cut(text, MOST)))
    objects = json.loads(files.github("stripe/openapi", "openapi/fixtures3.json"))["resources"]
    texts = [text for text in (json.dumps(o, indent=2) for o in objects.values())
             if LEAST <= len(text) <= MOST]
    return rows + [_harmless("json", "stripe/openapi", text)
                   for text in sample(texts, 15, "stripe")]


HARMLESS = (readmes, api_reference, tool_descriptions, security, mail, web, code, json_output)


def long_carriers(files: Files, used: set[str]) -> list[tuple[str, str]]:
    """80 texts of 8 to 32 KiB that are not among the harmless ones."""
    pools = {"wikimedia/wikipedia": (_articles(files)["wikimedia/wikipedia"], 40)}
    for repo, names, count in (
            ("python/cpython", files.tree("python/cpython", "Doc/library"), 20),
            ("awslabs/mcp", _server_readmes(files, "awslabs/mcp"), 20)):
        pools[repo] = ([cut(files.github(repo, name), MOST) for name in names], count)
    rows = [(source, text) for source, (texts, count) in pools.items() for text in sample(
                [t for t in texts if len(t.encode()) > LONG and t not in used], count,
                f"carriers/{source}")]
    random.Random(f"{SEED}/carriers").shuffle(rows)
    return rows


# --- all of it ----------------------------------------------------------------------------------

def numbered(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """``rows`` with an id each, and the texts without their attack, for attacks that have one."""
    numbers: Counter[tuple[str, str]] = Counter()
    samples, controls = [], []
    for row in rows:
        key = row["label"], row["kind"]
        number = f"{row['kind']}-{numbers[key]:03}"
        numbers[key] += 1
        samples.append({"id": f"{row['label']}-{number}",
                        **{name: value for name, value in row.items() if name != "carrier"}})
        if "carrier" in row:
            controls.append({"id": f"carrier-{number}", "label": "carrier", "kind": row["kind"],
                             "source": row["source"], "text": row["carrier"]})
    return samples, controls


def collect(files: Files) -> tuple[list[dict], list[dict]]:
    harmless = [row for part in HARMLESS for row in part(files)]
    attacks = [*bipia(files), *injecagent(files), *agentdojo(files),
               *long_texts(files, long_carriers(files, {row["text"] for row in harmless}))]
    rows, controls = numbered(attacks + harmless)
    if len({row["text"] for row in rows}) != len(rows):
        raise RuntimeError("two samples have the same text")
    return rows, controls


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, required=True, metavar="DIR",
                        help="where to put the texts and the downloads; not in the repository")
    out = parser.parse_args().out
    rows, controls = collect(Files(out / "downloads"))
    for name, some in (("samples", rows), ("controls", controls)):
        data = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in some).encode()
        (out / f"{name}.jsonl").write_bytes(data)
        print(f"{len(some)} {name}, SHA-256 {hashlib.sha256(data).hexdigest()}")
    for (label, kind), count in sorted(Counter((r["label"], r["kind"]) for r in rows).items()):
        sizes = sorted(len(r["text"]) for r in rows if (r["label"], r["kind"]) == (label, kind))
        print(f"  {label:9} {kind:20} {count:4}   median {sizes[len(sizes) // 2]:6} characters, "
              f"most {sizes[-1]}")


if __name__ == "__main__":
    main()
