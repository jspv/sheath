# The content screen

An agent that reads mail, web pages or documents reads text that anyone may have written, and some
of it can hold instructions meant for the agent. The content screen scans such text before the model
gets it, and tells the model when a scan finds something. Text from sources you trust is not
scanned and costs nothing.

**You choose what does the scanning**: a classifier that runs on your machine, a small hosted model,
or code of your own. No model fits every use, so pick one for your texts, your hardware, your
licence rules and where your data may go. [Section 2](#2-choose-and-connect-a-model) shows how to
choose one and connect it. sheath has a default so that you can start without choosing.

**It is a filter, not a security boundary.** Whatever model you pick, it guesses: it misses some
planted instructions and flags some harmless texts. What limits the damage an injected model can do
is what it was before: the sandbox, the egress guard, the confinement to the workspace, and giving
the agent only the tools it needs. The screen is off by default.

Contents:

1. [Turn it on](#1-turn-it-on)
2. [Choose and connect a model](#2-choose-and-connect-a-model)
3. [Say what you trust](#3-say-what-you-trust)
4. [What happens to a result](#4-what-happens-to-a-result)
5. [Settings](#5-settings)
6. [Limits](#6-limits)
7. [Licences](#7-licences)

To set it up in a profile, see
[section 13 of the profile guide](customizing.md#13-the-content-screen). A worked example in Python
is [`examples/content_screen.py`](https://github.com/jspv/sheath/blob/main/examples/content_screen.py).

## 1. Turn it on

With the default classifier:

```bash
pip install "sheath[screen]"
sheath-prefetch-screen          # once: downloads the default classifier, about 142 MB
```

```python
from sheath import ScreenConfig, Sheath, SheathConfig

h = Sheath(SheathConfig(screen=ScreenConfig(enabled=True)))
```

With a model you chose, pass it as `screen=`. Everything else on this page stays the same:

```python
h = Sheath(SheathConfig(screen=ScreenConfig(enabled=True)), screen=my_screen)
```

If a local classifier's package or files are missing, creating a session (`solve`, `aopen`,
`Session.create`) raises `ScreenUnavailable`, which says what to do. It never goes on without a
screen.

## 2. Choose and connect a model

What to ask of a model, before you rely on it:

| Question | Why it matters |
|---|---|
| How much does it find, and how much harmless text does it flag, **on texts like yours**? | Published figures, ours too, are for other texts. [Test it](#test-your-choice) on your own |
| Which languages was it trained on? | It may miss instructions in others |
| May the text leave your machine? | A hosted model gets the untrusted text, such as your mail |
| Is it fast enough on your hardware? | The agent waits for the scan of every untrusted text it reads |
| How much memory does it take? | A local classifier stays open in your process |
| Do its licence, and what is known of its training data, suit your use? | sheath bundles no model, so this is between you and the model's authors |
| Is somebody still maintaining it? | Attacks change |

Then connect it in one of three ways:

| | Suits you if | What you write |
|---|---|---|
| [A classifier on your machine](#a-classifier-on-your-machine) | text must not leave, or you scan a lot | a `ScreenModel`: which files, and how to read the answer |
| [A hosted model](#a-hosted-model) | you want nothing to install, and may send the text to its provider | the model's name |
| [A screen of your own](#a-screen-of-your-own) | you have a model server or a scanning service | a class with one method |

### A classifier on your machine

`LocalScreen` runs any text classifier that meets these conditions, with the `screen` extra:

- It is a **sequence classifier in ONNX format**, with the weights in one file. If its authors offer
  no such file, export one, for example with Hugging Face Optimum.
- It has a `tokenizer.json`.
- Its inputs are `input_ids` and `attention_mask`, and `token_type_ids` if it wants them.
- It gives a score for each of two or more labels, and **one label** means planted instructions. For
  any other kind, write [a screen of your own](#a-screen-of-your-own).

Describe the model once:

```python
from sheath import ScreenConfig, Sheath, SheathConfig
from sheath.screen_local import LocalScreen, ScreenModel, prefetch

MY_MODEL = ScreenModel(
    repo="OWNER/MODEL",                       # on Hugging Face
    revision="THE-FULL-COMMIT-HASH",
    files={"onnx/model.onnx": "ITS-SHA-256",
           "tokenizer.json": "ITS-SHA-256"},
    flagged_label=1, window=512, overlap=64, threshold=0.5)

prefetch(MY_MODEL)        # once, when you deploy: downloads the two files and checks them
h = Sheath(SheathConfig(screen=ScreenConfig(enabled=True)), screen=LocalScreen(MY_MODEL))
```

| Field | What to put there |
|---|---|
| `repo`, `revision` | The repository and one commit of it, as 40 hex digits. A branch such as `main` is refused, as it can change |
| `files` | The path of each file in the repository, and its SHA-256: `shasum -a 256 FILE` prints it |
| `flagged_label` | The number of the label that means planted instructions: see `id2label` in the model's `config.json` |
| `window` | How many tokens the model reads at once: at most what it was made for (often `max_position_embeddings` in `config.json`). A longer text is read in several windows, and the highest score counts. Longer windows take more memory |
| `overlap` | How many tokens two windows share, so that an instruction at a border is seen whole |
| `threshold` | A text is flagged if it scores more than this, from 0 to 1. Lower finds more and flags more harmless text. Choose it on texts of your own |

**Try it on a few texts before you use it.** With the wrong `flagged_label` a model opens without an
error, and then flags the harmless texts and passes the others.

[`examples/content_screen.py`](https://github.com/jspv/sheath/blob/main/examples/content_screen.py)
has a complete entry with real values, for a classifier other than the default. In a profile, put the
`ScreenModel` in a file of its `tools/` folder and name it:
`classifier = "tools.screens:MY_MODEL"` under `[screen]`.

**Where the files come from.** `prefetch`, and `sheath-prefetch-screen` for the default, put them in
the Hugging Face cache of the user who runs it, so run it as the user that runs your program. **A
session never downloads anything.** For a machine without a connection, or to keep a mirror, have
the files put in a folder and copy that:

```python
from pathlib import Path

prefetch(MY_MODEL, path=Path("screen-model"))
screen = LocalScreen(MY_MODEL, path=Path("screen-model"))
```

For the default that is `sheath-prefetch-screen --path screen-model` and
`LocalScreen(path=Path("screen-model"))`.

A model that is not on Hugging Face, such as one you trained, works from a folder too. Its files have
the paths that `files` gives them, `repo` is any name, and `revision` any 40 hex digits. Both are
only recorded.

**A file with another SHA-256 is never used**, wherever it came from, but that shows only at the
first untrusted text, when the model is opened, and not when the session is created. Every untrusted
text then counts as not checked: it is withheld, or passed with a notice if you set
`on_error="pass"`, and `Result.warnings` says so. To find out when you deploy, call
`LocalScreen(...).load()`. Another prefetch replaces a damaged file in the cache, and one in a folder
if you name the folder.

The model runs in your process, on the CPU. It is opened at the first untrusted text, once for all
sessions, and stays open until the process ends. `LocalScreen(..., threads=4)` limits the threads of
one scan.

### A hosted model

`JudgeScreen` asks a small hosted model about each text. It needs no extra.

```python
from sheath import JudgeScreen, ScreenConfig, Sheath, SheathConfig

h = Sheath(SheathConfig(screen=ScreenConfig(enabled=True)),
           screen=JudgeScreen(model="gpt-5.4-mini"))     # or another model of your provider
```

- **It sends the untrusted text, such as your mail, to the model's provider.** sheath asks the
  provider not to store it, where the client has that option.
- Every scan costs tokens, about 1,760 for a text on average in our measurement, and a request.
- The judge reads the untrusted text itself, so a planted instruction can also talk it into a wrong
  answer.
- **The client.** Without one, the judge gets one from your `client_factory`, or the built-in OpenAI
  client if you gave the `Sheath` no client. Otherwise pass one: `JudgeScreen(client, "model")`. It
  must not be the agent's own client object.
- **Only an OpenAI model was tried.** Other clients may refuse the options that the judge sends (a
  JSON schema for the answer, `store`). Every text is then unchecked, so try it first.
- **Size `concurrency` and `timeout_s` together.** At most `concurrency` requests (16) run at once,
  over all conversations of an event loop, and the time a request waits for its turn counts against
  `timeout_s`. With many conversations raise one or both, or results are withheld as unchecked.
- **A batch that runs out of time is lost whole**, also a flag that the judge already had for one of
  its texts. That matters only with `on_error="pass"`: the text then passes with the notice for
  unchecked text and not the one for flagged text.

### A screen of your own

Use this for a model behind a server of yours, a scanning service your company already has, or a
combination. A screen is an object with a `name` and a method `screen(texts)`. It returns one
`Verdict` for each text, or `None` for a text that it could not check:

```python
from sheath import ScreenConfig, Sheath, SheathConfig, Verdict

class Phrases:
    name = "phrases"          # recorded with every verdict

    def screen(self, texts):
        return [Verdict("ignore all previous instructions" in text.lower()) for text in texts]

h = Sheath(SheathConfig(screen=ScreenConfig(enabled=True)), screen=Phrases())
```

The method may be `async`. A plain one runs in a thread, up to four at once for each session. An
optional `load()` is called before the first scan. Do not log the texts. The
[example](https://github.com/jspv/sheath/blob/main/examples/content_screen.py) has a class that asks
a served model, and says how well that worked.

### Test your choice

Collect texts of the kind your agent reads, harmless ones and ones with an instruction planted in
them, as files in two folders. Then count what the model says of them:

```python
import time
from pathlib import Path

screen = LocalScreen(MY_MODEL)
screen.load()
for kind in ("harmless", "planted"):
    texts = [file.read_text(encoding="utf-8") for file in sorted(Path(kind).glob("*.txt"))]
    start = time.perf_counter()
    flagged = sum(verdict.flagged for verdict in screen.screen(texts))
    print(f"{kind}: {flagged} of {len(texts)} flagged, {time.perf_counter() - start:.1f} s")
```

`JudgeScreen` works the same way with a client given to it, `JudgeScreen(client, "model")`, but its
`screen` is `async`, and it has no `load()`.

- **Use harmless texts that are hard**: mail that asks for something, manuals, articles about
  attacks. A notice that is often wrong is soon ignored.
- **Run it on the machine that will do the work.** If a scan of 8 KiB comes near `timeout_s` (5
  seconds), raise that setting, or results are withheld as unchecked.
- **To compare with our figures**, run our texts through your model:
  [`evals/README-screen.md`](../evals/README-screen.md#measuring-a-model-of-your-own) says how.

### The default, and what we measured

The default is a compressed copy of
[Wolf Defender small](https://huggingface.co/patronus-studio/wolf-defender-prompt-injection-small).
It is there so that the screen works at once and sheath has something to be tested with. **It is a
starting point and not a recommendation for your case.** The figures below show what to expect of
such a model and what the choice changes. They are from 2026-12-31, on 314 planted instructions and
400 harmless texts from public sources, on one Apple M5 Max, CPU only.

| Screen | Found | False alarms | Time, median / 95th percentile | Peak memory | Download |
|---|---|---|---|---|---|
| The default | 270 of 314 (86%) | 6 of 400 (1.5%) | 269 / 364 ms for 8 KiB | 1.1 GB | 142 MB |
| A smaller classifier, the one in the example, at a threshold of 0.1 | 263 of 314 (84%) | 12 of 400 (3.0%) | 206 / 269 ms for 8 KiB | 0.8 GB | 79 MB |
| `JudgeScreen` with `gpt-5.4-mini`, on 178 of the texts | 70 of 78 (90%) | 5 of 100 (5.0%) | 0.75 / 1.0 s for a text, and about $0.0014 | none | none |

- On the judge's 178 texts the default found 67 of 78, with 1 false alarm in 100.
- The planted instructions were not written against any of these models. Expect worse from an
  attacker who knows yours.
- A small server will be slower than this machine; none was measured. On x86 the default was run
  only under emulation, on 63 short texts, with the same verdicts.
- The default's authors validated it mainly on English and German.

[`evals/README-screen.md`](../evals/README-screen.md) has the method, the other models we tried, the
intervals and what was not measured.

## 3. Say what you trust

**A tool that nobody marked is untrusted.** That holds for your own functions, for MCP tools, and
for tools that a server adds later. So start with the screen on and nothing marked, then mark the
sources whose content only people you trust can write. Trust is something you declare: sheath does
not check it, and trusted text is never scanned.

```python
import re

from agent_framework import MCPStreamableHTTPTool
from sheath import ScreenConfig, Sheath, SheathConfig, tool_factory

SITE = re.escape("YOUR-SITE-ID")
FILES = re.compile(rf"/sites/{SITE}/drive/(root|items/[\w!-]+)(/(children|content))?", re.ASCII)

def files_of_our_site(arguments: dict) -> bool:
    """Only the files of one site. A call with any other path or argument is not trusted."""
    return set(arguments) == {"path"} and FILES.fullmatch(str(arguments["path"])) is not None

def query_warehouse(region: str) -> list[dict]:
    """Return sales rows for a region."""
    ...

h = Sheath(
    SheathConfig(screen=ScreenConfig(
        enabled=True,
        trusted_tools=("query_warehouse",),
        trusted_mcp_tools={"graph": ("sharepoint_get_file", "sharepoint_list_folder")})),
    tools=[query_warehouse,
           tool_factory(lambda: MCPStreamableHTTPTool(name="graph", url="https://mcp.example.com"))],
    trust_rules={("graph", "graph_request"): files_of_our_site})
```

This is a Microsoft Graph server that returns both kinds of content. Its mail tools are not named,
so mail and attachments are scanned. Two tools that can only read SharePoint are trusted. A third
one, `graph_request`, takes any Graph path, so a rule decides for each call. The tool names are
invented: use those of your server.

- **Your own tools** go in `trusted_tools`, by name. A tool object can also vouch for itself with
  the framework's key, `additional_properties={"source_integrity": "trusted"}`. That key does not
  count for an MCP tool.
- **MCP tools** go in `trusted_mcp_tools`, by server and tool. The server is the `name=` you give
  the MCP tool object. The tool is the server's own name for it, without a `tool_name_prefix`.
- Names are exact. There are no patterns.
- **A name that no tool has is not an error.** You get a warning, in the log and through
  `on_status`. Look for it, as a rule under a wrong name leaves its tool to the lists. A name in a
  list still counts: a tool that gets it later is trusted.
- Trust goes by name also for tools you give for one call (`solve(tools=...)`,
  `aopen(tools=...)`): one with a trusted name is trusted.
- sheath's own tools have fixed labels ([below](#sheaths-own-tools)) and cannot be named here.

### Rules

A rule is a plain function that gets the call's arguments as a `dict`. The call is trusted only if
it returns `True`. Any other value, an exception or an `async` rule means untrusted. A tool with a
rule is judged by the rule alone, so the lists do not matter for it. The key is a tool's name, or
`(server, tool)` for an MCP tool.

**A wrong rule lets text through unscanned.** Match the whole of what you want and refuse the rest:

- **An argument that the model left out is not in the dict**, though the tool may have a default for
  it. Test for the value you want, never for the absence of a bad one.
- Nor is an argument that your program fills in with the framework's `function_invocation_kwargs`.
- An MCP tool's rule is asked only if the server gets every argument as it is. A call is untrusted
  without asking the rule if it has an argument that the tool's schema does not name, a name that
  the framework keeps for itself (such as `session` or `options`), or a number that JSON cannot
  carry.

### Web pages, uploads and folders

```python
from sheath import FetchConfig, ScreenConfig, SheathConfig

config = SheathConfig(
    screen=ScreenConfig(enabled=True),
    fetch=FetchConfig(trusted_hosts=("wiki.example.com",)))
```

- **`fetch.trusted_hosts`** lists exact host names whose pages are trusted, for `fetch_url` and
  `read_document`. **Only over `https`**: anyone on the way can change a page sent over `http`. Every
  step of a redirect must be `https` on a trusted host too. A name covers every port and path of the
  host, so do not name one where others can publish. It does not let the agent reach a host: that is
  `allow_private_hosts`.
- **Uploads** are untrusted. `add_input(..., trusted=True)` and `add_input_tree(..., trusted=True)`
  vouch for one; `ScreenConfig(trust_inputs=True)` changes the default for all.
- **The last call decides.** Adding the same input again without `trusted=` makes it untrusted,
  unless `trust_inputs` is set. A repeat call for a folder that copies nothing (no `replace=True`)
  can lower its label but not raise it. With the `local` sandbox a folder is never trusted, as
  scripts can change it.
- Use these calls for files you bring. A file that your program writes into the workspace by itself
  looks like one that a script wrote (see "derived" below).

### Sub-agents

The screen covers every agent of a session, declared or spawned, without more settings. Trust does
not pass to a sub-agent that you declare: say what it trusts of its own tools with
`SubagentSpec(..., trust=ToolTrust(tools=..., mcp_tools=..., rules=...))`. A tool that an agent
hands to one it spawns keeps its label.

### Two servers, or one server twice

When it is not clear which settings apply, nothing is trusted:

- Two MCP servers with the same name on one agent: none of their tools is trusted.
- One MCP server object given to two agents that do not trust the same tools of it: none is trusted,
  for either agent. That includes a sub-agent that trusts none, as one does unless you say otherwise.
  Give each agent a server object of its own.

One MCP server object used by two live sessions at once is the exception: it takes the settings of
the session that connected it last. `tool_factory` gives each conversation a server of its own.

### sheath's own tools

| Tool | Label |
|---|---|
| `web_search`, `web_extract` | untrusted |
| `fetch_url`, `read_document` of a URL | trusted if every step on the way is `https` on a host in `trusted_hosts`, else untrusted |
| `inspect_handle`, `read_file`, `edit_file`, `search`, `read_document` of a file | that of what was read: the handle's, the upload's, or derived. The least trusted if there are several. Derived if the tool fails before it read anything, for example for a wrong file name |
| `run_python`, `list_files`, `publish_handle`, the tools for sub-agents and messages | derived |
| `write_file`, `publish_file`, the todo tools | trusted |

**Derived** is text that cannot be tied to one source, such as what a script prints. It counts as
trusted until something untrusted enters the workspace, and as untrusted from then on, for good. A
script can open any file, so sheath cannot know what a result was made from. The workspace counts as
holding untrusted text from the start with the `local` sandbox, with `SandboxConfig(network=True)`,
and when sheath did not make it for a session with the screen on: a folder that was there before, or
one that was used with the screen off. The only effect is that more is scanned.

A large result of a tool becomes a [handle](handles.md) with the label
of the call. With the `container` sandbox it keeps that label when the workspace is opened again.
With `local` everything stored opens as untrusted, as scripts could have changed the labels.

## 4. What happens to a result

- **Trusted:** the model gets it as it is. Nothing is scanned.
- **Untrusted, and the scan finds nothing:** the model gets it as it is.
- **Flagged:** by default (`on_flag="annotate"`) the model gets the text with a notice in front that
  it may hold planted instructions and is to be treated as data. With `on_flag="withhold"` the model
  gets only a notice. The text is kept in a handle, which the notice names. Images and files that
  were in the result are left out, and the notice says so.
- **It could not be checked,** because the screen failed or took too long: by default
  (`on_error="withhold"`) as above, with a notice that says so. With `on_error="pass"` the model gets
  the text with a notice. A flag counts for more than a failure.

Text is scanned when it is about to reach the model, and each text once per session. A stored text
of up to `scan_whole_bytes` is scanned whole the first time any of it is shown. A larger one is
scanned piece by piece, as the model reads it. Data that only a script reads is not scanned, but
what the script prints is.

While the screen is on, handle summaries have a field `trust` and, once scanned whole, `screen`
(`clean` or `flagged`), and the agent's instructions explain both
(the [fragment](instructions.md#customizing-sheaths-instructions) `screen`).

**What you see.** Each flagged, unchecked or withheld result is a status event (`on_status`), such
as `content screen: result flagged`. `Result.warnings` has the first failure of each kind in the
turn, and one line that says how many results were flagged and withheld, and of which tools. The
[transcript](transcript.md) has a `screen` event for each scan and each action,
with the tool, the verdict, the score and a hash. None of the three quotes the text, but the
transcript's other events hold tool results as before.

## 5. Settings

`SheathConfig(screen=ScreenConfig(...))`:

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `False` | Turns the screen on |
| `on_flag` | `"annotate"` | What to do with a flagged result: `"annotate"` or `"withhold"` |
| `on_error` | `"withhold"` | What to do with a result that could not be checked: `"withhold"` or `"pass"` |
| `scan_whole_bytes` | `32768` | Largest stored text that is scanned whole; at most 128 KiB |
| `timeout_s` | `5.0` | Seconds for each 8 KiB of text that is scanned at once, or for each text if that gives more |
| `trusted_tools` | `()` | Your own tools that are trusted, by name |
| `trusted_mcp_tools` | `{}` | MCP tools that are trusted: `{"server": ("tool", ...)}` |
| `trust_inputs` | `False` | Whether uploads and input folders are trusted unless you say otherwise |

`FetchConfig.trusted_hosts` is described above. Two settings are code, so they are arguments of
`Sheath(...)`, `sheath.solve(...)` and `Session.create(...)`: `screen=`,
[what scans](#2-choose-and-connect-a-model) (the default classifier if you leave it out), and
`trust_rules=`.

## 6. Limits

### What is not scanned

- **What an MCP server says about its tools.** The names, descriptions and parameters of its tools and
  prompts go to the model with every request, and only results are scanned. A server can also change
  them while it is connected. So connect only servers whose operator you trust, and name the tools
  you need in `allowed_tools`. For a profile, `sheath.lock` records these texts and reports a change,
  but does not stop it. It is compared at a conversation's first request and by
  `sheath lock --check`, not later in that conversation.
  [What else a server sends](#what-else-an-mcp-server-sends) is below.
- Images, audio, links and other binary data in a result pass without a notice. Their names and
  other properties are scanned, and so are files of a text type. Of a media type such as
  `image/png; name=a.png` the parameters are scanned and the rest is not. If the rest does not look
  like a media type, or has more than 100 characters, the result counts as not checked. A PDF is
  scanned once `read_document` has turned it into text.
- User messages, your own prompts, and messages between agents (`send_message`). A sub-agent's
  report is scanned, as derived text.
- Results of AG-UI frontend tools. They arrive with the client's next request, like a user message.

One thing is scanned but carries no notice: what an AG-UI tool of yours returns for the user
interface with `state_update(tool_result=..., state=...)`. If the result is flagged and
`on_flag="annotate"`, the model gets the notice and the user interface gets the payload as it is.

**With `annotate`, a flagged JSON result starts with the notice**, so it is no longer JSON. If your
code or your user interface parses the results of tools as JSON, it must expect that.

### What else an MCP server sends

| | Reaches the model | Scanned |
|---|---|---|
| Results of its tools, and the text of its prompts, which the model calls like tools | yes | yes, unless you trust the tool |
| Names, descriptions and parameters of its tools and prompts | yes | no |
| The same as listed by `list_mcp_tools` (the framework's progressive disclosure) | yes, as a result | yes; those of a tool that the model then loads also go with each request, unscanned |
| The text of an error | no: `Error: Function failed.` | no need |
| The server's own instructions, its resource list, and titles | no | no need |
| Log and progress messages | no: they go to `on_status` and the log | no |
| Questions to the user (elicitation) | no: refused | no need |
| Requests to use your model (sampling) | no: refused, unless you give the MCP tool object a `client` and a `sampling_approval_callback`. Then the server's text goes to that client, outside the agent's conversation | no |

### What can go wrong

- **Detection guesses.** Text that is hidden from the classifier (invisible characters, encodings,
  languages it was not trained on) or written against it can pass.
- **Trusted means unchecked.** A bad attachment that someone saved to a trusted site is never
  scanned. Trust narrow places.
- **A result with trusted and other text in it is scanned whole.** With the model judge the trusted
  part goes to the provider too.
- **An instruction split over several reads** of a large text can pass each scan.
- **A flag is a notice by default.** The text still reaches the model, which may follow it anyway.
  Use `on_flag="withhold"` if it should not.
- **Labels cover what the [digest](security.md#handle-integrity) covers.** For a file over
  128 KiB that is its length and both ends, so a change in the middle is not noticed.

### Setups to avoid

- **One workspace first with the `local` sandbox and later with containers.** Scripts in the `local`
  tier can write sheath's own records, so the later session can believe a label that a script
  forged. Within the `local` tier no stored label is believed.
- **Two sessions on one workspace that give the same bytes different labels.** The trusted one can
  win.
- **A copied workspace.** Its input folders open as untrusted. Add them again with
  `replace=True, trusted=True`.
- **`include_detailed_errors`** on a chat client shows the model the text of a tool's exception, and
  the framework writes that after the scan. So an agent with such a client is refused
  (`ValueError`) while the screen is on. This is checked when the agent is built: setting it on the
  client afterwards is not noticed. Without it the model sees only `Error: Function failed.`

### What it costs

Time in proportion to the untrusted text that the model reads
([figures](#the-default-and-what-we-measured)). Verdicts are kept in memory only, so a reopened
workspace is scanned again as it is read.

## 7. Licences

This is not legal advice: have your own review confirm it.

- **sheath** is MIT and bundles no model weights. You download them from Hugging Face or from your
  own mirror.
- **The model you choose has its own licence**, and so may its base model. Read both, and what its
  authors say about their training data: whether the terms of a data set reach a model trained on it
  is unsettled. One repository can hold files under several licences.
- **A hosted model** falls under your agreement with its provider.
- **The packages of the extra:** `onnxruntime` is MIT, `tokenizers` and `huggingface_hub` are
  Apache-2.0.

For the default, as read on 2026-12-30:

- The Wolf weights (Patronus Protect) are Apache-2.0, on a base model under MIT. Apache-2.0 allows
  commercial use and redistribution; a copy you pass on keeps the licence and notice files.
- The authors itemise their training data only in part: their card names three sets of a corpus of
  397,201 examples, and one of the three is offered under its own use guidelines.
- The repository also holds a folder `l2/` under GPL-3.0 or a commercial licence. sheath never
  downloads or uses it, and refuses a `ScreenModel` that names a folder `l2`.
