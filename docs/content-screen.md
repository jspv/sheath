# The content screen

An agent that reads mail, web pages or documents reads text that anyone may have written, and some
of it can hold instructions meant for the agent. The content screen scans such text before the model
gets it, and tells the model when a scan finds something. Text from sources you trust is not
scanned and costs nothing.

**It is a filter, not a security boundary.** It guesses. In our measurement it missed about one
planted instruction in seven, and nobody there wrote instructions to get past it. What limits the
damage an injected model can do is what it was before: the sandbox, the egress guard, the
confinement to the workspace, and giving the agent only the tools it needs. The screen is off by
default.

Contents:

1. [Turn it on](#1-turn-it-on)
2. [Say what you trust](#2-say-what-you-trust)
3. [What happens to a result](#3-what-happens-to-a-result)
4. [Settings](#4-settings)
5. [Which screen](#5-which-screen)
6. [Limits](#6-limits)
7. [Licences](#7-licences)

To set it up in a profile, see
[section 13 of the profile guide](customizing.md#13-the-content-screen). A worked example in Python
is [`examples/content_screen.py`](https://github.com/jspv/sheath/blob/main/examples/content_screen.py).

## 1. Turn it on

```bash
pip install "sheath[screen]"
sheath-prefetch-screen          # once: downloads the classifier, about 142 MB, and checks its files
```

```python
from sheath import ScreenConfig, Sheath, SheathConfig

h = Sheath(SheathConfig(screen=ScreenConfig(enabled=True)))
```

`sheath-prefetch-screen` puts the files in the Hugging Face cache of the user who runs it, so run it
as the user that runs your program. **A session never downloads anything.** If the extra or the
model is missing, creating a session (`solve`, `aopen`, `Session.create`) raises
`ScreenUnavailable`, which says what to do. It never goes on without a screen.

**An offline machine, or a copy of your own.** On a machine with a connection, put the files in a
folder. Then copy it to where the program runs, or keep it as your mirror:

```bash
sheath-prefetch-screen --path screen-model
```

```python
from pathlib import Path
from sheath import ScreenConfig, Sheath, SheathConfig
from sheath.screen_local import LocalScreen

h = Sheath(SheathConfig(screen=ScreenConfig(enabled=True)),
           screen=LocalScreen(path=Path("screen-model")))
```

The revision and the SHA-256 of both files are fixed in sheath. A file that differs is never used,
wherever it came from, but **that shows only at the first untrusted text**, when the model is opened,
and not when the session is created. Every untrusted text then counts as not checked: it is withheld,
or passed with a notice if you set `on_error="pass"`, and `Result.warnings` says so. Running
`sheath-prefetch-screen` again replaces a damaged file in the cache. One in a folder of your own is
replaced only if you name the folder: `sheath-prefetch-screen --path screen-model`.

The model runs in your process, on the CPU. It is opened at the first untrusted text, once for all
sessions, and stays open until the process ends. On the machine we measured on, that took 0.4 s.

## 2. Say what you trust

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

A large result of a tool becomes a [handle](../README.md#large-results-and-handles) with the label
of the call. With the `container` sandbox it keeps that label when the workspace is opened again.
With `local` everything stored opens as untrusted, as scripts could have changed the labels.

## 3. What happens to a result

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
(the [fragment](../README.md#customizing-sheaths-instructions) `screen`).

**What you see.** Each flagged, unchecked or withheld result is a status event (`on_status`), such
as `content screen: result flagged`. `Result.warnings` has the first failure of each kind in the
turn, and one line that says how many results were flagged and withheld, and of which tools. The
[transcript](../README.md#session-transcript) has a `screen` event for each scan and each action,
with the tool, the verdict, the score and a hash. None of the three quotes the text, but the
transcript's other events hold tool results as before.

## 4. Settings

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
`Sheath(...)`, `sheath.solve(...)` and `Session.create(...)`: `screen=`, what scans (the local
classifier if you leave it out), and `trust_rules=`.

## 5. Which screen

Measured on 2026-12-31 on 314 planted instructions and 400 harmless texts from public sources, on
one Apple M5 Max, CPU only. [`evals/README-screen.md`](../evals/README-screen.md) has the method, the
intervals and what was not measured.

| Screen | Found | False alarms | 8 KiB of text, median / 95th percentile | Peak memory | Download |
|---|---|---|---|---|---|
| **Wolf small**, the default | 270 of 314 (86%) | 6 of 400 (1.5%) | 269 / 364 ms | 1.1 GB | 142 MB |
| Wolf edge, threshold 0.1 | 263 of 314 (84%) | 12 of 400 (3.0%) | 206 / 269 ms | 0.8 GB | 79 MB |

| 178 of these texts | Found | False alarms | For one text, median / 95th percentile |
|---|---|---|---|
| Model judge, `gpt-5.4-mini` | 70 of 78 | 5 of 100 | 0.75 / 1.0 s, and about $0.0014 |
| Wolf small, the default | 67 of 78 | 1 of 100 | see above |

- **The default is provisional** until the project's owner confirms it.
- **It misses our target for time**, 300 ms at the 95th percentile. A read of 50,000 characters takes
  1.6 s (median). A small server will be slower; none was measured.
- **These rates are for texts like ours.** Your mail and documents will give others. The planted
  instructions were not written against the classifier, so against an attacker who knows it expect
  worse.
- **On x86 the default was run only under emulation**, where it gave the same verdicts as on ARM for
  63 short texts (under 900 characters). It was not run on real x86 hardware.

### Wolf edge: smaller and faster

It meets the 300 ms with the default number of threads. The threshold was chosen on one half of the
texts. On the other half it found 141 of 171 and the default 145, with 2 false alarms each, which is
no difference that these data can tell. On all texts it has about twice the false alarms.

```python
from sheath import ScreenConfig, Sheath, SheathConfig
from sheath.screen_local import LocalScreen, ScreenModel, prefetch

WOLF_EDGE = ScreenModel(
    repo="patronus-studio/wolf-defender-prompt-injection-edge",
    revision="5ad6f87229f61dc293d0c7dee2e8ce09396adf81",
    files={
        "onnx/int8_int4_embeddings_x86_weight_only/model.onnx":
            "94068c581c389ea3f1bbe0231d8e6e135793b2a19f725b54207684962f8fd2a8",
        "tokenizer.json":
            "b3f42c219f2199c2c79649d4a8dee96a1868db65f15ab83fc47978a485e1ade3"},
    flagged_label=1, window=512, overlap=64, threshold=0.1)

prefetch(WOLF_EDGE)       # once, at deploy time; prefetch(WOLF_EDGE, path=...) also fills a folder
h = Sheath(SheathConfig(screen=ScreenConfig(enabled=True)), screen=LocalScreen(WOLF_EDGE))
```

Any other sequence classifier in ONNX format works the same way, if its weights are in one file and
it has a `tokenizer.json`. `LocalScreen(..., threads=4)` limits the threads of one scan.

### The model judge: nothing to download

`JudgeScreen` asks a small hosted model about each text. It needs no extra.

```python
from sheath import JudgeScreen, ScreenConfig, Sheath, SheathConfig

h = Sheath(SheathConfig(screen=ScreenConfig(enabled=True)),
           screen=JudgeScreen(model="gpt-5.4-mini"))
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

### Your own screen

A screen is an object with a `name` and a method `screen(texts)`. It returns one `Verdict` for each
text, or `None` for a text that it could not check:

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
  other languages) or written against it can pass. The default's authors validated it
  mainly on English and German.
- **Trusted means unchecked.** A bad attachment that someone saved to a trusted site is never
  scanned. Trust narrow places.
- **A result with trusted and other text in it is scanned whole.** With the model judge the trusted
  part goes to the provider too.
- **An instruction split over several reads** of a large text can pass each scan.
- **A flag is a notice by default.** The text still reaches the model, which may follow it anyway.
  Use `on_flag="withhold"` if it should not.
- **Labels cover what the [digest](../README.md#security-and-confinement) covers.** For a file over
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

Time in proportion to the untrusted text that the model reads ([figures](#5-which-screen)). Verdicts
are kept in memory only, so a reopened workspace is scanned again as it is read.

## 7. Licences

As read on 2026-12-30. This is not legal advice: have your own review confirm it.

- **sheath** is MIT and bundles no model weights. You download them from Hugging Face or from your
  own mirror.
- **The Wolf weights** (Patronus Protect) are Apache-2.0, on a base model under MIT. Apache-2.0
  allows commercial use and redistribution; a copy you pass on keeps the licence and notice files.
- **The repository of Wolf small also holds a folder `l2/`** under GPL-3.0 or a commercial licence.
  sheath never downloads or uses it, and refuses a `ScreenModel` that names it.
- **Wolf's authors itemise their training data only in part**: their card names three sets of a
  corpus of 397,201 examples, and one of the three is offered under its own use guidelines. Whether
  the terms of a data set reach a model trained on it is unsettled. A corporate review may want to
  know.
- **The packages of the extra:** `onnxruntime` is MIT, `tokenizers` and `huggingface_hub` are
  Apache-2.0.
- **The model judge** falls under your agreement with the model's provider.
