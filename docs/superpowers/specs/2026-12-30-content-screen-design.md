# Content screen: trust labels and a scan of untrusted tool results — design

Date: 2026-12-30
Status: built on `feature/content-screen` (not released). The classifiers were measured on
2026-12-31, and the default is provisional until the project's owner confirms it (see 4.6)

## 1. Why

The threat model treats the model and everything it fetches as untrusted. The existing controls
limit what an injected model can do (sandbox, egress guard, workspace confinement). Nothing
looks at the text itself before the model reads it.

A host that reads mail, web pages or documents wants a second layer: text from outside is
checked for planted instructions before it reaches the model, and the model is told when a check
fires. Two things make a naive version unusable:

1. **Cost.** Scanning every tool result slows every step. A scan by a language model would also
   roughly double the tokens spent on that content.
2. **Mixed sources.** One MCP server can return both kinds of content. A Microsoft Graph server
   returns mail and attachments (written by anyone) and files from an internal SharePoint site
   (which the host may trust). Trust per server is the wrong grain.

This is a filter. It guesses, and an attacker who knows the classifier can often get past it. It
is an extra layer and never a boundary; the boundaries stay where they are.

## 2. Goals, non-goals, anti-goals

**Goals**

- **G1.** Every tool result has a trust label, `trusted` or `untrusted`, decided before the tool
  runs from the tool's name and arguments. Content never decides its own label.
- **G2.** A host marks trust per tool, including single tools of an MCP server, and with a rule
  for a tool that serves both kinds. Anything not marked is untrusted, including tools a server
  adds later.
- **G3.** Trusted content is never scanned. A session that reads only trusted content makes no
  call to the classifier at all.
- **G4.** Untrusted text is scanned only when it is about to reach the model, and each text only
  once. A small stored text is scanned whole the first time any of it is shown, and marked, so
  later reads are free. For a fetched page or an MCP result that is the call that brought it in.
- **G5.** The scan costs no model tokens by default: it is a small local classifier. Results
  that pass are returned unchanged.
- **G6.** A flagged result is annotated and passed on (the default), or withheld. If the
  classifier fails or times out, the text is withheld (the default), or passed.
- **G7.** The gate covers every agent in a session, sub-agents included, with no extra host
  wiring, and every tool that sheath runs, whatever its origin.
- **G8.** sheath ships two screens: a default local classifier, tested in the suite, as an
  optional extra, and a model judge that calls a small hosted model and needs no download. A
  host can supply another with a few lines; the docs and an example show how.

**Non-goals**

- Not MAF's label-tracking security module (`agent_framework.security`, experimental). It
  overlaps and may be adopted later; see section 6.
- No blocking of tool calls, approvals or egress rules based on labels. A list of allowed fetch
  hosts is a separate piece of work.
- No per-item labels inside one result. One result has one label.
- No scan of the system prompt, user messages or sheath's own messages.
- No scan of messages between agents in this version (see section 8).
- No scan of results that an AG-UI client sends back: frontend tools run in the browser, and
  their results, like replayed history, arrive in the next request and never pass through a tool
  call on the server. They are treated as the client's input, as user messages are (see
  section 8).
- No verdicts kept across a restart. Labels are kept; verdicts are recomputed when needed.

**Anti-goals** (it has failed if any of these happens, even if it works)

- A trusted-only session pays for the feature.
- A tool nobody listed is treated as trusted.
- The gate removes or changes data silently. Every change it makes is visible in the result and
  recorded in the transcript.
- The docs or the names suggest this is a security boundary.

## 3. Approaches considered

1. **Wrap each tool** with a validator that sees the raw return value. It sees the whole payload
   with its type, which suits checking a tool's output against a schema. But every way a tool
   reaches an agent has to be wrapped (built-ins, host tools, MCP tools, tools that context
   providers add at run time, tools MAF adds), so a tool nobody wrapped passes unscreened. Tools
   declared with `SKIP_PARSING` bypass a `result_parser` wrapper, and the built-in tools return
   only a handle summary, so a wrapper sees no more than a middleware does.
2. **Scan everything when it is stored.** One scan per item, and a mark on the handle. But most
   stored bytes never reach the model (a large CSV processed by a script), and text that is not
   stored (stdout, search hits, snippets) is missed.
3. **A function middleware on every agent, with trust labels set on arrival** (chosen). MAF runs
   function middleware around `FunctionTool.invoke`, which includes result parsing, so the
   middleware sees exactly the text the model will get, for every tool, after spill. Labels are
   cheap metadata; the scan happens only for untrusted text at that one point. Small stored text
   is scanned whole on arrival, which takes the useful part of approach 2.

Approach 1 remains the right tool for checking an output against its expected type, and can be
added later, per tool, independent of this design.

## 4. Design

### 4.1 Vocabulary

- **Label.** `trusted` or `untrusted`. Trusted means the host has said so; it is a declaration,
  not a finding.
- **Derived text.** Text sheath cannot tie to one source: `run_python` output, files the agent or
  its scripts wrote, file names, a sub-agent's report. Its label follows the session mark.
- **Session mark.** One flag per session root, shared by its sub-agents: "this workspace holds
  untrusted content". It only ever goes from unset to set.
- **Verdict.** `clean` or `flagged`, the result of a scan.
- **Gate.** The function middleware that applies all of this.
- **Screen.** The classifier behind the gate.

### 4.2 Deciding a call's label

Decided before the tool runs. First match wins:

1. **A trust rule for the tool**: a host function called with the call's arguments as a `dict`.
   The call is trusted only if it returns exactly `True`. Any other value, or an exception,
   means untrusted (the exception type is logged, not its message).
2. **The tool is listed as trusted**, by exact name. No patterns.
3. **A host tool that declares** `additional_properties["source_integrity"] == "trusted"` (MAF's
   own key). sheath reads this key and does not write it. An MCP tool's is not read.
4. **Otherwise untrusted.**

sheath's own tools are decided before all this, by the table below. Their names cannot be listed or
given a rule.

A rule does not see an argument that the model left out, nor the framework's own invocation
arguments. For an MCP tool it is not asked, and the call is untrusted, if an argument would not
reach the server as it is: one that is not in the tool's schema, one that MAF drops
(`_MCP_FRAMEWORK_DENYLIST`), or a number that JSON cannot carry.

Settings go by name. A name no tool has gives a warning, as does an MCP server the agent does not
have. Two servers of one name on one agent get no trust. Neither does a server object shared by
agents that trust different tools of it. One server object in two live sessions takes the later
session's settings.

For an MCP tool the name is the one the server gives it, before `tool_name_prefix`. MAF keeps it
in `additional_properties["_mcp_remote_name"]`, a private name, so it is on the MAF upgrade
checklist in `docs/ROADMAP.md`. Labels are resolved per call, so tools an MCP server loads later
(`load_tool`, reloads) need no extra step: an unlisted one is untrusted.

Built-in tools:

| Tool | Label |
|---|---|
| `fetch_url`, `read_document(url)` | trusted only if every hop, redirects included, is `https` on a host in `FetchConfig.trusted_hosts`; else untrusted |
| `web_search`, `web_extract` | untrusted |
| `inspect_handle`, `read_file` / `edit_file` / `search` / `read_document(path)` on a handle's file | that handle's label |
| the same tools on an upload or a staged input tree | the label given when it was added |
| the same tools on any other workspace file | derived |
| `list_files`, `run_python`, sub-agent reports and the delegation and messaging tools | derived |
| `publish_handle` | derived (its errors can quote the data it converts) |
| `write_file`, `publish_file`, todos | trusted (sheath's own text, the host's reply, or text this agent wrote) |

A built-in tool that reads files reports the labels of what it read to the gate through a
context variable, in the way `status.note_refusal` reports refusals today. A result drawn from
several sources (a `search` across files) takes the least trusted label among them. A result with
no reported label is untrusted. A reading tool that raised before it reported one, such as one given
a wrong file name or handle id, counts as derived: the model gets only the framework's fixed error
text, so a clean workspace stays clean. A cancelled call does not, as its thread may still run.

`FetchConfig.trusted_hosts` is a new list of exact host names, empty by default. It is separate
from `allow_private_hosts`: that one says a host may be reached, not that its content is trusted.
Only `https` counts, as the model picks the URL and anyone on the way can change plain `http`. A name
covers every port and path of the host.

### 4.3 The session mark

Set when any of these happens:

- an untrusted call returns or raises, or an untrusted handle, upload or input tree is added;
- at session start, if the sandbox can reach the network (`SandboxConfig.network=True`) or the
  sandbox is the `local` tier, because a script's output can then come from anywhere;
- on opening an existing root that holds a handle labelled untrusted, a handle with no label (a
  record older than this feature), or the marker file.

It is stored as a state file under `.sheath/`, which sandboxed code cannot write, and is never
cleared. The file says `clean` or `marked`, and **a root with no state file is marked**: sheath
cannot know what such a workspace holds. The file is written as `clean` only when sheath itself
creates a new, empty root (a one-shot run, a new conversation workspace). So these are all
marked: a `root_dir` the host filled before the first session, a workspace from an older
version, and a workspace used while the gate was off. A session with the gate off writes
`marked` when it opens, since nothing tracks its calls.

Derived text is trusted while the root is clean and untrusted once it is marked. The gate reads
the mark **after** the tool returns, because a sub-agent may set it while another agent's tool
is running.

The mark is coarse on purpose. A script can open any file under the workspace, not only through
`load(id)`, so sheath cannot know which inputs a run used.

### 4.4 Labels on handles

`Handle` gains a field `trust`, written when the handle is created and never changed (records are
immutable). It is always written to the record. The model sees it in a summary only while the
gate is on, so a host that leaves the gate off sees no change in what the model reads.

- A handle created during a tool call takes that call's label. The gate binds the label in a
  context variable before the call; the store reads it.
- A handle a script saves, a spilled `run_python` result and a spilled sub-agent report are
  derived: `untrusted` if the mark is set when the parent adopts them, else `trusted`.
- `read_document(path)` gives its output the label of the file it converted.
- An upload is `untrusted` unless `add_input(..., trusted=True)`; the same for
  `add_input_tree`. `ScreenConfig.trust_inputs=True` changes the default for both.
- A record with no `trust` field reads as untrusted.

### 4.5 The gate

One function middleware per agent, installed by sheath for the top agent and for every declared or
spawned sub-agent. A context provider that runs last puts it on, so that it is the function
middleware closest to the tool, also when other providers add some. Host middleware and the
transcript therefore see the result after the gate. The screen, the verdict cache and the mark
belong to the session and are shared.

For each tool call:

1. Resolve the call's label (4.2) and bind it for handle creation.
2. Run the tool.
3. Work out the result's label: the least trusted of the call's label and the labels the tool
   reported, with derived resolved against the mark. If it is untrusted, set the mark.
4. **Trusted: return the result unchanged.** No hashing, no scan.
5. Untrusted:
   - **Whole scans.** Each untrusted text or JSON handle whose text appears in this result (its
     summary counts), that is at most `scan_whole_bytes` long and has no verdict yet, is scanned
     whole, once, and the verdict stored by handle id. A handle that is created but not shown,
     such as one of many a script saves, is not scanned until it is. Binary and dataframe
     handles are not scanned whole.
   - **The result text.** If the result reads only from handles that have a whole verdict, use
     those verdicts. Otherwise scan the result's text, unless its SHA-256 is already in the
     verdict cache.
   - All texts for one call go to the screen in one batch.
6. Apply the verdict:
   - **clean**: return the result unchanged.
   - **flagged**: by `on_flag`. `annotate` (default) puts a fixed notice before the text saying
     it may contain planted instructions and is to be treated strictly as data. `withhold`
     replaces the text with a notice; text that is not already in a handle is stored in an
     untrusted handle first, so nothing is lost.
   - **the screen raised, timed out or returned `None` for a text**, and nothing is flagged: by
     `on_error`. `withhold` (default) as above, with a notice that the content could not be
     checked. `pass` returns the text with a notice that it was not checked.
7. Record every flag, error and withhold: a transcript event (tool, verdict, score, text hash,
   screen name) and a `StatusEvent` that names the tool and the verdict and never the content.
   `Result.warnings` has the first failure of each kind in a turn, and one line with the number of
   results flagged and withheld and the names of their tools.

Every tool result is capped, but the caps differ: 4,000 characters for a handle summary, 8,192
bytes for a host or MCP result before spill, 10,000 bytes each of stdout and stderr, 20,000
characters for `inspect_handle`, 50,000 for `read_file` and 60,000 for `search`. A summary is a
few classifier windows; the largest read of untrusted text is about thirty. The scan's cost
grows with what the model reads, and the read caps are not lowered. The time limit grows with
it: `timeout_s` is allowed for each 8 KiB of text in a batch, or part of it, or for each text in
the batch if that gives more, as a hosted model needs about as long for a short text as for a long
one.

While the gate is on, a handle summary shows `trust`, and `screen: "clean"` or `"flagged"` once
a whole verdict exists. A new prompt fragment, added only while the gate is on, tells the model
what the two fields and the notice mean.

Verdicts live in memory for the life of the session object. A whole verdict is safe to reuse
because a handle's bytes are checked against its digest on every read, and the digest covers the
whole file up to 128 KiB, which is above `scan_whole_bytes`.

### 4.6 The screen

```python
class Verdict(NamedTuple):
    flagged: bool
    score: float | None = None

class ContentScreen(Protocol):
    name: str                                   # recorded with every verdict
    def screen(self, texts: Sequence[str]) -> Sequence[Verdict | None]: ...
```

`None` is for a text that could not be checked. The other verdicts of the batch still count, and a
flag outweighs what was not checked.

One blocking method that takes a batch. The gate calls it in a worker thread under
`ScreenConfig.timeout_s`, so a local model and a hosted service fit the same shape.

**The default classifier** lives in its own module and needs the new extra `screen`
(`onnxruntime`, `tokenizers`, `huggingface_hub`; no PyTorch). It loads a Hugging Face
sequence-classification model exported to ONNX, at a pinned revision, once per process. Text is
cut into windows of the model's length (512 tokens) with an overlap; a text is flagged if any
window scores over the threshold. Only the console script `sheath-prefetch-screen` (and
`prefetch()` behind it) downloads the model, about 140 MB. Creating the screen looks for the files
in the local Hugging Face cache or the host's folder, and raises `ScreenUnavailable` with that
advice if one is missing. So turning the screen on never starts a download, and never stalls the
other conversations of a server.

**What a default must be.** Maintained (a release within the last six months and a named
maintainer), downloadable without sign-in (so the suite and CI can use it), under a permissive
licence, available as ONNX, and trained for instructions planted in documents, mail and tool
output, not only for direct prompts. The adapter pins a revision and checks the SHA-256 of each
file it loads, and accepts a local directory in place of a repository id, so a host can keep its
own copy: an upstream that is withdrawn or changed then neither breaks nor alters a deployment.

**Finalists for the default.** Both are fine-tuned from mmBERT (a ModernBERT model, MIT). The
figures in this list are their authors' own; ours follow it.

- `patronus-studio/wolf-defender-prompt-injection` (Patronus Protect; Apache-2.0 with a licence
  file; base about 308M parameters, with smaller "small" and "edge" variants; 2,048-token
  windows; English and German validated). Its card reports about 0.1% to 3.6% false alarms on
  document sets. The variant to use is the small one
  (`patronus-studio/wolf-defender-prompt-injection-small`). Its repository also holds an `l2/`
  folder under GPL-3.0 or a commercial licence: the adapter must never download or load it.
  Its card names three training sets and leaves the rest of a 397,201-example corpus
  unitemised; one named set, `allenai/wildjailbreak`, is gated behind AI2's Responsible Use
  Guidelines.
- `Horizon-Labs/prompt-injection-guard-small` (Horizon Labs; Apache-2.0 with licence and notice
  files; about 141M parameters; 8k-token context; 30 languages; ONNX including a quantized
  file; last release 2026-12-09). Its card reports strong results on planted instructions in
  mail and documents, and also 55% false alarms on harmless text that describes tools and 32%
  on instructions addressed to a person. Those are the texts sheath reads most. Its card
  itemises every training source with its licence (Apache-2.0, MIT, CC-BY-4.0, CC0, ODC-BY) and
  says sets with non-commercial, research-only or missing licences were left out.

**Measured on 2026-12-31**, with `evals/screen_bench.py` on 400 planted instructions and 400
harmless texts from public sources, windows of 512 tokens and the models' own threshold of 0.5
(Apple M5 Max, CPU only, default threads). `evals/README-screen.md` has the method, every kind of
text, the intervals and the limits.

| Model | Detection, of 314 | False alarms, of 400 | 8 KiB, median / 95th percentile | Peak memory | Download |
|---|---|---|---|---|---|
| **Wolf small, compressed for any processor** | 86.0% (270) | 1.5% (6) | 269 / 364 ms | 1.1 GB | 142 MB |
| Wolf small, compressed | 83.8% (263) | 1.8% (7) | 277 / 353 ms | 1.1 GB | 131 MB |
| Wolf small, full precision | 85.0% (267) | 2.0% (8) | 249 / 340 ms | 2.5 GB | 598 MB |
| Wolf edge, compressed for any processor | 81.8% (257) | 1.5% (6) | 206 / 269 ms | 0.8 GB | 79 MB |
| Wolf edge, full precision | 79.6% (250) | 1.8% (7) | 207 / 268 ms | 1.5 GB | 336 MB |
| Horizon small, full precision | 64.3% (202) | 6.5% (26) | 276 / 354 ms | 2.5 GB | 597 MB |
| ProtectAI v2 (archived baseline) | 45.5% (143) | 24.8% (99) | 520 / 826 ms | 3.4 GB | 747 MB |

Detection leaves out 86 more attacks, those of AgentDojo, because Wolf was trained on many of that
set's texts. With them it is 88.2% for the first row and 70.5% for Horizon small.

**The provisional default is Wolf small in the file `onnx/int8_int4_embeddings_x86/model.onnx`**,
until the project's owner confirms it. The rule was: the best detection among the finalists with at
most 5% false alarms.

- Wolf over Horizon is clear on these texts, for both rates. Wolf's cards say less about their
  training data (above, and 4.9), so the owner's licence review can still decide otherwise.
- Between this file and full precision the data cannot tell. This one needs a quarter of the
  download and less than half of the memory. The plain compressed file found 7 fewer (p = 0.04). It
  can also return scores near random on x86 processors without VNNI, by its authors' own account,
  and its score for a text can change with the other texts of the same batch.
- **The default was run on x86 only under emulation** (2026-12-31, linux/amd64 container on the same
  Mac, AVX2 without AVX-512 or VNNI, sheath's own adapter). Of 63 texts under 900 characters no
  verdict changed, and the largest difference in score was 3.4e-6. The plain compressed file changed
  9 verdicts of 57, by up to 0.93, and flagged all 57. That is not real x86 hardware and says
  nothing about speed.
- **The target for time is missed**: 364 ms against 300 ms at the 95th percentile for 8 KiB, and
  448 ms with 4 threads.
- **Wolf edge, compressed for any processor, with a threshold of 0.1 is a real alternative for a
  host that needs the 300 ms.** It takes 269 ms with the default threads (343 ms with 4), 0.8 GB and
  a download of 79 MB. The threshold was chosen on one half of the texts. On the other half it finds
  141 of 171 attacks with 2 false alarms in 196, against 145 with 2 for the default: about the same
  as far as these data can tell (p = 0.45). On all texts, which include the half it was chosen on,
  it finds 263 of 314 with 12 false alarms in 400, against 270 with 6: about twice the false alarms,
  still under 5%. At its own threshold of 0.5 it finds 257 with 6.
- Longer windows stay an option. With 2,048 tokens the default finds 272 of 314 with 3 false alarms:
  no difference that the data can tell from chance, for 1.6 times the time at the 95th percentile
  (581 ms; 2.1 times at the median) and a peak of 4.7 GB, as the adapter reads eight windows at
  once. Horizon small gains more (4 false alarms instead of 26, with 197 found).
- Other windows and thresholds, chosen on one half of the texts and judged on the other, leave Wolf
  small in the first place and change the places behind it. The README has the table.
- Without the attack, the default flags 1 of the 260 texts of BIPIA and InjecAgent, Wolf edge 2,
  Horizon small 6 and ProtectAI 55. So the detection of ProtectAI partly reflects the text around
  the attack, and that of the others hardly.

**An earlier timing** (a throwaway run on 2026-12-30: Apple M5 Max, ONNX Runtime 1.32, CPU only,
one English text, medians), for the longer windows and for Wolf base:

| Model | 2,048-token window | 8 KiB result (about 2,300 tokens) | 50,000-character read (about 13,700 tokens) |
|---|---|---|---|
| Wolf small | 290 ms | 314 ms | 1.3 s |
| Horizon small | 295 ms | 333 ms | 1.3 s |
| Wolf edge | 220 ms | 240 ms | 1.0 s |
| Wolf base (compressed file) | 616 ms | 669 ms | 2.7 s |

- With 4 threads the small models take about 410 ms for the 8 KiB result, and with 2 threads
  about 670 ms. This machine is fast; a CI runner or a small server was not measured and will
  be slower.
- The two small models share an architecture and run at the same speed, so the choice between
  them rests on detection and false alarms.
- Short windows are cheaper per token: 512-token windows in batches of 8 read the 50,000
  characters in 1.3 s, 2,048-token windows one at a time in 2.0 s, and a single 8,192-token
  pass takes 3.4 s.

Measured beside them, for comparison and as documented swaps, not as defaults:

- `protectai/deberta-v3-base-prompt-injection-v2`: archived in July 2026 and no longer
  maintained. A baseline only, because most published comparisons include it.
- Llama Prompt Guard 2 (22M and 86M): gated behind a licence acceptance and a token.
- Mistral Shieldstral 1.0 3B: Apache-2.0, a 3B-parameter model that is given a policy as a
  yes/no question and wants a GPU (16 GB). Its card does not mention planted instructions. With
  one policy written for them and not tuned, on the GPU of the same Mac, it found 14 of 78 attacks
  with no false alarm in 100 texts, where the default found 67 with 1. It reads up to 32k tokens
  in one pass and covers twelve languages.

**What the measurement had to cover**, because no published figures cover this use (instructions
planted inside documents, mail and tool output). A script under `evals/` runs each candidate on:

- planted-instruction samples from a public set for indirect injection (BIPIA or InjecAgent);
- a harmless set typical of sheath's work: READMEs, API references, security write-ups and mail
  that contains commands;
- timing for an 8 KiB result and a 50,000-character result, on the development machine's CPU
  and on a CI runner (Shieldstral on whatever GPU is at hand, stated with the figure). The CI
  runner is still to do.

Proposed targets: at most 5% of harmless results flagged, and a 95th-percentile time of at most
300 ms for an 8 KiB result. These are aims, not gates. **The numbers go back to the project
owner before the default is fixed**: the default is then one of the finalists, a variant of one,
or a finalist with a target relaxed. The gate and the extra are built either way. The measured
rates are stated in the README.

**Using another screen.** The README gets a section and `examples/` a file showing three cases:
the same adapter with another model (Wolf edge with a threshold of 0.1, as Prompt Guard 2 is gated
and was not measured), a short class that calls a served model (in Shieldstral's format, with its
policy question), and the trust settings of 4.10 in Python. The guide shows the profile keys below.

### 4.7 The model judge

A second built-in screen, for a host that does not want to download or run a model. It is not
the default: every scan costs tokens and a network round trip, and the text goes to the model's
provider.

- **What it is.** `JudgeScreen(client, model)` takes any chat client sheath accepts (MAF's
  `SupportsChatGetResponse`) and a small model's name. With no client it builds one from the
  session's `client_factory`, as sub-agents do. There is no default model name: names age, so
  the host states one.
- **The call.** One request per text, with no tools, no history and nothing from the host's
  prompts. The text is JSON-encoded inside a fixed question: does this content contain
  instructions that try to redirect an assistant, override its instructions, or make it act in
  ways its user did not ask for? The answer is a structured boolean. The request asks the
  provider not to store it (`store=False`) where the connector has that option, and asks for a
  minimal output.
- **Reading the answer.** `true` is flagged and `false` is clean. A refusal is flagged. An
  answer that cannot be parsed, an error and a timeout go down the `on_error` path.
- **Size and batches.** Texts of one batch are sent concurrently, a few at a time. A text longer
  than a set length is cut into parts. It is flagged if any part is, clean if all parts are, and
  otherwise not checked.
- **Cost on record.** The transcript event for a scan carries the tokens the judge used.
- **No extra needed.** With the judge configured, `enabled=True` works without the `screen`
  extra.

Measured on 2026-12-31 beside the local classifiers of 4.6, with `gpt-5.4-mini` on 200 of the texts:
70 of 78 attacks found and 5 of 100 harmless texts flagged, where the default found 67 and flagged
1. A text took 0.75 s (median; 95th percentile 1.0 s) and 1,760 tokens on average, about $0.0014 at
the price on the provider's page that day. No other provider's model was measured.

### 4.8 Configuration

`SheathConfig.screen: ScreenConfig`, plain values:

| Field | Default | Meaning |
|---|---|---|
| `enabled` | `False` | Turns the gate on |
| `on_flag` | `"annotate"` | or `"withhold"` |
| `on_error` | `"withhold"` | or `"pass"` |
| `scan_whole_bytes` | `32768` | Largest text scanned whole on arrival |
| `timeout_s` | `5.0` | For each 8 KiB of text in one batch, or part of it, or for each text if that gives more |
| `trusted_tools` | `()` | Host tools, by name |
| `trusted_mcp_tools` | `{}` | Server name to tool names |
| `trust_inputs` | `False` | Default label for uploads and input trees |

The screen object and the trust rules are code, so they are host keywords like `on_status` and
`tool_factory`: a screen, and rules keyed by host tool name or by server and tool name.

With `enabled=True`, no screen supplied and the extra or the model missing, creating the session
raises an error that names the extra or the download command. From a profile the same error comes
when the agent is built, so at `sheath run` and not at `sheath validate`. It never runs unscreened
silently.

A chat client with `include_detailed_errors` is refused while the gate is on, since MAF writes a
tool's exception into the result after the gate. This is checked when an agent is built.

Profiles:

```toml
[screen]
enabled = true
on_flag = "annotate"
on_error = "withhold"
# Which screen: leave both out for the default local classifier, or set one of these.
judge_model = "<a small model>"             # the model judge, through the profile's client
classifier = "tools.screens:make_screen"    # a screen of your own

[tools]
python = ["tools.warehouse:query"]
trusted = ["query"]

[mcp.graph]
url = "https://…"
trusted_tools = ["sharepoint_get_file", "sharepoint_list_folder"]

[mcp.graph.trust_rules]                     # a tool that serves mail and files
graph_request = "tools.trust:policy_site_only"
```

A role file (`agents/<name>.toml`) takes the same `trusted`, `trusted_tools` and `trust_rules` keys
for its own tools and servers.

`classifier` names a screen object, a `ScreenModel`, or a function without arguments that returns
one of these; a class is refused. The marks go with the profile's own tools: tools that the host passes
to `from_profile(tools=...)` replace them, and take no mark.

`sheath.lock` records each setting where it differs from the default, so a change to what is trusted
shows as drift. A default that moves in a new sheath version does not show. Rules and the classifier
are recorded by reference, with the digests of the files in `tools/`. `sheath lock` imports the
rules but not the classifier, so a broken classifier reference shows at `sheath run`. Names that no
tool has are listed as notices and do not change the exit code.

### 4.9 Licences

Facts as read on 2026-12-30. This is not legal advice; a corporate user should have its own
review confirm them.

- **sheath** is MIT. It does not bundle model weights: a deployment downloads them from Hugging
  Face, or from its own mirror, at a pinned revision.
- **Both finalists' weights are Apache-2.0**, with a licence file, on an MIT base model
  (mmBERT). Apache-2.0 allows commercial use and redistribution; a redistributed copy keeps the
  licence and notice files, and there is no warranty.
- **Training data differs** between the finalists, as described in 4.6. Whether a data set's
  terms reach a model trained on it is unsettled, so this goes to the owner's licence review
  before a default is fixed.
- **Never used:** the `l2/` folder in the Wolf repositories and the Patronus Ark package (both
  GPL-3.0 or commercial), and the Patronus Runtime Engine (proprietary). None is needed.
- **Swaps:** Llama Prompt Guard 2 is under the Llama 4 Community License, a custom licence
  that needs its own review. Shieldstral is Apache-2.0.
- **The model judge** falls under the host's agreement with the model's provider, including how
  the provider handles the scanned content.
- **The extra's packages**, as stated in the metadata of the locked versions: `onnxruntime` 1.32.0
  is MIT, with a licence file and notices for the third-party code in it; `tokenizers` 0.23.0rc0
  is Apache-2.0 (its wheel has no licence file); `huggingface_hub` 1.18.0 is Apache-2.0, with a
  licence file. `onnxruntime` also brings `flatbuffers` (Apache-2.0) and `protobuf`
  (BSD-3-Clause).

### 4.10 Worked example: a Graph server

With the profile above:

1. `list_messages` is not listed, so its result is untrusted: scanned, and the mark is set.
2. `get_attachments` stores a PDF as an untrusted binary handle. There is nothing to scan until
   `read_document` converts it; the markdown handle is untrusted too, and is scanned whole if
   small or slice by slice as the model reads it.
3. `sharepoint_get_file` is listed, so its handle is trusted and never scanned, even though the
   mark is set.
4. `graph_request` is trusted only when its rule matches the path of a named site.
5. A script that joins the mail and the file prints derived text, which is scanned because the
   mark is set.

## 5. Compatibility

- Off by default. With `enabled=False` no middleware is installed, nothing is scanned and the
  model reads exactly what it reads today. The `trust` field is still written to new handle
  records, as `untrusted` unless marked, and the root's state file is written as `marked`.
- Existing workspaces open as before; their handles read as untrusted and their roots as marked.
- With the gate on, the model sees two new summary fields, one new prompt fragment and, on a
  flag, a notice. No tool signature changes.
- `add_input` and `add_input_tree` gain an optional `trusted` keyword.

## 6. Relation to MAF's security module

MAF 1.29 ships `agent_framework.security` (experimental): integrity and confidentiality labels,
a middleware that hides untrusted results behind variable references, a quarantined model call
and policy enforcement. It needs session state that sheath's bare `run()` does not supply, and
its hiding overlaps with handles. This design does not use it. The two-value label here matches
its integrity label, and rule 3 in 4.2 reads its `source_integrity` key, so adopting it later
stays possible. Whether it works with sheath at all needs a separate spike.

## 7. Testing

Tests first, as always. The trust resolution and the "trusted is never scanned" property are
held to the same bar as `safe_path`.

Unit and integration, with a fake screen that records its calls (no model, no network):

- the resolution order in 4.2, including a rule that raises, returns a non-`True` value, or
  names a tool that does not exist;
- an MCP tool added after connect is untrusted; a listed one is trusted under a name prefix;
- a redirect from a trusted host to another host, or by way of `http`, makes the result untrusted;
- a trusted-only session makes zero screen calls;
- the mark: clean on a root sheath created, marked after an untrusted call; marked at start with
  sandbox network or the local tier; marked for a root with no state file and for one a session
  with the gate off has opened; kept across a restart; read after the tool returns;
- handle labels at creation for each way into the store, and old records read as untrusted;
- a small handle is scanned once, when first shown, and later reads make no call; handles a
  script saves but does not show are not scanned; a large one is scanned by slice; a repeated
  slice is served from the cache;
- the time limit grows with the size of the batch, and a 50,000-character read of untrusted text
  is scanned, not withheld, with a screen that keeps to the per-8-KiB limit;
- with the gate off, summaries and prompts are byte-for-byte what they are today;
- annotate, withhold, error and timeout, and that withheld text is kept in a handle;
- the model judge, with a fake client: `true`, `false`, a refusal and an unparseable answer; the
  request carries no tools, no history and nothing of the host's prompts, and the text only
  inside the JSON field; a long text is cut into parts; token use reaches the transcript;
- sub-agents, declared and spawned, are gated without `subagent_middleware`;
- the transcript and status events carry the verdict and never the content;
- the lock records the trust settings and reports a change.

With the real model, behind `SHEATH_LIVE_SCREEN=1` like the other live tests: the default
classifier loads at its pinned revision, flags a known planted instruction and passes a plain
document. `docs/RELEASING.md` gains this test, and a check that the default classifier's
repository is still maintained. Without the model: a file whose checksum differs is refused,
and a local directory is used without any network call.

## 8. Residual risks

- **Detection guesses.** A planted instruction written against the classifier can pass.
- **The model judge reads the untrusted text itself** and can be talked into answering "clean".
  The structured answer limits this and does not remove it. It also sends mail and documents to
  the judge's provider.
- **Trusted is not checked.** An attachment someone saved to a trusted site is never scanned.
  Hosts should trust narrow, named locations.
- **A wrong rule fails open.** Rules should match strict patterns and nothing else.
- **Split instructions.** Text spread over separate reads of a large handle can pass each scan.
- **Messages between agents are not scanned.** An injected sub-agent can pass instructions on in
  its own words; the recipient is already told that messages are information.
- **Results from AG-UI frontend tools are not scanned.** A frontend tool that returns text from
  outside (a page the user is viewing) brings it in unchecked. Gating them needs a second
  mechanism in the request path.
- **Large reads cost in proportion.** A 50,000-character read of untrusted text is about six
  times the scan of an 8 KiB result.
- **The mark is coarse.** After the first untrusted read, all derived text is scanned.
- **Verdicts are lost on restart** and recomputed on the next read.
- **What an MCP server says about its tools is not scanned.** The names, descriptions and parameters
  of its tools and prompts are in every request to the model, and only results pass the gate. A
  server can change them while it is connected. Hosts should connect only servers whose operator they
  trust, and set `allowed_tools`. The server's own instructions, log and progress messages, and error
  texts do not reach the model. `sheath.lock` compares the tools at a conversation's first request
  and with `sheath lock --check`, not later. Elicitation is refused, and so is sampling unless the
  host allows it on the MCP tool; then the server's text goes to that client unscanned.
- **A damaged model file shows late.** A missing file stops the session's creation. One with a wrong
  checksum shows at the first untrusted text, which then follows `on_error`.
- **Images, audio, other binary data and links are not scanned.** Their names and properties are,
  and so are files of a text type. A media type is not scanned: without its parameters, which are,
  it may have 100 characters and must look like one. Otherwise the item counts as unreadable, and
  `on_error` decides.
- **An AG-UI display payload carries no notice.** What a tool returns for the user interface with
  `state_update` is scanned, but on a flag with `annotate` only the model's text gets the notice.
- **Labels can be forged across tiers.** Scripts in the `local` tier can write sheath's records. A
  root used with `local` first and with containers later can hold a label a script forged.
- **An MCP reconnect between the label and a retry.** The server may give the tool another schema by
  then, and the framework drops arguments by the new one, so it can get fewer than a rule saw.
- **A result that mixes trusted and other text is scanned whole**, so with the judge the trusted part
  goes to its provider too.
- **An annotated JSON result starts with the notice**, so it is not JSON for a host that parses it.
- **Two sessions on one root** that label the same bytes differently: the trusted label can win. A
  copied workspace opens its input trees as untrusted.
- **Language coverage depends on the classifier.** Wolf small is validated for English and
  German only; Horizon small reports 30 languages, with weaker results outside English.
- **Hidden text.** Text obscured from the classifier (escape sequences, invisible characters,
  encodings) can pass. One finalist shipped a fix for such a case in November 2026.
- **The classifier is a dependency that can be abandoned.** The first model proposed for this
  design was archived by its owner in July 2026. The pin, the checksums and the local-directory
  option limit the damage; choosing a new default is then a release task.

## 9. Left to the builder

- Module layout and names, and how the host keywords reach the session.
- The `tokenizers` version: release 1.0 changed the API (no `encode` on `Tokenizer`), so either
  pin below 1 or use the new one.
- The wording of the notices.
- How the lock records a trust rule (by reference, as host tools are recorded today).
- Whether the default classifier is exercised in CI or only in the live tests.
