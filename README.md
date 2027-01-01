# sheath

**A ready-made agent harness for Python. Works with any model provider.**

[![PyPI](https://img.shields.io/pypi/v/sheath)](https://pypi.org/project/sheath/)
[![Tests](https://github.com/jspv/sheath/actions/workflows/tests.yml/badge.svg)](https://github.com/jspv/sheath/actions/workflows/tests.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/jspv/sheath/blob/main/LICENSE)

A harness is everything around the model: where tool results go, where the code it writes runs, what it
may touch, and what you can see afterwards. sheath provides that part. You bring a model, your tools
and your instructions.

The model can come from OpenAI, Anthropic, AWS Bedrock, Azure or another provider, or
[run on your own machine](#choose-a-model). sheath is built on
[Microsoft Agent Framework](https://github.com/microsoft/agent-framework), an open-source library.
**It needs no Microsoft account, Azure subscription or other Microsoft service.**

## What you get

sheath works out of the box, and you add the tools that are specific to your agent.

**Ready to use, and yours to extend**

- **Built-in tools.** The agent can read, write, edit and search files, fetch web pages, search the
  web, turn PDF and Office files into Markdown, and run Python. [Tool list](https://github.com/jspv/sheath/blob/main/docs/reference.md#tool-surface)
- **Your own tools and MCP servers.** Add them in one list: `Sheath(tools=[my_function, my_mcp_server])`.
  A tool is a plain Python function. Yours get everything described below, with no extra code.
  [Connect your tools](#connect-your-tools)
- **Sub-agents.** The agent can hand work to others that run in parallel, each with its own model,
  tools and instructions. You define them, or let the agent create them within limits you set.
  [Sub-agents](https://github.com/jspv/sheath/blob/main/docs/sub-agents.md)

**Room for real data**

- **Large results stay out of the prompt.** When a tool returns more than 8 KB, or a DataFrame, sheath
  saves the full result to a file. The model gets a short summary and an id for it, such as `h1`.
  [Saved results](https://github.com/jspv/sheath/blob/main/docs/handles.md)
- **The model works on saved results with code.** It writes a Python script that opens a result by its
  id and computes what it needs. So it can total 50,000 rows from your database without reading them.
- **Scripts run in a sandbox.** By default that is a Podman or Docker container with no network, a
  read-only system and only the agent's workspace mounted. A local mode needs no container, and gives
  up that isolation. [Sandbox](https://github.com/jspv/sheath/blob/main/docs/security.md#sandbox-tiers)

**Control over what it does**

- **Content tagging and screening.** You say which sources you trust, down to a single tool of an MCP
  server. With screening on, sheath tags every result as trusted or not, and scans the untrusted ones
  for planted instructions before the model reads them. [Content screen](https://github.com/jspv/sheath/blob/main/docs/content-screen.md)
- **Transcripts.** Every run is logged: each model reply, tool call, script and saved result. They are
  linked, so you can follow a figure in an answer back to the call it came from.
  [Transcript](https://github.com/jspv/sheath/blob/main/docs/transcript.md)
- **Reproducible agents.** Define an agent as a folder, and `sheath lock` records its instructions,
  tools, settings and versions. Each later run is compared with that record, and you are told what has
  changed, whether through an upgrade, an edit or an MCP server. The model's wording can still vary,
  but you know it was given the same setup.
  [Locking](https://github.com/jspv/sheath/blob/main/docs/customizing.md#11-pinning-a-profile-sheathlock)
- **Tests for agents.** Keep test questions, and checks on the answers, in the same folder and run them
  with `sheath test`. [Testing](https://github.com/jspv/sheath/blob/main/docs/customizing.md#12-testing-a-profile-sheath-test)
- **Limits in code, not in the prompt.** File tools can't leave the workspace. Downloads can't reach
  your internal network unless you allow it. [Security](https://github.com/jspv/sheath/blob/main/docs/security.md)

**Ready for your application**

- **Conversations that keep their data.** A follow-up question can use what an earlier one fetched.
  Users can upload files and get files back. [Conversations](https://github.com/jspv/sheath/blob/main/docs/conversations.md)
- **A chat front end.** Stream answers, progress and tool calls to CopilotKit or any other AG-UI
  client, and ask the user before a tool runs. [AG-UI](https://github.com/jspv/sheath/blob/main/docs/ag-ui.md)

### What does it add to Microsoft Agent Framework?

Microsoft Agent Framework (MAF) has a harness agent of its own, and sheath is built on it. MAF supplies
the model clients, the tool loop, MCP connections, context compaction and the todo list. It also
offers parts you can add, such as a Docker shell and code sandboxes, and leaves it to you to fit them
together.

sheath adds the features above, already fitted together. When your database tool returns too much for
the prompt, for example, the result becomes a file that a script can open and the transcript can
trace. With screening on, it also keeps its trust tag. What you get back is still a MAF agent, so you can
[stream it, or use it in a workflow](https://github.com/jspv/sheath/blob/main/docs/agent-framework.md#use-it-as-a-maf-agent).

## Quickstart

You need Python 3.12 or later on Linux or macOS, and a model. This example uses OpenAI, sheath's
default. For any other provider or a local model, see [Choose a model](#choose-a-model).

```bash
pip install sheath
export OPENAI_API_KEY=sk-...      # or put it in a .env file in the folder you run from
```

Then choose where the agent's scripts run:

- **In a container (the default).** Have [Podman](https://podman.io/) or Docker running. The first run
  builds the image, so it takes longer.
- **On your machine.** Set `SHEATH_SANDBOX_BACKEND=local`. There is nothing else to install, but
  scripts run as you, with access to your files and network. sheath prints a warning.

Give the agent a function that returns data, and ask it something:

```python
import random

from sheath import Sheath


def query_orders(year: int) -> list[dict]:
    """Return all orders of a year: date, region, amount in EUR and status."""
    rng = random.Random(year)      # stands in for your database or API
    return [{"date": f"{year}-{rng.randint(1, 12):02}-{rng.randint(1, 28):02}",
             "region": rng.choice(["EU", "US", "APAC"]),
             "amount": round(rng.uniform(5, 500), 2),
             "status": rng.choice(["paid", "paid", "paid", "refunded"])}
            for _ in range(50_000)]


agent = Sheath(tools=[query_orders])
result = agent.solve("Which region had the highest paid revenue in 2025, and by how much?")
print(result.final_text)
```

The model answers, for example:

> **APAC had the highest paid revenue in 2025: €3,189,111.89**, exceeding runner-up EU by
> **€44,282.55**.
>
> Only orders marked **paid** were included; refunded orders were excluded. Data checks found no
> missing or invalid values. There were 20 identical rows, retained because no order IDs were
> available to confirm whether they were duplicates.

`query_orders` returned 3.9 MB of JSON. sheath saved it as `h1` and gave the model a
summary with a few sample rows. The model wrote a script that opened `h1` with `load("h1")`, checked
all 50,000 orders and added up the paid ones. The whole run took about 7,400 tokens.

## Using it

### Connect your tools

The built-in tools are there from the start. Add your own functions and MCP servers in one list. A
function needs a docstring and type hints, which tell the model what it is for.

```python
from agent_framework import MCPStdioTool

mail = MCPStdioTool(name="mail", command="uv", args=["run", "my-mail-server"])
agent = Sheath(tools=[query_orders, mail])
```

sheath starts the server, stops it afterwards, and treats its results like any other: what is large
goes to disk. More: [MCP servers](https://github.com/jspv/sheath/blob/main/docs/mcp.md) and
[which results are saved, and how](https://github.com/jspv/sheath/blob/main/docs/handles.md).

Two built-in tools need something from you: web search needs a [Tavily](https://tavily.com/) key in
`TAVILY_API_KEY`, and reading PDF and Office files needs `pip install "sheath[docling]"`. To leave
built-in tools out, name the groups you want: `Sheath(bundles=("code", "files"))`.

### Hold a conversation

`solve()` answers one question and cleans up. For follow-up questions, open a conversation. It
remembers what was said and keeps the data it fetched.

```python
import asyncio

async def main():
    chat = await agent.aopen("thread-42")       # an id you choose
    print((await chat.aask("Load the 2025 orders and summarize them.")).final_text)
    print((await chat.aask("Now only the EU.")).final_text)
    await chat.aclose()                         # deletes its data, unless you ask to keep it

asyncio.run(main())
```

You can hand the agent files (`chat.add_input`) or whole folders, and have it
[deliver reports and spreadsheets](https://github.com/jspv/sheath/blob/main/docs/conversations.md#exchanging-files-with-the-user)
to your program. More:
[Conversations, files and results](https://github.com/jspv/sheath/blob/main/docs/conversations.md).

### Check how it got there

Pass `keep=True` and the working folder stays after the answer:

```python
result = agent.solve("Which region had the highest paid revenue in 2025?", keep=True)

result.session_dir     # the folder: fetched data, files the agent wrote, and the log
result.error           # None, or why the run failed or stopped early
result.warnings        # problems it got past, such as a result that was too large
```

The log, `.sheath/transcript.jsonl`, has every model reply, tool call, script and result. **It holds
your data too**, and you can
[limit it or turn it off](https://github.com/jspv/sheath/blob/main/docs/transcript.md). To watch a
run while it works, pass [`on_status`](https://github.com/jspv/sheath/blob/main/docs/conversations.md#live-status-updates).

### Put it behind a chat interface

With `pip install "sheath[agui]"`, one endpoint serves [CopilotKit](https://docs.copilotkit.ai/) or any
other [AG-UI](https://docs.ag-ui.com/) client:

```python
from ag_ui.encoder import EventEncoder
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

app = FastAPI()

@app.post("/agent")
async def chat(request: Request):
    body, encoder = await request.json(), EventEncoder()

    async def events():
        async for event in agent.agui_stream(body):
            yield encoder.encode(event)

    return StreamingResponse(events(), media_type="text/event-stream")
```

Each chat thread gets its own workspace. See [AG-UI and CopilotKit](https://github.com/jspv/sheath/blob/main/docs/ag-ui.md) for approvals and
what to do before you put it online, or start from the
[complete example app](https://github.com/jspv/sheath/tree/main/examples/copilotkit).

### Define an agent in a folder

A profile is a folder that holds everything about one agent: model, instructions, tools, limits. You
can review it and keep it in version control like code, and run it without writing a program:

```bash
sheath init sales-analyst            # creates the folder, with comments that explain it
sheath run sales-analyst "Which region grew most in 2025?"
sheath test sales-analyst            # runs the test questions you put in it
sheath lock sales-analyst            # records what the agent is made of
```

After `sheath lock`, sheath tells you when an upgrade, or a change to an MCP server, alters what your
agent is told or can do. The [profile guide](https://github.com/jspv/sheath/blob/main/docs/customizing.md)
covers all of it, including
[testing](https://github.com/jspv/sheath/blob/main/docs/customizing.md#12-testing-a-profile-sheath-test)
and [pinning](https://github.com/jspv/sheath/blob/main/docs/customizing.md#11-pinning-a-profile-sheathlock).

### Split the work among agents

Describe the helpers, and the agent decides when to use them:

```python
from sheath import SubagentSpec

agent = Sheath(tools=[query_orders], subagents={
    "reader": SubagentSpec(
        description="Reads web pages and writes short notes to the workspace",
        bundles=("files", "web"),
        model="gpt-5.4-mini"),
})
```

More: [Sub-agents](https://github.com/jspv/sheath/blob/main/docs/sub-agents.md).

### Choose a model

Without a client, sheath uses OpenAI's `gpt-6.1-sol`. `SheathConfig(model="...")` picks another OpenAI
model. For everything else, create a client and pass it in:

```python
agent = Sheath(client=client, tools=[query_orders])
```

| Models from | Install | Client |
|---|---|---|
| Anthropic | `agent-framework-anthropic` | `agent_framework.anthropic.AnthropicClient(model="...")` |
| AWS Bedrock | `agent-framework-bedrock` | `agent_framework.amazon.BedrockChatClient(model="...", region="us-east-1")` |
| Azure OpenAI | included | `agent_framework.openai.OpenAIChatClient(azure_endpoint="...", model="...")` |
| Ollama, on your machine | `agent-framework-ollama` | `agent_framework.ollama.OllamaChatClient(model="...")` |
| Any server with an OpenAI-compatible API, such as vLLM or LM Studio | included | `agent_framework.openai.OpenAIChatCompletionClient(base_url="http://localhost:8000/v1", api_key="...", model="...")` |

These are MAF's clients, and any other MAF client works the same way. With a local model, your prompts
and data stay on your machine, unless the agent uses a tool that sends them elsewhere.
[Model providers](https://github.com/jspv/sheath/blob/main/docs/agent-framework.md) covers credentials, context size and sub-agents.

### Screen mail and web pages for planted instructions

```bash
pip install "sheath[screen]"
sheath-prefetch-screen            # downloads the default classifier once, about 142 MB
```

```python
from sheath import ScreenConfig, SheathConfig

agent = Sheath(SheathConfig(screen=ScreenConfig(enabled=True, trusted_tools=("query_orders",))),
               tools=[query_orders, mail])
```

Here the mail is scanned and the orders are not. Text that looks like planted instructions reaches the
model with a warning in front, or is held back if you prefer. A scan can miss things, so still limit
what the agent can do. [The content screen](https://github.com/jspv/sheath/blob/main/docs/content-screen.md) shows how to use a classifier or
model of your own.

### Ask from the command line

```bash
sheath -v "Summarize the main points of https://peps.python.org/pep-0020/"
```

`-v` shows what the agent is doing. The last line is the folder with its data, scripts and log.

## How it works

```
 your question
      │
      ▼
   the model ◄──── short results and summaries ─────┐
      │                                             │
      ├── calls your tools, MCP servers, the web ──►│ large results are saved as files
      │                                             │
      └── writes Python ──► runs in the sandbox ───►│ prints an answer, or saves new data
                            with the saved data
```

The loop repeats until the model answers. Two terms you will meet in the documentation:

- A **handle** is a saved result. The model sees its id and a summary. A script opens the data with
  `load("h1")`, and `save("name", data)` makes a new one.
- The **workspace** is the folder of one run or conversation. It holds the handles, scripts, uploads
  and log.

## Security

sheath assumes the model can be tricked by something it reads, so its limits don't depend on the
prompt:

| | Container sandbox (default) | Local sandbox |
|---|---|---|
| Scripts | No network, and no files but the workspace | Run as you, with your files and network: **not a security boundary** |
| The agent's file tools | Can't leave the workspace | Can't leave the workspace |
| The agent's downloads | Can't reach private addresses, unless you allow a host | Can't reach private addresses, unless you allow a host |

If a deployment must never run without a container, set `SandboxConfig(require_isolation=True)`.

With either sandbox:

- **Your own tools and MCP servers run with the access you give them.** An agent that can send mail
  can be talked into sending it, so give it only the tools it needs.
- **What the model reads goes to its provider**, unless you run the model yourself. That includes the short samples in the summaries of
  large results.

[Security and sandboxing](https://github.com/jspv/sheath/blob/main/docs/security.md) has the details
and the known gaps.

## Documentation

| Page | What it covers |
|---|---|
| [Conversations, files and results](https://github.com/jspv/sheath/blob/main/docs/conversations.md) | Using sheath in your program: follow-up questions, uploads and downloads, errors, live progress |
| [Large results and handles](https://github.com/jspv/sheath/blob/main/docs/handles.md) | What is saved, in which format, and how to read it |
| [MCP servers](https://github.com/jspv/sheath/blob/main/docs/mcp.md) | Connecting servers, large servers, many conversations at once |
| [Model providers and MAF](https://github.com/jspv/sheath/blob/main/docs/agent-framework.md) | Connecting a provider or a local model; using the underlying MAF agent directly or in a workflow |
| [Shaping how the agent works](https://github.com/jspv/sheath/blob/main/docs/instructions.md) | Planning, todo lists and self-checks; changing sheath's own instructions |
| [Profiles](https://github.com/jspv/sheath/blob/main/docs/customizing.md) | Agents defined in a folder, with tests and a lock file |
| [Sub-agents](https://github.com/jspv/sheath/blob/main/docs/sub-agents.md) | Delegating work, and letting agents create others |
| [AG-UI and CopilotKit](https://github.com/jspv/sheath/blob/main/docs/ag-ui.md) | Chat interfaces and approvals |
| [Session transcript](https://github.com/jspv/sheath/blob/main/docs/transcript.md) | The log: what is in it, tracing an answer, removing secrets |
| [Security and sandboxing](https://github.com/jspv/sheath/blob/main/docs/security.md) | Each protection, its limits, and preparing the container for production |
| [The content screen](https://github.com/jspv/sheath/blob/main/docs/content-screen.md) | Scanning untrusted text, and choosing a model for it |
| [Reference](https://github.com/jspv/sheath/blob/main/docs/reference.md) | Commands, the agent's tools, every setting, supported versions |

**Examples you can run:**

- [`copilotkit/`](https://github.com/jspv/sheath/tree/main/examples/copilotkit): a complete chat app
  with a web page, a backend and an MCP server
- [`agui_server.py`](https://github.com/jspv/sheath/blob/main/examples/agui_server.py): the smallest
  backend for a chat interface
- [`profiles/csv-analyst/`](https://github.com/jspv/sheath/tree/main/examples/profiles/csv-analyst):
  a profile that analyzes CSV files, with tests
- [`subagents_poem.py`](https://github.com/jspv/sheath/blob/main/examples/subagents_poem.py): an agent
  that creates its own helpers
- [`content_screen.py`](https://github.com/jspv/sheath/blob/main/examples/content_screen.py): mail
  that is scanned, and SharePoint files that are trusted

## Project status

sheath is in beta, and the API can still change between minor versions. The
[changelog](https://github.com/jspv/sheath/blob/main/CHANGELOG.md) says what to do when you upgrade,
and the [roadmap](https://github.com/jspv/sheath/blob/main/docs/ROADMAP.md) says what is planned.

Report bugs and ask for features in the [issues](https://github.com/jspv/sheath/issues). To work on the
code, see [Working on sheath](https://github.com/jspv/sheath/blob/main/docs/development.md).

Released under the [MIT License](https://github.com/jspv/sheath/blob/main/LICENSE).
