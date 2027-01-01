# Model providers and Microsoft Agent Framework

sheath builds an ordinary [Microsoft Agent Framework](https://github.com/microsoft/agent-framework)
(MAF) agent. MAF is an open-source library, and neither it nor sheath needs a Microsoft account or
service. This page shows how to run sheath on the model provider of your choice, and how to get hold
of the MAF agent itself.

## Examples for each provider

Anthropic, with `pip install agent-framework-anthropic` and a key in `ANTHROPIC_API_KEY`:

```python
from agent_framework.anthropic import AnthropicClient
from sheath import Sheath

agent = Sheath(client=AnthropicClient(model="YOUR-MODEL"))
```

AWS Bedrock, with `pip install agent-framework-bedrock` and your usual AWS credentials:

```python
from agent_framework.amazon import BedrockChatClient

agent = Sheath(client=BedrockChatClient(model="YOUR-MODEL-ID", region="us-east-1"))
```

A local model in [Ollama](https://ollama.com/), with `pip install agent-framework-ollama`:

```python
from agent_framework.ollama import OllamaChatClient

agent = Sheath(client=OllamaChatClient(model="gpt-oss:20b"))
```

Any server with an OpenAI-compatible API, such as vLLM, LM Studio or Ollama again. Nothing extra to
install:

```python
from agent_framework.openai import OpenAIChatCompletionClient

agent = Sheath(client=OpenAIChatCompletionClient(
    base_url="http://localhost:11434/v1", api_key="unused", model="gpt-oss:20b"))
```

- **The model has to support tool calling.**
- **Tell sheath the size of the model's context** if it is not 128,000 tokens:
  `Sheath(SheathConfig(max_context_window_tokens=32_000), client=...)`. sheath shortens the history
  to fit.
- **Sub-agents** need clients too: pass `client_factory=`, a function that takes a model name and
  returns a client. See [Sub-agents](sub-agents.md#clients).
- **On the command line**, `sheath "..."` uses OpenAI or Azure OpenAI. For anything else use a
  [profile](customizing.md#the-model-provider): it can name an OpenAI-compatible server, or a function
  that makes any other client.

**What we ran:** OpenAI, and `gpt-oss:20b` in Ollama both ways, with real models. The Anthropic and
Bedrock clients were run against a stand-in server, which shows that they accept what sheath sends
and not how a model there performs.

## Bring your own model client

The convenience entry points (`solve`, `Sheath(...)` with no `client`) use MAF's OpenAI client by default — following [MAF's own Python convention](https://github.com/microsoft/agent-framework/blob/main/python/README.md) (with `OPENAI_API_KEY` set, OpenAI is used). Any other client works if it implements MAF's chat-client protocol (`SupportsChatGetResponse`). You set up its authentication yourself. The same client is reused across one-shots and every continuous conversation. Whatever client you supply, `create_agent` applies the defaults in [Use it as a MAF agent](#use-it-as-a-maf-agent), including `store=False` for connectors that have that option (see [Model-provider storage](security.md#model-provider-storage)). Two injection points:

```python
# For solve, aopen and agui_stream
h = Sheath(SheathConfig(), client=my_client)

# When you build the agent yourself (see below)
agent = await session.create_agent(my_client, agent_instructions="…", tools=[…])
```

MAF's `OpenAIChatClient` already does Azure routing. For Azure with a **refreshing token provider**:

```python
from azure.identity import DefaultAzureCredential, get_bearer_token_provider
from agent_framework.openai import OpenAIChatClient
from sheath import Sheath, SheathConfig

token_provider = get_bearer_token_provider(      # fresh bearer token per call → handles refresh
    DefaultAzureCredential(), "https://cognitiveservices.azure.com/.default")

client = OpenAIChatClient(
    azure_endpoint="https://my-resource.openai.azure.com",
    api_version="2024-10-21",
    credential=token_provider,
    model="my-deployment",                       # Azure deployment name
)
h = Sheath(SheathConfig(), client=client)      # config.model is ignored; the client carries it
```

If you already hold a fully-built MAF chat client (your own custom-auth Azure / Foundry / OpenAI-compatible client), skip all of the above and just pass it: `Sheath(SheathConfig(), client=that)`.

## Use it as a MAF agent

`solve()` and conversations run a plain MAF agent for you. To run it yourself, for example to stream its answer or to use it in a workflow, build it with `Session.create_agent()`:

```python
import asyncio
from agent_framework.openai import OpenAIChatClient
from sheath import Session, SheathConfig

async def main():
    # Open a workspace, then build the agent that works in it. That is all that differs from MAF.
    async with Session.create(SheathConfig()) as session:
        agent = await session.create_agent(
            OpenAIChatClient(model="gpt-6.1-sol", env_file_path=".env"),
            agent_instructions="Reconcile EU sales and flag anomalies.",  # your task prompt
            tools=[query_sales, mcp],          # plain callables + MCPTools, spill-handled for you
            bundles=("code", "files", "web"),  # which built-in tool families to include
        )

        # `agent` is a MAF `Agent` — the usual interface, nothing sheath-specific from here:
        reply = await agent.run("Which regions look anomalous?")
        print(reply.text)

        # Multi-turn over a MAF AgentSession (history threads across calls):
        thread = agent.create_session()
        await agent.run("Now compare against last quarter.", session=thread)

        # Streaming:
        async for update in agent.run("Summarize the findings.", stream=True):
            print(update.text, end="")

asyncio.run(main())
```

The returned object is a standard MAF `Agent`, so it works wherever MAF expects one: as a step of a workflow, as a sub-agent, or behind an AG-UI endpoint. sheath builds it with MAF's own `create_harness_agent(client, …)`.

### Tool errors the model sees

When a tool raises, MAF tells the model only `Error: Function failed.`, hiding the exception text. sheath's own tools (`read_file`, `write_file`, `edit_file`, `list_files`, `search`, `run_python`, `read_document`) instead return their refusals as `Error: <message>`: the messages are written for the model and name only what it passed in, so it can correct course. Other exceptions stay opaque. MAF's `include_detailed_errors` on your client's `function_invocation_configuration` would show every exception's text, from your tools and MCP servers too, which can carry host paths or URLs with credentials; prefer returning an error string from your own tools. It is refused while the [content screen](content-screen.md) is on, as nothing would scan that text.

### Defaults `create_agent` sets

Sheath turns off the framework's built-in mode, file-memory and web-search providers (the agent's tools come from the bundles you select, not from MAF), and the framework's tool-approval middleware (it would raise unless every `run()` is given an `AgentSession`; sheath handles approvals only [over AG-UI](ag-ui.md), so the returned agent can be `run()` bare). Todos are off unless you ask for them with `behaviors=Behaviors(todos=True)` (see [Planning, todos and verification](instructions.md#planning-todos-and-verification)), which gives the agent the framework's `todos_*` tools, with sheath's wording, over a store on the sheath workspace session. It also sends `store=False` with every request — see [Model-provider storage](security.md#model-provider-storage). You can override `default_options` (your other options are kept; `{"store": True}` opts back in), `disable_tool_auto_approval`, and the token budgets `max_context_window_tokens` / `max_output_tokens` by passing them to `create_agent`. Unless you pass your own `before_compaction_strategy` / `after_compaction_strategy` (or `disable_compaction=True`), sheath builds MAF's context-window compaction with `preserve_first_user_group=True`, so truncation never drops the original request, and `keep_last_tool_call_groups` from `SheathConfig`; the provider switches (`disable_todo`, `disable_mode`, `disable_file_memory`, `disable_web_search`) are fixed, and passing one raises `TypeError`, as does `todo_provider` (before, it was silently ignored). `shell_executor`, `file_access_store` and `background_agents` are refused with `TypeError` too: each would give the model a shell, files or other agents outside the sandbox, `safe_path` and egress checks. Other framework options (for example `skills_provider`) pass through. On the one-shot and conversation paths, pass the same options as `agent_kwargs`: on `Sheath(...)` as the default, or per conversation on `aopen(...)` / per call on `solve`/`asolve`, which win key by key (`default_options` merge one level down). `agui_stream` uses the `Sheath` default.

### Compaction log noise

When the context fills up, MAF compacts it before each model call (older tool results collapse into short summaries, then the oldest turns are dropped). On every compacted call MAF also logs "Rejected N compaction summary message(s)…", with or without an `AgentSession`: its compaction runs inside a per-call history middleware whose summaries the outer pipeline cannot trace. Nothing is lost, because compaction is deterministic and recomputed on the next call, so `create_agent` installs a filter on the `agent_framework` logger that drops only that message.
