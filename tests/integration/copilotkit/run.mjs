// Drives the CopilotKit example with CopilotKit's own client, as its React hooks do, and prints
// one line for each check. run.sh copies this file into the built example, so that the client
// is the installed one, and starts the servers.
//
//   node run.mjs <the example's /api/copilotkit URL> <the scripted backend's URL>

globalThis.window ??= globalThis; // the client only connects where there is a window
const { CopilotKitCore } = await import("@copilotkit/core");

const [, , runtimeUrl, backendUrl] = process.argv;
const LIMIT_MS = 30_000;

// The client library logs a lot, also when all is well. Shown when a check fails.
let log = [];
const keep = (...args) => void log.push(args.map(String).join(" ").split("\n")[0]);
console.debug = console.info = console.warn = console.error = keep;

const core = new CopilotKitCore({ runtimeUrl, runtimeTransport: "single" });
core.subscribe({ onError: ({ code, error }) => keep(code, error) });
const titlesRead = [];
core.addTool({
  name: "get_page_title",
  description: "The title of the page the user sees.",
  handler: async ({ page }) => {
    titlesRead.push(page);
    return `${page} 2025`;
  },
});

const sleep = (ms) => new Promise((done) => setTimeout(done, ms));

function expect(what, got, wanted) {
  if (JSON.stringify(got) !== JSON.stringify(wanted)) {
    throw new Error(`${what}: got ${JSON.stringify(got)}, wanted ${JSON.stringify(wanted)}`);
  }
}

// One chat thread. `events` holds what the last request streamed.
class Chat {
  constructor(threadId = crypto.randomUUID(), messages = []) {
    this.agent = core.getAgent("sheath").clone();
    this.agent.threadId = threadId;
    this.agent.setMessages(messages);
    this.events = [];
    this.agent.subscribe({ onEvent: ({ event }) => void this.events.push(event) });
  }

  add(message) {
    this.agent.addMessage({ id: crypto.randomUUID(), ...message });
  }

  async say(content) {
    this.events = [];
    this.add({ role: "user", content });
    await core.runAgent({ agent: this.agent });
  }

  async answer(payload) {
    this.events = [];
    const [pending, ...others] = this.agent.pendingInterrupts;
    expect("other pending approvals", others.length, 0);
    await this.agent.runAgent({
      resume: [{ interruptId: pending.id, status: "resolved", payload }],
    });
  }

  get deltas() {
    return this.events.filter((e) => e.type === "TEXT_MESSAGE_CONTENT").map((e) => e.delta);
  }

  // The text of a reply that ended as it should.
  get reply() {
    const error = this.events.find((e) => e.type === "RUN_ERROR");
    if (error) throw new Error(`RUN_ERROR ${error.code ?? ""} ${error.message}`);
    expect("last event", this.events.at(-1)?.type, "RUN_FINISHED");
    return this.deltas.join("");
  }
}

async function ran() {
  return (await fetch(`${backendUrl}/ran`)).json();
}

const checks = {
  async "streaming"() {
    const chat = new Chat();
    await chat.say("hello");
    expect("reply", chat.reply, "one two three");
    if (chat.deltas.length < 2) throw new Error(`the text came in ${chat.deltas.length} piece`);
  },

  async "a second turn sees the first"() {
    const chat = new Chat();
    await chat.say("hello");
    await chat.say("history");
    expect("history", chat.reply, "user: hello | assistant: one two three");
  },

  async "a frontend tool"() {
    const chat = new Chat();
    await chat.say("title");
    expect("reply", chat.reply, "The tool said: Sales 2025");
    expect("calls of the tool", titlesRead, ["Sales"]);
  },

  async "tool approval"() {
    const before = await ran();
    const chat = new Chat();
    await chat.say("delete approved");
    expect("deleted before the answer", await ran(), before);
    await chat.answer({ approved: true });
    expect("reply to approve", chat.reply, "The tool said: deleted approved");
    expect("deleted after approve", await ran(), [...before, "approved"]);
    // The next request replays the approved call.
    await chat.say("hello");
    expect("reply after approve", chat.reply, "one two three");

    // Newer versions' useInterrupt hook also adds the answer as the result of the call.
    const hook = new Chat();
    await hook.say("delete hook");
    const { toolCallId } = hook.agent.pendingInterrupts[0];
    hook.add({ role: "tool", toolCallId, content: JSON.stringify({ approved: true }) });
    await hook.answer({ approved: true });
    expect("reply to the hook", hook.reply, "The tool said: deleted hook");

    const rejected = new Chat();
    await rejected.say("delete rejected");
    await rejected.answer({ approved: false });
    if (!rejected.reply.includes("rejected by user")) {
      throw new Error(`reply to reject: got ${JSON.stringify(rejected.reply)}`);
    }
    expect("deleted at the end", await ran(), [...before, "approved", "hook"]);
  },

  // The client itself refuses to send a message while it lists a pending approval. A page that was
  // loaded again no longer lists it, and must not be locked out of its thread.
  async "a new message instead of an answer"() {
    const before = await ran();
    const first = new Chat();
    await first.say("delete unanswered");
    expect("pending approvals", first.agent.pendingInterrupts.length, 1);
    const reloaded = new Chat(first.agent.threadId, first.agent.messages);
    await reloaded.say("hello");
    expect("reply", reloaded.reply, "one two three");
    await reloaded.say("hello"); // replays the cancelled call
    expect("second reply", reloaded.reply, "one two three");
    expect("deleted", await ran(), before);
  },

  async "status events"() {
    const chat = new Chat();
    await chat.say("count");
    expect("reply", chat.reply, "The tool said: 2 rows");
    const status = chat.events.filter((e) => e.type === "CUSTOM" && e.name === "sheath.status");
    if (!status.some((e) => e.value.tool === "count_rows" && e.value.message === "counting rows")) {
      throw new Error(`no status from the tool, got ${JSON.stringify(status)}`);
    }
  },

  // Stopping makes the runtime drop its request to the backend. (When only the browser goes away,
  // CopilotKit lets the run finish, so that a reloaded page can pick it up.)
  async "a dropped request frees the thread"() {
    const chat = new Chat();
    let ended = false;
    const slow = chat.say("slow").finally(() => void (ended = true)); // a minute long
    while (chat.deltas.length < 2 && !ended) await sleep(50);
    if (ended) {
      await slow; // throws if the request failed
      throw new Error(`the slow reply ended early: ${JSON.stringify(chat.reply)}`);
    }
    chat.agent.abortRun();
    await slow;
    const start = Date.now();
    await chat.say("hello");
    expect("reply", chat.reply, "one two three");
    const took = Date.now() - start;
    if (took > 10_000) throw new Error(`answered after ${took} ms`);
  },
};

const connected = Date.now() + LIMIT_MS;
while (!core.getAgent("sheath")) {
  if (Date.now() > connected) {
    console.log(`FAIL connect: no agent from ${runtimeUrl}\n${log.join("\n")}`);
    process.exit(1);
  }
  await sleep(100);
}

let failed = false;
for (const [name, check] of Object.entries(checks)) {
  log = [];
  try {
    const late = sleep(LIMIT_MS).then(() => {
      throw new Error(`no result after ${LIMIT_MS} ms`);
    });
    await Promise.race([check(), late]);
    console.log(`ok   ${name}`);
  } catch (error) {
    failed = true;
    console.log(`FAIL ${name}: ${error.message}${log.map((line) => `\n       ${line}`).join("")}`);
  }
}
process.exit(failed ? 1 : 0);
