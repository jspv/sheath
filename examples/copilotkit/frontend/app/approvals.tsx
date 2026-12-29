"use client";

import { useState } from "react";
import { useAgent } from "@copilotkit/react-core/v2";

// The model writes the arguments, and can use characters that show as nothing, look like a space, or
// reorder the text around them, so that a call looks like another one. This shows each as its code.
// Some emoji get codes too.
function visible(text: string) {
  const code = (c: string) => `\\u{${c.codePointAt(0)!.toString(16)}}`;
  return text
    .replace(/[\p{C}\p{Z}\p{Default_Ignorable_Code_Point}\u2800\uFFFC\u{16FE4}\u{1D159}]/gu, (c) =>
      c === " " || c === "\n" ? c : code(c),
    )
    // Many spaces inside a line can push what follows out of sight. (Indentation stays.)
    .replace(/(\S)( {3,})/g, (_, before, spaces) => before + code(" ").repeat(spaces.length));
}

function show(args: unknown) {
  const exact = (_key: string, value: unknown) => {
    // The backend sends a number that is infinite, or none (NaN), as null.
    if (value === null) return "(null, or a number that can't be shown exactly)";
    if (typeof value !== "number") return value;
    const rounded = Number.isInteger(value) && !Number.isSafeInteger(value); // by JavaScript
    return rounded || !Number.isFinite(value) ? "(a number that can't be shown exactly)" : value;
  };
  return visible(JSON.stringify(args, exact, 2));
}

// Asks the user before a tool with approval_mode="always_require" runs. The run stops there, and
// the agent lists the waiting calls in `pendingInterrupts`. All of them have to be answered in one
// request, so with several calls nothing is sent until each has an answer.
//
// CopilotKit's own useInterrupt hook does not show these requests in version 1.60.
//
// If you copy this: `agent.runAgent` leaves out your frontend tools and context, which only
// CopilotKit's own runAgent adds. This example has none.
export function Approvals() {
  const { agent } = useAgent({ agentId: "sheath" });
  const [given, setGiven] = useState<{ to: string; answers: Record<string, boolean> }>();
  const [error, setError] = useState("");

  const pending = agent.pendingInterrupts;
  if (agent.isRunning || pending.length === 0) return null;

  // Answers count only for the calls they were given to: a changed list starts without any.
  const asked = JSON.stringify(pending);
  const answers = given?.to === asked ? given.answers : {};

  async function answer(id: string, approved: boolean) {
    const all = { ...answers, [id]: approved };
    setGiven({ to: asked, answers: all });
    if (!pending.every((call) => call.id in all)) return;

    setError("");
    const resume = pending.map((call) => ({
      interruptId: call.id,
      status: "resolved" as const,
      payload: { approved: all[call.id] },
    }));
    try {
      await agent.runAgent(
        { resume },
        { onRunErrorEvent: ({ event }) => setError(event.message) },
      );
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    }
    setGiven(undefined); // after an error the calls still wait, and the buttons work again
  }

  return (
    <section
      aria-label="Approval needed"
      style={{
        position: "fixed", left: "1rem", bottom: "1rem", zIndex: 40, width: 420,
        maxWidth: "calc(100vw - 2rem)", maxHeight: "80vh", overflowY: "auto",
        boxSizing: "border-box", padding: "1rem", background: "white", color: "black",
        border: "1px solid #999", borderRadius: 8, boxShadow: "0 4px 16px rgb(0 0 0 / 20%)",
      }}
    >
      <strong>The agent asks to run:</strong>
      {pending.map((call) => {
        const { name, arguments: args } = call.metadata?.agent_framework?.function_call ?? {};
        const known = typeof name === "string" && args !== undefined;
        return (
          <div key={call.id} style={{ marginTop: "0.75rem" }}>
            <code style={{ overflowWrap: "anywhere" }}>
              {visible(known ? name : (call.message ?? "a tool"))}
            </code>
            {/* No scrolling of its own: the way to the buttons leads past all of it. */}
            <pre style={{ whiteSpace: "break-spaces", overflowWrap: "anywhere" }}>
              {known ? show(args) : "The request does not say what would run. You can only reject it."}
            </pre>
            {known && (
              <button aria-pressed={answers[call.id] === true} onClick={() => answer(call.id, true)}>
                Approve
              </button>
            )}{" "}
            <button aria-pressed={answers[call.id] === false} onClick={() => answer(call.id, false)}>
              Reject
            </button>
            {call.id in answers && (answers[call.id] ? " approved" : " rejected")}
          </div>
        );
      })}
      {pending.length > 1 && <p>Your answers are sent when every call has one.</p>}
      {error && (
        <p role="alert">
          Failed: {visible(error)}
          <br />
          Try again, or reload the page to start a new chat.
        </p>
      )}
    </section>
  );
}
