"use client";

import { useState } from "react";
import { useAgent } from "@copilotkit/react-core/v2";

// Asks the user before a tool with approval_mode="always_require" runs. The run stops there, and
// the agent lists the waiting calls in `pendingInterrupts`. All of them have to be answered in one
// request, so with several calls nothing is sent until each has an answer.
//
// CopilotKit's own useInterrupt hook does not show these requests in version 1.60.
export function Approvals() {
  const { agent } = useAgent({ agentId: "sheath" });
  const [answers, setAnswers] = useState<Record<string, boolean>>({});
  const [error, setError] = useState("");

  const pending = agent.pendingInterrupts;
  if (agent.isRunning || pending.length === 0) return null;

  async function answer(id: string, approved: boolean) {
    const all = { ...answers, [id]: approved };
    setAnswers(all);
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
    setAnswers({}); // after an error the calls still wait, and the buttons work again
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
        return (
          <div key={call.id} style={{ marginTop: "0.75rem" }}>
            <code>{name ?? call.message}</code>
            <pre style={{ whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>
              {JSON.stringify(args, null, 2)}
            </pre>
            <button aria-pressed={answers[call.id] === true} onClick={() => answer(call.id, true)}>
              Approve
            </button>{" "}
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
          Failed: {error}
          <br />
          Try again, or reload the page to start a new chat.
        </p>
      )}
    </section>
  );
}
