"use client";

import { useEffect, useState } from "react";

import type { Condition, Task } from "../editor/capture/telemetryClient";

const REFRESH_MS = 5_000;

type Session = {
  session_id: string;
  started_at: string;
  connected: boolean;
  tasks: Task[];
};

type Choice = Condition | "none" | "";

type Message = { kind: "ok" | "error"; text: string };

const CONDITION_LABELS: Record<Condition, string> = {
  no_ai: "No AI",
  ide_ai: "IDE AI",
  external_ai: "External AI",
};

const STATUS_LABELS: Record<Task["status"], string> = {
  pending: "Not started",
  active: "Open",
  submitted: "Submitted",
  expired: "Expired",
};

async function fetchSessions(): Promise<Session[]> {
  const response = await fetch("/api/telemetry/sessions", { cache: "no-store" });
  if (!response.ok) {
    throw new Error(`Could not load sessions: ${response.status}`);
  }
  return (await response.json()) as Session[];
}

function shortId(sessionId: string): string {
  return sessionId.slice(0, 8);
}

function startedLabel(startedAt: string): string {
  return new Date(startedAt).toLocaleString(undefined, { dateStyle: "medium", timeStyle: "short" });
}

function Connection({ connected }: { connected: boolean }) {
  return (
    <span className={connected ? "connection connection-on" : "connection"}>
      {connected ? "Connected" : "Not connected"}
    </span>
  );
}

export default function InterviewerDesk() {
  const [sessions, setSessions] = useState<Session[] | null>(null);
  const [loadFailed, setLoadFailed] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [text, setText] = useState("");
  const [condition, setCondition] = useState<Choice>("");
  const [sending, setSending] = useState(false);
  const [message, setMessage] = useState<Message | null>(null);

  useEffect(() => {
    let cancelled = false;
    const load = () => {
      fetchSessions()
        .then((list) => {
          if (!cancelled) {
            setSessions(list);
            setLoadFailed(false);
          }
        })
        .catch(() => {
          if (!cancelled) setLoadFailed(true);
        });
    };
    load();
    const timer = setInterval(load, REFRESH_MS);
    return () => {
      cancelled = true;
      clearInterval(timer);
    };
  }, [refreshKey]);

  // The newest session is shown until the interviewer picks another.
  const selected = sessions?.find((session) => session.session_id === selectedId) ?? sessions?.[0];
  const open = selected?.tasks.find((task) => task.status === "active");
  const canSend = selected !== undefined && text.trim() !== "" && condition !== "" && !sending;

  const select = (sessionId: string) => {
    setSelectedId(sessionId);
    setMessage(null);
  };

  const send = async () => {
    if (!selected || !canSend) {
      return;
    }
    setSending(true);
    setMessage(null);
    try {
      const response = await fetch(`/api/telemetry/sessions/${selected.session_id}/tasks`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ question_text: text, condition: condition === "none" ? null : condition }),
      });
      if (response.status === 201) {
        // The condition resets too, so every question's label is chosen on purpose.
        setText("");
        setCondition("");
        setMessage({
          kind: "ok",
          text: selected.connected
            ? "Sent. It is on the candidate's screen now."
            : "Sent. The candidate will see it when they open the editor.",
        });
        setRefreshKey((key) => key + 1);
      } else {
        setMessage({
          kind: "error",
          text:
            response.status === 404
              ? "This session no longer exists."
              : `The question was not sent (error ${response.status}).`,
        });
      }
    } catch {
      setMessage({ kind: "error", text: "Could not reach the server. Try again." });
    } finally {
      setSending(false);
    }
  };

  return (
    <div className="interviewer-desk">
      <section className="session-list" aria-label="Sessions">
        <p className="eyebrow">Sessions</p>
        {loadFailed && (
          <p className="field-note" role="status">
            Could not load sessions. Trying again every 5 seconds.
          </p>
        )}
        {sessions === null ? (
          !loadFailed && <p className="field-note">Loading sessions...</p>
        ) : sessions.length === 0 ? (
          <p className="field-note">No sessions yet. A session starts when a candidate opens the editor.</p>
        ) : (
          <ol>
            {sessions.map((session) => (
              <li key={session.session_id}>
                <button
                  className="session-button"
                  type="button"
                  aria-current={session.session_id === selected?.session_id}
                  onClick={() => select(session.session_id)}
                >
                  <span className="session-id">Session {shortId(session.session_id)}</span>
                  <span className="session-meta">
                    {startedLabel(session.started_at)} · {session.tasks.length}{" "}
                    {session.tasks.length === 1 ? "question" : "questions"}
                  </span>
                  <Connection connected={session.connected} />
                </button>
              </li>
            ))}
          </ol>
        )}
      </section>

      {selected && (
        <section className="session-detail" aria-label="Selected session">
          <div className="session-detail-head">
            <h2>Session {shortId(selected.session_id)}</h2>
            <Connection connected={selected.connected} />
          </div>

          {selected.tasks.length === 0 ? (
            <p className="field-note">No questions sent yet.</p>
          ) : (
            <div className="question-list">
              <ol>
                {selected.tasks.map((task) => (
                  <li key={task.task_id} className={`question-item question-${task.status}`}>
                    <span className="question-number">Q{task.seq + 1}</span>
                    <div className="question-body">
                      <p className="question-text">{task.question_text ?? "Untitled question"}</p>
                      <span className="question-condition">
                        {task.condition ? CONDITION_LABELS[task.condition] : "No condition"}
                      </span>
                    </div>
                    <span className="question-status">{STATUS_LABELS[task.status]}</span>
                  </li>
                ))}
              </ol>
            </div>
          )}

          <form
            className="question-form"
            onSubmit={(event) => {
              event.preventDefault();
              void send();
            }}
          >
            <label htmlFor="question-text">Question</label>
            <textarea
              id="question-text"
              value={text}
              onChange={(event) => setText(event.target.value)}
              placeholder="Write the question the candidate will answer."
            />
            <label htmlFor="question-condition">Condition</label>
            <select
              id="question-condition"
              value={condition}
              onChange={(event) => setCondition(event.target.value as Choice)}
            >
              <option value="" disabled>
                Choose a condition
              </option>
              <option value="no_ai">No AI</option>
              {/* Off until the editor has an AI assistant, or ide_ai labels would describe no-AI work. */}
              <option value="ide_ai" disabled>
                IDE AI (needs the editor assistant)
              </option>
              <option value="external_ai">External AI (a chat tool outside the editor)</option>
              <option value="none">No condition (not a study question)</option>
            </select>
            <p className="field-note">
              The candidate sees what the condition allows, and it labels this question&apos;s data for training.
              {open && ` Q${open.seq + 1} is open, so a new question waits until it is submitted or expires.`}
            </p>
            <button className="button button-accent" type="submit" disabled={!canSend}>
              {sending ? "Sending..." : "Send Question"}
            </button>
            {message && (
              <p className={message.kind === "error" ? "form-message form-message-error" : "form-message"} role="status">
                {message.text}
              </p>
            )}
          </form>
        </section>
      )}
    </div>
  );
}
