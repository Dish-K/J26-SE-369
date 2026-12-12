"use client";

import Editor, { loader, type OnMount } from "@monaco-editor/react";
import type { editor } from "monaco-editor";
import { useEffect, useState } from "react";

import { attachCapture } from "./capture/capture";
import { ACTIVE_PROFILE, EDITOR_PROFILES, MONACO_VERSION } from "./capture/editorOptions";
import {
  type CaptureStatus,
  type Condition,
  type Task,
  type TelemetryClient,
  telemetryClient,
} from "./capture/telemetryClient";

// Load the pinned Monaco, so the version in the fingerprint is the one that runs.
loader.config({ paths: { vs: `https://cdn.jsdelivr.net/npm/monaco-editor@${MONACO_VERSION}/min/vs` } });

const NOTICES: Partial<Record<CaptureStatus, string>> = {
  connecting: "Connecting...",
  reconnecting: "Reconnecting...",
  blocked: "This interview is already open in another tab. Return to that tab, or close it to continue here.",
  stopped: "The connection was lost. Reload the page to continue.",
};

type Submission = "open" | "confirming" | "submitting" | "failed";

const SUBMISSION_NOTICES: Partial<Record<Submission, string>> = {
  submitting: "Submitting...",
  failed: "Your answer was not submitted.",
};

// The participant has to follow the condition, or the question's label is wrong.
const CONDITION_NOTES: Record<Condition, string> = {
  no_ai: "Do not use any AI tool for this question.",
  ide_ai: "You may use the AI suggestions in this editor, and no other AI tool.",
  external_ai: "You may use an AI chat tool outside this editor.",
};

const STATUS_LABELS: Record<Task["status"], string> = {
  pending: "Not started",
  active: "Open",
  submitted: "Submitted",
  expired: "Expired",
};

// What to show when no question is open; the list comes from the server in seq order.
function idleNotice(tasks: Task[]): string {
  if (tasks.some((task) => task.status === "pending")) {
    return "Choose a question to start.";
  }
  const last = tasks.filter((task) => task.status === "submitted" || task.status === "expired").at(-1);
  if (!last) {
    return "Waiting for a question.";
  }
  return last.status === "expired"
    ? "This question has expired. Waiting for the next question."
    : "Submitted. Waiting for the next question.";
}

export default function CodeEditor() {
  const [client, setClient] = useState<TelemetryClient | null>(null);
  const [status, setStatus] = useState<CaptureStatus>("connecting");
  const [tasks, setTasks] = useState<Task[]>([]);
  const [instance, setInstance] = useState<editor.IStandaloneCodeEditor | null>(null);
  // Kept per question, so a new question starts with a fresh Submit button.
  const [submission, setSubmission] = useState<{ taskId: string; state: Submission } | null>(null);

  useEffect(() => {
    telemetryClient()
      .then(setClient)
      .catch((error: unknown) => console.error(error));
  }, []);

  useEffect(() => client?.onStatus(setStatus), [client]);

  useEffect(() => client?.onTasks(setTasks), [client]);

  useEffect(() => {
    if (!instance || !client) {
      return;
    }
    return attachCapture(instance, client);
  }, [instance, client]);

  const open = tasks.find((task) => task.status === "active");
  const state: Submission = open && submission?.taskId === open.task_id ? submission.state : "open";

  const startQuestion = (taskId: string) => {
    // No question is open here, so clearing the editor records nothing.
    instance?.setValue("");
    client?.start(taskId);
  };

  const submit = async () => {
    const model = instance?.getModel();
    if (!client || !model || !open) {
      return;
    }
    setSubmission({ taskId: open.task_id, state: "submitting" });
    const stored = await client.submit(model.getValue(), model.getVersionId());
    if (!stored) {
      setSubmission({ taskId: open.task_id, state: "failed" });
    }
  };

  const handleMount: OnMount = (mounted) => setInstance(mounted);
  const notice = NOTICES[status];
  const submissionNotice = open ? SUBMISSION_NOTICES[state] : undefined;
  const editable = status === "ready" && open !== undefined && state !== "submitting";
  const canStart = status === "ready" && open === undefined;

  return (
    <div className="editor-desk">
      {notice && (
        <p className="editor-notice" role="status">
          {notice}
          {status === "blocked" && (
            <button className="button button-accent" type="button" onClick={() => client?.retry()}>
              Try Again
            </button>
          )}
        </p>
      )}
      {tasks.length > 0 && (
        <section className="question-list" aria-label="Questions">
          <p className="eyebrow">Questions</p>
          <ol>
            {tasks.map((task) => (
              <li key={task.task_id} className={`question-item question-${task.status}`}>
                <span className="question-number">Q{task.seq + 1}</span>
                <p className="question-text">{task.question_text ?? "Untitled question"}</p>
                {task.status === "pending" ? (
                  <button
                    className="button button-plain"
                    type="button"
                    disabled={!canStart}
                    onClick={() => startQuestion(task.task_id)}
                  >
                    Start
                  </button>
                ) : (
                  <span className="question-status">{STATUS_LABELS[task.status]}</span>
                )}
              </li>
            ))}
          </ol>
        </section>
      )}
      {open ? (
        <section className="open-question" aria-label="Open question">
          <p className="eyebrow">Question {open.seq + 1}</p>
          <p className="open-question-text">{open.question_text}</p>
          {open.condition && <p className="open-question-condition">{CONDITION_NOTES[open.condition]}</p>}
        </section>
      ) : (
        status === "ready" && (
          <p className="editor-notice" role="status">
            {idleNotice(tasks)}
          </p>
        )
      )}
      {submissionNotice && (
        <p className="editor-notice" role="status">
          {submissionNotice}
        </p>
      )}
      <Editor
        height="60vh"
        defaultLanguage="python"
        // Read-only unless a question is open and capture is ready, so no keystroke goes unrecorded.
        options={{ ...EDITOR_PROFILES[ACTIVE_PROFILE], readOnly: !editable }}
        onMount={handleMount}
      />
      {open &&
        (state === "confirming" ? (
          <div className="editor-actions">
            <p>Submit this answer? You cannot change it afterwards.</p>
            <button className="button button-accent" type="button" onClick={() => void submit()}>
              Yes, Submit
            </button>
            <button className="button button-plain" type="button" onClick={() => setSubmission(null)}>
              Cancel
            </button>
          </div>
        ) : (
          state !== "submitting" && (
            <div className="editor-actions">
              <button
                className="button button-accent"
                type="button"
                disabled={!editable}
                onClick={() => setSubmission({ taskId: open.task_id, state: "confirming" })}
              >
                Submit Answer
              </button>
            </div>
          )
        ))}
    </div>
  );
}
