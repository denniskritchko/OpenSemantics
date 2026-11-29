// Joke input: trace a new prompt with circuit-tracer, or edit the selected one and compare.
import { useEffect, useState } from "react";
import type { TracerStatus } from "../lib/api";

export interface TraceJob {
  label: string;
  startedAt: number;
}

interface Props {
  prompt: string;
  target: string;
  onPromptChange: (value: string) => void;
  onTargetChange: (value: string) => void;
  /** Prompt of the graph currently shown, for "trace and compare". */
  basePrompt: string | null;
  status: TracerStatus | null;
  job: TraceJob | null;
  error: string | null;
  onTrace: (compare: boolean) => void;
}

function StatusPill({ status }: { status: TracerStatus | null }) {
  const [text, kind] = !status
    ? ["checking…", "muted"]
    : !status.running
      ? ["not running: start scripts/tracer_worker.sh", "off"]
      : !status.ready
        ? ["loading model…", "busy"]
        : status.busy
          ? ["busy", "busy"]
          : [`ready (${status.model ?? "model"})`, "ready"];
  return <span className={`pill ${kind}`}>circuit-tracer: {text}</span>;
}

function Elapsed({ since }: { since: number }) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), 1000);
    return () => clearInterval(timer);
  }, []);
  return <span className="num">{Math.round((now - since) / 1000)} s</span>;
}

export function TracePanel(props: Props) {
  const { prompt, target, basePrompt, status, job, error } = props;
  const canTrace = !job && prompt.trim() !== "" && !!status?.ready;
  const edited = basePrompt !== null && basePrompt.trim() !== prompt.trim();

  return (
    <section className="trace">
      <div className="trace-row">
        <label className="grow">
          Joke, cut off right before the punchline
          <textarea
            rows={2}
            value={prompt}
            maxLength={400}
            placeholder="I told my wife she was drawing her eyebrows too high. She looked"
            onChange={(e) => props.onPromptChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && (e.metaKey || e.ctrlKey) && canTrace) props.onTrace(edited);
            }}
          />
        </label>
        <label>
          Punchline word (optional)
          <input
            type="text"
            value={target}
            maxLength={40}
            placeholder="surprised"
            onChange={(e) => props.onTargetChange(e.target.value)}
          />
        </label>
        <div className="trace-buttons">
          <button className="primary" disabled={!canTrace || !edited} onClick={() => props.onTrace(true)}>
            Trace &amp; compare
          </button>
          <button disabled={!canTrace} onClick={() => props.onTrace(false)}>
            Trace only
          </button>
        </div>
      </div>
      <p className="hint">
        <StatusPill status={status} />{" "}
        {job ? (
          <>
            {job.label} <Elapsed since={job.startedAt} /> (a new prompt takes a few minutes; repeats are instant)
          </>
        ) : edited ? (
          "Trace & compare shows the selected graph next to your edited joke, explaining the same punchline."
        ) : (
          "Edit a word or two of the joke to compare, or type a new one. The graph explains the next word: " +
          "your punchline if you name one, otherwise the model's own top guesses."
        )}
      </p>
      {error && <p className="message error">{error}</p>}
    </section>
  );
}
