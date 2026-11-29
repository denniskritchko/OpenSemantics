// Joke input: trace a new prompt with circuit-tracer, or edit the selected one and compare.
import { useEffect, useState } from "react";
import type { TracerStatus } from "../lib/api";
import { formatDuration } from "../lib/format";

export interface TraceJob {
  label: string;
  /** This trace's position in the run: a compare may first re-trace the original (1 of 2). */
  index: number;
  count: number;
  startedAt: number;
  runStartedAt: number;
}

interface Props {
  prompt: string;
  target: string;
  onPromptChange: (value: string) => void;
  onTargetChange: (value: string) => void;
  /** Prompt of the graph currently shown, for "trace and compare". */
  basePrompt: string | null;
  status: TracerStatus | null;
  /** When `status` was fetched, so the time left can count down between polls. */
  statusAt: number;
  job: TraceJob | null;
  error: string | null;
  onTrace: (compare: boolean) => void;
}

const FALLBACK_SECONDS = 120;
const STAGES = {
  model: { step: 1, label: "Running the model on your joke" },
  features: { step: 2, label: "Tracing which features drive the prediction" },
  saving: { step: 3, label: "Saving the graph" },
} as const;

function useNow(intervalMs = 1000) {
  const [now, setNow] = useState(Date.now());
  useEffect(() => {
    const timer = setInterval(() => setNow(Date.now()), intervalMs);
    return () => clearInterval(timer);
  }, [intervalMs]);
  return now;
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

function TraceProgress({ job, status, statusAt }: { job: TraceJob; status: TracerStatus | null; statusAt: number }) {
  const now = useNow();
  const worker = status?.job ?? null;
  const typical = status?.typical_seconds ?? FALLBACK_SECONDS;
  const runElapsed = (now - job.runStartedAt) / 1000;
  // The worker's estimate for the current trace, counted down since it was fetched, plus a typical
  // trace for each one still queued in this run.
  const current = worker
    ? worker.eta_seconds - (now - statusAt) / 1000
    : typical - (now - job.startedAt) / 1000;
  const left = Math.max(0, current) + (job.count - job.index - 1) * typical;
  const fraction = Math.min(0.97, runElapsed / Math.max(1, runElapsed + left));
  const stage = worker ? STAGES[worker.stage] : null;

  return (
    <div className="progress">
      <div className="progress-head">
        <span className="spinner" aria-hidden />
        <strong>{job.label}</strong>
        <span className="muted num">
          {left >= 1 ? `about ${formatDuration(left)} left` : "almost done, taking a little longer than usual"}
          {" · "}
          {formatDuration(runElapsed)} elapsed
        </span>
      </div>
      <div
        className="bar"
        role="progressbar"
        aria-label="Tracing progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(fraction * 100)}
      >
        <div style={{ width: `${fraction * 100}%` }} />
      </div>
      <p className="hint">
        <span aria-live="polite">{stage ? `Step ${stage.step} of 3: ${stage.label}` : "Starting…"}</span>
        {worker?.stage === "features" && worker.total > 0 && (
          <span className="num">
            {" "}
            ({worker.done.toLocaleString()} of {worker.total.toLocaleString()} features)
          </span>
        )}
      </p>
    </div>
  );
}

export function TracePanel(props: Props) {
  const { prompt, target, basePrompt, status, statusAt, job, error } = props;
  const canTrace = !job && prompt.trim() !== "" && !!status?.ready;
  const edited = basePrompt !== null && basePrompt.trim() !== prompt.trim();
  const typical = status?.typical_seconds;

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
      {job ? (
        <TraceProgress job={job} status={status} statusAt={statusAt} />
      ) : (
        <p className="hint">
          <StatusPill status={status} />{" "}
          {edited
            ? "Trace & compare shows the selected graph next to your edited joke, explaining the same punchline."
            : "Edit a word or two of the joke to compare, or type a new one. The graph explains the next word: " +
              "your punchline if you name one, otherwise the model's own top guesses."}
          {typical ? ` A new prompt takes about ${formatDuration(typical)} here; repeats are instant.` : ""}
        </p>
      )}
      {error && <p className="message error">{error}</p>}
    </section>
  );
}
