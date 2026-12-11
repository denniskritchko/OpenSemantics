// "Explain this joke": a brief plain-language explanation from Claude (POST /api/explain) of the
// pun and, when the joke's attribution graph is on screen, of what that network suggests.
import { useEffect, useRef, useState } from "react";
import { explainJoke, type PunExplanation } from "../lib/api";

export interface ShownGraph {
  slug: string;
  /** The graph's prompt without <bos>: the joke up to the punchline. */
  prompt: string;
}

interface Props {
  /** The whole joke from the trace form (setup + punchline), used to fill the box. */
  joke: string;
  /** Graphs on screen; one whose prompt starts the joke is sent along for Claude to read. */
  graphs: ShownGraph[];
  /** Why explaining is switched off (e.g. the bundled example is shown); null when it works. */
  unavailable?: string | null;
}

const squash = (s: string) => s.split(/\s+/).filter(Boolean).join(" ");

export function ExplainPanel({ joke, graphs, unavailable = null }: Props) {
  const [text, setText] = useState(joke);
  const [result, setResult] = useState<{ joke: string; explanation: PunExplanation } | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const controller = useRef<AbortController | null>(null);

  // Follow the joke above (a newly picked graph, or edits there); the box can still be edited.
  useEffect(() => setText(joke), [joke]);
  useEffect(() => () => controller.current?.abort(), []);

  // Switching to a graph where explaining is off hides any earlier explanation.
  useEffect(() => {
    if (unavailable) {
      controller.current?.abort();
      setResult(null);
      setError(null);
    }
  }, [unavailable]);

  // Only a graph of this very joke describes it; edited text gets a text-only explanation.
  const graph = graphs.find((g) => g.prompt && squash(text).startsWith(squash(g.prompt))) ?? null;

  async function explain() {
    const asked = text.trim();
    controller.current?.abort();
    controller.current = new AbortController();
    setLoading(true);
    setError(null);
    try {
      const explanation = await explainJoke(asked, graph?.slug ?? null, controller.current.signal);
      setResult({ joke: asked, explanation });
    } catch (e) {
      if (e instanceof Error && e.name === "AbortError") return;
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }

  const shown = result?.explanation;
  return (
    <section className="explain">
      <div className="trace-row">
        <label className="grow">
          Whole joke to explain, punchline included
          <input
            type="text"
            value={text}
            maxLength={600}
            placeholder="Why did the scarecrow win an award? Because he was outstanding in his field."
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && text.trim() && !loading && !unavailable) explain();
            }}
          />
        </label>
        <div className="trace-buttons">
          <button
            className="primary"
            disabled={!text.trim() || loading || !!unavailable}
            title={unavailable ?? undefined}
            onClick={explain}
          >
            Explain this joke
          </button>
          {result && (
            <button onClick={() => setResult(null)} aria-label="Hide the explanation">
              Hide
            </button>
          )}
        </div>
      </div>
      {unavailable && <p className="hint explain-off">{unavailable}</p>}
      {!unavailable && !result && !loading && (
        <p className="hint">
          {graph
            ? "Claude explains the pun and what the graph on screen suggests about how the model got to the punchline."
            : "No graph of this joke is on screen, so Claude can explain the joke but not the network. Trace it first for both."}
        </p>
      )}
      {loading && (
        <p className="hint progress-head">
          <span className="spinner" aria-hidden /> Asking Claude…
        </p>
      )}
      {error && <p className="message error">{error}</p>}
      {shown && !loading && (
        <div className="explanation" aria-live="polite">
          <p className="explain-head">
            {shown.pun_word ? (
              <>
                Pun on <strong>“{shown.pun_word}”</strong>
              </>
            ) : (
              <strong>No pun found</strong>
            )}
            <span className="pill">{shown.kind}</span>
            {shown.meanings.length > 0 && <span className="muted">{shown.meanings.join("  ·  ")}</span>}
          </p>
          <p>{shown.explanation}</p>
          {shown.network ? (
            <>
              <h3>What the network suggests</h3>
              <p>{shown.network}</p>
            </>
          ) : (
            <p className="hint">No graph was used, so this explains the joke only.</p>
          )}
          <p className="hint">
            {result.joke !== text.trim() && <>About: “{result.joke}”. </>}
            Written by {shown.model}
            {shown.used_graph ? " from the attribution graph" : ""}. This is a readable summary, not a
            measurement: it may contain mistakes, and the LLM's real reasoning could differ from it.
          </p>
        </div>
      )}
    </section>
  );
}
