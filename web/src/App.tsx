import { useEffect, useState } from "react";
import {
  compareGraphs,
  getGraph,
  getTracerStatus,
  listGraphs,
  traceJoke,
  type CircuitGraph as Graph,
  type GraphComparison,
  type GraphSummary,
  type TracerStatus,
} from "./lib/api";
import { counterpart, stripBos, wordDiff, type WordPart } from "./lib/diff";
import { formatPct, formatToken } from "./lib/format";
import { CircuitGraph, type Layout } from "./components/CircuitGraph";
import { ComparePanel } from "./components/ComparePanel";
import { DetailsPanel } from "./components/DetailsPanel";
import { ExplainPanel, type ShownGraph } from "./components/ExplainPanel";
import { Legend } from "./components/Legend";
import { TracePanel, type TraceJob } from "./components/TracePanel";

type Side = "a" | "b";

function usePrefersDark() {
  const query = "(prefers-color-scheme: dark)";
  const [dark, setDark] = useState(() => window.matchMedia(query).matches);
  useEffect(() => {
    const media = window.matchMedia(query);
    const onChange = () => setDark(media.matches);
    media.addEventListener("change", onChange);
    return () => media.removeEventListener("change", onChange);
  }, []);
  return dark;
}

function useGraph(slug: string | null, maxNodes: number, includeErrors: boolean) {
  const [graph, setGraph] = useState<Graph | null>(null);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!slug) {
      setGraph(null);
      return;
    }
    const controller = new AbortController();
    getGraph(slug, { maxNodes, maxLinks: maxNodes * 4, includeErrors }, controller.signal)
      .then((g) => {
        setGraph(g);
        setError(null);
      })
      .catch((e) => {
        if (e.name !== "AbortError") setError(`Couldn't load graph "${slug}": ${e.message}`);
      });
    return () => controller.abort();
  }, [slug, maxNodes, includeErrors]);
  return { graph: graph?.slug === slug ? graph : null, error };
}

// The bundled example (data/examples/graphs) is for viewing without any setup, so the Claude
// explanation is switched off there; it works on graphs traced locally.
const EXAMPLE_EXPLAIN_OFF =
  "Explaining jokes is turned off for this bundled example. For this to work, circuit-tracer needs to be " +
  "installed and running (see the README setup) and a Claude API key needs to be in your .env file " +
  "(ANTHROPIC_API_KEY=...). Then trace a joke and explain it.";

function graphLabel(g: GraphSummary) {
  const text = stripBos(g.prompt) || g.slug;
  const short = text.length > 70 ? `…${text.slice(-69)}` : text;
  const label = g.target ? `${short} → ${formatToken(g.target)}` : short;
  return g.example ? `Example: ${label}` : label;
}

function Words({ parts }: { parts: WordPart[] }) {
  return (
    <>
      {parts.map((p, i) => (
        <span key={i}>
          {i > 0 && " "}
          {p.changed ? <mark>{p.text}</mark> : p.text}
        </span>
      ))}
    </>
  );
}

function Explains({ graph }: { graph: Graph }) {
  const logit = graph.target ? graph.nodes.find((n) => n.kind === "logit" && n.label === graph.target) : undefined;
  return (
    <span className="muted">
      {graph.target
        ? `explains ${formatToken(graph.target)} (${formatPct(logit?.prob)})`
        : "explains the top guesses"}
      {" · "}
      {graph.nodes.length} of {graph.total_nodes.toLocaleString()} nodes
    </span>
  );
}

export function App() {
  const [graphs, setGraphs] = useState<GraphSummary[] | null>(null);
  const [slug, setSlug] = useState<string | null>(null);
  const [compareSlug, setCompareSlug] = useState<string | null>(null);
  const [maxNodes, setMaxNodes] = useState(80);
  const [requestedNodes, setRequestedNodes] = useState(maxNodes);
  const [includeErrors, setIncludeErrors] = useState(true);
  const [layout, setLayout] = useState<Layout>("network");
  const [selection, setSelection] = useState<{ side: Side; id: string } | null>(null);
  const [listError, setListError] = useState<string | null>(null);
  const [prompt, setPrompt] = useState("");
  const [target, setTarget] = useState("");
  const [status, setStatus] = useState<TracerStatus | null>(null);
  const [statusAt, setStatusAt] = useState(Date.now());
  const [job, setJob] = useState<TraceJob | null>(null);
  const tracing = job !== null;
  const [traceError, setTraceError] = useState<string | null>(null);
  const [comparison, setComparison] = useState<GraphComparison | null>(null);
  const dark = usePrefersDark();

  const a = useGraph(slug, requestedNodes, includeErrors);
  const b = useGraph(compareSlug, requestedNodes, includeErrors);
  const comparing = !!compareSlug;

  async function refreshGraphs() {
    const list = await listGraphs();
    setGraphs(list);
    return list;
  }

  /** Show one graph on its own, and load its joke into the trace form for editing. */
  function showGraph(next: string | null, list = graphs) {
    const entry = list?.find((g) => g.slug === next);
    setSlug(next);
    setCompareSlug(null);
    setSelection(null);
    setPrompt(stripBos(entry?.prompt));
    setTarget(entry?.target?.trim() ?? "");
  }

  // The shown graphs live in the URL (?a=slug&b=slug), so a comparison can be bookmarked or demoed.
  useEffect(() => {
    refreshGraphs()
      .then((list) => {
        const params = new URLSearchParams(window.location.search);
        const has = (s: string | null) => list.some((g) => g.slug === s);
        showGraph(has(params.get("a")) ? params.get("a") : list[0]?.slug ?? null, list);
        if (has(params.get("b"))) setCompareSlug(params.get("b"));
      })
      .catch(() => setListError("Couldn't reach the API. Is uvicorn running on port 8000?"));
  }, []);

  useEffect(() => {
    if (!slug) return;
    const params = new URLSearchParams({ a: slug, ...(compareSlug ? { b: compareSlug } : {}) });
    window.history.replaceState(null, "", `?${params}`);
  }, [slug, compareSlug]);

  // Poll every second while tracing, so the progress indicator follows the worker closely.
  useEffect(() => {
    let active = true;
    const update = (s: TracerStatus) => {
      if (!active) return;
      setStatus(s);
      setStatusAt(Date.now());
    };
    const poll = () =>
      getTracerStatus()
        .then(update)
        .catch(() => update({ running: false, ready: false, busy: false }));
    poll();
    const timer = setInterval(poll, tracing ? 1000 : 5000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [tracing]);

  // Wait for the slider to settle before asking the backend to re-prune.
  useEffect(() => {
    const timer = setTimeout(() => setRequestedNodes(maxNodes), 250);
    return () => clearTimeout(timer);
  }, [maxNodes]);

  useEffect(() => {
    setComparison(null);
    if (!slug || !compareSlug) return;
    const controller = new AbortController();
    compareGraphs(slug, compareSlug, controller.signal)
      .then(setComparison)
      .catch((e) => {
        if (e.name !== "AbortError") setTraceError(`Couldn't compare the graphs: ${e.message}`);
      });
    return () => controller.abort();
  }, [slug, compareSlug]);

  const base = graphs?.find((g) => g.slug === slug);
  const basePrompt = base?.prompt ? stripBos(base.prompt) : null;

  async function runTrace(compare: boolean) {
    const punchline = target.trim() || null;
    // Circuits are only comparable if both graphs explain the same output, so re-trace the
    // original with the new punchline when it differs (instant if that was traced before).
    const retraceBase = compare && (base?.target?.trim() || null) !== punchline;
    const jobs = [
      ...(retraceBase ? [{ prompt: basePrompt!, label: "Tracing the original joke (1 of 2)" }] : []),
      { prompt: prompt.trim(), label: retraceBase ? "Tracing your edit (2 of 2)" : "Tracing your joke" },
    ];
    setTraceError(null);
    const runStartedAt = Date.now();
    try {
      const slugs: string[] = [];
      for (const [index, j] of jobs.entries()) {
        setJob({ label: j.label, index, count: jobs.length, startedAt: Date.now(), runStartedAt });
        slugs.push((await traceJoke(j.prompt, punchline)).slug);
      }
      const list = await refreshGraphs();
      const traced = slugs[slugs.length - 1];
      if (compare) {
        setSlug(retraceBase ? slugs[0] : slug);
        setCompareSlug(traced);
        setSelection(null);
      } else {
        showGraph(traced, list);
      }
    } catch (e) {
      setTraceError(e instanceof Error ? e.message : String(e));
    } finally {
      setJob(null);
    }
  }

  // Selecting a node in one graph also outlines the same feature/token in the other.
  const graphOf = (side: Side) => (side === "a" ? a.graph : b.graph);
  const selectedNode = selection ? graphOf(selection.side)?.nodes.find((n) => n.id === selection.id) : undefined;
  const otherGraph = selection && comparing ? graphOf(selection.side === "a" ? "b" : "a") : null;
  const match = selectedNode && otherGraph ? counterpart(selectedNode, otherGraph) : undefined;
  const selectedIdFor = (side: Side) =>
    !selectedNode ? null : selection!.side === side ? selectedNode.id : match?.id ?? null;
  const selectOn = (side: Side) => (id: string | null) => setSelection(id ? { side, id } : null);

  const pane = (side: Side, graph: Graph, words?: WordPart[]) => (
    <div className="pane" key={side}>
      <p className="caption">
        {comparing && <strong>{side === "a" ? "A " : "B "}</strong>}
        <Words parts={words!} />
        <br />
        <Explains graph={graph} />
        {graph.note && (
          <>
            <br />
            <span className="example-note">{graph.note}</span>
          </>
        )}
      </p>
      <CircuitGraph
        graph={graph}
        layout={layout}
        dark={dark}
        selectedId={selectedIdFor(side)}
        onSelect={selectOn(side)}
      />
    </div>
  );

  const errors = [listError, a.error, b.error].filter(Boolean);

  return (
    <div className="app">
      <header>
        <h1>OpenSemantics</h1>
        <div className="controls">
          <label>
            Graph
            <select value={slug ?? ""} onChange={(e) => showGraph(e.target.value)} disabled={!graphs?.length}>
              {graphs?.map((g) => (
                <option key={g.slug} value={g.slug}>
                  {graphLabel(g)}
                </option>
              ))}
            </select>
          </label>
          <label>
            Compare with
            <select
              value={compareSlug ?? ""}
              onChange={(e) => {
                setCompareSlug(e.target.value || null);
                setSelection(null);
              }}
              disabled={!graphs?.length}
            >
              <option value="">Nothing</option>
              {graphs
                ?.filter((g) => g.slug !== slug)
                .map((g) => (
                  <option key={g.slug} value={g.slug}>
                    {graphLabel(g)}
                  </option>
                ))}
            </select>
          </label>
          <label>
            Nodes
            <input
              type="range"
              min={10}
              max={300}
              step={10}
              value={maxNodes}
              onChange={(e) => setMaxNodes(Number(e.target.value))}
            />
            <span className="num">{maxNodes}</span>
          </label>
          <label>
            <input type="checkbox" checked={includeErrors} onChange={(e) => setIncludeErrors(e.target.checked)} />
            Error nodes
          </label>
          <div className="segmented" role="group" aria-label="Layout">
            {(["network", "layered"] as const).map((l) => (
              <button key={l} aria-pressed={layout === l} onClick={() => setLayout(l)}>
                {l === "network" ? "Network" : "Layers"}
              </button>
            ))}
          </div>
        </div>
        <TracePanel
          prompt={prompt}
          target={target}
          onPromptChange={setPrompt}
          onTargetChange={setTarget}
          basePrompt={basePrompt}
          status={status}
          statusAt={statusAt}
          job={job}
          error={traceError}
          onTrace={runTrace}
        />
        <ExplainPanel
          unavailable={base?.example ? EXAMPLE_EXPLAIN_OFF : null}
          joke={[prompt.trim(), target.trim()].filter(Boolean).join(" ")}
          graphs={[b.graph, a.graph]
            .filter((g): g is Graph => !!g)
            .map((g): ShownGraph => ({ slug: g.slug, prompt: stripBos(g.prompt) }))}
        />
        <Legend dark={dark} />
      </header>

      {errors.map((e) => (
        <p key={e} className="message error">
          {e}
        </p>
      ))}
      {graphs?.length === 0 && (
        <p className="message">No graphs yet. Type a joke above and press Trace only.</p>
      )}

      {comparing && a.graph && b.graph ? (
        <main className="compare">
          {(() => {
            const diff = wordDiff(stripBos(a.graph.prompt), stripBos(b.graph.prompt));
            return [pane("a", a.graph, diff.a), pane("b", b.graph, diff.b)];
          })()}
          {selectedNode && selection ? (
            <DetailsPanel
              graph={graphOf(selection.side)!}
              selectedId={selectedNode.id}
              onSelect={selectOn(selection.side)}
              counterpart={{ node: match, name: selection.side === "a" ? "B" : "A" }}
            />
          ) : comparison ? (
            <ComparePanel
              comparison={comparison}
              graphA={a.graph}
              graphB={b.graph}
              onSelect={(side, id) => setSelection({ side, id })}
            />
          ) : (
            <aside className="details hint">Comparing…</aside>
          )}
        </main>
      ) : (
        a.graph && (
          <main>
            {pane("a", a.graph, wordDiff(stripBos(a.graph.prompt), stripBos(a.graph.prompt)).a)}
            <DetailsPanel graph={a.graph} selectedId={selectedIdFor("a")} onSelect={selectOn("a")} />
          </main>
        )
      )}
    </div>
  );
}
