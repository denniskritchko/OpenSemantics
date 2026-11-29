import { useEffect, useState } from "react";
import { getGraph, listGraphs, type CircuitGraph as Graph, type GraphSummary } from "./lib/api";
import { CircuitGraph, type Layout } from "./components/CircuitGraph";
import { DetailsPanel } from "./components/DetailsPanel";
import { Legend } from "./components/Legend";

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

export function App() {
  const [graphs, setGraphs] = useState<GraphSummary[] | null>(null);
  const [slug, setSlug] = useState<string | null>(null);
  const [maxNodes, setMaxNodes] = useState(80);
  const [requestedNodes, setRequestedNodes] = useState(maxNodes);
  const [includeErrors, setIncludeErrors] = useState(true);
  const [layout, setLayout] = useState<Layout>("network");
  const [graph, setGraph] = useState<Graph | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const dark = usePrefersDark();

  useEffect(() => {
    listGraphs()
      .then((list) => {
        setGraphs(list);
        setSlug(list[0]?.slug ?? null);
      })
      .catch(() => setError("Couldn't reach the API. Is uvicorn running on port 8000?"));
  }, []);

  // Wait for the slider to settle before asking the backend to re-prune.
  useEffect(() => {
    const timer = setTimeout(() => setRequestedNodes(maxNodes), 250);
    return () => clearTimeout(timer);
  }, [maxNodes]);

  useEffect(() => {
    if (!slug) return;
    const controller = new AbortController();
    getGraph(slug, { maxNodes: requestedNodes, maxLinks: requestedNodes * 4, includeErrors }, controller.signal)
      .then((g) => {
        setGraph(g);
        setError(null);
        setSelectedId((id) => (id && g.nodes.some((n) => n.id === id) ? id : null));
      })
      .catch((e) => {
        if (e.name !== "AbortError") setError(`Couldn't load graph "${slug}": ${e.message}`);
      });
    return () => controller.abort();
  }, [slug, requestedNodes, includeErrors]);

  return (
    <div className="app">
      <header>
        <h1>OpenSemantics</h1>
        <div className="controls">
          <label>
            Graph
            <select
              value={slug ?? ""}
              onChange={(e) => {
                setSlug(e.target.value);
                setSelectedId(null);
              }}
              disabled={!graphs?.length}
            >
              {graphs?.map((g) => (
                <option key={g.slug} value={g.slug}>
                  {g.slug}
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
        <Legend dark={dark} />
      </header>

      {error && <p className="message error">{error}</p>}
      {graphs?.length === 0 && (
        <p className="message">
          No graphs in <code>data/processed/graphs/</code> yet. Generate one with <code>scripts/trace.sh</code>.
        </p>
      )}

      {graph && (
        <>
          <p className="prompt">
            {graph.prompt.replace(/^<bos>/, "")}
            <span className="muted">
              {" "}
              · showing {graph.nodes.length} of {graph.total_nodes.toLocaleString()} nodes,{" "}
              {graph.links.length} of {graph.total_links.toLocaleString()} edges
            </span>
          </p>
          <main>
            <CircuitGraph
              graph={graph}
              layout={layout}
              dark={dark}
              selectedId={selectedId}
              onSelect={setSelectedId}
            />
            <DetailsPanel graph={graph} selectedId={selectedId} onSelect={setSelectedId} />
          </main>
        </>
      )}
    </div>
  );
}
