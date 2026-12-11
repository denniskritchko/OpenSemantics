// Client for the FastAPI backend (src/opensemantics/api/app.py), proxied under /api by Vite.

export type NodeKind = "token" | "feature" | "error" | "logit";

export interface GraphNode {
  id: string;
  kind: NodeKind;
  /** Transcoder layer; null for input tokens. Logits sit above the last layer. */
  layer: number | null;
  /** Prompt position the node is active at. */
  ctx: number;
  token: string;
  label: string;
  /** circuit-tracer cumulative influence: lower means more important. Null for logits. */
  influence: number | null;
  activation: number | null;
  feature?: number;
  prob?: number;
  target?: boolean;
}

export interface GraphLink {
  source: string;
  target: string;
  /** Direct effect of source on target; negative means inhibition. */
  weight: number;
}

export interface Prediction {
  token: string;
  prob: number;
}

export interface CircuitGraph {
  slug: string;
  prompt: string;
  prompt_tokens: string[];
  total_nodes: number;
  total_links: number;
  nodes: GraphNode[];
  links: GraphLink[];
  /** Punchline token the graph explains (with its leading space), or null for the top guesses. */
  target: string | null;
  /** The model's top next-token guesses, recorded for graphs built from the web app. */
  predictions: Prediction[] | null;
  /** Disclaimer for bundled example graphs, which are trimmed copies of a full trace. */
  note: string | null;
}

export interface GraphSummary {
  slug: string;
  prompt: string | null;
  target: string | null;
  /** Bundled with the repo (data/examples/graphs), so it works without circuit-tracer. */
  example?: boolean;
}

export interface GraphOptions {
  maxNodes: number;
  maxLinks: number;
  includeErrors: boolean;
}

export interface TracerJob {
  /** "model": running the model (and attribution setup); "features": feature attribution, the
   *  slow step; "saving": writing the graph files. */
  stage: "model" | "features" | "saving";
  /** Feature nodes attributed so far, out of `total`, during the "features" stage. */
  done: number;
  total: number;
  elapsed: number;
  eta_seconds: number;
}

export interface TracerStatus {
  running: boolean;
  ready: boolean;
  busy: boolean;
  model?: string;
  /** How long a new prompt usually takes on this machine (median of recent traces). */
  typical_seconds?: number;
  job?: TracerJob | null;
}

export interface TraceResult {
  slug: string;
  cached: boolean;
  seconds?: number;
}

export interface FeatureSummary {
  key: string;
  id: string;
  layer: number;
  feature: number;
  token: string;
  activation: number;
  influence: number;
}

export interface ComparisonSide {
  slug: string;
  prompt: string;
  target: string | null;
  target_prob: number | null;
}

export interface GraphComparison {
  a: ComparisonSide;
  b: ComparisonSide;
  predictions: { token: string; prob_a: number | null; prob_b: number | null }[];
  only_a: FeatureSummary[];
  only_b: FeatureSummary[];
  changed: { key: string; a: FeatureSummary; b: FeatureSummary }[];
  shared_count: number;
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    const body = await res.json().catch(() => null);
    const detail = body?.detail;
    throw new Error(typeof detail === "string" ? detail : `${res.status} ${res.statusText}`);
  }
  return res.json();
}

export function listGraphs(signal?: AbortSignal): Promise<GraphSummary[]> {
  return request("/api/graphs", { signal });
}

export function getGraph(
  slug: string,
  { maxNodes, maxLinks, includeErrors }: GraphOptions,
  signal?: AbortSignal,
): Promise<CircuitGraph> {
  const params = new URLSearchParams({
    max_nodes: String(maxNodes),
    max_links: String(maxLinks),
    include_errors: String(includeErrors),
  });
  return request(`/api/graphs/${encodeURIComponent(slug)}?${params}`, { signal });
}

export function compareGraphs(a: string, b: string, signal?: AbortSignal): Promise<GraphComparison> {
  return request(`/api/compare?${new URLSearchParams({ a, b })}`, { signal });
}

export function getTracerStatus(): Promise<TracerStatus> {
  return request("/api/tracer");
}

export interface PunExplanation {
  /** The word or phrase the pun hinges on; empty if Claude found no pun. */
  pun_word: string;
  kind: "sound-alike" | "double meaning" | "other wordplay" | "not a pun";
  /** The readings the pun plays on. */
  meanings: string[];
  /** Why it's funny. */
  explanation: string;
  /** What the attribution graph suggests about how the model reached the punchline; "" without one. */
  network: string;
  /** The Claude model that answered. */
  model: string;
  /** The graph Claude read, or null. */
  used_graph: string | null;
}

/** Ask Claude (through the API) to explain a joke and, given its graph's slug, the network too.
 *  Takes a few seconds; repeats are cached. */
export function explainJoke(joke: string, slug: string | null, signal?: AbortSignal): Promise<PunExplanation> {
  return request("/api/explain", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ joke, slug }),
    signal,
  });
}

/** Run circuit-tracer on a prompt. Takes minutes for a new prompt; repeats return at once. */
export function traceJoke(prompt: string, target: string | null): Promise<TraceResult> {
  return request("/api/trace", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ prompt, target }),
  });
}
