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

export interface CircuitGraph {
  slug: string;
  prompt: string;
  prompt_tokens: string[];
  total_nodes: number;
  total_links: number;
  nodes: GraphNode[];
  links: GraphLink[];
}

export interface GraphSummary {
  slug: string;
  prompt: string | null;
}

export interface GraphOptions {
  maxNodes: number;
  maxLinks: number;
  includeErrors: boolean;
}

async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  const res = await fetch(url, { signal });
  if (!res.ok) throw new Error(`${res.status} ${res.statusText} for ${url}`);
  return res.json();
}

export function listGraphs(signal?: AbortSignal): Promise<GraphSummary[]> {
  return getJson("/api/graphs", signal);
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
  return getJson(`/api/graphs/${encodeURIComponent(slug)}?${params}`, signal);
}
