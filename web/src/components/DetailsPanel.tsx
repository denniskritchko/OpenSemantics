// Side panel: details and strongest connections of the selected node, or a table of the most
// influential nodes when nothing is selected (a non-visual way to read the graph).
import type { CircuitGraph, GraphLink, GraphNode } from "../lib/api";
import { formatPct, formatToken } from "../lib/format";

interface Props {
  graph: CircuitGraph;
  selectedId: string | null;
  onSelect: (id: string | null) => void;
  /** In compare mode: the matching node in the other graph, and what to call that graph. */
  counterpart?: { node: GraphNode | undefined; name: string };
}

const KIND_NAMES = { token: "Input token", feature: "Feature", error: "Error node", logit: "Output" };
const TOP = 8;

function nodeName(n: GraphNode) {
  return n.kind === "token" || n.kind === "logit" ? formatToken(n.label) : n.label;
}

export function DetailsPanel({ graph, selectedId, onSelect, counterpart }: Props) {
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  const node = selectedId ? byId.get(selectedId) : undefined;

  if (!node) {
    const ranked = graph.nodes
      .filter((n) => n.kind === "feature" || n.kind === "error")
      .sort((a, b) => (a.influence ?? 1) - (b.influence ?? 1))
      .slice(0, 15);
    return (
      <aside className="details">
        <h2>Most influential nodes</h2>
        <p className="hint">Click a node in the graph or a row here for details.</p>
        <table>
          <thead>
            <tr>
              <th>Node</th>
              <th>At token</th>
              <th className="num">Activation</th>
            </tr>
          </thead>
          <tbody>
            {ranked.map((n) => (
              <tr key={n.id} onClick={() => onSelect(n.id)} className="clickable">
                <td>{nodeName(n)}</td>
                <td>{formatToken(n.token)}</td>
                <td className="num">{n.activation?.toFixed(1) ?? "—"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </aside>
    );
  }

  const incoming = strongest(graph.links.filter((l) => l.target === node.id));
  const outgoing = strongest(graph.links.filter((l) => l.source === node.id));

  return (
    <aside className="details">
      <button className="link-button" onClick={() => onSelect(null)}>
        ← All nodes
      </button>
      <h2>{nodeName(node)}</h2>
      <dl>
        <dt>Type</dt>
        <dd>{KIND_NAMES[node.kind]}</dd>
        {node.layer != null && node.kind !== "logit" && (
          <>
            <dt>Layer</dt>
            <dd>{node.layer}</dd>
          </>
        )}
        <dt>Position</dt>
        <dd>
          {formatToken(node.token)} (token {node.ctx})
        </dd>
        {node.activation != null && (
          <>
            <dt>Activation</dt>
            <dd>{node.activation.toFixed(2)}</dd>
          </>
        )}
        {node.prob != null && (
          <>
            <dt>Probability</dt>
            <dd>{formatPct(node.prob)}</dd>
          </>
        )}
      </dl>
      {counterpart && node.kind !== "error" && (
        <p className="counterpart">
          In {counterpart.name}:{" "}
          {!counterpart.node
            ? "not among the nodes drawn (inactive, pruned, or hidden by the node limit)."
            : counterpart.node.prob != null
              ? `probability ${formatPct(counterpart.node.prob)}.`
              : counterpart.node.activation != null
                ? `activation ${counterpart.node.activation.toFixed(2)} at ${formatToken(counterpart.node.token)}.`
                : "present (outlined)."}
        </p>
      )}
      <EdgeList title="Driven by" links={incoming} end="source" byId={byId} onSelect={onSelect} />
      <EdgeList title="Drives" links={outgoing} end="target" byId={byId} onSelect={onSelect} />
    </aside>
  );
}

function strongest(links: GraphLink[]) {
  return [...links].sort((a, b) => Math.abs(b.weight) - Math.abs(a.weight)).slice(0, TOP);
}

interface EdgeListProps {
  title: string;
  links: GraphLink[];
  end: "source" | "target";
  byId: Map<string, GraphNode>;
  onSelect: (id: string) => void;
}

function EdgeList({ title, links, end, byId, onSelect }: EdgeListProps) {
  if (links.length === 0) return null;
  return (
    <section>
      <h3>{title}</h3>
      <table>
        <tbody>
          {links.map((l) => {
            const other = byId.get(l[end])!;
            return (
              <tr key={l[end]} onClick={() => onSelect(other.id)} className="clickable">
                <td>
                  <span className={`sign ${l.weight >= 0 ? "pos" : "neg"}`} aria-hidden />
                  {nodeName(other)}
                </td>
                <td>{other.kind === "token" ? "" : formatToken(other.token)}</td>
                <td className="num">
                  {l.weight >= 0 ? "+" : "−"}
                  {Math.abs(l.weight).toFixed(2)}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </section>
  );
}
