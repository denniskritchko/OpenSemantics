// Side panel in compare mode: how the outputs and active features changed from A to B.
import type { CircuitGraph, FeatureSummary, GraphComparison } from "../lib/api";
import { formatPct as pct, formatToken } from "../lib/format";

interface Props {
  comparison: GraphComparison;
  graphA: CircuitGraph;
  graphB: CircuitGraph;
  onSelect: (side: "a" | "b", id: string) => void;
}

export function ComparePanel({ comparison, graphA, graphB, onSelect }: Props) {
  const { a, b } = comparison;
  const shownA = new Set(graphA.nodes.map((n) => n.id));
  const shownB = new Set(graphB.nodes.map((n) => n.id));
  const sameTarget = a.target === b.target;

  return (
    <aside className="details">
      <h2>What changed from A to B</h2>
      {a.target && b.target && sameTarget && (
        <p className="headline">
          Punchline {formatToken(a.target)}: <span className="num">{pct(a.target_prob)}</span> →{" "}
          <span className="num">{pct(b.target_prob)}</span>
        </p>
      )}
      {!sameTarget && (
        <p className="message">
          A and B explain different outputs ({a.target ? formatToken(a.target) : "top guesses"} vs{" "}
          {b.target ? formatToken(b.target) : "top guesses"}), so their circuits aren't directly comparable.
        </p>
      )}

      <h3>Model's top guesses</h3>
      <table>
        <thead>
          <tr>
            <th>Next word</th>
            <th className="num">A</th>
            <th className="num">B</th>
          </tr>
        </thead>
        <tbody>
          {comparison.predictions.slice(0, 8).map((p) => (
            <tr key={p.token}>
              <td>{formatToken(p.token)}</td>
              <td className="num">{pct(p.prob_a)}</td>
              <td className="num">{pct(p.prob_b)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="hint">— means not in that prompt's top 10.</p>

      <FeatureList title="Features only in A" features={comparison.only_a} shown={shownA} onSelect={(id) => onSelect("a", id)} />
      <FeatureList title="Features only in B" features={comparison.only_b} shown={shownB} onSelect={(id) => onSelect("b", id)} />

      <h3>Biggest activation changes ({comparison.shared_count} features in both)</h3>
      <table>
        <tbody>
          {comparison.changed.map((c) => (
            <tr
              key={c.key}
              className={shownA.has(c.a.id) ? "clickable" : undefined}
              onClick={() => shownA.has(c.a.id) && onSelect("a", c.a.id)}
            >
              <td>{c.key}</td>
              <td>{formatToken(c.b.token)}</td>
              <td className="num">
                {c.a.activation.toFixed(1)} → {c.b.activation.toFixed(1)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="hint">
        Features are matched by layer and index. "Only in" means the feature isn't in the other graph at all: it was
        inactive there or pruned as unimportant. Rows you can click are among the nodes currently drawn.
      </p>
    </aside>
  );
}

interface FeatureListProps {
  title: string;
  features: FeatureSummary[];
  shown: Set<string>;
  onSelect: (id: string) => void;
}

function FeatureList({ title, features, shown, onSelect }: FeatureListProps) {
  return (
    <>
      <h3>{title}</h3>
      {features.length === 0 ? (
        <p className="hint">None.</p>
      ) : (
        <table>
          <tbody>
            {features.map((f) => (
              <tr
                key={f.key}
                className={shown.has(f.id) ? "clickable" : undefined}
                onClick={() => shown.has(f.id) && onSelect(f.id)}
              >
                <td>{f.key}</td>
                <td>{formatToken(f.token)}</td>
                <td className="num">{f.activation.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </>
  );
}
