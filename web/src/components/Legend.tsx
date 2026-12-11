import * as d3 from "d3";
import type { NodeKind } from "../lib/api";
import { SHAPES, layerRamp } from "./CircuitGraph";

const ITEMS: { kind: NodeKind; label: string }[] = [
  { kind: "token", label: "Input token" },
  { kind: "feature", label: "Feature" },
  { kind: "error", label: "Error (unexplained)" },
  { kind: "logit", label: "Output prediction" },
];

function Swatch({ kind, fill }: { kind: NodeKind; fill: string }) {
  return (
    <svg width="14" height="14" viewBox="-7 -7 14 14" aria-hidden>
      <path d={d3.symbol(SHAPES[kind], 90)() ?? ""} style={{ fill }} />
    </svg>
  );
}

export function Legend({ dark }: { dark: boolean }) {
  const ramp = layerRamp(dark);
  const gradient = `linear-gradient(to right, ${d3.range(0, 1.01, 0.25).map((t) => ramp(t)).join(", ")})`;
  return (
    <div className="legend">
      {ITEMS.map(({ kind, label }) => (
        <span key={kind} className="legend-item">
          <Swatch kind={kind} fill={kind === "feature" ? ramp(0.6) : `var(--node-${kind})`} />
          {label}
        </span>
      ))}
      <span className="legend-item">
        Layer <span className="ramp" style={{ background: gradient }} aria-hidden /> early → late
      </span>
      <span className="legend-item">
        <span className="edge-key pos" aria-hidden /> excites
      </span>
      <span className="legend-item">
        <span className="edge-key neg" aria-hidden /> inhibits
      </span>
      <span className="legend-item muted">Size = activation or probability · Edge width = strength · Drag to pan, Ctrl/⌘ + scroll or pinch to zoom</span>
    </div>
  );
}
