// Interactive D3 view of a circuit-tracer attribution graph.
// "network" lets edges pull related nodes together; "layered" pins nodes to (prompt position, layer)
// like circuit-tracer's own viewer (https://github.com/safety-research/circuit-tracer).
import { useEffect, useRef, useState } from "react";
import * as d3 from "d3";
import type { CircuitGraph as Graph, GraphNode, NodeKind } from "../lib/api";
import { formatPct, formatToken } from "../lib/format";

export type Layout = "network" | "layered";

interface SimNode extends GraphNode, d3.SimulationNodeDatum {}
interface SimLink extends d3.SimulationLinkDatum<SimNode> {
  weight: number;
}

interface Props {
  graph: Graph;
  layout: Layout;
  dark: boolean;
  selectedId: string | null;
  onSelect: (id: string | null) => void;
}

export const SHAPES: Record<NodeKind, d3.SymbolType> = {
  token: d3.symbolSquare,
  feature: d3.symbolCircle,
  error: d3.symbolDiamond,
  logit: d3.symbolTriangle,
};

/** Feature fill encodes layer depth on one blue ramp (dataviz reference palette steps 250-700). */
export function layerRamp(dark: boolean): (t: number) => string {
  return dark ? d3.interpolateLab("#1757ac", "#b6d5f8") : d3.interpolateLab("#84b9f3", "#0e3d7e");
}

const PAD = 48;
let instances = 0;
const idOf = (end: string | number | SimNode) => (typeof end === "object" ? end.id : String(end));

export function CircuitGraph({ graph, layout, dark, selectedId, onSelect }: Props) {
  const wrapRef = useRef<HTMLDivElement>(null);
  const svgRef = useRef<SVGSVGElement>(null);
  const tipRef = useRef<HTMLDivElement>(null);
  // Node positions survive re-renders, so switching layout or node count animates instead of jumping.
  const positions = useRef(new Map<string, { x: number; y: number }>());
  const focusRef = useRef<(id: string | null) => void>(() => {});
  const selectedRef = useRef(selectedId);
  const onSelectRef = useRef(onSelect);
  // Marker ids must be unique per page, and compare mode draws two graphs.
  const [markerPrefix] = useState(() => `circuit${instances++}`);
  onSelectRef.current = onSelect;

  useEffect(() => {
    selectedRef.current = selectedId;
    focusRef.current(selectedId);
  }, [selectedId]);

  useEffect(() => {
    const wrap = wrapRef.current!;
    const tip = tipRef.current!;
    let w = wrap.clientWidth;
    let h = wrap.clientHeight;

    const maxLayer = d3.max(graph.nodes, (n) => (n.kind === "feature" || n.kind === "error" ? n.layer! : 0)) || 1;
    const maxWeight = d3.max(graph.links, (l) => Math.abs(l.weight)) || 1;
    const maxAct = d3.max(graph.nodes, (n) => (n.kind === "feature" ? n.activation ?? 0 : 0)) || 1;
    const strokeWidth = d3.scaleSqrt().domain([0, maxWeight]).range([0.6, 4]);
    const strokeOpacity = d3.scaleLinear().domain([0, maxWeight]).range([0.2, 0.75]);
    const featureArea = d3.scaleLinear().domain([0, maxAct]).range([64, 400]);
    const color = d3.scaleSequential(layerRamp(dark)).domain([0, maxLayer]);

    const area = (n: GraphNode) =>
      n.kind === "feature" ? featureArea(n.activation ?? 0)
      : n.kind === "logit" ? 110 + 400 * (n.prob ?? 0)
      : n.kind === "token" ? 200
      : 110;
    const radius = (n: GraphNode) => Math.sqrt(area(n) / Math.PI);
    const row = (n: GraphNode) => (n.kind === "token" ? -1 : n.kind === "logit" ? maxLayer + 1 : n.layer!);
    // Outputs all sit at the last position, so they fan out leftward from it, most likely first.
    const logitRank = new Map(
      graph.nodes
        .filter((n) => n.kind === "logit")
        .sort((a, b) => (b.prob ?? 0) - (a.prob ?? 0))
        .map((n, i) => [n.id, i]),
    );
    const xOf = (n: GraphNode) => {
      const x = PAD + ((n.ctx + 0.5) * (w - 2 * PAD)) / graph.prompt_tokens.length;
      return n.kind === "logit" ? Math.max(PAD, x - logitRank.get(n.id)! * 85) : x;
    };
    const yOf = (n: GraphNode) => h - PAD - ((row(n) + 1) / (maxLayer + 2)) * (h - 2 * PAD);

    const nodes: SimNode[] = graph.nodes.map((n) => {
      const saved = positions.current.get(n.id);
      return { ...n, x: saved?.x ?? xOf(n) + (Math.random() - 0.5) * 20, y: saved?.y ?? yOf(n) };
    });
    const links: SimLink[] = graph.links.map((l) => ({ ...l }));
    const neighbors = new Map<string, Set<string>>(nodes.map((n) => [n.id, new Set()]));
    for (const l of graph.links) {
      neighbors.get(l.source)!.add(l.target);
      neighbors.get(l.target)!.add(l.source);
    }

    const svg = d3.select(svgRef.current!);
    svg.selectAll("*").remove();
    const defs = svg.append("defs");
    for (const sign of ["pos", "neg"]) {
      defs
        .append("marker")
        .attr("id", `${markerPrefix}-arrow-${sign}`)
        .attr("viewBox", "0 0 10 10")
        .attr("refX", 9)
        .attr("refY", 5)
        .attr("markerUnits", "userSpaceOnUse")
        .attr("markerWidth", 7)
        .attr("markerHeight", 7)
        .attr("orient", "auto")
        .append("path")
        .attr("d", "M0,0L10,5L0,10z")
        .style("fill", `var(--edge-${sign})`);
    }

    // The svg keeps its zoom state across rebuilds, so the new root group starts from it.
    const root = svg.append("g").attr("transform", d3.zoomTransform(svgRef.current!).toString());
    // A plain mouse wheel scrolls the page. Ctrl/⌘ + wheel or a trackpad pinch (sent as a ctrl wheel
    // event) zooms. Dragging still pans.
    const zoom = d3.zoom<SVGSVGElement, unknown>()
      .filter((e) => (e.type === "wheel" ? e.ctrlKey || e.metaKey : !e.ctrlKey && !e.button))
      .scaleExtent([0.2, 6])
      .on("zoom", (e) => root.attr("transform", e.transform));
    svg
      .call(zoom)
      .on("dblclick.zoom", null)
      .on("click", () => onSelectRef.current(null));

    function fit(animate: boolean) {
      const [x0, x1] = d3.extent(nodes, (n) => n.x!) as [number, number];
      const [y0, y1] = d3.extent(nodes, (n) => n.y!) as [number, number];
      const k = Math.min(1.5, w / (x1 - x0 + 2 * PAD), h / (y1 - y0 + 2 * PAD));
      const t = d3.zoomIdentity.translate(w / 2, h / 2).scale(k).translate(-(x0 + x1) / 2, -(y0 + y1) / 2);
      if (animate) svg.transition().duration(400).call(zoom.transform, t);
      else svg.call(zoom.transform, t);
    }

    const guides = root.append("g").attr("class", "guides");
    const linkSel = root
      .append("g")
      .selectAll<SVGLineElement, SimLink>("line")
      .data(links)
      .join("line")
      .attr("class", "link")
      .style("stroke", (l) => (l.weight >= 0 ? "var(--edge-pos)" : "var(--edge-neg)"))
      .attr("stroke-width", (l) => strokeWidth(Math.abs(l.weight)))
      .attr("stroke-opacity", (l) => strokeOpacity(Math.abs(l.weight)))
      .attr("marker-end", (l) => `url(#${markerPrefix}-arrow-${l.weight >= 0 ? "pos" : "neg"})`);

    const nodeSel = root
      .append("g")
      .selectAll<SVGGElement, SimNode>("g")
      .data(nodes)
      .join("g")
      .attr("class", (n) => `node node-${n.kind}`);
    nodeSel.append("circle").attr("class", "hit").attr("r", (n) => radius(n) + 5);
    nodeSel
      .append("path")
      .attr("class", "mark")
      .attr("d", (n) => d3.symbol(SHAPES[n.kind], area(n))())
      .style("fill", (n) => (n.kind === "feature" ? color(n.layer!) : `var(--node-${n.kind})`));
    nodeSel
      .filter((n) => n.kind === "token" || n.kind === "logit")
      .append("text")
      .attr("class", "label")
      .attr("text-anchor", "middle")
      .attr("dy", (n) => (n.kind === "token" ? radius(n) + 14 : -(radius(n) + 6)))
      .text((n) =>
        n.kind === "logit" ? `${formatToken(n.label)} ${formatPct(n.prob)}` : formatToken(n.label),
      );

    function focus(id: string | null) {
      const near = id ? neighbors.get(id) : undefined;
      nodeSel
        .classed("dim", (n) => !!near && n.id !== id && !near.has(n.id))
        .classed("selected", (n) => n.id === selectedRef.current);
      linkSel.classed("dim", (l) => !!id && idOf(l.source) !== id && idOf(l.target) !== id);
    }
    focusRef.current = focus;
    focus(selectedRef.current);

    function showTip(event: MouseEvent, n: SimNode) {
      const lines = [
        n.kind === "logit" ? `Output ${formatToken(n.label)}` : n.label,
        n.kind === "token" ? `Input token, position ${n.ctx}` : `${n.kind}, layer ${n.layer}`,
        n.kind === "token" ? "" : `at ${formatToken(n.token)} (position ${n.ctx})`,
        n.activation != null ? `activation ${n.activation.toFixed(2)}` : "",
        n.prob != null ? `probability ${formatPct(n.prob)}` : "",
      ].filter(Boolean);
      tip.replaceChildren(
        ...lines.map((text, i) => {
          const el = document.createElement(i === 0 ? "strong" : "div");
          el.textContent = text;
          return el;
        }),
      );
      tip.hidden = false;
      moveTip(event);
    }
    function moveTip(event: MouseEvent) {
      const box = wrap.getBoundingClientRect();
      const x = Math.min(event.clientX - box.left + 14, box.width - tip.offsetWidth - 8);
      tip.style.transform = `translate(${x}px, ${event.clientY - box.top + 14}px)`;
    }

    const sim = d3.forceSimulation(nodes);
    const linkForce = d3.forceLink<SimNode, SimLink>(links).id((n) => n.id);

    nodeSel
      .on("mouseenter", (e, n) => {
        focus(n.id);
        showTip(e, n);
      })
      .on("mousemove", (e) => moveTip(e))
      .on("mouseleave", () => {
        focus(selectedRef.current);
        tip.hidden = true;
      })
      .on("click", (e, n) => {
        e.stopPropagation();
        onSelectRef.current(n.id);
      })
      .call(
        d3.drag<SVGGElement, SimNode>()
          .on("start", (e, n) => {
            if (!e.active) sim.alphaTarget(0.2).restart();
            n.fx = n.x;
            n.fy = n.y;
          })
          .on("drag", (e, n) => {
            n.fx = e.x;
            n.fy = e.y;
          })
          .on("end", (e, n) => {
            if (!e.active) sim.alphaTarget(0);
            n.fx = null;
            n.fy = null;
          }),
      );

    function applyLayout() {
      guides.selectAll("*").remove();
      sim.force("link", linkForce).force("collide", d3.forceCollide<SimNode>((n) => radius(n) + 3));
      if (layout === "layered") {
        linkForce.strength(0);
        sim
          .force("charge", null)
          .force("x", d3.forceX<SimNode>(xOf).strength(0.5))
          .force("y", d3.forceY<SimNode>(yOf).strength(0.9));
        const ticks = d3.range(0, maxLayer + 1, 5);
        const yRow = (r: number) => h - PAD - ((r + 1) / (maxLayer + 2)) * (h - 2 * PAD);
        guides
          .selectAll("line")
          .data(ticks)
          .join("line")
          .attr("x1", PAD / 2)
          .attr("x2", w - PAD / 2)
          .attr("y1", yRow)
          .attr("y2", yRow);
        guides
          .selectAll("text")
          .data(ticks)
          .join("text")
          .attr("x", 4)
          .attr("y", (r) => yRow(r) - 4)
          .text((r) => `L${r}`);
      } else {
        linkForce.distance(70).strength((l) => 0.1 + (0.6 * Math.abs(l.weight)) / maxWeight);
        sim
          .force("charge", d3.forceManyBody().strength(-160))
          .force("x", d3.forceX(w / 2).strength(0.08))
          .force("y", d3.forceY(h / 2).strength(0.08));
      }
    }
    applyLayout();

    function draw() {
      linkSel.each(function (l) {
        const s = l.source as SimNode;
        const t = l.target as SimNode;
        const dx = t.x! - s.x!;
        const dy = t.y! - s.y!;
        const d = Math.hypot(dx, dy) || 1;
        const r = radius(t) + 2;
        d3.select(this)
          .attr("x1", s.x!)
          .attr("y1", s.y!)
          .attr("x2", t.x! - (dx / d) * r)
          .attr("y2", t.y! - (dy / d) * r);
      });
      nodeSel.attr("transform", (n) => `translate(${n.x},${n.y})`);
    }

    // A new graph is pre-settled off screen so it appears roughly in place and can be framed at once;
    // after that the view is re-framed once, when the simulation first comes to rest.
    if (graph.nodes.some((n) => !positions.current.has(n.id))) {
      sim.stop().tick(150);
      draw();
      fit(false);
      sim.restart();
    }
    let framed = false;
    sim.on("tick", draw).on("end", () => {
      if (!framed) fit(true);
      framed = true;
    });

    const resize = new ResizeObserver(() => {
      if (wrap.clientWidth === w && wrap.clientHeight === h) return;
      w = wrap.clientWidth;
      h = wrap.clientHeight;
      applyLayout();
      sim.alpha(0.3).restart();
    });
    resize.observe(wrap);

    return () => {
      resize.disconnect();
      sim.stop();
      for (const n of nodes) positions.current.set(n.id, { x: n.x!, y: n.y! });
    };
  }, [graph, layout, dark]);

  return (
    <div className="graph-wrap" ref={wrapRef}>
      <svg ref={svgRef} role="img" aria-label={`Attribution graph for: ${graph.prompt}`} />
      <div className="tooltip" ref={tipRef} hidden />
    </div>
  );
}
