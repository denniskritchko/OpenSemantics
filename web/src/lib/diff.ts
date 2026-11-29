import type { CircuitGraph, GraphNode } from "./api";

export interface WordPart {
  text: string;
  changed: boolean;
}

/** Mark the words that differ between two prompts (longest common subsequence over words). */
export function wordDiff(a: string, b: string): { a: WordPart[]; b: WordPart[] } {
  const wa = a.split(/\s+/).filter(Boolean);
  const wb = b.split(/\s+/).filter(Boolean);
  const lcs = Array.from({ length: wa.length + 1 }, () => new Array<number>(wb.length + 1).fill(0));
  for (let i = wa.length - 1; i >= 0; i--) {
    for (let j = wb.length - 1; j >= 0; j--) {
      lcs[i][j] = wa[i] === wb[j] ? lcs[i + 1][j + 1] + 1 : Math.max(lcs[i + 1][j], lcs[i][j + 1]);
    }
  }
  const partsA: WordPart[] = [];
  const partsB: WordPart[] = [];
  let i = 0;
  let j = 0;
  while (i < wa.length || j < wb.length) {
    if (i < wa.length && j < wb.length && wa[i] === wb[j]) {
      partsA.push({ text: wa[i++], changed: false });
      partsB.push({ text: wb[j++], changed: false });
    } else if (j < wb.length && (i >= wa.length || lcs[i][j + 1] >= lcs[i + 1][j])) {
      partsB.push({ text: wb[j++], changed: true });
    } else {
      partsA.push({ text: wa[i++], changed: true });
    }
  }
  return { a: partsA, b: partsB };
}

/** The same feature (layer + index), output token, or input token in another graph, if shown there. */
export function counterpart(node: GraphNode, other: CircuitGraph): GraphNode | undefined {
  if (node.kind === "feature") {
    const matches = other.nodes.filter(
      (n) => n.kind === "feature" && n.layer === node.layer && n.feature === node.feature,
    );
    return matches.find((n) => n.ctx === node.ctx) ?? matches[0];
  }
  if (node.kind === "error") return undefined;
  return other.nodes.find((n) => n.kind === node.kind && n.label === node.label);
}

export function stripBos(prompt: string | null | undefined): string {
  return (prompt ?? "").replace(/^<bos>/, "");
}
