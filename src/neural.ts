/**
 * The knowledge graph.
 *
 * Similarity is measured by shared search keys: two conversations link when
 * they mention enough of the same terms. The clusters that fall out are "shared
 * vocabulary", not "similar meaning", but the signal needs no model and stays
 * inspectable.
 */

import * as knowledgeBase from "./knowledge-base.ts";
import type { NeuralData, NeuralLink, NeuralNode, TopicCluster } from "./types.ts";

/** Shared keys needed before two conversations are considered related. */
const MIN_SHARED_KEYS = 2;
/**
 * Jaccard floor. Key lists run to 24 entries and phrase the same idea
 * differently ("flat bar" vs "flat bar thickness"), so the ratio is diluted:
 * measured on the archive, the clearly-related pairs scored 0.07–0.20 and the
 * unrelated ones 0.00–0.04. Shared count separates them far better, so this
 * only exists to stop two very long lists linking on two incidental terms.
 */
const MIN_JACCARD = 0.05;
/** Links per node, so one hub conversation cannot dominate the graph. */
const MAX_DEGREE = 3;
/** How many terms name a cluster. */
const CLUSTER_TERMS = 2;

function normalizeKey(key: string): string {
  return key.trim().toLowerCase();
}

/** Jaccard overlap of two key sets, 0 when either is empty. */
export function keyOverlap(left: string[], right: string[]): number {
  if (!left.length || !right.length) return 0;
  const a = new Set(left.map(normalizeKey));
  const b = new Set(right.map(normalizeKey));
  let shared = 0;
  for (const key of a) if (b.has(key)) shared += 1;
  if (!shared) return 0;
  return shared / (a.size + b.size - shared);
}

export function sharedKeyCount(left: string[], right: string[]): number {
  const b = new Set(right.map(normalizeKey));
  let shared = 0;
  for (const key of new Set(left.map(normalizeKey))) {
    if (b.has(key)) shared += 1;
  }
  return shared;
}

/**
 * Connected components over the link graph. A cheap stand-in for k-means: no
 * centroid to compute, and a conversation that shares nothing with any other
 * becomes its own cluster rather than being forced into one.
 */
function components(
  ids: string[],
  links: Array<{ source: string; target: string }>,
): Map<string, number> {
  const parent = new Map<string, string>();
  for (const id of ids) parent.set(id, id);
  const find = (id: string): string => {
    let at = id;
    while (parent.get(at) !== at) at = parent.get(at)!;
    return at;
  };
  for (const { source, target } of links) {
    const left = find(source);
    const right = find(target);
    if (left !== right) parent.set(left, right);
  }
  const clusterOf = new Map<string, number>();
  const roots = new Map<string, number>();
  for (const id of ids) {
    const root = find(id);
    if (!roots.has(root)) roots.set(root, roots.size);
    clusterOf.set(id, roots.get(root)!);
  }
  return clusterOf;
}

export interface NeuralOptions {
  startDate?: string | null;
  endDate?: string | null;
}

/** Nodes, key-overlap links, and vocabulary clusters for the whole archive. */
export function neuralMap(
  root: string,
  options: NeuralOptions = {},
): NeuralData {
  const entries = knowledgeBase
    .walk(root)
    .map(({ entry }) => entry)
    .filter((entry) => {
      const day = entry.startedAt?.slice(0, 10) ?? "";
      if (options.startDate && day < options.startDate) return false;
      if (options.endDate && day > options.endDate) return false;
      return true;
    })
    .sort(
      (left, right) =>
        (left.startedAt ?? "").localeCompare(right.startedAt ?? "") ||
        left.id.localeCompare(right.id),
    );

  const days = [
    ...new Set(
      entries
        .map((entry) => entry.startedAt?.slice(0, 10))
        .filter((day): day is string => Boolean(day)),
    ),
  ].sort();

  if (!entries.length) return { nodes: [], links: [], clusters: [], days };

  const candidates: Array<{ score: number; source: string; target: string }> = [];
  for (let i = 0; i < entries.length; i += 1) {
    for (let j = i + 1; j < entries.length; j += 1) {
      const left = entries[i]!;
      const right = entries[j]!;
      const shared = sharedKeyCount(left.keys, right.keys);
      if (shared < MIN_SHARED_KEYS) continue;
      const score = keyOverlap(left.keys, right.keys);
      if (score < MIN_JACCARD) continue;
      candidates.push({ score, source: left.id, target: right.id });
    }
  }
  candidates.sort((a, b) => b.score - a.score);

  const degree = new Map<string, number>();
  const links: NeuralLink[] = [];
  for (const { score, source, target } of candidates) {
    if ((degree.get(source) ?? 0) >= MAX_DEGREE) continue;
    if ((degree.get(target) ?? 0) >= MAX_DEGREE) continue;
    links.push({
      source,
      target,
      weight: Math.round(score * 10_000) / 10_000,
      kind: "keys",
    });
    degree.set(source, (degree.get(source) ?? 0) + 1);
    degree.set(target, (degree.get(target) ?? 0) + 1);
  }

  const clusterOf = components(
    entries.map((entry) => entry.id),
    links,
  );

  const clusterKeys = new Map<number, Map<string, number>>();
  const pointCounts = new Map<number, number>();
  for (const entry of entries) {
    const cluster = clusterOf.get(entry.id) ?? 0;
    pointCounts.set(cluster, (pointCounts.get(cluster) ?? 0) + 1);
    const counter = clusterKeys.get(cluster) ?? new Map<string, number>();
    for (const key of entry.keys) {
      const normalized = normalizeKey(key);
      counter.set(normalized, (counter.get(normalized) ?? 0) + 1);
    }
    clusterKeys.set(cluster, counter);
  }

  // Name each cluster by the keys its members share, skipping terms that appear
  // in most clusters: those describe the archive, not the cluster.
  //
  // A cluster of one conversation shares nothing with anything, so its "shared
  // keys" are just that one file's keys — including mis-transcribed ones. Those
  // clusters get their date instead, which is always true and never noise.
  const documentFrequency = new Map<string, number>();
  for (const counter of clusterKeys.values()) {
    for (const key of counter.keys()) {
      documentFrequency.set(key, (documentFrequency.get(key) ?? 0) + 1);
    }
  }
  const clusterCount = Math.max(1, clusterKeys.size);

  const clusters: TopicCluster[] = [...clusterKeys.entries()]
    .sort((left, right) => left[0] - right[0])
    .map(([id, counter]) => {
      const count = pointCounts.get(id) ?? 0;
      if (count < 2) {
        // Several singletons often share a day, so the time is what tells them
        // apart in the legend.
        const member = entries.find((entry) => clusterOf.get(entry.id) === id);
        const stamp = member?.endedAt ?? member?.startedAt;
        return {
          id,
          count,
          label: stamp ? stamp.slice(0, 16).replace("T", " ") : "unfiled",
        };
      }
      const terms = [...counter.entries()]
        .filter(([, occurrences]) => occurrences >= 2)
        .filter(([term]) => (documentFrequency.get(term) ?? 0) < clusterCount)
        .sort((left, right) => right[1] - left[1] || (left[0] < right[0] ? -1 : 1))
        .slice(0, CLUSTER_TERMS)
        .map(([term]) => term);
      return {
        id,
        count,
        label: terms.length ? terms.join(" / ") : "misc",
      };
    });

  const nodes: NeuralNode[] = entries.map((entry) => ({
    id: entry.id,
    // A conversation graph is about when things were said, so a node is named
    // by the moment the recording stopped. The topic lives in its cluster
    // colour and in the tooltip, not in the label.
    label: entry.endedAt ?? entry.startedAt ?? entry.id,
    started_at: entry.startedAt,
    ended_at: entry.endedAt,
    duration_s: entry.durationS,
    // The vector path counted indexed chunks; without an index the number that
    // means something is how many keys the conversation carries.
    segments: entry.keys.length,
    // The whole summary, not a slice. Summaries run to 2500 characters, and
    // cutting them here truncated mid-word ("DCDCs (Direct") before the tooltip
    // could even clamp them. The client decides how much to show.
    summary: entry.summary,
    cluster: clusterOf.get(entry.id) ?? 0,
    x: 0,
    y: 0,
  }));

  layout(nodes, links, clusterOf);

  return { nodes, links, clusters, days };
}

/**
 * Place nodes once, on the server, so the browser never simulates.
 *
 * A force layout is O(n^2) per iteration, which is fine at 12 nodes and stops
 * being fine in the thousands. Clusters are placed on rings by size and their
 * members around them, which is stable, cheap, and keeps related conversations
 * near each other. Positions are normalised to 0..1 so the client can scale
 * them to whatever viewport it has.
 */
export function layout(
  nodes: NeuralNode[],
  links: NeuralLink[],
  clusterOf: Map<string, number>,
): void {
  const byCluster = new Map<number, NeuralNode[]>();
  for (const node of nodes) {
    const cluster = clusterOf.get(node.id) ?? node.cluster;
    if (!byCluster.has(cluster)) byCluster.set(cluster, []);
    byCluster.get(cluster)!.push(node);
  }

  // Largest cluster at the centre, the rest around it by size.
  const ordered = [...byCluster.entries()].sort(
    (left, right) => right[1].length - left[1].length,
  );
  const clusterCount = ordered.length;

  ordered.forEach(([cluster, members], index) => {
    const isCentre = index === 0 && clusterCount > 1;
    const ringRadius = isCentre
      ? 0
      : 0.24 + 0.2 * Math.sqrt(index / Math.max(1, clusterCount - 1));
    const angle = isCentre ? 0 : (index / Math.max(1, clusterCount - 1)) * Math.PI * 2;
    const cx = isCentre ? 0.5 : 0.5 + Math.cos(angle) * ringRadius;
    const cy = isCentre ? 0.5 : 0.5 + Math.sin(angle) * ringRadius;

    // Members sit on a ring sized to their count, so a big cluster spreads out
    // instead of collapsing into one dot.
    const memberRadius = Math.min(0.16, 0.035 * Math.sqrt(members.length));
    members.forEach((node, memberIndex) => {
      const theta =
        (memberIndex / Math.max(1, members.length)) * Math.PI * 2 +
        cluster * 0.7;
      node.x = clamp01(cx + Math.cos(theta) * memberRadius);
      node.y = clamp01(cy + Math.sin(theta) * memberRadius);
    });
  });

  // A single cluster should still use the space rather than sit in one corner.
  if (clusterCount === 1) {
    const members = ordered[0]?.[1] ?? [];
    members.forEach((node, memberIndex) => {
      const theta = (memberIndex / Math.max(1, members.length)) * Math.PI * 2;
      const radius = members.length === 1 ? 0 : 0.3;
      node.x = clamp01(0.5 + Math.cos(theta) * radius);
      node.y = clamp01(0.5 + Math.sin(theta) * radius);
    });
  }
}

function clamp01(value: number): number {
  return Math.max(0.02, Math.min(0.98, value));
}
