/**
 * Pure tree retrieval: the archive is the index.
 *
 * Nothing here embeds, chunks, or ranks by similarity. The LLM walks the
 * `knowledge-base/<month>/<day>/<id>.md` tree the way a person walks a filing
 * cabinet: read the labels at one level, choose which children to open, repeat
 * until a leaf, then read the real page before answering.
 *
 * Three properties keep it honest:
 *   - Keys are union-merged upward, never re-summarized, so a term can only
 *     be lost once (at extraction) instead of once per level.
 *   - Navigation is a beam, not a path: several candidates survive each level.
 *   - The transcript is ground truth. A leaf is only believed after the model
 *     confirms it answers the question, and a rejection backs up a level.
 */

import { config } from "./config.ts";
import { logger } from "./log.ts";
import * as knowledgeBase from "./knowledge-base.ts";
import type { Entry } from "./types.ts";

const log = logger("tree");

/** One node the navigator can choose between. */
export interface TreeNode {
  /** Stable address: a month, a day, or a conversation id. */
  id: string;
  /** Human label shown to the model. */
  label: string;
  /** Keys covering this node's whole subtree, frequency-pruned. */
  keys: string[];
  /** Summary text; empty for a month or day that holds no summary of its own. */
  summary: string;
  /** Conversation ids directly under this node. */
  children: string[];
  /** How many conversations this node covers. */
  conversations: number;
}

export interface TreePath {
  /** Node ids visited, root first. */
  path: string[];
  /** Why each node was chosen, in the model's own words. */
  reasons: string[];
}

export interface TreeHit {
  id: string;
  path: string;
  summary: string;
  transcript: string;
  keys: string[];
  startedAt: string | null;
  /** The navigation that reached this leaf. */
  route: TreePath;
}

export interface TreeAnswer {
  answer: string;
  hits: TreeHit[];
  /** Every node the model looked at, so a miss is debuggable. */
  considered: string[];
  /** Leaves the model opened and rejected, with its reason. */
  rejected: Array<{ id: string; reason: string }>;
  /** How many times navigation backed up a level. */
  backtracks: number;
  /** True when nothing in the archive answered the question. */
  exhausted: boolean;
}

/** Model that reads node labels and picks which to open. */
export interface Navigator {
  /**
   * Ranks `nodes` against `question` and returns the ids to open, best
   * first, plus one short reason each. Must return at most `limit` ids.
   */
  choose(
    question: string,
    nodes: TreeNode[],
    limit: number,
  ): Promise<{ id: string; reason: string }[]>;
  /** True when `transcript` actually answers `question`. */
  verify(
    question: string,
    transcript: string,
  ): Promise<{ answers: boolean; reason: string }>;
  /** Writes the final answer from the excerpts that passed verification. */
  answer(question: string, hits: TreeHit[]): Promise<string>;
}

/** A key survives at a level only if this many conversations mention it. */
export interface PrunePolicy {
  month: number;
  day: number;
}

export const DEFAULT_PRUNE: PrunePolicy = { month: 20, day: 1 };

function dayOf(entry: Entry): string {
  return entry.startedAt?.slice(0, 10) ?? "unknown";
}

function monthOf(entry: Entry): string {
  return entry.startedAt?.slice(0, 7) ?? "unknown";
}

/**
 * Union of child keys, keeping only those mentioned by at least `minCount`
 * conversations. Frequency pruning is what lets the root stay small: a term
 * seen once in a million conversations is noise there, and it still lives in
 * its own day node where a query about it will look.
 */
export function rollUpKeys(
  counts: Map<string, number>,
  minCount: number,
): string[] {
  return [...counts.entries()]
    .filter(([, count]) => count >= minCount)
    .sort((left, right) => right[1] - left[1] || (left[0] < right[0] ? -1 : 1))
    .map(([key]) => key);
}

/**
 * A fixed `minCount` prunes a small archive to nothing: at 12 conversations,
 * `minCount: 20` empties every month node and the navigator sees no keys at
 * all. The threshold is therefore capped at a fraction of the node's own
 * conversation count, so a small archive keeps its keys and a large one still
 * gets pruned.
 */
export function pruneThreshold(minCount: number, conversations: number): number {
  if (minCount <= 1) return 1;
  return Math.max(1, Math.min(minCount, Math.ceil(conversations / 4)));
}

function addKeys(counts: Map<string, number>, keys: string[]): void {
  for (const key of keys) {
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
}

/**
 * The whole archive as a navigable tree. Rebuilt per query: with no index to
 * maintain, walking a few hundred Markdown files costs less than keeping a
 * database in sync with them.
 */
export function buildTree(
  root: string,
  prune: PrunePolicy = DEFAULT_PRUNE,
): Map<string, TreeNode> {
  const nodes = new Map<string, TreeNode>();
  const entries = knowledgeBase.walk(root);
  if (!entries.length) return nodes;

  const byMonth = new Map<string, Map<string, Entry[]>>();
  for (const { entry } of entries) {
    const month = monthOf(entry);
    const day = dayOf(entry);
    if (!byMonth.has(month)) byMonth.set(month, new Map());
    const days = byMonth.get(month)!;
    if (!days.has(day)) days.set(day, []);
    days.get(day)!.push(entry);
  }

  const monthKeys = new Map<string, number>();
  const monthChildren: string[] = [];

  for (const [month, days] of [...byMonth].sort()) {
    const counts = new Map<string, number>();
    const dayIds: string[] = [];
    let monthConversations = 0;

    for (const [day, list] of [...days].sort()) {
      const dayCounts = new Map<string, number>();
      const leafIds: string[] = [];
      for (const entry of list) {
        nodes.set(entry.id, {
          id: entry.id,
          label: `${entry.id} (${day}, ${entry.durationS?.toFixed(0) ?? "?"} s)`,
          keys: entry.keys,
          summary: entry.summary,
          children: [],
          conversations: 1,
        });
        leafIds.push(entry.id);
        addKeys(dayCounts, entry.keys);
        addKeys(counts, entry.keys);
      }
      const dayKeys = rollUpKeys(dayCounts, prune.day);
      nodes.set(day, {
        id: day,
        label: `${day} (${list.length} conversation${list.length === 1 ? "" : "s"})`,
        keys: dayKeys,
        summary: "",
        children: leafIds,
        conversations: list.length,
      });
      dayIds.push(day);
      monthConversations += list.length;
    }

    const pruned = rollUpKeys(counts, pruneThreshold(prune.month, monthConversations));
    nodes.set(month, {
      id: month,
      label: `${month} (${monthConversations} conversations)`,
      keys: pruned,
      summary: "",
      children: dayIds,
      conversations: monthConversations,
    });
    monthChildren.push(month);
    for (const [key, count] of counts) {
      monthKeys.set(key, (monthKeys.get(key) ?? 0) + count);
    }
  }

  const total = entries.length;
  nodes.set("root", {
    id: "root",
    label: `knowledge base (${total} conversation${total === 1 ? "" : "s"})`,
    keys: rollUpKeys(monthKeys, pruneThreshold(prune.month, total)),
    summary: "",
    children: monthChildren,
    conversations: total,
  });
  return nodes;
}

/** How many tokens a node list costs to show the model, roughly. */
export function estimateTokens(nodes: TreeNode[]): number {
  let chars = 0;
  for (const node of nodes) {
    chars += node.id.length + node.label.length + node.summary.length;
    for (const key of node.keys) chars += key.length + 2;
  }
  return Math.ceil(chars / 4);
}

export interface NavigateOptions {
  /** Candidates kept per level. */
  beam?: number;
  /** Leaves read before giving up. */
  maxLeaves?: number;
  /** Times navigation may back up a level after a rejected leaf. */
  maxBacktracks?: number;
  prune?: PrunePolicy;
}

/**
 * Walk the tree for `question` and return the leaves worth reading.
 *
 * The beam widens as it descends, so a wrong pick at the top is still
 * recoverable at the bottom, and `maxBacktracks` lets a rejected leaf send
 * navigation back up for the next candidate instead of ending the search.
 */
export async function navigate(
  root: string,
  question: string,
  navigator: Navigator,
  options: NavigateOptions = {},
): Promise<{
  hits: TreeHit[];
  considered: string[];
  rejected: Array<{ id: string; reason: string }>;
  backtracks: number;
  exhausted: boolean;
}> {
  const beam = Math.max(1, options.beam ?? 3);
  const maxLeaves = Math.max(1, options.maxLeaves ?? 3);
  const maxBacktracks = Math.max(0, options.maxBacktracks ?? 3);
  const nodes = buildTree(root, options.prune ?? DEFAULT_PRUNE);

  const considered = new Set<string>();
  const rejected: Array<{ id: string; reason: string }> = [];
  const hits: TreeHit[] = [];
  let backtracks = 0;

  const rootNode = nodes.get("root");
  if (!rootNode || !rootNode.children.length) {
    return { hits, considered: [], rejected, backtracks, exhausted: true };
  }

  // Frontier of nodes to expand, each with the route that reached it.
  let frontier: Array<{ id: string; route: TreePath }> = [
    { id: "root", route: { path: [], reasons: [] } },
  ];
  let leaves: Array<{ id: string; route: TreePath }> = [];

  for (;;) {
    const candidates: Array<{ id: string; route: TreePath }> = [];
    for (const { id, route } of frontier) {
      const node = nodes.get(id);
      if (!node) continue;
      for (const child of node.children) {
        if (considered.has(child)) continue;
        // `route` already ends with this parent, so it is inherited as-is.
        candidates.push({ id: child, route });
      }
    }
    if (!candidates.length) break;

    const candidateNodes = candidates
      .map((candidate) => nodes.get(candidate.id))
      .filter((node): node is TreeNode => node !== undefined);
    for (const node of candidateNodes) considered.add(node.id);

    const chosen = await navigator.choose(
      question,
      candidateNodes,
      Math.min(beam, candidateNodes.length),
    );
    const picked = chosen
      .map((choice) => {
        const candidate = candidates.find((c) => c.id === choice.id);
        return candidate
          ? {
              id: candidate.id,
              route: {
                path: [...candidate.route.path, choice.id],
                reasons: [...candidate.route.reasons, choice.reason],
              },
            }
          : null;
      })
      .filter((item): item is { id: string; route: TreePath } => item !== null);

    if (!picked.length) break;

    const inner = picked.filter((item) => {
      const node = nodes.get(item.id);
      return node !== undefined && node.children.length > 0;
    });
    const outer = picked.filter((item) => {
      const node = nodes.get(item.id);
      return node !== undefined && node.children.length === 0;
    });
    leaves = [...leaves, ...outer];
    if (!inner.length) break;
    frontier = inner;
  }

  // Read leaves best-first, verifying each before believing it.
  for (const leaf of leaves) {
    if (hits.length >= maxLeaves) break;
    const found = knowledgeBase.find(root, leaf.id);
    if (!found) continue;
    const entry = knowledgeBase.read(found);
    const verdict = await navigator.verify(question, entry.transcript);
    if (!verdict.answers) {
      rejected.push({ id: leaf.id, reason: verdict.reason });
      backtracks += 1;
      if (backtracks > maxBacktracks) break;
      continue;
    }
    hits.push({
      id: entry.id,
      path: found,
      summary: entry.summary,
      transcript: entry.transcript,
      keys: entry.keys,
      startedAt: entry.startedAt,
      route: leaf.route,
    });
  }

  return {
    hits,
    considered: [...considered],
    rejected,
    backtracks,
    exhausted: hits.length === 0,
  };
}

/** Prompt text listing nodes for the navigator, cheapest useful form. */
export function formatNodes(nodes: TreeNode[]): string {
  return nodes
    .map((node, index) => {
      const keys = node.keys.length ? node.keys.join(", ") : "(no keys)";
      const summary = node.summary ? `\n   summary: ${node.summary}` : "";
      return `[${index + 1}] ${node.id} — ${node.label}\n   keys: ${keys}${summary}`;
    })
    .join("\n");
}

export interface TreeServiceOptions {
  root?: string;
  navigator: Navigator;
  navigate?: NavigateOptions;
}

/** Query entry point: navigate, verify, then answer from what survived. */
export async function askTree(
  question: string,
  options: TreeServiceOptions,
): Promise<TreeAnswer> {
  const root = options.root ?? config.knowledgeBaseDir;
  const result = await navigate(root, question, options.navigator, options.navigate);
  if (!result.hits.length) {
    log.info(`tree: no leaf answered "${question}" (${result.considered.length} nodes considered)`);
    return {
      answer: "I could not find that in the knowledge base.",
      hits: [],
      considered: result.considered,
      rejected: result.rejected,
      backtracks: result.backtracks,
      exhausted: true,
    };
  }
  const answer = await options.navigator.answer(question, result.hits);
  return {
    answer,
    hits: result.hits,
    considered: result.considered,
    rejected: result.rejected,
    backtracks: result.backtracks,
    exhausted: false,
  };
}
