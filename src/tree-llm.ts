/**
 * LLM-backed tree navigator.
 *
 * A 1.7B model is a weak ranker, so every decision here is made as easy as
 * possible: it chooses from a numbered list rather than emitting free-form
 * queries, it is asked for JSON it can be parsed out of, and a malformed
 * answer degrades to the first `limit` nodes instead of failing the query.
 */

import { InferenceClient } from "./inference.ts";
import { logger } from "./log.ts";
import { formatNodes, type Navigator, type TreeHit, type TreeNode } from "./tree.ts";

const log = logger("tree-llm");

export const CHOOSE_PROMPT =
  "You choose which items to open to answer a question. You are given " +
  "numbered items, each with search keys and maybe a summary. Pick the items " +
  "most likely to contain the answer. Reply with JSON only, no prose: " +
  '{"choices":[{"n":1,"why":"short reason"}]}. Use the item numbers. ' +
  "Pick only items that plausibly relate; if none do, reply " +
  '{"choices":[]}.';

export const VERIFY_PROMPT =
  "You check whether a transcript answers a question. Reply with JSON only: " +
  '{"answers":true,"why":"short reason"}. Use answers:true only when the ' +
  "transcript really contains the answer, not merely a related topic. Use " +
  "answers:false when it does not, and say what it is about instead.";

export const TREE_ANSWER_PROMPT =
  "You answer questions about the user's recorded conversations. Use only " +
  "the numbered excerpts. Cite the excerpts you rely on as [1], [2]. If the " +
  "excerpts do not answer the question, say so plainly. Do not invent " +
  "details, names, or numbers. Answer in a few sentences.";

interface Choice {
  n?: unknown;
  why?: unknown;
}

interface Verdict {
  answers?: unknown;
  why?: unknown;
}

/** Pull the first JSON object out of a reply that may be wrapped in prose. */
export function parseJsonObject(text: string): Record<string, unknown> | null {
  const start = text.indexOf("{");
  if (start < 0) return null;
  let depth = 0;
  let inString = false;
  let escaped = false;
  for (let i = start; i < text.length; i += 1) {
    const char = text[i]!;
    if (inString) {
      if (escaped) escaped = false;
      else if (char === "\\") escaped = true;
      else if (char === '"') inString = false;
      continue;
    }
    if (char === '"') inString = true;
    else if (char === "{") depth += 1;
    else if (char === "}") {
      depth -= 1;
      if (depth === 0) {
        try {
          const parsed: unknown = JSON.parse(text.slice(start, i + 1));
          return typeof parsed === "object" && parsed !== null && !Array.isArray(parsed)
            ? (parsed as Record<string, unknown>)
            : null;
        } catch {
          return null;
        }
      }
    }
  }
  return null;
}

/** Words that appear in almost any window, so they must not steer it. */
const EXCERPT_STOPWORDS: Record<string, true> = {
  the: true, and: true, for: true, that: true, this: true, with: true,
  what: true, when: true, where: true, which: true, who: true, how: true,
  did: true, does: true, was: true, were: true, are: true, you: true,
  your: true, our: true, about: true, into: true, over: true, from: true,
  can: true, could: true, would: true, should: true, have: true, has: true,
  had: true, not: true, but: true, all: true, any: true, say: true,
  said: true, tell: true, me: true, there: true, been: true, also: true,
};

/** How much of one transcript the answer step may show. */
const EXCERPT_CHARS = 6_000;

/**
 * A window of the transcript centred on the question's words.
 *
 * Truncating from the start loses the answer whenever it sits late in a long
 * recording — a real failure here, where "rebar finder" was at character 11149
 * of 11883 and a 6000-character prefix dropped it. So the window follows the
 * query instead, and falls back to the head when nothing matches.
 *
 * Scoring counts distinct terms in the window, which a frequent word can game:
 * "rebar" appears early and often, so a window full of it outscored the one
 * that also held "finder" and the price. Positions are therefore weighted by
 * how many distinct terms occur near them, so the window lands where the
 * question's words cluster rather than where one of them repeats.
 */
export function excerptAround(question: string, transcript: string): string {
  if (transcript.length <= EXCERPT_CHARS) return transcript;
  const terms = [
    ...new Set(
      (question.toLowerCase().match(/[a-z0-9]+/g) ?? []).filter(
        (term) => term.length > 2 && !EXCERPT_STOPWORDS[term],
      ),
    ),
  ];
  if (!terms.length) return transcript.slice(0, EXCERPT_CHARS);

  const lowered = transcript.toLowerCase();
  const positions = terms.map((term) => {
    const hits: number[] = [];
    for (let at = lowered.indexOf(term); at >= 0; at = lowered.indexOf(term, at + 1)) {
      hits.push(at);
    }
    return hits;
  });

  let bestStart = 0;
  let bestScore = -1;
  const step = 500;
  // The last window must reach the end of the transcript: a term near the tail
  // is unreachable if iteration stops at `length - EXCERPT_CHARS`, which is
  // exactly where "finder" sat here.
  const lastStart = Math.max(0, transcript.length - EXCERPT_CHARS);
  for (let start = 0; start <= lastStart; start += step) {
    const end = start + EXCERPT_CHARS;
    // A term counts once, however often it repeats inside the window.
    let score = 0;
    for (const hits of positions) {
      if (hits.some((at) => at >= start && at < end)) score += 1;
    }
    if (score > bestScore) {
      bestScore = score;
      bestStart = start;
    }
  }
  if (bestScore <= 0) return transcript.slice(0, EXCERPT_CHARS);
  const from = Math.max(0, bestStart - 200);
  const prefix = from > 0 ? "…\n" : "";
  return `${prefix}${transcript.slice(from, from + EXCERPT_CHARS)}`;
}

export class LlmNavigator implements Navigator {
  constructor(private readonly client: InferenceClient = new InferenceClient()) {}

  async choose(
    question: string,
    nodes: TreeNode[],
    limit: number,
  ): Promise<{ id: string; reason: string }[]> {
    if (!nodes.length || limit <= 0) return [];
    const text = await this.client.askRaw(
      [
        { role: "system", content: CHOOSE_PROMPT },
        {
          role: "user",
          content:
            `Question: ${question}\n\nItems:\n${formatNodes(nodes)}\n\n` +
            `Pick up to ${limit} items. JSON only.`,
        },
      ],
      256,
    );
    const parsed = parseJsonObject(text);
    const choices = Array.isArray(parsed?.choices) ? (parsed.choices as Choice[]) : [];
    const out: { id: string; reason: string }[] = [];
    for (const choice of choices) {
      const index = Number(choice.n) - 1;
      if (!Number.isInteger(index) || index < 0 || index >= nodes.length) continue;
      const node = nodes[index]!;
      if (out.some((picked) => picked.id === node.id)) continue;
      out.push({
        id: node.id,
        reason: typeof choice.why === "string" ? choice.why : "chosen",
      });
      if (out.length >= limit) break;
    }
    if (!out.length) {
      // A model that answers with prose instead of JSON must not silently end
      // the search: fall back to the listed order, which is date order.
      log.warn(`tree: navigator returned no usable choice; taking the first ${limit}`);
      return nodes
        .slice(0, limit)
        .map((node) => ({ id: node.id, reason: "fallback: listed order" }));
    }
    return out;
  }

  async verify(
    question: string,
    transcript: string,
  ): Promise<{ answers: boolean; reason: string }> {
    const text = await this.client.askRaw(
      [
        { role: "system", content: VERIFY_PROMPT },
        {
          role: "user",
          content: `Question: ${question}\n\nTranscript:\n${excerptAround(question, transcript)}\n\nJSON only.`,
        },
      ],
      128,
    );
    const parsed = parseJsonObject(text) as Verdict | null;
    if (!parsed || typeof parsed.answers !== "boolean") {
      // Refusing to read a leaf because the verdict was unparseable would lose
      // a real answer, so treat it as worth reading and let the answer step
      // decide.
      log.warn("tree: unparseable verify verdict; treating the leaf as relevant");
      return { answers: true, reason: "verdict unparseable; kept" };
    }
    return {
      answers: parsed.answers,
      reason: typeof parsed.why === "string" ? parsed.why : "",
    };
  }

  async answer(question: string, hits: TreeHit[]): Promise<string> {
    const blocks = hits
      .map((hit, index) => {
        const when = (hit.startedAt ?? "").slice(0, 16).replace("T", " ");
        return `[${index + 1}] ${when} · ${hit.id}\n${excerptAround(question, hit.transcript)}`;
      })
      .join("\n\n");
    const text = await this.client.askRaw(
      [
        { role: "system", content: TREE_ANSWER_PROMPT },
        { role: "user", content: `Excerpts:\n\n${blocks}\n\nQuestion: ${question}` },
      ],
      512,
    );
    return text.trim();
  }
}
