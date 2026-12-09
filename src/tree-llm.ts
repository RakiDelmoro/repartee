/**
 * LLM-backed tree navigator.
 *
 * A small model is a weak ranker, so every decision here is made as easy as
 * possible: it chooses from a numbered list rather than emitting free-form
 * queries, and every structured reply is constrained by a JSON Schema the
 * server enforces while decoding. A malformed reply is therefore impossible,
 * which removes the parse-and-fallback paths this used to need.
 *
 * What a schema cannot do is make the content right: it guarantees that `n` is
 * an integer, not that the model picked the right item.
 */

import { InferenceClient, type JsonSchema } from "./inference.ts";
import { logger } from "./log.ts";
import { formatNodes, type Navigator, type TreeHit, type TreeNode } from "./tree.ts";

const log = logger("tree-llm");

/**
 * The wording matters more than it looks. Asking a model to "pick the items
 * most likely to contain the answer" invites it to filter, and a cautious model
 * then returns an empty list even when one item obviously matches. Asking it to
 * *rank* and always return a fixed count removes the option to decline, which
 * is what made this prompt work on both a 1.7B and a 4B model.
 */
export const CHOOSE_PROMPT =
  "Rank the numbered items by how well their search keys match the question. " +
  "Return the top 3 as choices, best first, with a short reason each. " +
  "You must always return exactly 3 choices, never an empty list.";

export const VERIFY_PROMPT =
  "You check whether a transcript answers a question. Use answers:true only " +
  "when the transcript really contains the answer, not merely a related topic. " +
  "Use answers:false when it does not, and say what it is about instead.";

export const TREE_ANSWER_PROMPT =
  "You answer questions about the user's recorded conversations. Use only " +
  "the numbered excerpts. Cite the excerpts you rely on as [1], [2]. If the " +
  "excerpts do not answer the question, say so plainly. Do not invent " +
  "details, names, or numbers. Answer in a few sentences.";

/** How many candidates one level may return, whatever the beam asks for. */
const MAX_CHOICES = 8;
/**
 * Reason strings are capped in the schema, not just in the prompt. An unbounded
 * string lets the model ramble until it hits max_tokens mid-JSON, and truncated
 * JSON is unparseable — the grammar cannot help once the budget runs out.
 */
const MAX_REASON_CHARS = 160;

export const CHOICE_SCHEMA: JsonSchema = {
  name: "tree_choice",
  schema: {
    type: "object",
    properties: {
      choices: {
        type: "array",
        maxItems: MAX_CHOICES,
        items: {
          type: "object",
          properties: {
            n: { type: "integer" },
            why: { type: "string", maxLength: MAX_REASON_CHARS },
          },
          required: ["n", "why"],
        },
      },
    },
    required: ["choices"],
  },
};

export const VERDICT_SCHEMA: JsonSchema = {
  name: "tree_verdict",
  schema: {
    type: "object",
    properties: {
      answers: { type: "boolean" },
      why: { type: "string", maxLength: MAX_REASON_CHARS },
    },
    required: ["answers", "why"],
  },
};

interface ChoiceReply {
  choices: Array<{ n: number; why: string }>;
}

interface VerdictReply {
  answers: boolean;
  why: string;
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
    // 256 truncated a verbose model mid-JSON, and truncated JSON cannot be
    // parsed. The schema's maxLength is advisory — llama.cpp does not enforce
    // it — so the token budget is the only real bound on the reply length.
    const reply = await this.client.askJson<ChoiceReply>(
      [
        { role: "system", content: CHOOSE_PROMPT },
        {
          role: "user",
          content:
            `Question: ${question}\n\nItems:\n${formatNodes(nodes)}\n\n` +
            `Pick up to ${limit} items.`,
        },
      ],
      512,
      CHOICE_SCHEMA,
    );
    const out: { id: string; reason: string }[] = [];
    for (const choice of reply.choices) {
      // The schema guarantees an integer, not one that is in range.
      const index = choice.n - 1;
      if (index < 0 || index >= nodes.length) continue;
      const node = nodes[index]!;
      if (out.some((picked) => picked.id === node.id)) continue;
      out.push({ id: node.id, reason: choice.why });
      if (out.length >= limit) break;
    }
    if (!out.length) {
      // An empty list means the model declined every candidate, which the
      // prompt now forbids. Opening the listed order beats ending the search:
      // leaf verification is what decides whether a node was worth reading.
      log.warn("tree: navigator returned no choice; taking the listed order");
      return nodes
        .slice(0, limit)
        .map((node) => ({ id: node.id, reason: "no choice returned; listed order" }));
    }
    return out;
  }

  async verify(
    question: string,
    transcript: string,
  ): Promise<{ answers: boolean; reason: string }> {
    const reply = await this.client.askJson<VerdictReply>(
      [
        { role: "system", content: VERIFY_PROMPT },
        {
          role: "user",
          content: `Question: ${question}\n\nTranscript:\n${excerptAround(question, transcript)}`,
        },
      ],
      128,
      VERDICT_SCHEMA,
    );
    return { answers: reply.answers, reason: reply.why };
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
