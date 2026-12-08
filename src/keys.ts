/**
 * Search-key extraction.
 *
 * Keys are the tree's lexical anchors. A summary is a lossy compression, so a
 * name or number it drops is unreachable forever; a key list is not. They are
 * extracted once, from the transcript, and union-merged upward without ever
 * being re-summarized.
 */

import { InferenceClient } from "./inference.ts";
import { logger } from "./log.ts";

const log = logger("keys");

export const KEY_PROMPT =
  "Extract search keys from a conversation transcript. Keys are the specific " +
  "words someone would use to find this conversation later: people's names, " +
  "places, products, technical terms, project names, and distinctive numbers " +
  "with their units. Use the transcript's own wording. Do not add generic " +
  "words like meeting, discussion, conversation, or work, and never output " +
  "the words from this instruction as keys. " +
  'Example for a transcript about anchoring steel: {"keys":["I-beam","U-channel",' +
  '"flat bar","4mm","weld","Angela"]}. ' +
  "Reply with JSON only: {\"keys\":[\"term\",\"term\"]}. Give 8 to 20 keys, " +
  "most distinctive first.";

/** Words that carry no retrieval value, so a sloppy model cannot add them. */
const GENERIC: Record<string, true> = {
  meeting: true, meetings: true, discussion: true, discussions: true,
  conversation: true, conversations: true, work: true, working: true,
  talk: true, talking: true, said: true, says: true, people: true,
  person: true, thing: true, things: true, time: true, day: true,
  today: true, yeah: true, okay: true, like: true, just: true,
  know: true, think: true, going: true, really: true, actually: true,
  summary: true, transcript: true, question: true, answer: true,
  topic: true, topics: true,
  // A small model sometimes echoes the instruction's own vocabulary back as
  // keys; these are never in a transcript, so they are safe to drop.
  "search keys": true, "key": true, "keys": true, "term": true, "terms": true,
  "technical term": true, "project name": true, "number with unit": true,
  "product": true, "place": true, "name": true, "names": true, "word": true,
  "words": true, "phrase": true, "phrases": true, "example": true,
};

const MAX_KEYS = 24;
const MAX_KEY_LENGTH = 48;

export function normalizeKeys(raw: unknown): string[] {
  if (!Array.isArray(raw)) return [];
  const out: string[] = [];
  for (const item of raw) {
    if (typeof item !== "string") continue;
    const key = item.trim().replace(/\s+/g, " ");
    if (!key || key.length > MAX_KEY_LENGTH) continue;
    if (GENERIC[key.toLowerCase()]) continue;
    if (out.some((existing) => existing.toLowerCase() === key.toLowerCase())) continue;
    out.push(key);
    if (out.length >= MAX_KEYS) break;
  }
  return out;
}

/** Pull the first JSON object out of a reply that may be wrapped in prose. */
function parseJsonObject(text: string): Record<string, unknown> | null {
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

/**
 * Keys for one transcript. A model that returns nothing usable must not leave
 * the conversation unsearchable, so this falls back to the transcript's own
 * distinctive words: capitalized terms and numbers, which is what a person
 * would search for anyway.
 */
export async function extractKeys(
  transcript: string,
  client: InferenceClient = new InferenceClient(),
): Promise<string[]> {
  const text = transcript.trim();
  if (!text) return [];
  try {
    const reply = await client.askRaw(
      [
        { role: "system", content: KEY_PROMPT },
        { role: "user", content: text.slice(0, 12_000) },
      ],
      384,
    );
    const parsed = parseJsonObject(reply);
    const keys = normalizeKeys(parsed?.keys);
    if (keys.length) return keys;
    log.warn("key extraction returned nothing usable; falling back to transcript terms");
  } catch (error) {
    log.warn("key extraction failed; falling back to transcript terms", error);
  }
  return fallbackKeys(text);
}

/**
 * Capitalized terms and numbers, most frequent first.
 *
 * Sentence-initial words are capitalized by grammar, not because they are
 * names, so a term is only kept when it appears capitalized *away* from a
 * sentence start too, or appears more than once. That is what separates
 * "I-beam" from "The".
 */
export function fallbackKeys(transcript: string): string[] {
  const counts = new Map<string, number>();
  const midSentence = new Set<string>();
  const pattern = /\b(?:[A-Z][a-zA-Z0-9-]{2,}|\d[\d,.]*\s?(?:m|mm|kg|GB|MB|%|PHP|USD)?)\b/g;
  const sentenceStart = /(?:^|[.!?]\s+|\n)\s*$/;
  for (const match of transcript.matchAll(pattern)) {
    const term = match[0].trim();
    if (GENERIC[term.toLowerCase()]) continue;
    counts.set(term, (counts.get(term) ?? 0) + 1);
    const before = transcript.slice(Math.max(0, match.index - 2), match.index);
    if (!sentenceStart.test(before)) midSentence.add(term);
  }
  return [...counts.entries()]
    .filter(([term, count]) => count > 1 || midSentence.has(term))
    .sort((left, right) => right[1] - left[1] || (left[0] < right[0] ? -1 : 1))
    .slice(0, MAX_KEYS)
    .map(([term]) => term);
}
