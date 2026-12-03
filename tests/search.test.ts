import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, test } from "bun:test";

import * as knowledgeBase from "../src/knowledge-base.ts";
import {
  chunkText,
  contentHash,
  ftsQuery,
  Index,
  reciprocalRankFusion,
  type EmbeddingSource,
} from "../src/search.ts";
import { composeAnswer } from "../src/api.ts";
import type { Entry, SearchHit } from "../src/types.ts";

const roots: string[] = [];

function tempRoot(): string {
  const root = mkdtempSync(join(tmpdir(), "repartee-search-"));
  roots.push(root);
  return root;
}

afterEach(() => {
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

class FakeEmbedder implements EmbeddingSource {
  name = "fake-embedder";
  dim = 4;

  async encode(texts: string[]): Promise<Float32Array[]> {
    return texts.map((text) => {
      const lowered = text.toLowerCase();
      const vector = Float32Array.from([
        Number(lowered.includes("anchor") || lowered.includes("i-beam")),
        Number(
          lowered.includes("php") ||
            lowered.includes("6,000") ||
            lowered.includes("rebar"),
        ),
        Number(lowered.includes("car") || lowered.includes("accident")),
        Number(lowered.includes("led") || lowered.includes("wavelength")),
      ]);
      let norm = 0;
      for (const value of vector) norm += value * value;
      norm = Math.sqrt(norm) || 1;
      for (let i = 0; i < vector.length; i += 1) vector[i] = vector[i]! / norm;
      return vector;
    });
  }
}

function entry(
  id: string,
  overrides: Partial<Entry> = {},
): Entry {
  return {
    id,
    device: "rep01",
    startedAt: "2026-11-28T12:00:00",
    endedAt: "2026-11-28T12:00:12",
    durationS: 12.5,
    language: "English",
    model: "fake",
    audio: `data/recordings/${id}.wav`,
    audioBytes: 1234,
    status: "summarized",
    createdAt: "2026-11-28T12:00:13",
    summary: "",
    transcript: "",
    ...overrides,
  };
}

describe("chunking and lexical helpers", () => {
  test("chunk_text keeps sentence boundaries and offsets", () => {
    const text = "One sentence here. Another sentence follows. A third one ends here.";
    const chunks = chunkText(text, {
      limit: 35,
      sessionId: "s1",
    });
    expect(chunks.length).toBeGreaterThanOrEqual(2);
    for (const chunk of chunks) {
      expect(chunk.text.length).toBeGreaterThan(0);
      expect(chunk.charStart).toBeGreaterThanOrEqual(0);
      expect(chunk.charEnd).toBeGreaterThan(chunk.charStart);
      expect(chunk.charEnd).toBeLessThanOrEqual(text.length);
      expect(chunk.sessionId).toBe("s1");
      expect(chunk.kind).toBe("transcript");
    }
  });

  test("fts_query handles phrases and numbers", () => {
    const expression = ftsQuery('PHP 6,000 "flat bar"');
    expect(expression).toContain('"PHP"');
    expect(expression).toContain('"6"');
    expect(expression).toContain('"flat bar"');
  });

  test("rrf prefers a segment found by both retrievers", () => {
    const lexical = [
      {
        segment_id: 1,
        session_id: "a",
        kind: "transcript",
        seq: 0,
        text: "lex",
        char_start: 0,
        char_end: 3,
        start_s: null,
        end_s: null,
        bm: 1,
      },
    ];
    const semantic = [
      {
        segment_id: 2,
        session_id: "b",
        kind: "transcript",
        seq: 0,
        text: "sem",
        char_start: 0,
        char_end: 3,
        start_s: null,
        end_s: null,
        embedding: new Uint8Array(),
      },
      {
        segment_id: 1,
        session_id: "a",
        kind: "transcript",
        seq: 0,
        text: "lex",
        char_start: 0,
        char_end: 3,
        start_s: null,
        end_s: null,
        embedding: new Uint8Array(),
      },
    ];
    const fused = reciprocalRankFusion(lexical, semantic);
    expect(fused[0]!.segment_id).toBe(1);
    expect(fused[0]!.matched_by).toBe("lexical+semantic");
  });

  test("content hash changes with content", () => {
    const left = contentHash(entry("s1", { transcript: "a" }));
    const right = contentHash(entry("s1", { transcript: "b" }));
    expect(left).not.toBe(right);
  });
});

describe("hybrid index", () => {
  test("builds and queries lexical, semantic, and scoped results", async () => {
    const root = join(tempRoot(), "knowledge-base");
    const embedder = new FakeEmbedder();
    knowledgeBase.write(
      root,
      entry("anchor-session", {
        summary: "We discussed anchoring the strap to the I-beam.",
        transcript:
          "We discussed anchoring the strap to the I-beam with a washer.",
      }),
    );
    knowledgeBase.write(
      root,
      entry("rebar-session", {
        startedAt: "2026-11-29T12:00:00",
        summary: "The rebar finder costs PHP 6,000.",
        transcript:
          "The rebar finder costs PHP 6,000. We hit rebar in the slab.",
      }),
    );

    const index = new Index(join(tempRoot(), "kb.sqlite"));
    const stats = await index.build(root, { embedder });
    expect(stats.sessions).toBe(2);
    expect(Number(stats.chunks)).toBeGreaterThanOrEqual(2);
    expect(stats.embedded_chunks).toBe(stats.chunks);

    const exact = await index.search("PHP 6,000", { exact: true });
    const hybrid = await index.search("where did we discuss anchoring?", {
      embedder,
    });
    const lexicalOnly = await index.search("rebar", { lexicalOnly: true });

    expect(exact[0]!.id).toBe("rebar-session");
    expect(exact[0]!.matched_by).toBe("lexical");
    expect(hybrid[0]!.id).toBe("anchor-session");
    expect(hybrid[0]!.matched_by).toContain("semantic");
    expect(lexicalOnly[0]!.id).toBe("rebar-session");

    const neural = await index.neural();
    expect(new Set(neural.nodes.map((node) => node.id))).toEqual(
      new Set(["anchor-session", "rebar-session"]),
    );
    expect(neural.clusters.length).toBeGreaterThan(0);
    for (const node of neural.nodes) expect(typeof node.cluster).toBe("number");
    for (const link of neural.links) expect(link.source).not.toBe(link.target);

    const scoped = await index.neural({
      startDate: "2026-11-29",
      endDate: "2026-11-29",
    });
    expect(scoped.nodes.map((node) => node.id)).toEqual(["rebar-session"]);
    const scopedExact = await index.search("rebar", {
      exact: true,
      startDate: "2026-11-29",
      endDate: "2026-11-29",
    });
    expect(new Set(scopedExact.map((row) => row.id))).toEqual(
      new Set(["rebar-session"]),
    );
  });

  test("incremental rebuild updates changed sessions and prunes deleted ones", async () => {
    const root = join(tempRoot(), "knowledge-base");
    const embedder = new FakeEmbedder();
    const path = knowledgeBase.write(
      root,
      entry("session-1", {
        summary: "Old topic.",
        transcript: "We discussed the old topic.",
      }),
    );
    const index = new Index(join(tempRoot(), "kb.sqlite"));
    await index.build(root, { embedder });

    knowledgeBase.write(
      root,
      entry("session-1", {
        summary: "Holiday memories.",
        transcript: "The cat slept during the holiday.",
      }),
      true,
    );
    const updated = await index.build(root, { embedder });
    expect(updated.updated_sessions).toBe(1);
    const rows = await index.search("holiday", { exact: true });
    expect(rows[0]!.id).toBe("session-1");

    rmSync(path);
    const removed = await index.build(root, { embedder });
    expect(removed.removed_sessions).toBe(1);
    expect(await index.search("holiday", { exact: true })).toEqual([]);
  });
});

describe("answer composition", () => {
  function hit(overrides: Partial<SearchHit>): SearchHit {
    return {
      id: "s1",
      path: null,
      device: null,
      started_at: "2026-11-28T07:11:47",
      duration_s: 10,
      kind: "transcript",
      seq: 0,
      segment_id: 1,
      start_s: null,
      end_s: null,
      snippet: "",
      text: "Another conversation.",
      score: 1,
      matched_by: "lexical",
      ...overrides,
    };
  }

  test("chooses the relevant sentence", () => {
    const rows = [
      hit({
        text:
          "- Cost/effort: 50 m of I-beam and 200 bolts.\n" +
          "- Conclusion: anchoring prefab steel to concrete is hard; " +
          "use the existing bottom-floor column.",
      }),
      hit({ id: "s2", text: "Another conversation." }),
    ];
    const answer = composeAnswer(
      "where did we discuss anchoring prefab steel?",
      rows,
    );
    expect(answer).toContain("existing bottom-floor column");
    expect(answer).not.toContain("Cost/effort");
    expect(answer).toContain("1 other conversation");
  });

  test("exact mode prefers the phrase", () => {
    const rows = [
      hit({ text: "The rebar finder costs PHP 6,000. Other text." }),
    ];
    const answer = composeAnswer("PHP 6,000", rows, true);
    expect(answer).toContain("PHP 6,000");
    expect(answer.startsWith("I found the exact term")).toBe(true);
  });
});
