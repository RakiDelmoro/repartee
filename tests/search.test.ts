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
  topK,
  type EmbeddingSource,
} from "../src/search.ts";
import { composeAnswer, SearchService } from "../src/api.ts";
import {
  answerBlocks,
  formatAnswerBlocks,
  type AnswerBlock,
  type Answerer,
} from "../src/inference.ts";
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
        semantic_score: 0.9,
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
        semantic_score: 0.8,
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

  test("ingest indexes one new entry without walking the archive", async () => {
    const root = join(tempRoot(), "knowledge-base");
    const embedder = new FakeEmbedder();
    knowledgeBase.write(
      root,
      entry("session-1", {
        summary: "The rebar finder costs PHP 6,000.",
        transcript: "We hit rebar in the slab.",
      }),
    );
    const index = new Index(join(tempRoot(), "kb.sqlite"));
    await index.build(root, { embedder });

    const added = knowledgeBase.write(
      root,
      entry("session-2", {
        startedAt: "2026-11-30T12:00:00",
        summary: "Anchoring the strap to the I-beam.",
        transcript: "We anchored the strap to the I-beam with a washer.",
      }),
    );
    const stats = await index.ingest(added, { embedder });
    expect(stats.session).toBe("session-2");
    expect(stats.embedded_chunks).toBe(stats.chunks);

    // A fresh Index maps the file again, so a server that never saw the append
    // still finds the new conversation.
    const reader = new Index(index.path);
    const semantic = await reader.search("where did we discuss anchoring?", {
      embedder,
    });
    expect(semantic[0]!.id).toBe("session-2");
    expect(semantic[0]!.matched_by).toContain("semantic");
    const scoped = await reader.search("rebar", {
      exact: true,
      startDate: "2026-11-30",
      endDate: "2026-11-30",
    });
    expect(scoped).toEqual([]);
  });

  test("keeps the best scores when more chunks match than the limit", async () => {
    const root = join(tempRoot(), "knowledge-base");
    const embedder = new FakeEmbedder();
    // 60 chunks that all embed identically: more than FTS_LIMIT (50), so the
    // bounded shortlist has to drop some of them.
    for (let i = 0; i < 6; i += 1) {
      knowledgeBase.write(
        root,
        entry(`session-${i}`, {
          summary: "",
          transcript: "The car accident. ".repeat(400),
        }),
      );
    }
    const index = new Index(join(tempRoot(), "kb.sqlite"));
    const stats = await index.build(root, { embedder });
    expect(Number(stats.chunks)).toBeGreaterThan(50);

    const hits = await index.search("car accident", { embedder, limit: 50 });
    expect(hits).toHaveLength(50);
    expect(new Set(hits.map((hit) => hit.id))).toEqual(
      new Set([
        "session-0",
        "session-1",
        "session-2",
        "session-3",
        "session-4",
        "session-5",
      ]),
    );
  });

  test("topK keeps the highest scores in order", () => {
    const scores = Float32Array.from([0.1, 0.9, 0.5, 0.7, 0.3]);
    expect(topK(scores, 3, (index) => index * 10)).toEqual([
      { index: 10, score: expect.any(Number) },
      { index: 30, score: expect.any(Number) },
      { index: 20, score: expect.any(Number) },
    ]);
    expect(topK(scores, 3, (index) => index).map((hit) => hit.index)).toEqual([
      1, 3, 2,
    ]);
    expect(topK(scores, 0, (index) => index)).toEqual([]);
    expect(topK(Float32Array.from([0.2, 0.2]), 5, (index) => index)).toHaveLength(2);
  });

  test("ingest refuses to seed an index that was never built", async () => {
    const root = join(tempRoot(), "knowledge-base");
    const embedder = new FakeEmbedder();
    const path = knowledgeBase.write(
      root,
      entry("session-1", { summary: "Anchoring.", transcript: "We anchored." }),
    );
    const index = new Index(join(tempRoot(), "kb.sqlite"));
    const stats = await index.ingest(path, { embedder });
    expect(stats.skipped).toBe("missing index");
    expect(index.exists()).toBe(false);
  });

  test("re-embeds when the vector file is lost", async () => {
    const root = join(tempRoot(), "knowledge-base");
    const embedder = new FakeEmbedder();
    knowledgeBase.write(
      root,
      entry("session-1", {
        summary: "Anchoring the strap to the I-beam.",
        transcript: "We anchored the strap to the I-beam with a washer.",
      }),
    );
    const index = new Index(join(tempRoot(), "kb.sqlite"));
    await index.build(root, { embedder });
    rmSync(`${index.path}.vectors.f32`);

    const rebuilt = await index.build(root, { embedder });
    expect(rebuilt.embedded_chunks).toBe(rebuilt.chunks);
    const hits = await index.search("where did we discuss anchoring?", {
      embedder,
    });
    expect(hits[0]!.id).toBe("session-1");
    expect(hits[0]!.matched_by).toContain("semantic");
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

describe("answer blocks", () => {
  function hit(overrides: Partial<SearchHit> = {}): SearchHit {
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
      text: "We anchored the strap to the I-beam.",
      score: 1,
      matched_by: "lexical",
      ...overrides,
    };
  }

  test("numbers excerpts in rank order and labels them", () => {
    const blocks = answerBlocks([
      hit({ id: "a" }),
      hit({ id: "b", kind: "summary", started_at: null }),
    ]);
    expect(blocks.map((block) => block.hit.id)).toEqual(["a", "b"]);
    const rendered = formatAnswerBlocks(blocks);
    expect(rendered.startsWith("[1] 2026-11-28 07:11 · transcript")).toBe(true);
    expect(rendered).toContain("[2] summary");
  });

  test("truncates the last excerpt instead of dropping it", () => {
    const blocks = answerBlocks(
      [
        hit({ id: "a", text: "short" }),
        hit({ id: "b", text: "word ".repeat(400) }),
      ],
      120,
    );
    expect(blocks.length).toBe(2);
    expect(blocks[1]!.text.length).toBeLessThan(100);
    expect(blocks[1]!.text.endsWith("word")).toBe(true);
    expect(formatAnswerBlocks(blocks).length).toBeLessThanOrEqual(140);
  });

  test("keeps citations contiguous when an excerpt is empty", () => {
    const blocks = answerBlocks([hit({ id: "a", text: "   " }), hit({ id: "b" })]);
    expect(blocks.map((block) => block.hit.id)).toEqual(["b"]);
    expect(formatAnswerBlocks(blocks).startsWith("[1] ")).toBe(true);
  });
});

describe("ask with a language model", () => {
  class FakeAnswerer implements Answerer {
    calls: Array<{ question: string; blocks: AnswerBlock[] }> = [];

    constructor(private readonly behaviour: () => Promise<string>) {}

    async ask(question: string, blocks: AnswerBlock[]): Promise<string> {
      this.calls.push({ question, blocks });
      return this.behaviour();
    }
  }

  async function service(answerer: Answerer | null): Promise<SearchService> {
    const root = join(tempRoot(), "knowledge-base");
    knowledgeBase.write(
      root,
      entry("anchor-session", {
        summary: "We discussed anchoring the strap to the I-beam.",
        transcript:
          "We discussed anchoring the strap to the I-beam with a washer.",
      }),
    );
    const built = new SearchService({
      indexPath: join(tempRoot(), "kb.sqlite"),
      knowledgeBaseDir: root,
      embedder: null,
      answerer,
    });
    await built.initialize();
    return built;
  }

  test("answers with the model and cites the excerpts it was given", async () => {
    const answerer = new FakeAnswerer(async () => "You used a washer [1].");
    const result = await (await service(answerer)).answer({
      query: "how did we anchor the strap?",
      limit: 5,
    });

    expect(result.mode).toBe("llm");
    expect(result.answer).toBe("You used a washer [1].");
    expect(answerer.calls).toHaveLength(1);
    expect(answerer.calls[0]!.question).toBe("how did we anchor the strap?");
    expect(answerer.calls[0]!.blocks.length).toBeGreaterThan(0);
    // sources are exactly the numbered blocks, so [n] resolves in the UI
    expect(result.sources).toEqual(
      answerer.calls[0]!.blocks.map((block) => block.hit),
    );
    expect(result.sessions).toEqual(["anchor-session"]);
  });

  test("falls back to the template when the model fails", async () => {
    const answerer = new FakeAnswerer(async () => {
      throw new Error("llama-server down");
    });
    const result = await (await service(answerer)).answer({
      query: "how did we anchor the strap?",
    });

    expect(result.mode).toBe("template");
    expect(result.answer).toBe(
      composeAnswer("how did we anchor the strap?", result.sources),
    );
  });

  test("falls back to the template when the model returns nothing", async () => {
    const answerer = new FakeAnswerer(async () => "   ");
    const result = await (await service(answerer)).answer({
      query: "how did we anchor the strap?",
    });

    expect(result.mode).toBe("template");
    expect(result.answer).toContain("strongest match");
  });

  test("exact mode still quotes instead of asking the model", async () => {
    const answerer = new FakeAnswerer(async () => "should not be used");
    const result = await (await service(answerer)).answer({
      query: "washer",
      exact: true,
    });

    expect(result.mode).toBe("template");
    expect(answerer.calls).toHaveLength(0);
    expect(result.answer.startsWith("I found the exact term")).toBe(true);
  });

  test("without an answerer the service still answers from the template", async () => {
    const result = await (await service(null)).answer({
      query: "how did we anchor the strap?",
    });

    expect(result.mode).toBe("template");
    expect(result.sources.length).toBeGreaterThan(0);
  });
});
