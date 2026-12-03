import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, test } from "bun:test";

import * as knowledgeBase from "../src/knowledge-base.ts";
import type { Entry } from "../src/types.ts";

const roots: string[] = [];

function tempRoot(): string {
  const root = mkdtempSync(join(tmpdir(), "repartee-kb-"));
  roots.push(root);
  return root;
}

afterEach(() => {
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

function entry(overrides: Partial<Entry> = {}): Entry {
  return {
    id: "20261128-120000-rep01",
    device: "rep01",
    startedAt: "2026-11-28T12:00:00",
    endedAt: "2026-11-28T12:00:12",
    durationS: 12.5,
    language: "English",
    model: "fake",
    audio: "data/recordings/20261128-120000-rep01.wav",
    audioBytes: 1234,
    status: "summarized",
    createdAt: "2026-11-28T12:00:13",
    summary: "Visa paperwork.",
    transcript: "We discussed the visa paperwork.",
    ...overrides,
  };
}

describe("knowledge base", () => {
  test("write and read round trip", () => {
    const root = tempRoot();
    const path = knowledgeBase.write(root, entry());
    const read = knowledgeBase.read(path);
    expect(path).toBe(join(root, "2026-11-28", "20261128-120000-rep01.md"));
    expect(read.id).toBe("20261128-120000-rep01");
    expect(read.summary).toBe("Visa paperwork.");
    expect(read.transcript).toBe("We discussed the visa paperwork.");
    expect(read.audio).toBe("data/recordings/20261128-120000-rep01.wav");
  });

  test("keeps an existing file unless forced", () => {
    const root = tempRoot();
    knowledgeBase.write(root, entry({ summary: "Old summary." }));
    knowledgeBase.write(root, entry({ summary: "New summary." }));
    const kept = knowledgeBase.read(
      knowledgeBase.find(root, "20261128-120000-rep01")!,
    );
    knowledgeBase.write(root, entry({ summary: "New summary." }), true);
    const replaced = knowledgeBase.read(
      knowledgeBase.find(root, "20261128-120000-rep01")!,
    );
    expect(kept.summary).toBe("Old summary.");
    expect(replaced.summary).toBe("New summary.");
  });

  test("searches summaries and transcripts case-insensitively", () => {
    const root = tempRoot();
    knowledgeBase.write(root, entry());
    knowledgeBase.write(
      root,
      entry({
        id: "20261129-090000-rep01",
        startedAt: "2026-11-29T09:00:00",
        summary: "Holiday memories.",
        transcript: "The cat slept.",
      }),
    );
    const byTranscript = knowledgeBase.search(root, "VISA");
    const bySummary = knowledgeBase.search(root, "holiday");
    expect(byTranscript.map((row) => row.id)).toEqual([
      "20261128-120000-rep01",
    ]);
    expect(byTranscript[0]!.snippet?.toLowerCase()).toContain("visa");
    expect(bySummary.map((row) => row.id)).toEqual(["20261129-090000-rep01"]);
  });

  test("recent orders by start time and respects the limit", () => {
    const root = tempRoot();
    knowledgeBase.write(root, entry());
    knowledgeBase.write(
      root,
      entry({
        id: "20261129-090000-rep01",
        startedAt: "2026-11-29T09:00:00",
      }),
    );
    expect(knowledgeBase.recent(root, 1).map((row) => row.id)).toEqual([
      "20261129-090000-rep01",
    ]);
  });

  test("get returns the transcript and rejects duplicate ids", () => {
    const root = tempRoot();
    knowledgeBase.write(root, entry());
    expect(
      knowledgeBase.get(root, "20261128-120000-rep01")?.transcript,
    ).toBe("We discussed the visa paperwork.");
    expect(knowledgeBase.get(root, "missing")).toBeNull();
    expect(knowledgeBase.count(root)).toBe(1);

    const other = join(root, "2026-11-29", "20261128-120000-rep01.md");
    knowledgeBase.writeRaw(other, "not read");
    expect(() => knowledgeBase.find(root, "20261128-120000-rep01")).toThrow(
      "duplicate conversation id",
    );
  });
});
