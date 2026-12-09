import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, test } from "bun:test";

import * as transcripts from "../src/transcripts.ts";
import type { Transcript } from "../src/types.ts";

const roots: string[] = [];

function tempStore(): string {
  const root = mkdtempSync(join(tmpdir(), "repartee-transcripts-"));
  roots.push(root);
  process.env.REPARTEE_TRANSCRIPTS = join(root, "transcripts");
  return root;
}

afterEach(() => {
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
  delete process.env.REPARTEE_TRANSCRIPTS;
});

function transcript(overrides: Partial<Transcript> = {}): Transcript {
  return {
    text: "We discussed anchoring the I-beam with a washer.",
    language: "English",
    durationS: 12.5,
    chunks: [{ startS: 0, endS: 12.5 }],
    words: [
      { startS: 0, endS: 0.4, text: "We" },
      { startS: 0.4, endS: 0.9, text: "discussed" },
    ],
    model: "fake",
    elapsedS: 0.1,
    ...overrides,
  };
}

function stored(id: string, startedAt: string | null = "2026-12-08T06:25:10") {
  return {
    schema: 1,
    id,
    audio: `data/recordings/${id}.wav`,
    audioBytes: 4096,
    device: "rep01",
    startedAt,
    transcript: transcript(),
  };
}

describe("transcript store", () => {
  test("round-trips a transcript with its word timings", () => {
    tempStore();
    const path = transcripts.write(stored("20261208-062510-rep01"));
    const back = transcripts.read(path);
    expect(back.id).toBe("20261208-062510-rep01");
    expect(back.transcript.words).toHaveLength(2);
    expect(back.transcript.words[1]).toEqual({
      startS: 0.4,
      endS: 0.9,
      text: "discussed",
    });
  });

  test("files under the recording's own day", () => {
    tempStore();
    const path = transcripts.write(stored("a", "2026-12-08T06:25:10"));
    expect(path).toContain(join("transcripts", "2026-12-08", "a.json"));
  });

  test("puts a recording with no date in unknown", () => {
    tempStore();
    const path = transcripts.write(stored("b", null));
    expect(path).toContain(join("transcripts", "unknown", "b.json"));
  });

  test("find locates a transcript across day folders", () => {
    tempStore();
    transcripts.write(stored("c", "2026-11-28T12:00:00"));
    const found = transcripts.find("c");
    expect(found).not.toBeNull();
    expect(found).toContain("2026-11-28");
    expect(transcripts.find("missing")).toBeNull();
  });

  test("refuses a transcript written by another schema", () => {
    tempStore();
    const path = transcripts.write({ ...stored("d"), schema: 99 });
    expect(() => transcripts.read(path)).toThrow(/schema 99/);
  });

  test("exists agrees with find", () => {
    tempStore();
    expect(transcripts.find("e")).toBeNull();
    transcripts.write(stored("e"));
    expect(transcripts.find("e")).not.toBeNull();
  });

  test("idFor strips the extension", () => {
    expect(transcripts.idFor("/tmp/20261208-062510-rep01.wav")).toBe(
      "20261208-062510-rep01",
    );
  });
});
