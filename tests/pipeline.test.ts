import {
  mkdirSync,
  mkdtempSync,
  readFileSync,
  rmSync,
  writeFileSync,
} from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { afterEach, describe, expect, test } from "bun:test";

import * as knowledgeBase from "../src/knowledge-base.ts";
import {
  donePath,
  errorPath,
  parseFilename,
  processReady,
  processRecording,
  type Transcriber,
} from "../src/worker.ts";
import type { Transcript } from "../src/types.ts";

const roots: string[] = [];

function tempRoot(): string {
  const root = mkdtempSync(join(tmpdir(), "repartee-pipeline-"));
  roots.push(root);
  // The transcript store is process-global, so each test needs its own or a
  // transcript written by one test makes the next one skip transcription.
  process.env.REPARTEE_TRANSCRIPTS = join(root, "transcripts");
  return root;
}

afterEach(() => {
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
  delete process.env.REPARTEE_TRANSCRIPTS;
});

class FakeTranscriber implements Transcriber {
  calls = 0;
  summaryCalls = 0;

  constructor(
    readonly text = "We discussed the visa paperwork.",
    readonly summary = "Visa paperwork.",
  ) {}

  async transcribe(): Promise<Transcript> {
    this.calls += 1;
    return {
      text: this.text,
      language: "English",
      durationS: 12.5,
      chunks: [{ startS: 0, endS: 12.5 }],
      words: this.text
        .split(/\s+/)
        .filter(Boolean)
        .map((word, index) => ({
          startS: index * 0.5,
          endS: index * 0.5 + 0.4,
          text: word,
        })),
      model: "fake",
      elapsedS: 0.1,
    };
  }

  async summarize(): Promise<string> {
    this.summaryCalls += 1;
    return this.summary;
  }
}

class FailingSummary extends FakeTranscriber {
  async summarize(): Promise<string> {
    this.summaryCalls += 1;
    throw new Error("summary model unavailable");
  }
}

function recording(root: string, name = "20261128-120000-rep01.wav"): string {
  const path = join(root, name);
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, "not real pcm; the fake transcriber never decodes it");
  return path;
}

describe("pipeline", () => {
  test("parses receiver filenames and falls back for foreign names", () => {
    expect(parseFilename("20261128-120000-rep01.wav")).toEqual({
      device: "rep01",
      startedAt: "2026-11-28T12:00:00",
    });
    expect(parseFilename("conv_d4005da6db98-60s.wav")).toEqual({
      device: "conv_d4005da6db98-60s",
      startedAt: null,
    });
  });

  test("writes one Markdown entry from a done recording", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    writeFileSync(donePath(path), "done\n");
    const fake = new FakeTranscriber();

    const processed = await processReady(
      join(root, "knowledge-base"),
      fake,
      recordings,
    );

    expect(processed).toBe(1);
    const entry = knowledgeBase.get(join(root, "knowledge-base"), "20261128-120000-rep01");
    expect(entry?.device).toBe("rep01");
    expect(entry?.started_at).toBe("2026-11-28T12:00:00");
    expect(entry?.transcript).toBe("We discussed the visa paperwork.");
    expect(entry?.summary).toBe("Visa paperwork.");
    expect(entry?.status).toBe("summarized");
    expect(entry?.audio).toBe(path);
  });

  test("requires a done marker and skips error markers", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    const fake = new FakeTranscriber();
    expect(await processReady(join(root, "kb"), fake, recordings)).toBe(0);
    expect(fake.calls).toBe(0);

    writeFileSync(donePath(path), "done\n");
    writeFileSync(errorPath(path), "boom\n");
    expect(await processReady(join(root, "kb"), fake, recordings)).toBe(0);
    expect(fake.calls).toBe(0);
  });

  test("is idempotent and force rewrites", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    writeFileSync(donePath(path), "done\n");
    const fake = new FakeTranscriber();
    expect(await processReady(join(root, "kb"), fake, recordings)).toBe(1);
    expect(await processReady(join(root, "kb"), fake, recordings)).toBe(0);
    expect(fake.calls).toBe(1);

    writeFileSync(errorPath(path), "old failure\n");
    const stored = await processRecording(path, fake, join(root, "kb"), {
      force: true,
    });
    expect(stored.summary).toBe("Visa paperwork.");
    expect(() => readFileSync(errorPath(path))).toThrow();
  });

  test("quarantines the recording when summarization fails", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    writeFileSync(donePath(path), "done\n");
    await processReady(join(root, "kb"), new FailingSummary(), recordings);
    // A conversation is stored complete or not at all: half an entry that
    // looks finished is the state this pipeline must not produce.
    expect(knowledgeBase.get(join(root, "kb"), "20261128-120000-rep01")).toBeNull();
    expect(() => readFileSync(errorPath(path))).not.toThrow();
  });

  test("flags short transcripts and quarantines empty ones", async () => {
    const root = tempRoot();
    const recordings = join(root, "recordings");
    const path = recording(recordings);
    writeFileSync(donePath(path), "done\n");
    const short = new FakeTranscriber("Thank you.");
    await processReady(join(root, "kb"), short, recordings);
    const entry = knowledgeBase.get(join(root, "kb"), "20261128-120000-rep01");
    expect(entry?.status).toBe("short");
    expect(entry?.summary).toBe("");
    expect(short.summaryCalls).toBe(0);

    const emptyRecordings = join(root, "empty-recordings");
    const other = recording(emptyRecordings, "20261128-120001-rep01.wav");
    writeFileSync(donePath(other), "done\n");
    const empty = new FakeTranscriber("   ");
    const processed = await processReady(join(root, "kb2"), empty, emptyRecordings);
    expect(processed).toBe(0);
    expect(() => readFileSync(errorPath(other))).not.toThrow();
  });
});
