import { chmodSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import { afterEach, describe, expect, test } from "bun:test";

import { encodeWav } from "../src/audio.ts";
import { CohereTranscriber } from "../src/asr.ts";

/**
 * The line protocol of `native/asr-host`: a `ready` event, then one row per
 * utterance per job, then a `done` event.
 */
const HEADER = '{"event":"ready","load_ms":1.0}';
const DONE = '{"event":"done","mel_ms":0,"encode_ms":0,"decode_ms":0}';

const scripts: string[] = [];

afterEach(() => {
  for (const path of scripts.splice(0)) {
    rmSync(path, { force: true });
  }
});

/**
 * A stand-in for the resident host. It reads one job line from stdin, replies
 * with the given rows plus `done`, and keeps reading so a second job in the
 * same process is served without a reload.
 */
function fakeHost(rows: string, options: { exitCode?: number } = {}): string {
  const path = `/tmp/repartee-fake-host-${Math.random().toString(16).slice(2)}.sh`;
  Bun.write(
    path,
    [
      "#!/bin/sh",
      `printf '%s\\n' '${HEADER}'`,
      "while IFS= read -r _job; do",
      "  cat <<'ROWS'",
      rows,
      "ROWS",
      `  printf '%s\\n' '${DONE}'`,
      "done",
      `exit ${options.exitCode ?? 0}`,
      "",
    ].join("\n"),
  );
  chmodSync(path, 0o755);
  scripts.push(path);
  return path;
}

const MODEL =
  "/workspaces/repartee/models/cohere-transcribe-2.0/cohere-transcribe-2.0-Q8_0.gguf";
const roots: string[] = [];

function fixture(seconds: number): string {
  const root = mkdtempSync(join(tmpdir(), "repartee-asr-test-"));
  roots.push(root);
  const path = join(root, "fixture.wav");
  Bun.write(path, encodeWav(new Float32Array(16_000 * seconds)));
  return path;
}

afterEach(() => {
  for (const root of roots.splice(0)) {
    rmSync(root, { recursive: true, force: true });
  }
});

describe("asr", () => {
  test("reports availability from the host binary and model paths", () => {
    expect(
      new CohereTranscriber({ binary: "/bin/sh", model: MODEL }).available(),
    ).toBe(true);
    expect(
      new CohereTranscriber({
        binary: "/nonexistent/repartee-asr-host",
        model: MODEL,
      }).available(),
    ).toBe(false);
  });

  test("refuses to run without the model file", async () => {
    const asr = new CohereTranscriber({
      binary: "/bin/sh",
      model: "/nonexistent/model.gguf",
    });
    await expect(asr.transcribe("/tmp/whatever.wav")).rejects.toThrow(
      /ASR model not found/,
    );
  });

  test("joins chunk transcripts and keeps the chunk plan", async () => {
    const host = fakeHost(
      [
        '{"file":"/tmp/asr/0000.f32","text":"First part.","error":null}',
        '{"file":"/tmp/asr/0001.f32","text":"Second part.","error":null}',
        '{"file":"/tmp/asr/0002.f32","text":"Third part.","error":null}',
      ].join("\n"),
    );
    const asr = new CohereTranscriber({
      binary: host,
      model: MODEL,
      chunkSeconds: 1,
    });
    try {
      // 2.5 s of silence at 16 kHz: three chunks at a 1 s limit.
      const transcript = await asr.transcribe(fixture(2.5));
      expect(transcript.text).toBe("First part. Second part. Third part.");
      expect(transcript.chunks.length).toBe(3);
      expect(transcript.model).toBe(MODEL);
    } finally {
      await asr.close();
    }
  });

  test("serves a second recording without reloading the model", async () => {
    const host = fakeHost('{"file":"/tmp/asr/0000.f32","text":"Again.","error":null}');
    const asr = new CohereTranscriber({
      binary: host,
      model: MODEL,
      chunkSeconds: 60,
    });
    try {
      const first = await asr.transcribe(fixture(1));
      const second = await asr.transcribe(fixture(1));
      expect(first.text).toBe("Again.");
      expect(second.text).toBe("Again.");
    } finally {
      await asr.close();
    }
  });

  test("fails the job when the repetition guard truncates a chunk", async () => {
    const host = fakeHost(
      '{"file":"/tmp/asr/0000.f32","text":"I am doing this. I am doing this.",' +
        '"error":"output repetition: decode stopped when the output began repeating itself"}',
    );
    const asr = new CohereTranscriber({
      binary: host,
      model: MODEL,
      chunkSeconds: 60,
    });
    try {
      await expect(asr.transcribe(fixture(1))).rejects.toThrow(
        /repetition guard/,
      );
    } finally {
      await asr.close();
    }
  });

  test("fails the job when a chunk is truncated at the context budget", async () => {
    const host = fakeHost(
      '{"file":"/tmp/asr/0000.f32","text":"partial",' +
        '"error":"output truncated: decode stopped at the context budget"}',
    );
    const asr = new CohereTranscriber({
      binary: host,
      model: MODEL,
      chunkSeconds: 60,
    });
    try {
      await expect(asr.transcribe(fixture(1))).rejects.toThrow(/truncated/);
    } finally {
      await asr.close();
    }
  });

  test("fails the job on any other per-chunk error", async () => {
    const host = fakeHost(
      '{"file":"/tmp/asr/0000.f32","text":"","error":"wav: bad header"}',
    );
    const asr = new CohereTranscriber({
      binary: host,
      model: MODEL,
      chunkSeconds: 60,
    });
    try {
      await expect(asr.transcribe(fixture(1))).rejects.toThrow(/bad header/);
    } finally {
      await asr.close();
    }
  });
});
