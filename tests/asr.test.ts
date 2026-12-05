import { chmodSync } from "node:fs";

import { describe, expect, test } from "bun:test";

import { encodeWav } from "../src/audio.ts";
import { CohereTranscriber } from "../src/asr.ts";

/**
 * The JSONL contract of `transcribe-cli --batch --batch-jsonl`: one row per
 * utterance, preceded by a header object that carries no `file`.
 */
const HEADER = '{"type":"batch_header","load_ms":1.0}';

function fakeCli(rows: string, exitCode = 0): string {
  const path = `/tmp/repartee-fake-cli-${Math.random().toString(16).slice(2)}.sh`;
  Bun.write(
    path,
    `#!/bin/sh\nprintf '%s\\n' '${HEADER}'\ncat <<'ROWS'\n${rows}\nROWS\nexit ${exitCode}\n`,
  );
  chmodSync(path, 0o755);
  return path;
}

const MODEL = "/workspaces/repartee/models/cohere-transcribe-03-2026-Q8_0.gguf";

describe("asr", () => {
  test("reports availability from the binary and model paths", () => {
    expect(
      new CohereTranscriber({ binary: "/bin/sh", model: MODEL }).available(),
    ).toBe(true);
    expect(
      new CohereTranscriber({
        binary: "/nonexistent/transcribe-cli",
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
    const cli = fakeCli(
      [
        '{"file":"/tmp/asr/0000.wav","text":"First part."}',
        '{"file":"/tmp/asr/0001.wav","text":"Second part."}',
        '{"file":"/tmp/asr/0002.wav","text":"Third part."}',
      ].join("\n"),
    );
    const asr = new CohereTranscriber({
      binary: cli,
      model: MODEL,
      chunkSeconds: 1,
    });
    // 2.5 s of silence at 16 kHz: three chunks at a 1 s limit.
    await Bun.write(
      "/tmp/repartee-asr-fixture.wav",
      encodeWav(new Float32Array(40_000)),
    );
    const transcript = await asr.transcribe("/tmp/repartee-asr-fixture.wav");
    expect(transcript.text).toBe("First part. Second part. Third part.");
    expect(transcript.chunks.length).toBe(3);
    expect(transcript.model).toBe(MODEL);
  });

  test("fails the job when the repetition guard truncates a chunk", async () => {
    const cli = fakeCli(
      '{"file":"/tmp/asr/0000.wav","text":"I am doing this. I am doing this.",' +
        '"error":"output repetition: decode stopped when the output began repeating itself"}',
    );
    const asr = new CohereTranscriber({
      binary: cli,
      model: MODEL,
      chunkSeconds: 60,
    });
    await Bun.write(
      "/tmp/repartee-asr-fixture.wav",
      encodeWav(new Float32Array(16_000)),
    );
    await expect(
      asr.transcribe("/tmp/repartee-asr-fixture.wav"),
    ).rejects.toThrow(/repetition guard/);
  });

  test("fails the job on any other per-chunk error", async () => {
    const cli = fakeCli('{"file":"/tmp/asr/0000.wav","text":"","error":"wav: bad header"}');
    const asr = new CohereTranscriber({
      binary: cli,
      model: MODEL,
      chunkSeconds: 60,
    });
    await Bun.write(
      "/tmp/repartee-asr-fixture.wav",
      encodeWav(new Float32Array(16_000)),
    );
    await expect(asr.transcribe("/tmp/repartee-asr-fixture.wav")).rejects.toThrow(
      /bad header/,
    );
  });
});
