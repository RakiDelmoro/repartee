import { describe, expect, test } from "bun:test";

import { decodeWav, encodeWav, planChunks } from "../src/audio.ts";

function tone(seconds: number, value: number, rate = 16_000): Float32Array {
  return new Float32Array(Math.round(seconds * rate)).fill(value);
}

function join(...parts: Float32Array[]): Float32Array {
  const out = new Float32Array(parts.reduce((sum, part) => sum + part.length, 0));
  let offset = 0;
  for (const part of parts) {
    out.set(part, offset);
    offset += part.length;
  }
  return out;
}

describe("audio", () => {
  test("WAV encode and decode round trip", () => {
    const samples = Float32Array.from([0, 0.5, -0.5, 0.25]);
    const decoded = decodeWav(encodeWav(samples));
    expect(decoded.sampleRate).toBe(16_000);
    expect(decoded.samples.length).toBe(samples.length);
    for (let i = 0; i < samples.length; i += 1) {
      expect(decoded.samples[i]!).toBeCloseTo(samples[i]!, 3);
    }
  });

  test("splits at a pause before the hard limit", () => {
    const wav = join(
      tone(55, 0.05),
      tone(2, 0),
      tone(53, 0.05),
      tone(2, 0),
      tone(38, 0.05),
    );
    const chunks = planChunks(wav, 16_000, 60);
    expect(chunks.map((chunk) => Math.round(chunk.startS))).toEqual([0, 56, 111]);
    for (const chunk of chunks) {
      expect(chunk.endS - chunk.startS).toBeLessThanOrEqual(60);
    }
    expect(chunks.at(-1)!.endS).toBeCloseTo(wav.length / 16_000);
  });

  test("hard cuts when speech never pauses", () => {
    const chunks = planChunks(tone(150, 0.05), 16_000, 60);
    expect(chunks.map((chunk) => [chunk.startS, chunk.endS])).toEqual([
      [0, 60],
      [60, 120],
      [120, 150],
    ]);
  });

  test("keeps short and empty recordings coherent", () => {
    expect(planChunks(tone(12, 0.05), 16_000, 60)).toEqual([
      { startS: 0, endS: 12 },
    ]);
    expect(planChunks(new Float32Array(0), 16_000, 60)).toEqual([]);
  });
});
