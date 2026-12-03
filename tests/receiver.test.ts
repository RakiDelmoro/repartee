import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, test } from "bun:test";

import { decodeWav } from "../src/audio.ts";
import {
  encodeStart,
  FINAL_ACK_FLAG,
  IngestServer,
  MAGIC,
  RecordFramer,
  recordingPath,
  resetRecordingClock,
  START_SIZE,
  TYPE_AUDIO,
  TYPE_END,
  TYPE_START,
  VERSION,
  type ParsedStart,
  type WritableLink,
} from "../src/receiver.ts";

const roots: string[] = [];

function tempRoot(): string {
  const root = mkdtempSync(join(tmpdir(), "repartee-receiver-"));
  roots.push(root);
  return root;
}

afterEach(() => {
  resetRecordingClock();
  for (const root of roots.splice(0)) rmSync(root, { recursive: true, force: true });
});

class TestLink implements WritableLink {
  label = "test";
  writes: Uint8Array[] = [];

  async write(data: Uint8Array): Promise<void> {
    this.writes.push(data);
  }

  async close(): Promise<void> {}
}

function startPayload(sessionId: number, first = 0): Uint8Array {
  const payload = new Uint8Array(START_SIZE);
  const view = new DataView(payload.buffer);
  view.setUint32(0, sessionId, true);
  view.setUint32(4, first, true);
  view.setUint32(8, 16_000, true);
  view.setUint16(12, 1, true);
  view.setUint16(14, 16, true);
  payload.set(new TextEncoder().encode("TESTDEVICE"), 32);
  return payload;
}

function pcm(samples: number): Uint8Array {
  const bytes = new Uint8Array(samples * 2);
  const view = new DataView(bytes.buffer);
  for (let i = 0; i < samples; i += 1) {
    view.setInt16(i * 2, Math.round(16_000 * Math.sin((2 * Math.PI * 440 * i) / 16_000)), true);
  }
  return bytes;
}

function ackOf(record: Uint8Array): { id: number; samples: number; flags: number } {
  const view = new DataView(record.buffer, record.byteOffset, record.byteLength);
  return {
    id: view.getUint32(12, true),
    samples: view.getUint32(16, true),
    flags: view.getUint16(6, true),
  };
}

describe("recording names", () => {
  test("timestamp and device id are path safe and monotonic", () => {
    resetRecordingClock();
    const root = tempRoot();
    const now = new Date(2026, 10, 5, 14, 30, 12);
    expect(recordingPath(root, "55AA0123BCDE", now)).toBe(
      join(root, "2026-11-05", "20261105-143012-55AA0123BCDE.wav"),
    );
    expect(recordingPath(root, "../room 1", now)).toBe(
      join(root, "2026-11-05", "20261105-143013-room1.wav"),
    );
  });
});

describe("framer", () => {
  test("resyncs past console text and split records", () => {
    const start: ParsedStart = {
      sessionId: 0x51a1,
      firstSample: 0,
      rate: 16_000,
      channels: 1,
      bits: 16,
      startUnixMs: 0n,
      deviceUptimeMs: 0n,
      deviceId: "TESTDEVICE",
    };
    const record = encodeStart(start);
    const framer = new RecordFramer();
    framer.push(new TextEncoder().encode("I (312) app: boot\r\n"));
    framer.push(record.subarray(0, 10));
    expect(framer.nextRecord()).toBeNull();
    framer.push(record.subarray(10));
    const parsed = framer.nextRecord();
    expect(parsed?.typ).toBe(TYPE_START);
    expect(parsed?.payload.length).toBe(START_SIZE);

    framer.push(new TextEncoder().encode("noise"));
    const next = encodeStart(start);
    framer.push(next);
    expect(framer.nextRecord()?.typ).toBe(TYPE_START);
  });
});

function wavFiles(root: string): string[] {
  const files: string[] = [];
  for (const entry of readdirSync(root, { withFileTypes: true })) {
    if (entry.isFile() && entry.name.endsWith(".wav")) {
      files.push(join(root, entry.name));
    } else if (entry.isDirectory()) {
      for (const child of readdirSync(join(root, entry.name), {
        withFileTypes: true,
      })) {
        if (child.isFile() && child.name.endsWith(".wav")) {
          files.push(join(root, entry.name, child.name));
        }
      }
    }
  }
  return files.sort();
}

describe("ingest", () => {
  test("records PCM, ACKs it, and finalizes on END", async () => {
    const out = tempRoot();
    const server = new IngestServer(out);
    const link = new TestLink();
    const sid = 0x51a1;
    const samples = 1600;
    const audio = pcm(samples);

    await server.handleRecord(link, TYPE_START, 0, startPayload(sid));
    await server.flushAcks();
    expect(ackOf(link.writes[0]!)).toEqual({ id: sid, samples: 0, flags: 0 });

    await server.handleRecord(link, TYPE_AUDIO, 0, audio);
    await server.flushAcks();
    expect(ackOf(link.writes[1]!)).toEqual({
      id: sid,
      samples,
      flags: 0,
    });

    const files = wavFiles(out);
    expect(files.length).toBe(1);
    expect(readFileSync(files[0]!).subarray(0, 4).toString()).toBe("RIFF");
    expect(readdirSync(out).some((name) => name.endsWith(".done"))).toBe(false);

    const end = new Uint8Array(16);
    const view = new DataView(end.buffer);
    view.setUint32(0, sid, true);
    view.setUint32(4, samples, true);
    await server.handleRecord(link, TYPE_END, 0, end);
    await server.flushAcks();

    const finalAck = ackOf(link.writes.at(-1)!);
    expect(finalAck).toEqual({
      id: sid,
      samples,
      flags: FINAL_ACK_FLAG,
    });
    const path = files[0]!;
    expect(readFileSync(`${path}.done`).toString()).toContain(".");
    const decoded = decodeWav(new Uint8Array(readFileSync(path)));
    expect(decoded.samples.length).toBe(samples);
    await server.stop();
  });

  test("duplicate START and resume truncate to the acknowledged sample", async () => {
    const out = tempRoot();
    const server = new IngestServer(out);
    const link = new TestLink();
    const sid = 0x51a2;
    const samples = 1600;
    const audio = pcm(samples);

    await server.handleRecord(link, TYPE_START, 0, startPayload(sid));
    await server.handleRecord(link, TYPE_START, 0, startPayload(sid));
    await server.flushAcks();
    const path = wavFiles(out)[0]!;
    expect(ackOf(link.writes.at(-1)!)).toEqual({
      id: sid,
      samples: 0,
      flags: 0,
    });

    await server.handleRecord(link, TYPE_AUDIO, 0, audio);
    await server.flushAcks();
    expect(ackOf(link.writes.at(-1)!)).toEqual({
      id: sid,
      samples,
      flags: 0,
    });

    await server.handleRecord(link, TYPE_START, 0, startPayload(sid, 800));
    await server.flushAcks();
    expect(ackOf(link.writes.at(-1)!)).toEqual({
      id: sid,
      samples: 800,
      flags: 0,
    });
    await server.stop();
    const decoded = decodeWav(new Uint8Array(readFileSync(path)));
    expect(decoded.samples.length).toBe(800);
  });

  test("header has the CREC magic and version", () => {
    const record = encodeStart({
      sessionId: 1,
      firstSample: 0,
      rate: 16_000,
      channels: 1,
      bits: 16,
      startUnixMs: 0n,
      deviceUptimeMs: 0n,
      deviceId: "x",
    });
    const view = new DataView(record.buffer);
    expect(view.getUint32(0, true)).toBe(MAGIC);
    expect(view.getUint8(4)).toBe(VERSION);
  });
});
