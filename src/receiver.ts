import {
  closeSync,
  existsSync,
  ftruncateSync,
  fsyncSync,
  mkdirSync,
  openSync,
  writeFileSync,
  writeSync,
} from "node:fs";
import { join } from "node:path";
import { SerialPort } from "bun-serial";

import { logger } from "./log.ts";

const log = logger("receiver");

export const MAGIC = 0x43455243;
export const VERSION = 1;
export const HDR_SIZE = 12;
export const START_SIZE = 48;
export const END_SIZE = 16;
export const ACK_SIZE = 8;
export const TYPE_START = 1;
export const TYPE_AUDIO = 2;
export const TYPE_END = 3;
/**
 * Host-to-device readiness beacon. The firmware only opens a session while one
 * of these arrived within HOST_READY_TIMEOUT_MS (2 s), so a receiver that never
 * sends PING records nothing at all. That is deliberate: it keeps audio from
 * piling up in the device's 4 MB PSRAM queue with nowhere to go.
 */
export const TYPE_PING = 0x80;
export const PING_SIZE = 8;
export const TYPE_ACK = 0x81;
export const FINAL_ACK_FLAG = 0x0001;
export const MAX_AUDIO_BYTES = 6400;

const RETRY_OPEN_SECONDS = 1;
const FINALIZE_IDLE_SECONDS = 300;
const CLEANUP_INTERVAL_SECONDS = 60;
/**
 * How often to announce readiness. The firmware's window is 2 s, so 500 ms
 * leaves room for a missed write without spamming the device's 512-byte RX
 * buffer.
 */
const PING_INTERVAL_MS = 500;
const DEVICE_RE = /[^A-Za-z0-9]/g;

export interface RecordHeader {
  typ: number;
  flags: number;
  length: number;
}

export interface ParsedStart {
  sessionId: number;
  firstSample: number;
  rate: number;
  channels: number;
  bits: number;
  startUnixMs: bigint;
  deviceUptimeMs: bigint;
  deviceId: string;
}

export function header(typ: number, flags: number, length: number): Uint8Array {
  const buffer = new Uint8Array(HDR_SIZE);
  const view = new DataView(buffer.buffer);
  view.setUint32(0, MAGIC, true);
  view.setUint8(4, VERSION);
  view.setUint8(5, typ);
  view.setUint16(6, flags, true);
  view.setUint32(8, length, true);
  return buffer;
}

export function encodeStart(start: ParsedStart): Uint8Array {
  const payload = new Uint8Array(START_SIZE);
  const view = new DataView(payload.buffer);
  view.setUint32(0, start.sessionId, true);
  view.setUint32(4, start.firstSample, true);
  view.setUint32(8, start.rate, true);
  view.setUint16(12, start.channels, true);
  view.setUint16(14, start.bits, true);
  view.setBigUint64(16, start.startUnixMs, true);
  view.setBigUint64(24, start.deviceUptimeMs, true);
  const id = new TextEncoder().encode(start.deviceId);
  payload.set(id.subarray(0, 16), 32);
  const out = new Uint8Array(HDR_SIZE + START_SIZE);
  out.set(header(TYPE_START, 0, START_SIZE));
  out.set(payload, HDR_SIZE);
  return out;
}

export function encodeEnd(
  sessionId: number,
  totalSamples: number,
  reason: number,
): Uint8Array {
  const payload = new Uint8Array(END_SIZE);
  const view = new DataView(payload.buffer);
  view.setUint32(0, sessionId, true);
  view.setUint32(4, totalSamples, true);
  view.setUint8(8, reason);
  const out = new Uint8Array(HDR_SIZE + END_SIZE);
  out.set(header(TYPE_END, 0, END_SIZE));
  out.set(payload, HDR_SIZE);
  return out;
}

export function encodeAck(
  sessionId: number,
  ackedSamples: number,
  final = false,
): Uint8Array {
  const out = new Uint8Array(HDR_SIZE + ACK_SIZE);
  out.set(header(TYPE_ACK, final ? FINAL_ACK_FLAG : 0, ACK_SIZE));
  const view = new DataView(out.buffer);
  view.setUint32(HDR_SIZE, sessionId, true);
  view.setUint32(HDR_SIZE + 4, ackedSamples, true);
  return out;
}

export function encodePing(): Uint8Array {
  const out = new Uint8Array(HDR_SIZE + PING_SIZE);
  out.set(header(TYPE_PING, 0, PING_SIZE));
  // The firmware ignores the payload; it only needs the record to arrive.
  return out;
}

export function parseStart(payload: Uint8Array): ParsedStart {
  const view = new DataView(
    payload.buffer,
    payload.byteOffset,
    payload.byteLength,
  );
  const rawId = payload.subarray(32, 48);
  let end = rawId.length;
  for (let i = 0; i < rawId.length; i += 1) {
    if (rawId[i] === 0) {
      end = i;
      break;
    }
  }
  return {
    sessionId: view.getUint32(0, true),
    firstSample: view.getUint32(4, true),
    rate: view.getUint32(8, true),
    channels: view.getUint16(12, true),
    bits: view.getUint16(14, true),
    startUnixMs: view.getBigUint64(16, true),
    deviceUptimeMs: view.getBigUint64(24, true),
    deviceId:
      new TextDecoder().decode(rawId.subarray(0, end)) || "unknown",
  };
}

export function plausible(typ: number, length: number): boolean {
  if (typ === TYPE_START) return length === START_SIZE;
  if (typ === TYPE_END) return length === END_SIZE;
  if (typ === TYPE_ACK) return length === ACK_SIZE;
  return (
    typ === TYPE_AUDIO && length > 0 && length <= MAX_AUDIO_BYTES && length % 2 === 0
  );
}

function findMagic(buffer: Uint8Array): number {
  for (let i = 0; i + 3 < buffer.length; i += 1) {
    if (
      buffer[i] === 0x43 &&
      buffer[i + 1] === 0x52 &&
      buffer[i + 2] === 0x45 &&
      buffer[i + 3] === 0x43
    ) {
      return i;
    }
  }
  return -1;
}

/** Incremental CREC framer with resync over interleaved ESP-IDF log text. */
export class RecordFramer {
  private buffer = new Uint8Array(0);

  push(chunk: Uint8Array): void {
    if (!chunk.length) return;
    const next = new Uint8Array(this.buffer.length + chunk.length);
    next.set(this.buffer);
    next.set(chunk, this.buffer.length);
    this.buffer = next;
  }

  reset(): void {
    this.buffer = new Uint8Array(0);
  }

  nextRecord(): { typ: number; flags: number; payload: Uint8Array } | null {
    for (;;) {
      if (this.buffer.length < HDR_SIZE) return null;
      const index = findMagic(this.buffer);
      if (index < 0) {
        this.buffer = this.buffer.subarray(
          Math.max(0, this.buffer.length - 3),
        );
        return null;
      }
      if (index > 0) {
        log.debug(`skipping ${index} non-protocol bytes`);
        this.buffer = this.buffer.subarray(index);
        if (this.buffer.length < HDR_SIZE) return null;
      }
      const view = new DataView(
        this.buffer.buffer,
        this.buffer.byteOffset,
        this.buffer.byteLength,
      );
      const version = view.getUint8(4);
      const typ = view.getUint8(5);
      const flags = view.getUint16(6, true);
      const length = view.getUint32(8, true);
      if (version !== VERSION || !plausible(typ, length)) {
        this.buffer = this.buffer.subarray(1);
        continue;
      }
      if (this.buffer.length < HDR_SIZE + length) return null;
      const payload = this.buffer.slice(HDR_SIZE, HDR_SIZE + length);
      this.buffer = this.buffer.subarray(HDR_SIZE + length);
      return { typ, flags, payload };
    }
  }
}

export function wavHeader(
  rate: number,
  channels: number,
  bits: number,
  dataBytes: number,
): Uint8Array {
  const blockAlign = (channels * bits) / 8;
  const buffer = new ArrayBuffer(44);
  const view = new DataView(buffer);
  const write = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i += 1) {
      view.setUint8(offset + i, value.charCodeAt(i));
    }
  };
  write(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  write(8, "WAVE");
  write(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, channels, true);
  view.setUint32(24, rate, true);
  view.setUint32(28, rate * blockAlign, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bits, true);
  write(36, "data");
  view.setUint32(40, dataBytes, true);
  return new Uint8Array(buffer);
}

let lastStamp: Date | null = null;

export function resetRecordingClock(): void {
  lastStamp = null;
}

export function recordingPath(
  outDir: string,
  device: string,
  now = new Date(),
): string {
  let stamp = new Date(now.getTime());
  if (lastStamp && stamp <= lastStamp) {
    stamp = new Date(lastStamp.getTime() + 1000);
  }
  stamp.setMilliseconds(0);
  for (;;) {
    lastStamp = stamp;
    const pad = (value: number) => String(value).padStart(2, "0");
    const day =
      `${stamp.getFullYear()}-${pad(stamp.getMonth() + 1)}-${pad(stamp.getDate())}`;
    const date =
      `${stamp.getFullYear()}${pad(stamp.getMonth() + 1)}${pad(stamp.getDate())}-` +
      `${pad(stamp.getHours())}${pad(stamp.getMinutes())}${pad(stamp.getSeconds())}`;
    const slug = device.replace(DEVICE_RE, "") || "device";
    const directory = join(outDir, day);
    mkdirSync(directory, { recursive: true });
    const path = join(directory, `${date}-${slug}.wav`);
    if (!existsSync(path)) return path;
    stamp = new Date(stamp.getTime() + 1000);
  }
}

interface Session {
  key: string;
  sessionId: number;
  path: string;
  fd: number;
  rate: number;
  channels: number;
  bits: number;
  received: number;
  lastActivity: number;
  lastReport: number;
  active: boolean;
  finalized: boolean;
}

export interface WritableLink {
  readonly label: string;
  write(data: Uint8Array): Promise<void>;
  close(): Promise<void> | void;
}

export class IngestServer {
  readonly outDir: string;
  readonly sessions = new Map<string, Session>();
  private current: Session | null = null;
  private ackChain: Promise<void> = Promise.resolve();
  private cleanupTimer: ReturnType<typeof setInterval> | null = null;
  private closed = false;

  constructor(outDir: string) {
    this.outDir = outDir;
    mkdirSync(outDir, { recursive: true });
  }

  startCleanup(): void {
    if (this.cleanupTimer) return;
    this.cleanupTimer = setInterval(() => {
      const now = performance.now();
      for (const session of this.sessions.values()) {
        if (
          !session.finalized &&
          !session.active &&
          now - session.lastActivity > FINALIZE_IDLE_SECONDS * 1000
        ) {
          this.finalize(session);
        }
      }
    }, CLEANUP_INTERVAL_SECONDS * 1000);
  }

  async stop(): Promise<void> {
    this.closed = true;
    clearInterval(this.cleanupTimer ?? undefined);
    this.cleanupTimer = null;
    for (const session of this.sessions.values()) {
      if (!session.finalized) this.finalize(session);
    }
    await this.ackChain.catch(() => {});
  }

  onLinkClose(): void {
    if (this.current && !this.current.finalized) {
      this.current.active = false;
      this.current.lastActivity = performance.now();
    }
    this.current = null;
  }

  handleBytes(link: WritableLink, framer: RecordFramer, chunk: Uint8Array): void {
    framer.push(chunk);
    for (;;) {
      const record = framer.nextRecord();
      if (!record) return;
      void this.handleRecord(link, record.typ, record.flags, record.payload).catch(
        (error) => log.error("record handler failed", error),
      );
    }
  }

  private async sendAck(
    link: WritableLink,
    sessionId: number,
    samples: number,
    final = false,
  ): Promise<void> {
    const frame = encodeAck(sessionId, samples, final);
    this.ackChain = this.ackChain
      .then(() => link.write(frame))
      .catch((error) => log.warn(`ACK write failed: ${String(error)}`));
  }

  private writeHeader(session: Session): void {
    const dataBytes = session.received * (session.channels * session.bits) / 8;
    writeSync(
      session.fd,
      wavHeader(session.rate, session.channels, session.bits, dataBytes),
      0,
      44,
      0,
    );
  }

  private finalize(session: Session): void {
    if (session.finalized) return;
    try {
      this.writeHeader(session);
      fsyncSync(session.fd);
      closeSync(session.fd);
      writeFileSync(`${session.path}.done`, `${Date.now() / 1000}\n`, "utf8");
      log.info(
        `finalized ${session.path} ` +
          `(${(session.received / session.rate).toFixed(2)} s, ${session.received} samples)`,
      );
    } catch (error) {
      log.error(`finalize ${session.path} failed`, error);
    }
    session.active = false;
    session.finalized = true;
    if (this.current === session) this.current = null;
  }

  async flushAcks(): Promise<void> {
    await this.ackChain;
  }

  async handleRecord(
    link: WritableLink,
    typ: number,
    flags: number,
    payload: Uint8Array,
  ): Promise<void> {
    if (this.closed) return;
    if (typ === TYPE_START) {
      if (payload.length !== START_SIZE) {
        log.error(`bad START length ${payload.length}`);
        return;
      }
      const start = parseStart(payload);
      const key = `${start.deviceId}\0${start.sessionId}`;
      if (
        this.current &&
        this.current.key !== key &&
        this.current.active &&
        !this.current.finalized
      ) {
        this.finalize(this.current);
      }
      log.info(
        `START ${start.deviceId} session=${start.sessionId.toString(16)} ` +
          `first=${start.firstSample} rate=${start.rate} ch=${start.channels} ` +
          `bits=${start.bits} uptime=${start.deviceUptimeMs}`,
      );

      const existing = this.sessions.get(key);
      if (existing?.finalized) {
        await this.sendAck(link, start.sessionId, existing.received, true);
        this.current = null;
        return;
      }
      if (existing?.active) {
        if (start.firstSample > existing.received) {
          log.error(
            `reject duplicate START gap for ${key}: first=${start.firstSample} received=${existing.received}`,
          );
          return;
        }
        if (start.firstSample < existing.received) {
          const offset = 44 + start.firstSample * (existing.channels * existing.bits) / 8;
          ftruncateSync(existing.fd, offset);
          existing.received = start.firstSample;
        }
        existing.active = true;
        existing.lastActivity = performance.now();
        this.current = existing;
        await this.sendAck(link, start.sessionId, existing.received);
        return;
      }
      if (existing) {
        if (start.firstSample > existing.received) {
          log.error(
            `reject START resume gap for ${key}: first=${start.firstSample} received=${existing.received}`,
          );
          return;
        }
        const offset = 44 + start.firstSample * (existing.channels * existing.bits) / 8;
        ftruncateSync(existing.fd, offset);
        existing.received = start.firstSample;
        existing.active = true;
        existing.lastActivity = performance.now();
        this.current = existing;
        await this.sendAck(link, start.sessionId, existing.received);
        return;
      }

      if (start.firstSample !== 0) {
        log.error(
          `reject START gap for new session ${key}: first=${start.firstSample}`,
        );
        return;
      }
      const path = recordingPath(this.outDir, start.deviceId);
      const fd = openSync(path, "w+");
      writeSync(
        fd,
        wavHeader(start.rate, start.channels, start.bits, 0),
        0,
        44,
        0,
      );
      const session: Session = {
        key,
        sessionId: start.sessionId,
        path,
        fd,
        rate: start.rate,
        channels: start.channels,
        bits: start.bits,
        received: 0,
        lastActivity: performance.now(),
        lastReport: 0,
        active: true,
        finalized: false,
      };
      this.sessions.set(key, session);
      this.current = session;
      log.info(`new recording ${path}`);
      await this.sendAck(link, start.sessionId, 0);
      return;
    }

    if (typ === TYPE_AUDIO) {
      const session = this.current;
      if (!session || session.finalized) {
        log.warn(`AUDIO without active session from ${link.label}`);
        return;
      }
      if (!session.active) {
        log.error(`AUDIO for inactive session ${session.key}`);
        return;
      }
      if (payload.length % ((session.channels * session.bits) / 8) !== 0) {
        log.warn(`AUDIO payload not sample-aligned: ${payload.length} bytes`);
      }
      const offset = 44 + session.received * ((session.channels * session.bits) / 8);
      writeSync(session.fd, payload, 0, payload.length, offset);
      session.received += Math.floor(payload.length / ((session.channels * session.bits) / 8));
      const now = performance.now();
      session.lastActivity = now;
      if (now - session.lastReport >= 5000) {
        session.lastReport = now;
        this.writeHeader(session);
        log.info(
          `recording ${session.path}: ${(session.received / session.rate).toFixed(1)} s, ${session.received} samples`,
        );
      }
      await this.sendAck(link, session.sessionId, session.received);
      return;
    }

    if (typ === TYPE_END) {
      if (payload.length !== END_SIZE) {
        log.error(`bad END length ${payload.length}`);
        return;
      }
      const view = new DataView(
        payload.buffer,
        payload.byteOffset,
        payload.byteLength,
      );
      const sessionId = view.getUint32(0, true);
      const totalSamples = view.getUint32(4, true);
      const reason = view.getUint8(8);
      log.info(
        `END session=${sessionId.toString(16)} total=${totalSamples} reason=${reason}`,
      );
      let session = this.current?.sessionId === sessionId ? this.current : null;
      if (!session) {
        for (const candidate of this.sessions.values()) {
          if (candidate.sessionId === sessionId) {
            session = candidate;
            break;
          }
        }
      }
      if (!session) {
        log.error(`END for unknown session ${sessionId.toString(16)}`);
        return;
      }
      if (session.finalized) {
        await this.sendAck(link, sessionId, session.received, true);
        return;
      }
      if (session.received !== totalSamples) {
        log.warn(
          `END total ${totalSamples} disagrees with received ${session.received}`,
        );
      }
      this.finalize(session);
      await this.sendAck(link, sessionId, session.received, true);
      return;
    }

    log.warn(`unsupported record type 0x${typ.toString(16)}`);
  }
}

class BunSerialLink implements WritableLink {
  readonly label: string;
  private readonly port: SerialPort;

  constructor(port: SerialPort, label: string) {
    this.port = port;
    this.label = label;
  }

  write(data: Uint8Array): Promise<void> {
    return this.port.write(data);
  }

  async close(): Promise<void> {
    await this.port.close().catch(() => {});
  }
}

/** Record every session the device sends, reconnecting until stopped. */
export async function runSerial(
  serialPath: string,
  outDir: string,
): Promise<void> {
  const server = new IngestServer(outDir);
  server.startCleanup();
  let stopping = false;
  let activePort: SerialPort | null = null;

  const stop = () => {
    stopping = true;
    void activePort?.close().catch(() => {});
  };
  process.once("SIGINT", stop);
  process.once("SIGTERM", stop);

  log.info(`serial: reading ${serialPath}, writing to ${outDir}`);
  try {
    while (!stopping) {
      const port = new SerialPort({
        path: serialPath,
        baudRate: 115_200,
        autoOpen: false,
        hupcl: false,
        lock: true,
        onListenerError: (error) => log.error("serial listener failed", error),
      });
      activePort = port;
      const link = new BunSerialLink(port, serialPath);
      const framer = new RecordFramer();
      let opened = false;
      const { promise: closed, resolve: closedResolve } =
        Promise.withResolvers<void>();

      port.on("data", (chunk) => server.handleBytes(link, framer, chunk));
      port.on("error", (error) => {
        log.warn(`serial: ${error.message}`);
        if (opened) void port.close().catch(() => {});
        closedResolve();
      });
      port.on("close", () => {
        if (opened) log.warn(`serial: ${serialPath} closed; reopening`);
        server.onLinkClose();
        closedResolve();
      });

      try {
        await port.open();
        opened = true;
        log.info(`serial: ${serialPath} open`);
      } catch (error) {
        log.warn(
          `serial: open ${serialPath} failed: ${
            error instanceof Error ? error.message : String(error)
          }`,
        );
        port.removeAllListeners();
        await port.close().catch(() => {});
        activePort = null;
        await Bun.sleep(RETRY_OPEN_SECONDS * 1000);
        continue;
      }

      // Announce readiness for as long as this link is up. Without it the
      // firmware's gate never opens and no session is ever recorded.
      const beacon = setInterval(() => {
        void link.write(encodePing()).catch((error) => {
          log.debug(`serial: ping failed: ${String(error)}`);
        });
      }, PING_INTERVAL_MS);

      await closed;
      clearInterval(beacon);
      server.onLinkClose();
      await port.close().catch(() => {});
      activePort = null;
      if (!stopping) await Bun.sleep(RETRY_OPEN_SECONDS * 1000);
    }
  } finally {
    process.removeListener("SIGINT", stop);
    process.removeListener("SIGTERM", stop);
    await server.stop();
  }
}
