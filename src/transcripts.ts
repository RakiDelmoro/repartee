/**
 * Transcript store: the durable output of speech-to-text.
 *
 * Transcribing is the expensive stage — roughly 2x realtime on CPU for a
 * recording — while summarising and key extraction cost two LLM calls and a
 * few seconds. Keeping the transcript as its own artifact means the cheap
 * stage can be re-run freely: a new summary prompt or key extractor no longer
 * pays for a re-transcription.
 *
 * It also preserves the per-word timings the ASR model reports, which are
 * computed today and then discarded.
 */

import {
  existsSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  renameSync,
  writeFileSync,
} from "node:fs";
import { basename, dirname, join } from "node:path";

import { config } from "./config.ts";
import { logger } from "./log.ts";
import type { Transcript } from "./types.ts";

const log = logger("transcripts");

const SCHEMA_VERSION = 1;

/** A transcript plus what is needed to rebuild an entry without re-listening. */
export interface StoredTranscript {
  schema: number;
  id: string;
  /** Path of the audio this came from, relative to the project when possible. */
  audio: string;
  audioBytes: number;
  device: string;
  startedAt: string | null;
  transcript: Transcript;
}

export function transcriptsDir(): string {
  // Read at call time, not module load: tests point this at a temp directory,
  // and a module-level constant would already hold the real path.
  return process.env.REPARTEE_TRANSCRIPTS ?? join(config.dataDir, "transcripts");
}

/**
 * Where a recording's transcript lives. The day folder mirrors the recording's
 * own date, so the tree stays browsable next to `data/recordings/`.
 */
export function pathFor(id: string, startedAt: string | null): string {
  const day = startedAt?.slice(0, 10);
  const folder = day && /^\d{4}-\d{2}-\d{2}$/.test(day) ? day : "unknown";
  return join(transcriptsDir(), folder, `${id}.json`);
}

export function exists(id: string, startedAt: string | null): boolean {
  return existsSync(pathFor(id, startedAt));
}

/** Every transcript path under the store, oldest folder name first. */
export function find(id: string): string | null {
  const dir = transcriptsDir();
  if (!existsSync(dir)) return null;
  for (const day of readdirSync(dir, { withFileTypes: true })) {
    if (!day.isDirectory()) continue;
    const candidate = join(dir, day.name, `${id}.json`);
    if (existsSync(candidate)) return candidate;
  }
  return null;
}

export function read(path: string): StoredTranscript {
  const text = readFileSync(path, "utf8");
  const parsed: unknown = JSON.parse(text);
  if (
    typeof parsed !== "object" ||
    parsed === null ||
    !("transcript" in parsed)
  ) {
    throw new Error(`${path}: not a transcript`);
  }
  const stored = parsed as StoredTranscript;
  if (stored.schema !== SCHEMA_VERSION) {
    throw new Error(
      `${path}: transcript schema ${stored.schema} is not ${SCHEMA_VERSION}; re-transcribe it`,
    );
  }
  return stored;
}

/** Write atomically, so a crash cannot leave a half-written transcript. */
export function write(stored: StoredTranscript): string {
  const path = pathFor(stored.id, stored.startedAt);
  mkdirSync(dirname(path), { recursive: true });
  const tmp = `${path}.${process.pid}.tmp`;
  writeFileSync(tmp, `${JSON.stringify(stored, null, 2)}\n`, "utf8");
  renameSync(tmp, path);
  log.debug(`wrote ${path}`);
  return path;
}

/** The id a recording maps to: its filename without the extension. */
export function idFor(audioPath: string): string {
  return basename(audioPath).replace(/\.[^.]+$/, "");
}
