import { existsSync, readdirSync, statSync, unlinkSync, writeFileSync } from "node:fs";
import { basename, join, relative, resolve } from "node:path";

import { config } from "./config.ts";
import { AsrUnavailableError } from "./asr.ts";
import { InferenceUnavailableError } from "./inference.ts";
import * as knowledgeBase from "./knowledge-base.ts";
import * as transcripts from "./transcripts.ts";
import { logger } from "./log.ts";
import type { Entry, EntryRow, Transcript } from "./types.ts";
import type { StoredTranscript } from "./transcripts.ts";

const log = logger("worker");

const SAFE_STEM_RE = /[^A-Za-z0-9_-]/g;
const MIN_TRANSCRIPT_WORDS = 3;
const DONE_SUFFIX = ".done";
const ERROR_SUFFIX = ".error";

const FILENAME_RE_FIXED =
  /^(\d{8})-(\d{6})-([A-Za-z0-9]{1,32})\.(wav|flac|ogg|opus|mp3|m4a)$/;

/** Stage 1: audio to text. */
export interface Transcriber {
  transcribe(path: string): Promise<Transcript>;
}

/** Stage 2: text to summary. */
export interface Summarizer {
  summarize(text: string): Promise<string>;
}

export function parseFilename(name: string): {
  device: string;
  startedAt: string | null;
} {
  const match = FILENAME_RE_FIXED.exec(name);
  if (!match) {
    const stem = name.replace(/\.[^.]+$/, "");
    return {
      device: stem.replace(SAFE_STEM_RE, "").slice(0, 32) || "unknown",
      startedAt: null,
    };
  }
  const [, date, clock, device] = match;
  return {
    device: device!,
    startedAt:
      `${date!.slice(0, 4)}-${date!.slice(4, 6)}-${date!.slice(6, 8)}` +
      `T${clock!.slice(0, 2)}:${clock!.slice(2, 4)}:${clock!.slice(4, 6)}`,
  };
}

export function donePath(path: string): string {
  return `${path}${DONE_SUFFIX}`;
}

export function errorPath(path: string): string {
  return `${path}${ERROR_SUFFIX}`;
}

function localIso(date: Date): string {
  const pad = (value: number) => String(value).padStart(2, "0");
  return (
    `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}` +
    `T${pad(date.getHours())}:${pad(date.getMinutes())}:${pad(date.getSeconds())}`
  );
}

function startedAt(path: string, parsed: string | null): string {
  if (parsed) return parsed;
  return localIso(new Date(statSync(path).mtime));
}

function endedAt(started: string, durationS: number | null): string | null {
  if (durationS === null) return null;
  const date = new Date(started);
  if (Number.isNaN(date.getTime())) return null;
  date.setSeconds(date.getSeconds() + durationS);
  return localIso(date);
}

function audioRef(path: string): string {
  const absolute = resolve(path);
  const rel = relative(config.home, absolute);
  return rel.startsWith("..") ? absolute : rel;
}

/**
 * Stage 1: audio to text, persisted under `data/transcripts/`.
 *
 * Skips when a transcript already exists unless `force` is set, so the
 * expensive stage never runs twice for the same recording.
 */
export async function transcribeRecording(
  path: string,
  transcriber: Transcriber,
  options: { force?: boolean } = {},
): Promise<StoredTranscript> {
  const force = options.force ?? false;
  const sessionId = basename(path).replace(/\.[^.]+$/, "");
  const { device, startedAt: parsedStart } = parseFilename(basename(path));
  const start = startedAt(path, parsedStart);

  const existing = transcripts.find(sessionId);
  if (existing && !force) {
    log.info(`${sessionId} already transcribed; skipping`);
    return transcripts.read(existing);
  }

  const transcript = await transcriber.transcribe(path);
  if (!transcript.text.trim()) {
    throw new Error(`empty transcript for ${basename(path)}`);
  }
  const stored: StoredTranscript = {
    schema: 1,
    id: sessionId,
    audio: audioRef(path),
    audioBytes: statSync(path).size,
    device,
    startedAt: start,
    transcript,
  };
  const written = transcripts.write(stored);
  log.info(
    `${basename(path)}: ${transcript.durationS.toFixed(1)} s audio, ` +
      `${transcript.text.length} chars, ${transcript.words.length} words, wrote ${written}`,
  );
  return stored;
}

/**
 * Stage 2: transcript to knowledge-base entry.
 *
 * Reads the stored transcript, so re-summarising or re-extracting keys never
 * pays for speech-to-text again.
 */
export async function buildEntry(
  stored: StoredTranscript,
  summarizer: Summarizer,
  root: string,
  options: { force?: boolean; summaryEnabled?: boolean } = {},
): Promise<EntryRow> {
  const force = options.force ?? false;
  const summaryEnabled = options.summaryEnabled ?? config.summaryEnabled;
  const sessionId = stored.id;
  const existing = knowledgeBase.find(root, sessionId);
  if (existing && !force) {
    log.info(`${sessionId} already stored; skipping`);
    const row = knowledgeBase.get(root, sessionId);
    if (!row) throw new Error(`could not read stored entry ${sessionId}`);
    return row;
  }

  const text = stored.transcript.text.trim();
  if (!text) throw new Error(`empty transcript for ${sessionId}`);

  const wordCount = text.split(/\s+/).filter(Boolean).length;
  let summary = "";
  // A stored conversation is either complete or quarantined. Dropping the
  // summary would leave a half-processed entry that looks finished.
  if (summaryEnabled && wordCount >= MIN_TRANSCRIPT_WORDS) {
    summary = (await summarizer.summarize(text)).trim();
  }

  const start = stored.startedAt;
  const entry: Entry = {
    id: sessionId,
    device: stored.device,
    startedAt: start,
    endedAt: start ? endedAt(start, stored.transcript.durationS) : null,
    durationS: stored.transcript.durationS,
    language: stored.transcript.language,
    model: stored.transcript.model,
    audio: stored.audio,
    audioBytes: stored.audioBytes,
    status:
      wordCount < MIN_TRANSCRIPT_WORDS
        ? "short"
        : summary
          ? "summarized"
          : "transcribed",
    createdAt: new Date().toISOString().slice(0, 19),
    summary,
    transcript: text,
    // The worker has no key extractor: `bun run keys` backfills them, and a
    // conversation without keys is still reachable through its summary.
    keys: [],
  };

  const written = knowledgeBase.write(root, entry, force);
  log.info(`${sessionId}: ${entry.status}, wrote ${written}`);
  const row = knowledgeBase.get(root, sessionId);
  if (!row) throw new Error(`could not read stored entry ${sessionId}`);
  return row;
}

/** Both stages, for callers that just want a recording turned into an entry. */
export async function processRecording(
  path: string,
  transcriber: Transcriber & Summarizer,
  root: string,
  options: { force?: boolean; summaryEnabled?: boolean } = {},
): Promise<EntryRow> {
  const stored = await transcribeRecording(path, transcriber, {
    force: options.force,
  });
  const row = await buildEntry(stored, transcriber, root, options);
  try {
    unlinkSync(errorPath(path));
  } catch {
    // No stale error marker.
  }
  return row;
}

function recordingFiles(root: string): string[] {
  if (!existsSync(root)) return [];
  const files: string[] = [];
  for (const entry of readdirSync(root, { withFileTypes: true })) {
    if (entry.isFile() && entry.name.endsWith(".wav")) {
      files.push(join(root, entry.name));
      continue;
    }
    if (!entry.isDirectory() || !/^\d{4}-\d{2}-\d{2}$/.test(entry.name)) {
      continue;
    }
    const day = join(root, entry.name);
    for (const child of readdirSync(day, { withFileTypes: true })) {
      if (child.isFile() && child.name.endsWith(".wav")) {
        files.push(join(day, child.name));
      }
    }
  }
  return files.sort();
}

export async function processReady(
  root: string,
  transcriber: Transcriber & Summarizer,
  recordings: string,
  options: {
    requireDone?: boolean;
    force?: boolean;
    onStored?: (entry: EntryRow) => Promise<void> | void;
  } = {},
): Promise<number> {
  const requireDone = options.requireDone ?? true;
  let processed = 0;
  const paths = recordingFiles(recordings);

  for (const path of paths) {
    if (existsSync(errorPath(path))) {
      log.debug(`${basename(path)} has an error marker; skipping`);
      continue;
    }
    if (requireDone && !existsSync(donePath(path))) continue;
    if (knowledgeBase.exists(root, basename(path, ".wav"))) continue;
    try {
      const entry = await processRecording(path, transcriber, root, {
        force: options.force,
      });
      // Indexing inside the same try means an embed failure quarantines the
      // recording too. A stored conversation the index cannot see is the
      // silent half-state this pipeline must not produce.
      await options.onStored?.(entry);
      processed += 1;
    } catch (error) {
      if (
        error instanceof InferenceUnavailableError ||
        error instanceof AsrUnavailableError
      ) {
        log.warn(
          `model unavailable; leaving ${basename(path)} queued: ${error.message}`,
        );
        return processed;
      }
      log.error(`failed to process ${basename(path)}`, error);
      writeFileSync(
        errorPath(path),
        error instanceof Error ? (error.stack ?? error.message) : String(error),
        "utf8",
      );
    }
  }
  return processed;
}

export async function runWorker(options: {
  root: string;
  recordings: string;
  pollSeconds: number;
  transcriber: Transcriber & Summarizer;
  once?: boolean;
  ready?: () => Promise<boolean>;
  onStored?: (entry: EntryRow) => Promise<void> | void;
}): Promise<void> {
  log.info(`watching ${options.recordings}, writing ${options.root}`);
  let warned = false;
  for (;;) {
    if (options.ready && !(await options.ready())) {
      if (!warned) {
        log.warn("inference unavailable; leaving recordings queued");
        warned = true;
      }
      if (options.once) return;
      await Bun.sleep(Math.max(0.1, options.pollSeconds) * 1000);
      continue;
    }
    warned = false;
    await processReady(options.root, options.transcriber, options.recordings, {
      onStored: options.onStored,
    });
    if (options.once) return;
    await Bun.sleep(Math.max(0.1, options.pollSeconds) * 1000);
  }
}
