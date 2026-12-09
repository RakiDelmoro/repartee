import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { FileSink } from "bun";

import {
  cleanText,
  loadAudioFile,
  planChunks,
  sliceSamples,
  TARGET_RATE,
} from "./audio.ts";
import { config } from "./config.ts";
import { logger } from "./log.ts";
import type { AudioChunk, Transcript, WordTiming } from "./types.ts";

const log = logger("asr");

/**
 * The host stops a decode when its output starts looping and reports this for
 * that utterance. The text it returns is missing whatever followed the loop,
 * so it must never be stored as a transcript.
 */
const REPETITION_ERROR = "output repetition";

/** Matches what the host writes for an utterance whose decode was cut short. */
const TRUNCATED_ERROR = "output truncated";

interface HostWord {
  t0: number;
  t1: number;
  text: string;
}

interface HostLine {
  event?: "ready" | "done" | "error";
  load_ms?: number;
  file?: string;
  text?: string;
  error?: string | null;
  /** Per-word timings in ms, relative to the chunk. Absent on older models. */
  words?: HostWord[];
}

export class AsrUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "AsrUnavailableError";
  }
}

/**
 * Resident speech-to-text process.
 *
 * transcribe-cli loads the model, transcribes, and exits, so every recording
 * pays an 11 s model load. This keeps one long-lived CPU process with the
 * model loaded and feeds it jobs over stdin, so the load happens once.
 *
 * CPU only on purpose: the GPU belongs to the language models, so a recording
 * being transcribed never competes with an in-flight query.
 */
class AsrHost {
  private process: Bun.Subprocess | null = null;
  private ready: Promise<void> | null = null;
  private lines: string[] = [];
  private waiter: (() => void) | null = null;
  /** True once the current host is gone; the next job starts a fresh one. */
  private dead = false;
  /** True after shutdown(): no further job may start a host. */
  private stopped = false;
  /** Serializes jobs: the host serves one batch at a time. */
  private queue: Promise<unknown> = Promise.resolve();

  constructor(
    private readonly binary: string,
    private readonly model: string,
    private readonly language: string,
    private readonly threads: number,
    private readonly timeoutMs: number,
    private readonly style: string,
    private readonly backend: string,
  ) {}

  /** True when the host binary and model file are both present. */
  available(): boolean {
    return existsSync(this.binary) && existsSync(this.model);
  }

  private async ensureStarted(): Promise<void> {
    if (this.stopped) {
      throw new AsrUnavailableError("ASR host was shut down");
    }
    if (this.ready) return this.ready;
    if (!existsSync(this.binary)) {
      throw new AsrUnavailableError(`ASR host not found at ${this.binary}`);
    }
    if (!existsSync(this.model)) {
      throw new AsrUnavailableError(`ASR model not found at ${this.model}`);
    }

    this.ready = (async () => {
      const args = [
        this.binary,
        "--model",
        this.model,
        "--language",
        this.language,
      ];
      if (this.style) args.push("--style", this.style);
      if (this.backend) args.push("--backend", this.backend);
      if (this.threads > 0) args.push("--threads", String(this.threads));

      const started = performance.now();
      const child = Bun.spawn(args, { stdin: "pipe", stdout: "pipe", stderr: "pipe" });
      this.process = child;
      this.dead = false;

      void child.exited.then((code) => {
        this.dead = true;
        this.ready = null;
        this.process = null;
        // A crash must not look like a finished job; wake any waiter so the
        // pending job fails instead of hanging.
        this.waiter?.();
        this.waiter = null;
        if (!this.stopped) {
          log.error(`ASR host exited (${code}); the next job will restart it`);
        }
      });

      void this.drain(child.stderr, (line) => log.warn(`host: ${line}`));
      void this.drain(child.stdout, (line) => {
        this.lines.push(line);
        this.waiter?.();
        this.waiter = null;
      });

      const first = await this.nextLine();
      const event = JSON.parse(first) as HostLine;
      if (event.event !== "ready") {
        throw new AsrUnavailableError(
          `ASR host did not report ready: ${first}`,
        );
      }
      const loadS = (performance.now() - started) / 1000;
      log.info(
        `ASR host ready in ${loadS.toFixed(1)} s (model load ${(
          (event.load_ms ?? 0) / 1000
        ).toFixed(1)} s)`,
      );
    })().catch((error) => {
      // A failed start must not poison later attempts.
      this.ready = null;
      this.process?.kill();
      this.process = null;
      throw error;
    });

    return this.ready;
  }

  private async drain(
    stream: ReadableStream<Uint8Array>,
    onLine: (line: string) => void,
  ): Promise<void> {
    const reader = stream.getReader();
    const decoder = new TextDecoder();
    let text = "";
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        text += decoder.decode(value, { stream: true });
        let newline = text.indexOf("\n");
        while (newline >= 0) {
          const line = text.slice(0, newline);
          text = text.slice(newline + 1);
          if (line.trim()) onLine(line);
          newline = text.indexOf("\n");
        }
      }
    } catch {
      // The stream closes when the process exits; the exit handler reports it.
    }
    if (text.trim()) onLine(text);
  }

  private async nextLine(): Promise<string> {
    for (;;) {
      const line = this.lines.shift();
      if (line !== undefined) return line;
      if (this.dead) {
        throw new AsrUnavailableError("ASR host exited while a job was running");
      }
      const { promise, resolve } = Promise.withResolvers<void>();
      this.waiter = resolve;
      await promise;
    }
  }

  /**
   * Transcribe raw float32 mono 16 kHz PCM files in one batch. `pcm` holds one
   * path per utterance; the host decodes them all in a single run.
   */
  async transcribeFiles(files: string[], counts: number[]): Promise<HostLine[]> {
    const job = this.queue.then(() => this.runJob(files, counts));
    // Keep the chain alive even when a job rejects, so later jobs still run.
    this.queue = job.catch(() => {});
    return job;
  }

  private async runJob(files: string[], counts: number[]): Promise<HostLine[]> {
    await this.ensureStarted();
    const child = this.process;
    if (!child) {
      throw new AsrUnavailableError("ASR host is not running");
    }

    const dir = mkdtempSync(join(tmpdir(), "repartee-asr-"));
    const listFile = join(dir, "list.txt");
    try {
      writeFileSync(
        listFile,
        `${files.map((file, index) => `${file} ${counts[index]}`).join("\n")}\n`,
      );

      // `stdin: "pipe"` yields a FileSink, which has no getWriter().
      const stdin = child.stdin as FileSink;
      stdin.write(`${listFile}\n`);
      await stdin.flush();

      // One cancellable timer per job. Racing each read against a fresh sleep
      // would leave the losing timer pending and keep the event loop alive for
      // the whole timeout after the job is done.
      const { promise: expired, resolve: expire } = Promise.withResolvers<void>();
      const timer = setTimeout(() => {
        // A wedged decode must not take the process down with it: restart the
        // host so the next recording gets a clean model.
        this.kill();
        expire();
      }, this.timeoutMs);

      const rows: HostLine[] = [];
      try {
        for (;;) {
          const line = await Promise.race([
            this.nextLine(),
            expired.then(() => {
              throw new Error(
                `ASR host timed out after ${Math.round(this.timeoutMs / 1000)} s`,
              );
            }),
          ]);

          const parsed = JSON.parse(line) as HostLine;
          if (parsed.event === "done") return rows;
          if (parsed.event === "error") {
            // A job-level fault (out of memory, backend error) leaves the model
            // loaded, so the host keeps serving.
            throw new Error(`ASR host: ${parsed.error ?? "unknown error"}`);
          }
          rows.push(parsed);
        }
      } finally {
        clearTimeout(timer);
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }

  /** Kill the current host and drop its state; the next job starts a fresh one. */
  private kill(): void {
    this.dead = true;
    this.ready = null;
    this.process?.kill();
    this.process = null;
    this.lines = [];
    this.waiter?.();
    this.waiter = null;
  }

  /** Stop the host. Safe to call when it was never started. */
  async shutdown(): Promise<void> {
    const child = this.process;
    this.stopped = true;
    this.ready = null;
    this.process = null;
    if (!child) return;
    try {
      (child.stdin as FileSink).end();
    } catch {
      // Already gone.
    }
    const { promise: exited, resolve: markExited } = Promise.withResolvers<void>();
    const timer = setTimeout(() => {
      child.kill();
      markExited();
    }, 3_000);
    void child.exited.then(() => markExited());
    try {
      await exited;
    } finally {
      clearTimeout(timer);
    }
  }
}

/**
 * Drop the last `seconds` of a recording, defaulting to the configured value.
 *
 * The firmware keeps a session open for 60 s of continuous non-speech before
 * closing it, so every recording ends with about a minute of room tone. The
 * caller must guarantee the recording came from that firmware: a recording
 * made before it closed after 2 s, and cutting 57 s from one of those would
 * delete real speech.
 *
 * A recording shorter than the trim is emptied, not skipped. That is
 * deliberate: a session only opens after speech, so a file this short holds
 * nothing worth transcribing, and keeping the guard would only preserve noise.
 */
export function trimTail(
  samples: Float32Array,
  sampleRate: number,
  seconds: number = config.asrTrimTailSeconds,
): Float32Array {
  const drop = Math.floor(seconds * sampleRate);
  if (drop <= 0) return samples;
  return samples.subarray(0, Math.max(0, samples.length - drop));
}

/**
 * Speech-to-text through the resident ASR host.
 *
 * Audio is cut into pause-aligned chunks and every chunk of a recording is
 * decoded by one batch run, so the model is loaded once per process instead of
 * once per recording.
 */
export class CohereTranscriber {
  readonly binary: string;
  readonly model: string;
  readonly language: string;
  readonly chunkSeconds: number;
  readonly timeoutMs: number;
  readonly threads: number;
  readonly style: string;
  readonly backend: string;
  readonly trimSeconds: number;
  private readonly host: AsrHost;

  constructor(
    options: {
      binary?: string;
      model?: string;
      language?: string;
      chunkSeconds?: number;
      timeoutMs?: number;
      threads?: number;
      style?: string;
      backend?: string;
      trimSeconds?: number;
    } = {},
  ) {
    this.binary = options.binary ?? config.asrBinary;
    this.model = options.model ?? config.asrModel;
    this.language = options.language ?? config.asrLanguage;
    this.chunkSeconds = options.chunkSeconds ?? config.asrChunkSeconds;
    this.timeoutMs = options.timeoutMs ?? config.asrTimeoutMs;
    this.threads = options.threads ?? config.asrThreads;
    this.style = options.style ?? config.asrStyle;
    this.backend = options.backend ?? config.asrBackend;
    this.trimSeconds = options.trimSeconds ?? config.asrTrimTailSeconds;
    this.host = new AsrHost(
      this.binary,
      this.model,
      this.language,
      this.threads,
      this.timeoutMs,
      this.style,
      this.backend,
    );
  }

  /** True when the host binary and model file are both present. */
  available(): boolean {
    return this.host.available();
  }

  /** Release the resident model. Used by one-shot commands and tests. */
  async close(): Promise<void> {
    await this.host.shutdown();
  }

  async transcribe(path: string): Promise<Transcript> {
    if (!existsSync(this.binary)) {
      throw new AsrUnavailableError(`ASR host not found at ${this.binary}`);
    }
    if (!existsSync(this.model)) {
      throw new AsrUnavailableError(`ASR model not found at ${this.model}`);
    }

    const started = performance.now();
    const loaded = await loadAudioFile(path);
    const durationS = loaded.samples.length / loaded.sampleRate;
    // Drop the firmware's closing minute of room tone before chunking. The WAV
    // on disk keeps the full recording; only this copy is shortened.
    const samples = trimTail(loaded.samples, loaded.sampleRate, this.trimSeconds);
    const keptS = samples.length / loaded.sampleRate;
    const sampleRate = loaded.sampleRate;
    const chunks = planChunks(samples, sampleRate, this.chunkSeconds);
    log.info(
      `${path}: ${durationS.toFixed(2)} s` +
        (keptS < durationS ? `, transcribing ${keptS.toFixed(2)} s` : "") +
        `, ${chunks.length} chunk(s) of <=${this.chunkSeconds} s`,
    );

    const dir = mkdtempSync(join(tmpdir(), "repartee-asr-"));
    try {
      const files: string[] = [];
      const counts: number[] = [];
      for (const [index, chunk] of chunks.entries()) {
        const pcm = sliceSamples(samples, chunk, sampleRate);
        const file = join(dir, `${String(index).padStart(4, "0")}.f32`);
        // The host reads raw float32; no WAV header to parse per utterance.
        writeFileSync(file, new Float32Array(pcm));
        files.push(file);
        counts.push(pcm.length);
      }

      const rows = await this.host.transcribeFiles(files, counts);
      const pieces: string[] = [];
      const words: WordTiming[] = [];
      for (const [index, row] of rows.entries()) {
        if (row.error) {
          if (row.error.includes(REPETITION_ERROR)) {
            throw new Error(
              `${path}: chunk ${index + 1}/${chunks.length} hit the repetition guard; ` +
                `transcript would be incomplete`,
            );
          }
          if (row.error.includes(TRUNCATED_ERROR)) {
            throw new Error(
              `${path}: chunk ${index + 1}/${chunks.length} was truncated at the ` +
                `context budget; transcript would be incomplete`,
            );
          }
          throw new Error(
            `${path}: chunk ${index + 1}/${chunks.length} failed: ${row.error}`,
          );
        }
        const text = cleanText(row.text ?? "");
        if (text) pieces.push(text);
        // Word times are relative to the chunk, so shift them into the
        // recording's own timeline.
        const offset = chunks[index]?.startS ?? 0;
        for (const word of row.words ?? []) {
          const text = word.text.trim();
          if (!text) continue;
          words.push({
            startS: offset + word.t0 / 1000,
            endS: offset + word.t1 / 1000,
            text,
          });
        }
      }
      if (rows.length !== chunks.length) {
        throw new Error(
          `${path}: ASR host returned ${rows.length} rows for ${chunks.length} chunks`,
        );
      }

      return {
        text: pieces.join(" ").trim(),
        language: config.language,
        durationS,
        chunks,
        words,
        model: this.model,
        elapsedS: (performance.now() - started) / 1000,
      };
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }
}
