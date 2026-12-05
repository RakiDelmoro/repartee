import { existsSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  cleanText,
  encodeWav,
  loadAudioFile,
  planChunks,
  sliceSamples,
  TARGET_RATE,
} from "./audio.ts";
import { config } from "./config.ts";
import { logger } from "./log.ts";
import type { AudioChunk, Transcript } from "./types.ts";

const log = logger("asr");

/**
 * transcribe-cli stops a decode when its output starts looping and reports
 * `output repetition` for that utterance. The text it returns is missing
 * whatever followed the loop, so it must never be stored as a transcript.
 */
const REPETITION_ERROR = "output repetition";

interface BatchRow {
  file?: string;
  text?: string;
  error?: string;
}

export class AsrUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "AsrUnavailableError";
  }
}

/**
 * Speech-to-text through transcribe.cpp's `transcribe-cli`.
 *
 * Audio is cut into pause-aligned chunks and every chunk of a recording is
 * decoded by one `--batch` invocation, so the model is loaded once per
 * recording instead of once per chunk.
 */
export class CohereTranscriber {
  readonly binary: string;
  readonly model: string;
  readonly language: string;
  readonly backend: string;
  readonly chunkSeconds: number;
  readonly timeoutMs: number;

  constructor(
    options: {
      binary?: string;
      model?: string;
      language?: string;
      backend?: string;
      chunkSeconds?: number;
      timeoutMs?: number;
    } = {},
  ) {
    this.binary = options.binary ?? config.asrBinary;
    this.model = options.model ?? config.asrModel;
    this.language = options.language ?? config.asrLanguage;
    this.backend = options.backend ?? config.asrBackend;
    this.chunkSeconds = options.chunkSeconds ?? config.asrChunkSeconds;
    this.timeoutMs = options.timeoutMs ?? config.asrTimeoutMs;
  }

  /** True when the binary and model file are both present. */
  available(): boolean {
    return existsSync(this.binary) && existsSync(this.model);
  }

  async transcribe(path: string): Promise<Transcript> {
    if (!existsSync(this.binary)) {
      throw new AsrUnavailableError(`transcribe-cli not found at ${this.binary}`);
    }
    if (!existsSync(this.model)) {
      throw new AsrUnavailableError(`ASR model not found at ${this.model}`);
    }

    const started = performance.now();
    const { samples, sampleRate } = await loadAudioFile(path);
    const durationS = samples.length / sampleRate;
    const chunks = planChunks(samples, sampleRate, this.chunkSeconds);
    log.info(
      `${path}: ${durationS.toFixed(2)} s, ${chunks.length} chunk(s) of <=${this.chunkSeconds} s`,
    );

    const dir = mkdtempSync(join(tmpdir(), "repartee-asr-"));
    try {
      const files = chunks.map((chunk, index) => {
        const file = join(dir, `${String(index).padStart(4, "0")}.wav`);
        writeFileSync(
          file,
          encodeWav(sliceSamples(samples, chunk, sampleRate), TARGET_RATE),
        );
        return file;
      });
      const listFile = join(dir, "list.txt");
      writeFileSync(listFile, `${files.join("\n")}\n`);

      const rows = await this.runBatch(listFile);
      const pieces: string[] = [];
      for (const [index, row] of rows.entries()) {
        if (row.error) {
          if (row.error.includes(REPETITION_ERROR)) {
            throw new Error(
              `${path}: chunk ${index + 1}/${chunks.length} hit the repetition guard; ` +
                `transcript would be incomplete`,
            );
          }
          throw new Error(
            `${path}: chunk ${index + 1}/${chunks.length} failed: ${row.error}`,
          );
        }
        const text = cleanText(row.text ?? "");
        if (text) pieces.push(text);
      }
      if (rows.length !== chunks.length) {
        throw new Error(
          `${path}: transcribe-cli returned ${rows.length} rows for ${chunks.length} chunks`,
        );
      }

      return {
        text: pieces.join(" ").trim(),
        language: config.language,
        durationS,
        chunks,
        model: this.model,
        elapsedS: (performance.now() - started) / 1000,
      };
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }

  private async runBatch(listFile: string): Promise<BatchRow[]> {
    const proc = Bun.spawn(
      [
        this.binary,
        "-m",
        this.model,
        "-l",
        this.language,
        "-q",
        "--backend",
        this.backend,
        "--batch",
        listFile,
        "--batch-jsonl",
      ],
      { stdout: "pipe", stderr: "pipe" },
    );

    const timer = setTimeout(() => proc.kill(), this.timeoutMs);
    const [stdout, stderr, code] = await Promise.all([
      new Response(proc.stdout).text(),
      new Response(proc.stderr).text(),
      proc.exited,
    ]);
    clearTimeout(timer);

    if (code !== 0) {
      const detail = stderr.trim().slice(-500);
      // A missing CUDA driver or an unreadable model is an environment
      // problem, not a bad recording: leave the job queued.
      if (/cuda|device|backend|cannot|unable|no such file/i.test(detail)) {
        throw new AsrUnavailableError(
          `transcribe-cli exited ${code}: ${detail || "no stderr"}`,
        );
      }
      throw new Error(`transcribe-cli exited ${code}: ${detail || "no stderr"}`);
    }

    const rows: BatchRow[] = [];
    for (const line of stdout.split("\n")) {
      if (!line.trim()) continue;
      const row: unknown = JSON.parse(line);
      // The first line is a {"type":"batch_header"} summary, not an utterance.
      if (
        typeof row === "object" &&
        row !== null &&
        "file" in row &&
        typeof row.file === "string"
      ) {
        rows.push(row as BatchRow);
      }
    }
    return rows;
  }
}
