import { mkdirSync } from "node:fs";
import { join, resolve } from "node:path";

function env(name: string, fallback: string): string {
  const value = process.env[name];
  return value === undefined || value === "" ? fallback : value;
}

function numberEnv(name: string, fallback: number): number {
  const value = Number(process.env[name]);
  return Number.isFinite(value) ? value : fallback;
}

function boolEnv(name: string, fallback: boolean): boolean {
  const value = process.env[name];
  if (value === undefined || value === "") return fallback;
  return !["0", "false", "no", "off"].includes(value.toLowerCase());
}

const HOME = resolve(env("REPARTEE_HOME", process.cwd()));
const DATA_DIR = resolve(env("REPARTEE_DATA", join(HOME, "data")));

export const config = {
  home: HOME,
  dataDir: DATA_DIR,
  recordingsDir: resolve(
    env("REPARTEE_RECORDINGS", join(DATA_DIR, "recordings")),
  ),
  knowledgeBaseDir: resolve(
    env("REPARTEE_KNOWLEDGE_BASE", join(HOME, "knowledge-base")),
  ),
  serialDevice: env("REPARTEE_SERIAL", "/dev/ttyACM0"),

  /** OpenAI-compatible llama-server for the language model. */
  inferenceUrl: env("REPARTEE_INFERENCE_URL", "http://127.0.0.1:8080/v1"),
  inferenceModel: env("REPARTEE_INFERENCE_MODEL", "Qwen3-4B-Instruct-2507"),
  language: env("REPARTEE_STT_LANGUAGE", "English"),
  /** transcribe.cpp build tree; the resident host binary is built from it. */
  asrBinary: env("REPARTEE_ASR_BINARY", "/opt/asr-host/repartee-asr-host"),
  asrModel: resolve(
    env(
      "REPARTEE_ASR_GGUF",
      join(HOME, "models", "cohere-transcribe-2.0", "cohere-transcribe-2.0-Q8_0.gguf"),
    ),
  ),
  /** Cohere Transcribe is validated on ~35 s clips; longer input loops. */
  asrChunkSeconds: numberEnv("REPARTEE_ASR_CHUNK_SECONDS", 35),
  asrTimeoutMs: numberEnv("REPARTEE_ASR_TIMEOUT_MS", 3_600_000),
  /** CPU threads for the ASR host; 0 lets the library pick. */
  asrThreads: numberEnv("REPARTEE_ASR_THREADS", 0),
  /**
   * cuda only. CUDA measured ~10x faster on encode+decode (0.8 s vs 17.6 s on a
   * 60 s excerpt), and a CPU fallback would silently make a long recording take
   * minutes instead of seconds. Set REPARTEE_ASR_BACKEND=cpu to override
   * deliberately; there is no automatic fallback.
   */
  asrBackend: env("REPARTEE_ASR_BACKEND", "cuda"),
  /** ISO code, or "auto" to let the model detect the language. */
  asrLanguage: env("REPARTEE_ASR_LANGUAGE", "en"),
  /** "verbatim" keeps fillers and repetitions; "clean" removes them. */
  asrStyle: env("REPARTEE_ASR_STYLE", "verbatim"),
  /**
   * Seconds to drop from the end of a recording before transcribing it.
   *
   * The firmware records every block while a session is open and closes it only
   * after 60 s of continuous non-speech, so every recording ends with about a
   * minute of room tone. Measured on a real session: speech sits at -33 to
   * -37 dB and the tail at -39 to -43 dB, stable for the full minute.
   *
   * The WAV on disk is never touched; only what reaches the ASR model is
   * shortened, which saves roughly two chunks of wasted transcription per
   * recording. 0 disables the trim.
   */
  asrTrimTailSeconds: numberEnv("REPARTEE_ASR_TRIM_TAIL_SECONDS", 57),
  summaryEnabled: boolEnv("REPARTEE_SUMMARY", true),
  summaryMaxChars: 24_000,
  summaryMaxTokens: 900,
  inferenceTimeoutMs: numberEnv("REPARTEE_INFERENCE_TIMEOUT_MS", 600_000),

  /** Written answers for /api/ask; the language model is always required. */
  answerMaxTokens: numberEnv("REPARTEE_ANSWER_MAX_TOKENS", 512),
  answerContextChars: numberEnv("REPARTEE_ANSWER_CONTEXT_CHARS", 6_000),
  answerTimeoutMs: numberEnv("REPARTEE_ANSWER_TIMEOUT_MS", 60_000),


  workerPollSeconds: numberEnv("REPARTEE_WORKER_POLL", 2),

  webHost: env("REPARTEE_WEB_HOST", "127.0.0.1"),
  webPort: numberEnv("REPARTEE_WEB_PORT", 3000),
  production: process.env.NODE_ENV === "production",
} as const;

export function ensureDirs(): void {
  mkdirSync(config.recordingsDir, { recursive: true });
  mkdirSync(config.knowledgeBaseDir, { recursive: true });
}
