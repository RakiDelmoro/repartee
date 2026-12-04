import { unlink } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";

import {
  cleanText,
  encodeWav,
  loadAudioFile,
  planChunks,
  shouldSplitEmpty,
  sliceSamples,
  TARGET_RATE,
} from "./audio.ts";
import { config } from "./config.ts";
import { logger } from "./log.ts";
import type { SearchHit, Transcript } from "./types.ts";

const log = logger("inference");

export const SUMMARY_PROMPT =
  "Summarize the conversation for a technical knowledge base. Cover the whole " +
  "conversation, including the beginning, middle, and end. Preserve every major " +
  "topic, decisions, dimensions and numbers, named parts, rejected alternatives, " +
  "and unresolved questions. Use three sentences for a short conversation and " +
  "six to ten concise bullet points for a long or multi-topic conversation. " +
  "Do not explain your reasoning or add facts.";

export const ANSWER_PROMPT =
  "You answer questions about the user's recorded conversations. Use only " +
  "the numbered excerpts. Cite the excerpts you rely on as [1], [2]. If the " +
  "excerpts do not answer the question, say so plainly. Do not invent " +
  "details, names, or numbers. Answer in a few sentences.";

export class InferenceUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "InferenceUnavailableError";
  }
}

function endpoint(base: string, path: string): string {
  return new URL(path, base.endsWith("/") ? base : `${base}/`).toString();
}

async function postJson(
  url: string,
  body: unknown,
  timeoutMs: number,
): Promise<unknown> {
  let response: Response;
  try {
    response = await fetch(url, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(body),
      signal: AbortSignal.timeout(timeoutMs),
    });
  } catch (error) {
    throw new InferenceUnavailableError(
      `${url}: ${error instanceof Error ? error.message : String(error)}`,
    );
  }
  if (!response.ok) {
    const text = await response.text().catch(() => "");
    const detail = text.slice(0, 500);
    if (response.status >= 500 || response.status === 429) {
      throw new InferenceUnavailableError(
        `${url}: HTTP ${response.status} ${detail}`,
      );
    }
    throw new Error(`${url}: HTTP ${response.status} ${detail}`);
  }
  return response.json();
}

function contentOf(payload: unknown): string {
  if (
    typeof payload !== "object" ||
    payload === null ||
    !("choices" in payload) ||
    !Array.isArray(payload.choices)
  ) {
    throw new Error("inference response is missing choices");
  }
  const first = payload.choices[0];
  if (
    typeof first !== "object" ||
    first === null ||
    !("message" in first) ||
    typeof first.message !== "object" ||
    first.message === null ||
    !("content" in first.message)
  ) {
    throw new Error("inference response is missing message");
  }
  const content = first.message.content;
  if (typeof content !== "string") {
    throw new Error("inference response is missing message.content");
  }
  return cleanText(content);
}

export class InferenceClient {
  readonly url: string;
  readonly model: string;
  readonly language: string;
  readonly chunkSeconds: number;
  readonly maxNewTokens: number;
  readonly timeoutMs: number;

  constructor(
    options: {
      url?: string;
      model?: string;
      language?: string;
      chunkSeconds?: number;
      maxNewTokens?: number;
      timeoutMs?: number;
    } = {},
  ) {
    this.url = options.url ?? config.inferenceUrl;
    this.model = options.model ?? config.inferenceModel;
    this.language = options.language ?? config.language;
    this.chunkSeconds = options.chunkSeconds ?? config.chunkSeconds;
    this.maxNewTokens = options.maxNewTokens ?? config.maxNewTokens;
    this.timeoutMs = options.timeoutMs ?? config.inferenceTimeoutMs;
  }

  async health(): Promise<boolean> {
    try {
      const response = await fetch(new URL("/health", this.url), {
        signal: AbortSignal.timeout(1_000),
      });
      return response.ok;
    } catch {
      return false;
    }
  }

  private async generate(
    messages: unknown[],
    maxTokens: number,
    timeoutMs = this.timeoutMs,
  ): Promise<string> {
    const payload = await postJson(
      endpoint(this.url, "chat/completions"),
      {
        model: this.model,
        messages,
        max_tokens: maxTokens,
        temperature: 0,
        stream: false,
      },
      timeoutMs,
    );
    return contentOf(payload);
  }

  private async transcribeChunk(
    samples: Float32Array,
    depth = 0,
  ): Promise<string> {
    const temp = join(
      tmpdir(),
      `repartee-${process.pid}-${Date.now()}-${Math.random().toString(16).slice(2)}.wav`,
    );
    try {
      await Bun.write(temp, encodeWav(samples));
      const data = Buffer.from(await Bun.file(temp).arrayBuffer()).toString(
        "base64",
      );
      const text = await this.generate(
        [
          {
            role: "system",
            content: `Perform ASR in ${this.language}.`,
          },
          {
            role: "user",
            content: [
              {
                type: "input_audio",
                input_audio: { data, format: "wav" },
              },
            ],
          },
        ],
        this.maxNewTokens,
      );
      if (!text && shouldSplitEmpty(samples) && depth < 1) {
        log.warn(
          `empty transcript for ${(samples.length / TARGET_RATE).toFixed(1)}s chunk; retrying split`,
        );
        const half = Math.floor(samples.length / 2);
        const left = await this.transcribeChunk(
          samples.subarray(0, half),
          depth + 1,
        );
        const right = await this.transcribeChunk(
          samples.subarray(half),
          depth + 1,
        );
        return `${left} ${right}`.trim();
      }
      return text;
    } finally {
      await unlink(temp).catch(() => {});
    }
  }

  async transcribe(path: string): Promise<Transcript> {
    const started = performance.now();
    const { samples, sampleRate } = await loadAudioFile(path);
    const durationS = samples.length / sampleRate;
    const chunks = planChunks(samples, sampleRate, this.chunkSeconds);
    log.info(`${path}: ${durationS.toFixed(2)} s, ${chunks.length} chunk(s)`);

    const pieces: string[] = [];
    for (let i = 0; i < chunks.length; i += 1) {
      const chunk = chunks[i]!;
      log.info(
        `chunk ${i + 1}/${chunks.length}: ${chunk.startS.toFixed(2)}-${chunk.endS.toFixed(2)} s`,
      );
      const part = await this.transcribeChunk(
        sliceSamples(samples, chunk, sampleRate),
      );
      if (part) pieces.push(part);
    }
    return {
      text: pieces.join(" ").trim(),
      language: this.language,
      durationS,
      chunks,
      model: this.model,
      elapsedS: (performance.now() - started) / 1000,
    };
  }

  private async summaryOnce(text: string): Promise<string> {
    return this.generate(
      [
        { role: "system", content: SUMMARY_PROMPT },
        { role: "user", content: text },
      ],
      config.summaryMaxTokens,
    );
  }

  async summarize(text: string): Promise<string> {
    const trimmed = text.trim();
    if (!trimmed) return "";
    if (trimmed.length <= config.summaryMaxChars) {
      return this.summaryOnce(trimmed);
    }

    const parts: string[] = [];
    let buffer = "";
    for (const sentence of trimmed.split(/(?<=[.!?])\s+/)) {
      if (
        buffer.length + sentence.length + 1 > config.summaryMaxChars &&
        buffer
      ) {
        parts.push(buffer);
        buffer = "";
      }
      buffer = `${buffer} ${sentence}`.trim();
    }
    if (buffer) parts.push(buffer);

    const partials: string[] = [];
    for (const part of parts) {
      const summary = await this.summaryOnce(part);
      if (summary) partials.push(summary);
    }
    return partials.length ? this.summaryOnce(partials.join("\n\n")) : "";
  }

  async ask(question: string, blocks: AnswerBlock[]): Promise<string> {
    if (!blocks.length) return "";
    return this.generate(
      [
        { role: "system", content: ANSWER_PROMPT },
        {
          role: "user",
          content:
            `Excerpts:\n\n${formatAnswerBlocks(blocks)}\n\n` +
            `Question: ${question}`,
        },
      ],
      config.answerMaxTokens,
      config.answerTimeoutMs,
    );
  }
}

/** One retrieved excerpt, numbered so the model can cite it. */
export interface AnswerBlock {
  hit: SearchHit;
  text: string;
}

/** Model that turns retrieved excerpts into a written answer. */
export interface Answerer {
  ask(question: string, blocks: AnswerBlock[]): Promise<string>;
}

function hitLabel(hit: SearchHit): string {
  const when = (hit.started_at ?? "").slice(0, 16).replace("T", " ");
  return when ? `${when} · ${hit.kind}` : hit.kind;
}

/**
 * Fits as many top-ranked hits as `maxChars` allows, numbering them [1..n] in
 * rank order. Truncates the last one at a word boundary rather than dropping
 * it, so citation numbers stay contiguous and match the returned sources.
 */
export function answerBlocks(
  hits: SearchHit[],
  maxChars: number = config.answerContextChars,
): AnswerBlock[] {
  const blocks: AnswerBlock[] = [];
  let budget = maxChars;
  for (const hit of hits) {
    const header = `[${blocks.length + 1}] ${hitLabel(hit)}`;
    const available = budget - header.length - 1;
    if (available <= 0) break;
    const body = (hit.text || hit.snippet).trim();
    if (!body) continue;
    let text = body;
    if (body.length > available) {
      const cut = body.lastIndexOf(" ", available);
      text = (cut > available / 2 ? body.slice(0, cut) : body.slice(0, available)).trim();
    }
    if (!text) break;
    blocks.push({ hit, text });
    budget -= header.length + text.length + 1;
  }
  return blocks;
}

export function formatAnswerBlocks(blocks: AnswerBlock[]): string {
  return blocks
    .map(
      (block, index) => `[${index + 1}] ${hitLabel(block.hit)}\n${block.text}`,
    )
    .join("\n\n");
}

export class EmbeddingClient {
  readonly url: string;
  readonly name: string;
  readonly timeoutMs: number;
  readonly batchSize = 16;
  dim = 0;

  constructor(
    options: {
      url?: string;
      model?: string;
      timeoutMs?: number;
    } = {},
  ) {
    this.url = options.url ?? config.embeddingsUrl;
    this.name = options.model ?? config.embeddingsModel;
    this.timeoutMs = options.timeoutMs ?? config.embeddingsTimeoutMs;
  }

  async health(): Promise<boolean> {
    try {
      const response = await fetch(new URL("/health", this.url), {
        signal: AbortSignal.timeout(1_000),
      });
      return response.ok;
    } catch {
      return false;
    }
  }

  async encode(texts: string[]): Promise<Float32Array[]> {
    if (!texts.length) return [];
    const vectors: Float32Array[] = [];
    for (let offset = 0; offset < texts.length; offset += this.batchSize) {
      const batch = texts.slice(offset, offset + this.batchSize);
      const payload = await postJson(
        endpoint(this.url, "embeddings"),
        {
          model: this.name,
          input: batch,
        },
        this.timeoutMs,
      );
      if (
        typeof payload !== "object" ||
        payload === null ||
        !("data" in payload) ||
        !Array.isArray(payload.data)
      ) {
        throw new Error("embeddings response is missing data");
      }
      const rows = payload.data;
      if (rows.length !== batch.length) {
        throw new Error(
          `embeddings response has ${rows.length} rows for ${batch.length} inputs`,
        );
      }
      for (const row of rows) {
        if (
          typeof row !== "object" ||
          row === null ||
          !("embedding" in row) ||
          !Array.isArray(row.embedding)
        ) {
          throw new Error("embeddings response is missing a vector");
        }
        const values = row.embedding;
        const vector = new Float32Array(values.length);
        for (let index = 0; index < values.length; index += 1) {
          const value: unknown = values[index];
          if (typeof value !== "number") {
            throw new Error("embeddings response contains a non-numeric vector");
          }
          vector[index] = value;
        }
        let norm = 0;
        for (const value of vector) norm += value * value;
        norm = Math.sqrt(norm) || 1;
        for (let i = 0; i < vector.length; i += 1) {
          vector[i] = (vector[i] ?? 0) / norm;
        }
        this.dim = vector.length;
        vectors.push(vector);
      }
    }
    return vectors;
  }
}
