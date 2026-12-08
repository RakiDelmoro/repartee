import { cleanText } from "./audio.ts";
import { config } from "./config.ts";
import { logger } from "./log.ts";
import type { SearchHit } from "./types.ts";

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

/**
 * Exact-words mode still writes the answer with the model: the retrieval arm
 * is narrowed to the phrase, but the answer must not silently drop to a
 * non-AI path.
 */
export const EXACT_ANSWER_PROMPT =
  "The user searched for an exact phrase. Quote that phrase verbatim from the " +
  "numbered excerpts, cite the excerpt as [1], [2], and add at most one " +
  "sentence of surrounding context. Do not paraphrase, do not invent details, " +
  "names, or numbers. If the phrase is absent from the excerpts, say so plainly.";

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

function messageContent(payload: unknown): string {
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
  return content;
}

/**
 * A JSON Schema the server enforces while decoding. Tokens that would break it
 * are masked out, so the reply is valid JSON by construction — no fences, no
 * preamble, no wrong types. It constrains shape only: a schema cannot make the
 * content correct.
 */
export interface JsonSchema {
  name: string;
  schema: Record<string, unknown>;
}

export class InferenceClient {
  readonly url: string;
  readonly model: string;
  readonly timeoutMs: number;

  constructor(
    options: {
      url?: string;
      model?: string;
      timeoutMs?: number;
    } = {},
  ) {
    this.url = options.url ?? config.inferenceUrl;
    this.model = options.model ?? config.inferenceModel;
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

  protected async generate(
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
    return cleanText(messageContent(payload));
  }

  /**
   * Generate against a schema and return the parsed value. The server cannot
   * emit anything outside the schema, so a parse failure means the server
   * ignored `response_format` — a bug to surface, not to work around.
   */
  protected async generateJson<T>(
    messages: unknown[],
    maxTokens: number,
    schema: JsonSchema,
    timeoutMs = this.timeoutMs,
  ): Promise<T> {
    const payload = await postJson(
      endpoint(this.url, "chat/completions"),
      {
        model: this.model,
        messages,
        max_tokens: maxTokens,
        temperature: 0,
        stream: false,
        response_format: { type: "json_schema", json_schema: schema },
      },
      timeoutMs,
    );
    // Not cleanText: it collapses whitespace, which would corrupt JSON.
    const text = messageContent(payload);
    try {
      return JSON.parse(text) as T;
    } catch (error) {
      throw new Error(
        `model returned text outside the ${schema.name} schema: ${text.slice(0, 200)}`,
        { cause: error },
      );
    }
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

  /** Raw completion with an explicit prompt, for callers that own their own. */
  async askRaw(messages: unknown[], maxTokens: number): Promise<string> {
    return this.generate(messages, maxTokens, config.answerTimeoutMs);
  }

  /**
   * Completion constrained to `schema`, returned already parsed. The server
   * masks every token that would break the schema, so callers never have to
   * dig JSON out of prose or tolerate a malformed reply.
   */
  async askJson<T>(
    messages: unknown[],
    maxTokens: number,
    schema: JsonSchema,
  ): Promise<T> {
    return this.generateJson<T>(messages, maxTokens, schema, config.answerTimeoutMs);
  }

  async ask(
    question: string,
    blocks: AnswerBlock[],
    exact = false,
  ): Promise<string> {
    if (!blocks.length) return "";
    return this.generate(
      [
        {
          role: "system",
          content: exact ? EXACT_ANSWER_PROMPT : ANSWER_PROMPT,
        },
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
  ask(
    question: string,
    blocks: AnswerBlock[],
    exact?: boolean,
  ): Promise<string>;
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
