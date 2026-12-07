import { existsSync } from "node:fs";
import { join, resolve } from "node:path";

import { config } from "./config.ts";
import {
  answerBlocks,
  InferenceUnavailableError,
  type Answerer,
} from "./inference.ts";
import * as knowledgeBase from "./knowledge-base.ts";
import { logger } from "./log.ts";
import { Index, type EmbeddingSource } from "./search.ts";
import type { NeuralData, SearchHit } from "./types.ts";

const log = logger("api");
const ROOT = resolve(import.meta.dir, "..");

/** No model, no answer: the request fails instead of degrading. */
export class ModelUnavailableError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "ModelUnavailableError";
  }
}

function stringField(payload: Record<string, unknown>, key: string): string {
  const value = payload[key];
  return typeof value === "string" ? value : "";
}

function boolField(payload: Record<string, unknown>, key: string): boolean {
  const value = payload[key];
  return value === true || value === "true" || value === 1;
}

export interface AskResult {
  answer: string;
  sources: SearchHit[];
  sessions: string[];
  /** Always "llm": a template answer is no longer a possible outcome. */
  mode: "llm";
}

export class SearchService {
  readonly index: Index;
  readonly embedder: EmbeddingSource;
  readonly knowledgeBaseDir: string;
  readonly answerer: Answerer;

  constructor(options: {
    indexPath: string;
    knowledgeBaseDir: string;
    embedder: EmbeddingSource;
    answerer: Answerer;
  }) {
    this.index = new Index(options.indexPath);
    this.knowledgeBaseDir = options.knowledgeBaseDir;
    this.embedder = options.embedder;
    this.answerer = options.answerer;
  }

  async initialize(): Promise<void> {
    await this.index.build(this.knowledgeBaseDir, { embedder: this.embedder });
  }

  health(): Record<string, unknown> {
    return {
      ok: true,
      index: this.index.path,
      semantic: true,
      model: this.embedder.name,
      answer: true,
    };
  }

  async search(payload: Record<string, unknown>): Promise<SearchHit[]> {
    const query = stringField(payload, "query").trim();
    if (!query) return [];
    const limit = Math.max(1, Math.min(50, Number(payload.limit ?? 10) || 10));
    return this.index.search(query, {
      limit,
      embedder: this.embedder,
      exact: boolField(payload, "exact"),
      startDate: stringField(payload, "start") || null,
      endDate: stringField(payload, "end") || null,
    });
  }

  async answer(payload: Record<string, unknown>): Promise<AskResult> {
    const query = stringField(payload, "query").trim();
    const exact = boolField(payload, "exact");
    const rows = await this.search(payload);
    const sessions = [...new Set(rows.map((row) => row.id))].sort();
    // Nothing retrieved is a legitimate answer, not a model failure: there is
    // no excerpt to hand the model.
    if (!rows.length) {
      return {
        answer: "I could not find that in the knowledge base.",
        sources: [],
        sessions,
        mode: "llm",
      };
    }
    const blocks = answerBlocks(rows);
    if (!blocks.length) {
      throw new ModelUnavailableError(
        "the retrieved excerpts were empty; there is nothing to answer from",
      );
    }
    const answer = (await this.answerer.ask(query, blocks, exact)).trim();
    if (!answer) {
      throw new ModelUnavailableError("the language model returned no answer");
    }
    return {
      answer,
      // Only the excerpts that fit the prompt were numbered, so [n] in the
      // answer indexes this list.
      sources: blocks.map((block) => block.hit),
      sessions,
      mode: "llm",
    };
  }

  async neural(
    startDate: string | null,
    endDate: string | null,
  ): Promise<NeuralData> {
    return this.index.neural({ startDate, endDate });
  }
}

const DATE_RE = /^\d{4}-\d{2}-\d{2}$/;

function json(body: unknown, status = 200): Response {
  return Response.json(body, {
    status,
    headers: { "cache-control": "no-store" },
  });
}

function parseBody(request: Request): Promise<Record<string, unknown>> {
  return request
    .json()
    .then((value) => {
      if (
        typeof value !== "object" ||
        value === null ||
        Array.isArray(value)
      ) {
        return {};
      }
      return Object.fromEntries(Object.entries(value));
    })
    .catch(() => ({}));
}

let cachedBundle: { at: number; code: string } | null = null;

async function appBundle(): Promise<string> {
  if (config.production) {
    const dist = join(ROOT, "web", "dist", "app.js");
    if (existsSync(dist)) return Bun.file(dist).text();
  }
  const entry = join(ROOT, "web", "src", "main.ts");
  const mtime = Bun.file(entry).lastModified;
  if (cachedBundle && cachedBundle.at >= mtime) return cachedBundle.code;
  const result = await Bun.build({
    entrypoints: [entry],
    target: "browser",
    format: "esm",
    minify: false,
    sourcemap: "inline",
  });
  if (!result.success) {
    const message = result.logs.map((line) => String(line)).join("\n");
    return `document.body.innerHTML = ${JSON.stringify(
      `<pre style="padding:24px;color:#ff6b8b">Build failed\n\n${message}</pre>`,
    )};`;
  }
  const output = result.outputs[0];
  if (!output) return "console.error('no web bundle output');";
  const code = await output.text();
  cachedBundle = { at: mtime, code };
  return code;
}

function staticFile(path: string, type: string): Response | null {
  if (!existsSync(path)) return null;
  return new Response(Bun.file(path), {
    headers: { "content-type": type },
  });
}

export interface WebServer {
  readonly hostname: string;
  readonly port: number;
  stop(closeActiveConnections?: boolean): void;
}

export function startServer(service: SearchService): WebServer {
  const server = Bun.serve({
    port: config.webPort,
    hostname: config.webHost,
    development: !config.production,
    async fetch(request) {
      const url = new URL(request.url);
      try {
        if (request.method === "OPTIONS") {
          return new Response(null, {
            status: 204,
            headers: {
              "access-control-allow-origin": "*",
              "access-control-allow-headers": "content-type",
              "access-control-allow-methods": "GET, POST, OPTIONS",
            },
          });
        }
        if (url.pathname === "/health" || url.pathname === "/api/health") {
          return json(service.health());
        }
        if (url.pathname === "/api/neural" && request.method === "GET") {
          const start = url.searchParams.get("start");
          const end = url.searchParams.get("end");
          if (start && !DATE_RE.test(start)) {
            return json({ error: "invalid start date" }, 400);
          }
          if (end && !DATE_RE.test(end)) {
            return json({ error: "invalid end date" }, 400);
          }
          return json(await service.neural(start, end));
        }
        if (
          url.pathname.startsWith("/api/conversation/") &&
          request.method === "GET"
        ) {
          const sessionId = decodeURIComponent(url.pathname.split("/").pop() ?? "");
          const row = knowledgeBase.get(service.knowledgeBaseDir, sessionId);
          return row
            ? json(row)
            : json({ error: "not found", id: sessionId }, 404);
        }
        if (url.pathname === "/api/ask" && request.method === "POST") {
          return json(await service.answer(await parseBody(request)));
        }
        if (url.pathname === "/" || url.pathname === "/index.html") {
          return (
            staticFile(
              join(ROOT, "web", "index.html"),
              "text/html; charset=utf-8",
            ) ?? new Response("not found", { status: 404 })
          );
        }
        if (url.pathname === "/style.css") {
          return (
            staticFile(join(ROOT, "web", "style.css"), "text/css; charset=utf-8") ??
            new Response("not found", { status: 404 })
          );
        }
        if (url.pathname === "/app.js") {
          return new Response(await appBundle(), {
            headers: {
              "content-type": "text/javascript; charset=utf-8",
              "cache-control": "no-store",
            },
          });
        }
        return new Response("not found", { status: 404 });
      } catch (error) {
        log.error(`${request.method} ${url.pathname} failed`, error);
        // A missing or failing model is a service condition the caller can act
        // on, not an internal bug: say so instead of hiding it behind a 500.
        if (
          error instanceof ModelUnavailableError ||
          error instanceof InferenceUnavailableError
        ) {
          return json(
            { error: "model unavailable", detail: error.message },
            503,
          );
        }
        return json({ error: "internal error" }, 500);
      }
    },
  });
  log.info(`web on http://${server.hostname}:${server.port}`);
  return {
    hostname: server.hostname ?? config.webHost,
    port: server.port ?? config.webPort,
    stop: (closeActiveConnections?: boolean) =>
      server.stop(closeActiveConnections),
  };
}
