import { existsSync } from "node:fs";
import { join, resolve } from "node:path";

import { config } from "./config.ts";
import {
  answerBlocks,
  EmbeddingClient,
  type Answerer,
} from "./inference.ts";
import * as knowledgeBase from "./knowledge-base.ts";
import { logger } from "./log.ts";
import { Index } from "./search.ts";
import type { NeuralData, SearchHit } from "./types.ts";

const log = logger("api");
const ROOT = resolve(import.meta.dir, "..");

const STOPWORDS: Record<string, true> = {
  the: true, and: true, for: true, that: true, this: true, with: true,
  from: true, where: true, what: true, when: true, which: true, who: true,
  how: true, did: true, does: true, was: true, were: true, are: true,
  you: true, your: true, our: true, about: true, into: true, over: true,
  then: true, than: true, them: true, they: true, have: true, has: true,
  had: true, not: true, but: true, can: true, could: true, would: true,
};

function tokens(text: string): Set<string> {
  const result = new Set<string>();
  for (const token of text.toLowerCase().match(/[a-z0-9]+/g) ?? []) {
    if (token.length > 2 && !STOPWORDS[token]) result.add(token);
  }
  return result;
}

function segments(text: string): string[] {
  const pieces: string[] = [];
  for (const rawLine of text.split("\n")) {
    const line = rawLine.trim().replace(/^-+/, "").trim();
    if (!line) continue;
    for (const part of line.split(/(?<=[.!?])\s+/)) {
      const value = part.trim();
      if (value) pieces.push(value);
    }
  }
  return pieces;
}

function bestExcerpt(
  query: string,
  rows: SearchHit[],
  exact: boolean,
): [string, SearchHit | undefined] {
  const queryTokens = tokens(query);
  const phrase = query.trim().replace(/^"|"$/g, "").toLowerCase().split(/\s+/).join(" ");
  let best = "";
  let bestRow = rows[0];
  let bestScore = -1;
  for (const row of rows.slice(0, 8)) {
    for (const segment of segments(row.text || row.snippet || "")) {
      const lowered = segment.toLowerCase();
      let score: number;
      if (exact && phrase && lowered.includes(phrase)) {
        score = 10;
      } else {
        const segmentTokens = tokens(segment);
        let overlap = 0;
        for (const token of queryTokens) {
          if (segmentTokens.has(token)) overlap += 1;
        }
        score = overlap / Math.max(1, queryTokens.size);
        if (queryTokens.size > 0 && overlap === queryTokens.size) score += 0.25;
      }
      if (segment.length >= 40 && segment.length <= 360) score += 0.05;
      if (score > bestScore) {
        bestScore = score;
        best = segment.slice(0, 360);
        bestRow = row;
      }
    }
  }
  if (!best && rows.length) {
    best = (rows[0]!.text || "").replace(/\s+/g, " ").slice(0, 360);
    bestRow = rows[0];
  }
  return [best, bestRow];
}

export function composeAnswer(
  query: string,
  rows: SearchHit[],
  exact = false,
): string {
  if (!rows.length) return "I could not find that in the knowledge base.";
  const [excerpt, top] = bestExcerpt(query, rows, exact);
  const started = (top?.started_at ?? "").slice(0, 16).replace("T", " ");
  if (!excerpt) return "I found a matching conversation, but its text is empty.";
  const sessions = new Set(rows.map((row) => row.id));
  const lead = exact
    ? `I found the exact term in the conversation from ${started}.`
    : `The strongest match is in the conversation from ${started}.`;
  const others = sessions.size - 1;
  const tail =
    others > 0
      ? ` I also found related moments in ${others} other conversation${others === 1 ? "" : "s"}; the neural map highlights them.`
      : "";
  return `${lead} “${excerpt}”${tail}`;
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
  /** How the answer was produced: the model, the template, or nothing. */
  mode: "llm" | "template";
}

export class SearchService {
  readonly index: Index;
  readonly embedder: EmbeddingClient | null;
  readonly knowledgeBaseDir: string;
  readonly answerer: Answerer | null;
  private activeEmbedder: EmbeddingClient | null = null;

  constructor(options: {
    indexPath: string;
    knowledgeBaseDir: string;
    embedder: EmbeddingClient | null;
    answerer?: Answerer | null;
  }) {
    this.index = new Index(options.indexPath);
    this.knowledgeBaseDir = options.knowledgeBaseDir;
    this.embedder = options.embedder;
    this.answerer = options.answerer ?? null;
  }

  async initialize(): Promise<void> {
    let embedder = this.embedder;
    if (embedder && !(await embedder.health())) {
      log.warn(`embeddings server unavailable at ${embedder.url}; lexical only`);
      embedder = null;
    }
    try {
      await this.index.build(this.knowledgeBaseDir, { embedder });
      this.activeEmbedder = embedder;
    } catch (error) {
      log.warn("index build failed; retrying lexical only", error);
      await this.index.build(this.knowledgeBaseDir, { embedder: null });
      this.activeEmbedder = null;
    }
  }

  health(): Record<string, unknown> {
    return {
      ok: true,
      index: this.index.path,
      semantic: this.activeEmbedder !== null,
      model: this.activeEmbedder?.name ?? null,
      answer: this.answerer !== null && config.answerEnabled,
    };
  }

  async search(payload: Record<string, unknown>): Promise<SearchHit[]> {
    const query = stringField(payload, "query").trim();
    if (!query) return [];
    const limit = Math.max(1, Math.min(50, Number(payload.limit ?? 10) || 10));
    return this.index.search(query, {
      limit,
      embedder: this.activeEmbedder,
      lexicalOnly: boolField(payload, "lexical_only"),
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
    const fallback = () =>
      composeAnswer(query, rows, exact);

    if (!rows.length || !this.answerer) {
      return { answer: fallback(), sources: rows, sessions, mode: "template" };
    }
    // Exact search is a lookup, not a question: the template already quotes the
    // matched phrase verbatim, which is the point of that mode.
    if (exact || !config.answerEnabled) {
      return { answer: fallback(), sources: rows, sessions, mode: "template" };
    }
    const blocks = answerBlocks(rows);
    if (!blocks.length) {
      return { answer: fallback(), sources: rows, sessions, mode: "template" };
    }
    try {
      const answer = (await this.answerer.ask(query, blocks)).trim();
      if (!answer) {
        return { answer: fallback(), sources: rows, sessions, mode: "template" };
      }
      return {
        answer,
        // Only the excerpts that fit the prompt were numbered, so [n] in the
        // answer indexes this list.
        sources: blocks.map((block) => block.hit),
        sessions,
        mode: "llm",
      };
    } catch (error) {
      log.warn("answer generation failed; using template answer", error);
      return { answer: fallback(), sources: rows, sessions, mode: "template" };
    }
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
