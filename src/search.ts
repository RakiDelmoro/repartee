import { createHash } from "node:crypto";
import { existsSync, mkdirSync } from "node:fs";
import { dirname } from "node:path";
import { Database } from "bun:sqlite";

import { logger } from "./log.ts";
import * as knowledgeBase from "./knowledge-base.ts";
import type {
  Entry,
  NeuralData,
  NeuralLink,
  NeuralNode,
  SearchHit,
  TopicCluster,
} from "./types.ts";

const log = logger("search");

const SCHEMA_VERSION = 1;
const CHUNKER_VERSION = 1;
const CHUNK_CHARS = 800;
const FTS_LIMIT = 50;
const RRF_K = 60;

const ASR_FILLERS: Record<string, true> = {
  okay: true, yeah: true, yes: true, right: true, know: true, think: true,
  going: true, gonna: true, actually: true, maybe: true, thing: true,
  things: true, really: true, well: true, watching: true, house: true,
  patio: true, guy: true, guys: true, like: true, just: true, so: true,
  now: true, only: true, back: true, one: true, two: true, out: true,
  up: true, down: true, get: true, got: true, make: true, made: true,
  want: true, need: true, much: true, could: true, would: true,
  should: true, come: true, don: true, week: true, speech: true,
  phase: true, january: true, february: true, march: true, april: true,
  may: true, june: true, july: true, august: true, september: true,
  october: true, november: true, december: true,
};

const STOPWORDS: Record<string, true> = {
  ...ASR_FILLERS,
  the: true, and: true, for: true, that: true, this: true, with: true,
  from: true, where: true, what: true, when: true, which: true, who: true,
  how: true, did: true, does: true, was: true, were: true, are: true,
  you: true, your: true, our: true, about: true, into: true, over: true,
  then: true, than: true, them: true, they: true, have: true, has: true,
  had: true, not: true, but: true, can: true, will: true, been: true,
  their: true, there: true, these: true, those: true, also: true,
  its: true, "it's": true, "i'm": true,
};

export interface Chunk {
  sessionId: string;
  kind: string;
  seq: number;
  text: string;
  charStart: number;
  charEnd: number;
  startS: number | null;
  endS: number | null;
}

interface LexicalRow {
  segment_id: number;
  session_id: string;
  kind: string;
  seq: number;
  text: string;
  char_start: number;
  char_end: number;
  start_s: number | null;
  end_s: number | null;
  bm: number;
}

interface SemanticRow {
  segment_id: number;
  session_id: string;
  kind: string;
  seq: number;
  text: string;
  char_start: number;
  char_end: number;
  start_s: number | null;
  end_s: number | null;
  embedding: Uint8Array;
}

interface FusedRow extends Omit<LexicalRow, "bm"> {
  score: number;
  matched_by: string;
  semantic_score?: number;
}

function sentenceSpans(text: string): Array<[number, number]> {
  const spans: Array<[number, number]> = [];
  for (const match of text.matchAll(/[^.!?]+(?:[.!?]+|$)/g)) {
    const raw = match[0];
    const startOffset = match.index ?? 0;
    const stripped = raw.trim();
    if (!stripped) continue;
    const start = startOffset + (raw.length - raw.trimStart().length);
    spans.push([start, start + stripped.length]);
  }
  return spans;
}

export function chunkText(
  text: string,
  options: {
    limit?: number;
    sessionId?: string;
    kind?: string;
    startedAtS?: number;
    durationS?: number | null;
  } = {},
): Chunk[] {
  const limit = options.limit ?? CHUNK_CHARS;
  const sessionId = options.sessionId ?? "";
  const kind = options.kind ?? "transcript";
  const startedAtS = options.startedAtS ?? 0;
  const durationS = options.durationS ?? null;
  const trimmed = text.trim();
  if (!trimmed) return [];

  let spans = sentenceSpans(trimmed);
  if (!spans.length) spans = [[0, trimmed.length]];

  const groups: Array<[number, number]> = [];
  let [start, end] = spans[0]!;
  for (const [nextStart, nextEnd] of spans.slice(1)) {
    if (nextEnd - start <= limit) {
      end = nextEnd;
    } else {
      groups.push([start, end]);
      start = nextStart;
      end = nextEnd;
    }
  }
  groups.push([start, end]);

  const pieces: Array<[number, number]> = [];
  for (const [groupStart, groupEnd] of groups) {
    let left = groupStart;
    const right = groupEnd;
    while (right - left > limit) {
      let cut = left + limit;
      const space = trimmed.lastIndexOf(" ", cut - 1);
      if (space > left + limit / 2) cut = space;
      pieces.push([left, cut]);
      left = cut;
      while (left < right && /\s/.test(trimmed[left] ?? "")) left += 1;
    }
    pieces.push([left, right]);
  }

  const chunks: Chunk[] = [];
  const total = trimmed.length;
  pieces.forEach(([pieceStart, pieceEnd], seq) => {
    const body = trimmed.slice(pieceStart, pieceEnd).trim();
    if (!body) return;
    const chunkStart =
      durationS && total ? startedAtS + (durationS * pieceStart) / total : null;
    const chunkEnd =
      durationS && total ? startedAtS + (durationS * pieceEnd) / total : null;
    chunks.push({
      sessionId,
      kind,
      seq,
      text: body,
      charStart: pieceStart,
      charEnd: pieceEnd,
      startS: chunkStart,
      endS: chunkEnd,
    });
  });
  return chunks;
}

export function chunksForEntry(entry: Entry): Chunk[] {
  const chunks: Chunk[] = [];
  if (entry.summary.trim()) {
    chunks.push(
      ...chunkText(entry.summary, {
        sessionId: entry.id,
        kind: "summary",
        durationS: entry.durationS,
      }),
    );
  }
  chunks.push(
    ...chunkText(entry.transcript, {
      sessionId: entry.id,
      kind: "transcript",
      durationS: entry.durationS,
    }),
  );
  return chunks;
}

export function contentHash(entry: Entry): string {
  return createHash("sha256")
    .update(
      JSON.stringify([
        entry.id,
        entry.startedAt,
        entry.endedAt,
        entry.durationS,
        entry.device,
        entry.model,
        entry.status,
        entry.summary,
        entry.transcript,
      ]),
    )
    .digest("hex");
}

export function ftsQuery(query: string): string {
  const phrases = [...query.matchAll(/"([^"]+)"/g)]
    .map((match) => match[1]?.trim() ?? "")
    .filter(Boolean)
    .map((phrase) => `"${phrase.replaceAll('"', '""')}"`);
  const bare = query.replace(/"[^"]+"/g, " ");
  const terms = [...bare.matchAll(/[A-Za-z0-9_]+/g)].map(
    (match) => match[0],
  );
  return [...phrases, ...terms.map((term) => `"${term}"`)].join(" OR ");
}

export function reciprocalRankFusion(
  lexical: LexicalRow[],
  semantic: SemanticRow[],
  options: { k?: number; lexicalBoost?: number } = {},
): FusedRow[] {
  const k = options.k ?? RRF_K;
  const lexicalBoost = options.lexicalBoost ?? 1;
  const merged = new Map<number, FusedRow>();
  const add = (
    row: LexicalRow | SemanticRow,
    score: number,
    matchedBy: string,
  ) => {
    const current = merged.get(row.segment_id) ?? {
      segment_id: row.segment_id,
      session_id: row.session_id,
      kind: row.kind,
      seq: row.seq,
      text: row.text,
      char_start: row.char_start,
      char_end: row.char_end,
      start_s: row.start_s,
      end_s: row.end_s,
      score: 0,
      matched_by: "",
    };
    current.score += score;
    current.matched_by = current.matched_by
      ? `${current.matched_by}+${matchedBy}`
      : matchedBy;
    merged.set(row.segment_id, current);
  };
  lexical.forEach((row, index) => add(row, lexicalBoost / (k + index + 1), "lexical"));
  semantic.forEach((row, index) => add(row, 1 / (k + index + 1), "semantic"));
  return [...merged.values()]
    .map((row) => ({
      ...row,
      matched_by: row.matched_by
        .split("+")
        .sort()
        .join("+"),
    }))
    .sort((a, b) => b.score - a.score);
}

function vectorFromBlob(blob: Uint8Array): Float32Array {
  return new Float32Array(
    blob.buffer,
    blob.byteOffset,
    Math.floor(blob.byteLength / 4),
  );
}

function blobFromVector(vector: Float32Array): Uint8Array {
  return new Uint8Array(vector.buffer, vector.byteOffset, vector.byteLength);
}

function dot(left: Float32Array, right: Float32Array): number {
  const length = Math.min(left.length, right.length);
  let sum = 0;
  for (let i = 0; i < length; i += 1) sum += (left[i] ?? 0) * (right[i] ?? 0);
  return sum;
}

function kmeans(vectors: Float32Array[], k: number, iterations = 25): number[] {
  if (!vectors.length) return [];
  const count = vectors.length;
  const clusters = Math.min(k, count);
  const centroids = Array.from({ length: clusters }, (_, index) => {
    const source = vectors[Math.floor((index * count) / clusters)]!;
    return Float32Array.from(source);
  });
  const labels = new Array<number>(count).fill(0);
  for (let iteration = 0; iteration < iterations; iteration += 1) {
    let changed = false;
    for (let i = 0; i < count; i += 1) {
      let best = 0;
      let bestDistance = Infinity;
      for (let c = 0; c < clusters; c += 1) {
        const distance = 1 - dot(vectors[i]!, centroids[c]!);
        if (distance < bestDistance) {
          bestDistance = distance;
          best = c;
        }
      }
      if (labels[i] !== best) {
        labels[i] = best;
        changed = true;
      }
    }
    const sums = Array.from({ length: clusters }, () =>
      new Float32Array(vectors[0]!.length),
    );
    const counts = new Array<number>(clusters).fill(0);
    for (let i = 0; i < count; i += 1) {
      const label = labels[i]!;
      counts[label] = (counts[label] ?? 0) + 1;
      for (let d = 0; d < sums[label]!.length; d += 1) {
        sums[label]![d] = (sums[label]![d] ?? 0) + (vectors[i]![d] ?? 0);
      }
    }
    for (let c = 0; c < clusters; c += 1) {
      if (!counts[c]) continue;
      for (let d = 0; d < centroids[c]!.length; d += 1) {
        centroids[c]![d] = (sums[c]![d] ?? 0) / counts[c]!;
      }
    }
    if (!changed) break;
  }
  return labels;
}

export interface EmbeddingSource {
  name: string;
  dim: number;
  encode(texts: string[]): Promise<Float32Array[]>;
}

export class Index {
  readonly path: string;

  constructor(path: string) {
    this.path = path;
  }

  exists(): boolean {
    return existsSync(this.path);
  }

  private connect(): Database {
    mkdirSync(dirname(this.path), { recursive: true });
    const db = new Database(this.path);
    db.exec("PRAGMA foreign_keys = ON");
    db.exec("PRAGMA journal_mode = WAL");
    db.exec("PRAGMA busy_timeout = 5000");
    return db;
  }

  private initSchema(db: Database): void {
    db.exec(`
      CREATE TABLE IF NOT EXISTS meta (
        key TEXT PRIMARY KEY,
        value TEXT
      );
      CREATE TABLE IF NOT EXISTS sessions (
        id TEXT PRIMARY KEY,
        path TEXT NOT NULL,
        hash TEXT NOT NULL,
        device TEXT,
        started_at TEXT,
        duration_s REAL
      );
      CREATE TABLE IF NOT EXISTS segments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        kind TEXT NOT NULL,
        seq INTEGER NOT NULL,
        text TEXT NOT NULL,
        char_start INTEGER NOT NULL,
        char_end INTEGER NOT NULL,
        start_s REAL,
        end_s REAL,
        embedding BLOB,
        dim INTEGER,
        model TEXT
      );
      CREATE INDEX IF NOT EXISTS segments_session ON segments(session_id);
      CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts
        USING fts5(text, tokenize = 'porter unicode61');
    `);
  }

  private drop(db: Database): void {
    db.exec(`
      DROP TABLE IF EXISTS segments_fts;
      DROP TABLE IF EXISTS segments;
      DROP TABLE IF EXISTS sessions;
      DROP TABLE IF EXISTS meta;
    `);
  }

  private meta(db: Database): Record<string, string> {
    const rows = db.query<{ key: string; value: string }, []>(
      "SELECT key, value FROM meta",
    ).all();
    return Object.fromEntries(rows.map((row) => [row.key, row.value]));
  }

  private deleteSession(db: Database, sessionId: string): void {
    const ids = db.query<{ id: number }, [string]>(
      "SELECT id FROM segments WHERE session_id = ?",
    ).all(sessionId);
    for (const { id } of ids) {
      db.query("DELETE FROM segments_fts WHERE rowid = ?").run(id);
    }
    db.query("DELETE FROM segments WHERE session_id = ?").run(sessionId);
    db.query("DELETE FROM sessions WHERE id = ?").run(sessionId);
  }

  private insertChunk(db: Database, chunk: Chunk): number {
    const result = db.query(
      `INSERT INTO segments
         (session_id, kind, seq, text, char_start, char_end, start_s, end_s)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
    ).run(
      chunk.sessionId,
      chunk.kind,
      chunk.seq,
      chunk.text,
      chunk.charStart,
      chunk.charEnd,
      chunk.startS,
      chunk.endS,
    );
    const segmentId = Number(result.lastInsertRowid);
    db.query("INSERT INTO segments_fts (rowid, text) VALUES (?, ?)").run(
      segmentId,
      chunk.text,
    );
    return segmentId;
  }

  async build(
    root: string,
    options: { embedder?: EmbeddingSource | null; rebuild?: boolean } = {},
  ): Promise<Record<string, unknown>> {
    const started = performance.now();
    const embedder = options.embedder ?? null;
    let rebuild = options.rebuild ?? false;
    const db = this.connect();
    try {
      this.initSchema(db);
      let meta = this.meta(db);
      if (meta.schema && meta.schema !== String(SCHEMA_VERSION)) {
        log.info("index schema changed; rebuilding");
        rebuild = true;
      }
      if (meta.chunker && meta.chunker !== String(CHUNKER_VERSION)) {
        log.info("chunker changed; rebuilding");
        rebuild = true;
      }
      if (
        embedder &&
        meta.embedding_model &&
        meta.embedding_model !== embedder.name
      ) {
        log.info("embedding model changed; rebuilding all embeddings");
        rebuild = true;
      }
      if (rebuild) {
        this.drop(db);
        this.initSchema(db);
        meta = {};
      }

      const entries = knowledgeBase.walk(root);
      const existing = new Map(
        db
          .query<{ id: string; hash: string }, []>("SELECT id, hash FROM sessions")
          .all()
          .map((row) => [row.id, row.hash]),
      );

      let removed = 0;
      let updated = 0;
      db.transaction(() => {
        for (const row of db
          .query<{ id: string; path: string }, []>(
            "SELECT id, path FROM sessions",
          )
          .all()) {
          if (!existsSync(row.path)) {
            this.deleteSession(db, row.id);
            removed += 1;
          }
        }

        for (const { path, entry } of entries) {
          const digest = contentHash(entry);
          if (!rebuild && existing.get(entry.id) === digest) continue;
          this.deleteSession(db, entry.id);
          db.query(
            `INSERT INTO sessions (id, path, hash, device, started_at, duration_s)
             VALUES (?, ?, ?, ?, ?, ?)`,
          ).run(
            entry.id,
            path,
            digest,
            entry.device,
            entry.startedAt,
            entry.durationS,
          );
          for (const chunk of chunksForEntry(entry)) {
            this.insertChunk(db, chunk);
          }
          updated += 1;
        }
      })();

      let embedded = 0;
      if (embedder) {
        const missing = db
          .query<{ id: number; text: string }, []>(
            "SELECT id, text FROM segments WHERE embedding IS NULL",
          )
          .all();
        const vectors = await embedder.encode(missing.map((row) => row.text));
        for (let i = 0; i < missing.length; i += 1) {
          const vector = vectors[i]!;
          db.query(
            "UPDATE segments SET embedding = ?, dim = ?, model = ? WHERE id = ?",
          ).run(blobFromVector(vector), vector.length, embedder.name, missing[i]!.id);
        }
        embedded = missing.length;
      }

      const sessions = db
        .query<{ count: number }, []>("SELECT COUNT(*) AS count FROM sessions")
        .get()!.count;
      const chunks = db
        .query<{ count: number }, []>("SELECT COUNT(*) AS count FROM segments")
        .get()!.count;

      const nextMeta: Record<string, string> = {
        schema: String(SCHEMA_VERSION),
        chunker: String(CHUNKER_VERSION),
        embedding_model: embedder?.name ?? meta.embedding_model ?? "",
        embedding_dim:
          embedder?.dim ? String(embedder.dim) : meta.embedding_dim ?? "",
        built_at: new Date().toISOString(),
        sessions: String(sessions),
        chunks: String(chunks),
      };
      for (const [key, value] of Object.entries(nextMeta)) {
        db.query(
          `INSERT INTO meta (key, value) VALUES (?, ?)
           ON CONFLICT(key) DO UPDATE SET value = excluded.value`,
        ).run(key, value);
      }

      return {
        index: this.path,
        sessions,
        chunks,
        updated_sessions: updated,
        removed_sessions: removed,
        embedded_chunks: embedded,
        seconds: Math.round((performance.now() - started) / 10) / 100,
      };
    } finally {
      db.close();
    }
  }

  private hasEmbeddings(db: Database): boolean {
    return (
      db
        .query<{ one: number }, []>(
          "SELECT 1 AS one FROM segments WHERE embedding IS NOT NULL LIMIT 1",
        )
        .get() !== null
    );
  }

  private lexical(
    db: Database,
    query: string,
    startDate?: string | null,
    endDate?: string | null,
  ): LexicalRow[] {
    const expression = ftsQuery(query);
    if (!expression) return [];
    const conditions = ["segments_fts MATCH ?"];
    const params: Array<string | number> = [expression];
    if (startDate) {
      conditions.push("substr(session.started_at, 1, 10) >= ?");
      params.push(startDate);
    }
    if (endDate) {
      conditions.push("substr(session.started_at, 1, 10) <= ?");
      params.push(endDate);
    }
    params.push(FTS_LIMIT);
    try {
      return db
        .query<LexicalRow, Array<string | number>>(
          `SELECT s.id AS segment_id, s.session_id, s.kind, s.seq,
                  s.text, s.char_start, s.char_end, s.start_s, s.end_s,
                  bm25(segments_fts) AS bm
           FROM segments_fts
           JOIN segments s ON s.id = segments_fts.rowid
           JOIN sessions session ON session.id = s.session_id
           WHERE ${conditions.join(" AND ")}
           ORDER BY bm
           LIMIT ?`,
        )
        .all(...params);
    } catch (error) {
      log.warn(`invalid FTS query: ${query}`, error);
      return [];
    }
  }

  private async semanticRows(
    db: Database,
    query: string,
    embedder: EmbeddingSource,
    startDate?: string | null,
    endDate?: string | null,
  ): Promise<SemanticRow[]> {
    const conditions = ["g.embedding IS NOT NULL"];
    const params: string[] = [];
    if (startDate) {
      conditions.push("substr(session.started_at, 1, 10) >= ?");
      params.push(startDate);
    }
    if (endDate) {
      conditions.push("substr(session.started_at, 1, 10) <= ?");
      params.push(endDate);
    }
    const rows = db
      .query<SemanticRow, string[]>(
        `SELECT g.id AS segment_id, g.session_id, g.kind, g.seq, g.text,
                g.char_start, g.char_end, g.start_s, g.end_s, g.embedding
         FROM segments g
         JOIN sessions session ON session.id = g.session_id
         WHERE ${conditions.join(" AND ")}`,
      )
      .all(...params);
    if (!rows.length) return [];
    const queryVector = (await embedder.encode([query]))[0]!;
    return rows
      .map((row) => ({
        row,
        score: dot(vectorFromBlob(row.embedding), queryVector),
      }))
      .sort((left, right) => right.score - left.score)
      .slice(0, FTS_LIMIT)
      .map(({ row, score }) => ({ ...row, semantic_score: score }));
  }

  async search(
    query: string,
    options: {
      limit?: number;
      embedder?: EmbeddingSource | null;
      lexicalOnly?: boolean;
      exact?: boolean;
      startDate?: string | null;
      endDate?: string | null;
    } = {},
  ): Promise<SearchHit[]> {
    const text = query.trim();
    if (!text) return [];
    if (!this.exists()) {
      throw new Error(`search index missing: ${this.path}; run \`bun run index\``);
    }
    const limit = Math.max(1, Math.min(50, options.limit ?? 10));
    const db = this.connect();
    try {
      const lexical = this.lexical(db, text, options.startDate, options.endDate);
      const meta = this.meta(db);
      const semanticEmbedder =
        options.embedder &&
        (!meta.embedding_model || meta.embedding_model === options.embedder.name)
          ? options.embedder
          : null;
      let semantic: SemanticRow[] = [];
      if (
        !options.lexicalOnly &&
        !options.exact &&
        semanticEmbedder &&
        this.hasEmbeddings(db)
      ) {
        try {
          semantic = await this.semanticRows(
            db,
            text,
            semanticEmbedder,
            options.startDate,
            options.endDate,
          );
        } catch (error) {
          log.warn("semantic search unavailable; using lexical only", error);
        }
      }
      const fused = reciprocalRankFusion(lexical, semantic, {
        lexicalBoost: options.exact ? 2 : 1,
      }).slice(0, limit);
      if (!fused.length) return [];

      const sessionIds = [...new Set(fused.map((row) => row.session_id))];
      const placeholders = sessionIds.map(() => "?").join(",");
      const sessions = new Map(
        db
          .query<
            {
              id: string;
              path: string;
              device: string;
              started_at: string | null;
              duration_s: number | null;
            },
            string[]
          >(
            `SELECT id, path, device, started_at, duration_s
             FROM sessions WHERE id IN (${placeholders})`,
          )
          .all(...sessionIds)
          .map((row) => [row.id, row]),
      );

      return fused.map((row) => {
        const session = sessions.get(row.session_id);
        const textValue = row.text;
        return {
          id: row.session_id,
          path: session?.path ?? null,
          device: session?.device ?? null,
          started_at: session?.started_at ?? null,
          duration_s: session?.duration_s ?? null,
          kind: row.kind,
          seq: row.seq,
          segment_id: row.segment_id,
          start_s: row.start_s,
          end_s: row.end_s,
          snippet:
            textValue.length > 400 ? `${textValue.slice(0, 400)}…` : textValue,
          text: textValue,
          score: Math.round(row.score * 1_000_000) / 1_000_000,
          matched_by: row.matched_by,
        };
      });
    } finally {
      db.close();
    }
  }

  async neural(options: {
    maxClusters?: number;
    startDate?: string | null;
    endDate?: string | null;
  } = {}): Promise<NeuralData> {
    if (!this.exists()) {
      throw new Error(`search index missing: ${this.path}; run \`bun run index\``);
    }
    const startDate = options.startDate;
    const endDate = options.endDate;
    const dateConditions: string[] = [];
    const dateParams: string[] = [];
    if (startDate) {
      dateConditions.push("substr(s.started_at, 1, 10) >= ?");
      dateParams.push(startDate);
    }
    if (endDate) {
      dateConditions.push("substr(s.started_at, 1, 10) <= ?");
      dateParams.push(endDate);
    }
    const where = dateConditions.length
      ? `WHERE ${dateConditions.join(" AND ")}`
      : "";
    const db = this.connect();
    try {
      const days = db
        .query<{ day: string }, []>(
          `SELECT DISTINCT substr(started_at, 1, 10) AS day
           FROM sessions WHERE started_at IS NOT NULL ORDER BY day`,
        )
        .all()
        .map((row) => row.day);

      const sessions = db
        .query<
          {
            id: string;
            path: string;
            device: string;
            started_at: string | null;
            duration_s: number | null;
            segments: number;
            summary: string | null;
          },
          string[]
        >(
          `SELECT s.id, s.path, s.device, s.started_at, s.duration_s,
                  COUNT(g.id) AS segments,
                  MIN(CASE WHEN g.kind = 'summary' THEN g.text END) AS summary
           FROM sessions s
           LEFT JOIN segments g ON g.session_id = s.id
           ${where}
           GROUP BY s.id
           ORDER BY s.started_at, s.id`,
        )
        .all(...dateParams);
      if (!sessions.length) {
        return { nodes: [], links: [], clusters: [], days };
      }

      const rowConditions = ["g.embedding IS NOT NULL"];
      const rowParams: string[] = [];
      if (startDate) {
        rowConditions.push("substr(s.started_at, 1, 10) >= ?");
        rowParams.push(startDate);
      }
      if (endDate) {
        rowConditions.push("substr(s.started_at, 1, 10) <= ?");
        rowParams.push(endDate);
      }
      const rows = db
        .query<
          {
            segment_id: number;
            session_id: string;
            kind: string;
            seq: number;
            text: string;
            embedding: Uint8Array;
          },
          string[]
        >(
          `SELECT g.id AS segment_id, g.session_id, g.kind, g.seq,
                  g.text, g.embedding
           FROM segments g
           JOIN sessions s ON s.id = g.session_id
           WHERE ${rowConditions.join(" AND ")}
           ORDER BY g.session_id, g.kind, g.seq`,
        )
        .all(...rowParams);

      const vectors = rows.map((row) => vectorFromBlob(row.embedding));
      const labels =
        rows.length >= 4
          ? kmeans(
              vectors,
              Math.min(
                options.maxClusters ?? 6,
                Math.max(2, Math.round(rows.length / 24)),
                rows.length,
              ),
            )
          : new Array<number>(rows.length).fill(0);

      const clusterTokens = new Map<number, Map<string, number>>();
      const pointCounts = new Map<number, number>();
      labels.forEach((label) => {
        pointCounts.set(label, (pointCounts.get(label) ?? 0) + 1);
      });
      rows.forEach((row, index) => {
        const label = labels[index]!;
        const counter = clusterTokens.get(label) ?? new Map<string, number>();
        for (const token of row.text.toLowerCase().match(/[a-z0-9]+/g) ?? []) {
          if (token.length <= 2 || STOPWORDS[token]) continue;
          counter.set(token, (counter.get(token) ?? 0) + 1);
        }
        clusterTokens.set(label, counter);
      });

      const documentFrequency = new Map<string, number>();
      for (const counter of clusterTokens.values()) {
        for (const token of counter.keys()) {
          documentFrequency.set(token, (documentFrequency.get(token) ?? 0) + 1);
        }
      }
      const clusterCount = Math.max(1, clusterTokens.size);
      let averageTerms = 0;
      for (const counter of clusterTokens.values()) {
        for (const count of counter.values()) averageTerms += count;
      }
      averageTerms /= clusterCount;

      const clusters: TopicCluster[] = [];
      for (const [clusterId, counter] of [...clusterTokens.entries()].sort(
        (left, right) => left[0] - right[0],
      )) {
        let total = 0;
        for (const count of counter.values()) total += count;
        total = Math.max(1, total);
        const scored = [...counter.entries()]
          .map(([term, count]) => [
            term,
            (count / total) *
              Math.log(1 + averageTerms / Math.max(1, documentFrequency.get(term) ?? 1)),
            count,
          ] as const)
          .sort(
            (left, right) =>
              right[1] - left[1] ||
              right[2] - left[2] ||
              (left[0] < right[0] ? 1 : -1),
          );
        const minimum = (pointCounts.get(clusterId) ?? 0) >= 10 ? 3 : 1;
        const terms = scored
          .filter((entry) => entry[2] >= minimum)
          .slice(0, 2)
          .map((entry) => entry[0]);
        clusters.push({
          id: clusterId,
          count: pointCounts.get(clusterId) ?? 0,
          label: terms.length ? terms.join(" / ") : "misc",
        });
      }

      const sessionClusterCounts = new Map<string, Map<number, number>>();
      rows.forEach((row, index) => {
        const counts =
          sessionClusterCounts.get(row.session_id) ?? new Map<number, number>();
        const label = labels[index]!;
        counts.set(label, (counts.get(label) ?? 0) + 1);
        sessionClusterCounts.set(row.session_id, counts);
      });
      const sessionClusters = new Map<string, number>();
      for (const [sessionId, counts] of sessionClusterCounts) {
        const best = [...counts.entries()].sort(
          (left, right) => right[1] - left[1] || left[0] - right[0],
        )[0];
        if (best) sessionClusters.set(sessionId, best[0]);
      }

      const nodes: NeuralNode[] = sessions.map((session) => ({
        id: session.id,
        label: session.started_at
          ? session.started_at.slice(0, 16).replace("T", " ")
          : session.id,
        started_at: session.started_at,
        duration_s: session.duration_s,
        segments: session.segments,
        summary: (session.summary ?? "").slice(0, 180),
        cluster: sessionClusters.get(session.id) ?? 0,
      }));

      const summaries = new Map<string, Float32Array[]>();
      const allVectors = new Map<string, Float32Array[]>();
      rows.forEach((row, index) => {
        const vector = vectors[index]!;
        const all = allVectors.get(row.session_id) ?? [];
        all.push(vector);
        allVectors.set(row.session_id, all);
        if (row.kind === "summary") {
          const list = summaries.get(row.session_id) ?? [];
          list.push(vector);
          summaries.set(row.session_id, list);
        }
      });

      const vectorIds = sessions
        .map((session) => session.id)
        .filter(
          (id) => (summaries.get(id)?.length ?? 0) > 0 || (allVectors.get(id)?.length ?? 0) > 0,
        );
      const links: NeuralLink[] = [];
      if (vectorIds.length > 1) {
        const sessionVectors = vectorIds.map((id) => {
          const candidates = summaries.get(id)?.length
            ? summaries.get(id)!
            : allVectors.get(id)!;
          const mean = new Float32Array(candidates[0]!.length);
          for (const vector of candidates) {
            for (let d = 0; d < mean.length; d += 1) {
              mean[d] = (mean[d] ?? 0) + (vector[d] ?? 0) / candidates.length;
            }
          }
          let norm = 0;
          for (const value of mean) norm += value * value;
          norm = Math.sqrt(norm) || 1;
          for (let d = 0; d < mean.length; d += 1) mean[d] = (mean[d] ?? 0) / norm;
          return mean;
        });
        const candidates: Array<{ score: number; left: string; right: string }> =
          [];
        for (let i = 0; i < vectorIds.length; i += 1) {
          for (let j = i + 1; j < vectorIds.length; j += 1) {
            const score = dot(sessionVectors[i]!, sessionVectors[j]!);
            if (score >= 0.45) {
              candidates.push({ score, left: vectorIds[i]!, right: vectorIds[j]! });
            }
          }
        }
        candidates.sort((a, b) => b.score - a.score);
        const degree = new Map(vectorIds.map((id) => [id, 0]));
        for (const { score, left, right } of candidates) {
          if ((degree.get(left) ?? 0) >= 3 || (degree.get(right) ?? 0) >= 3) {
            continue;
          }
          links.push({
            source: left,
            target: right,
            weight: Math.round(score * 10_000) / 10_000,
            kind: "semantic",
          });
          degree.set(left, (degree.get(left) ?? 0) + 1);
          degree.set(right, (degree.get(right) ?? 0) + 1);
        }
      }

      return { nodes, links, clusters, days };
    } finally {
      db.close();
    }
  }
}
