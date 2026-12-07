import { createHash } from "node:crypto";
import {
  closeSync,
  existsSync,
  mkdirSync,
  openSync,
  statSync,
  truncateSync,
  writeSync,
} from "node:fs";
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

const SCHEMA_VERSION = 2;
const CHUNKER_VERSION = 1;
const CHUNK_CHARS = 800;
const FTS_LIMIT = 50;
const RRF_K = 60;
/** Chunks embedded per request while backfilling, so memory stays bounded. */
const EMBED_BATCH = 256;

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
  semantic_score: number;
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

function dot(left: Float32Array, right: Float32Array): number {
  const length = Math.min(left.length, right.length);
  let sum = 0;
  for (let i = 0; i < length; i += 1) sum += (left[i] ?? 0) * (right[i] ?? 0);
  return sum;
}

/**
 * Keeps the `k` highest scores seen so far, highest first, and reports the
 * caller's id for each. A full sort costs O(n log n); this scans once and only
 * shifts the shortlist when a chunk beats the current worst.
 */
export function topK(
  scores: ArrayLike<number>,
  k: number,
  map: (index: number) => number,
): Array<{ index: number; score: number }> {
  const best: Array<{ index: number; score: number }> = [];
  if (k <= 0) return best;
  let floor = -Infinity;
  for (let i = 0; i < scores.length; i += 1) {
    const score = scores[i]!;
    if (best.length === k && score <= floor) continue;
    let at = best.length;
    while (at > 0 && best[at - 1]!.score < score) at -= 1;
    best.splice(at, 0, { index: map(i), score });
    if (best.length > k) best.pop();
    floor = best.length === k ? best[k - 1]!.score : -Infinity;
  }
  return best;
}

/**
 * Vectors live in one flat little-endian float32 file, `dim` values per slot,
 * addressed by `vectors.slot`. Readers mmap it, so a query touches the bytes
 * in place instead of allocating a copy per row the way a per-row BLOB does.
 */
class VectorStore {
  readonly path: string;
  private bytes: Uint8Array | null = null;
  private view: Float32Array | null = null;
  private mappedLength = -1;

  constructor(path: string) {
    this.path = path;
  }

  /** Bytes already appended, whether or not a reader has mapped them. */
  size(): number {
    try {
      return statSync(this.path).size;
    } catch {
      return 0;
    }
  }

  /**
   * The whole file as one typed array, or null when it is empty. Bun.mmap
   * returns a zero-offset view, so it is always 4-byte aligned.
   */
  load(dim: number): Float32Array | null {
    if (dim <= 0) return null;
    const length = this.size();
    if (length < 4) return null;
    if (!this.view || length !== this.mappedLength) {
      this.bytes = Bun.mmap(this.path);
      this.mappedLength = this.bytes.byteLength;
      this.view = new Float32Array(
        this.bytes.buffer,
        this.bytes.byteOffset,
        Math.floor(this.mappedLength / 4),
      );
    }
    return this.view;
  }

  /** One vector as a view into the mapped file; no copy. */
  at(slot: number, dim: number): Float32Array {
    const all = this.load(dim);
    if (!all) throw new Error(`vector store ${this.path} is empty`);
    return all.subarray(slot * dim, (slot + 1) * dim);
  }

  /** Append one vector at the next slot and return that slot. */
  append(vector: Float32Array): number {
    const bytes = new Uint8Array(
      vector.buffer,
      vector.byteOffset,
      vector.byteLength,
    );
    const slot = Math.floor(this.size() / vector.byteLength);
    this.write(bytes, slot * vector.byteLength);
    return slot;
  }

  /** Drop any mapping and empty the file so the next append starts at slot 0. */
  reset(): void {
    this.bytes = null;
    this.view = null;
    this.mappedLength = -1;
    if (existsSync(this.path)) truncateSync(this.path, 0);
  }

  private write(bytes: Uint8Array, offset: number): void {
    const fd = openSync(this.path, existsSync(this.path) ? "r+" : "w+");
    try {
      writeSync(fd, bytes, 0, bytes.byteLength, offset);
    } finally {
      closeSync(fd);
    }
  }
}

/** Sessions whose `started_at` falls inside the inclusive date range. */
function dateRange(
  startDate: string | null | undefined,
  endDate: string | null | undefined,
  column: string,
): { clause: string; params: string[] } {
  const clauses: string[] = [];
  const params: string[] = [];
  // started_at is an ISO timestamp, so the bound is the end of that day.
  if (startDate) {
    clauses.push(`${column} >= ?`);
    params.push(startDate.length === 10 ? `${startDate}T00:00:00` : startDate);
  }
  if (endDate) {
    clauses.push(`${column} <= ?`);
    params.push(endDate.length === 10 ? `${endDate}T23:59:59.999` : endDate);
  }
  return { clause: clauses.join(" AND "), params };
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
  readonly vectors: VectorStore;

  constructor(path: string) {
    this.path = path;
    this.vectors = new VectorStore(`${path}.vectors.f32`);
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
      CREATE INDEX IF NOT EXISTS sessions_started ON sessions(started_at);
      CREATE TABLE IF NOT EXISTS segments (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
        kind TEXT NOT NULL,
        seq INTEGER NOT NULL,
        text TEXT NOT NULL,
        char_start INTEGER NOT NULL,
        char_end INTEGER NOT NULL,
        start_s REAL,
        end_s REAL
      );
      CREATE INDEX IF NOT EXISTS segments_session ON segments(session_id);
      CREATE TABLE IF NOT EXISTS vectors (
        slot INTEGER PRIMARY KEY,
        segment_id INTEGER NOT NULL UNIQUE
          REFERENCES segments(id) ON DELETE CASCADE
      );
      CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts
        USING fts5(text, tokenize = 'porter unicode61');
    `);
  }

  private drop(db: Database): void {
    db.exec(`
      DROP TABLE IF EXISTS segments_fts;
      DROP TABLE IF EXISTS vectors;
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

  private writeMeta(
    db: Database,
    values: Record<string, string>,
  ): void {
    const set = db.query(
      `INSERT INTO meta (key, value) VALUES (?, ?)
       ON CONFLICT(key) DO UPDATE SET value = excluded.value`,
    );
    for (const [key, value] of Object.entries(values)) set.run(key, value);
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

  /** Replace one conversation's rows and chunks inside the caller's transaction. */
  private storeSession(
    db: Database,
    path: string,
    entry: Entry,
  ): number[] {
    this.deleteSession(db, entry.id);
    db.query(
      `INSERT INTO sessions (id, path, hash, device, started_at, duration_s)
       VALUES (?, ?, ?, ?, ?, ?)`,
    ).run(
      entry.id,
      path,
      contentHash(entry),
      entry.device,
      entry.startedAt,
      entry.durationS,
    );
    return chunksForEntry(entry).map((chunk) => this.insertChunk(db, chunk));
  }

  /**
   * True when the vector file still backs every row that names a slot. A file
   * that was deleted, truncated, or left behind by an older schema fails here
   * and the caller re-embeds instead of reading garbage.
   */
  private vectorsConsistent(db: Database, dim: number): boolean {
    const row = db
      .query<{ slot: number | null; rows: number }, []>(
        "SELECT MAX(slot) AS slot, COUNT(*) AS rows FROM vectors",
      )
      .get();
    const rows = row?.rows ?? 0;
    if (!rows) return true;
    if (!dim) return false;
    const size = this.vectors.size();
    return size >= ((row?.slot ?? 0) + 1) * dim * 4 && size % (dim * 4) === 0;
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
    options: { embedder: EmbeddingSource; rebuild?: boolean },
  ): Promise<Record<string, unknown>> {
    const started = performance.now();
    const embedder = options.embedder;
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
      if (meta.embedding_model && meta.embedding_model !== embedder.name) {
        log.info("embedding model changed; rebuilding all embeddings");
        rebuild = true;
      }
      if (rebuild) {
        this.drop(db);
        this.initSchema(db);
        this.vectors.reset();
        meta = {};
      } else if (!this.vectorsConsistent(db, Number(meta.embedding_dim ?? 0))) {
        log.warn("vector store does not match the index; re-embedding all chunks");
        db.transaction(() => db.query("DELETE FROM vectors").run()).immediate();
        this.vectors.reset();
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
          if (!rebuild && existing.get(entry.id) === contentHash(entry)) continue;
          this.storeSession(db, path, entry);
          updated += 1;
        }
      }).immediate();

      let dim = Number(meta.embedding_dim ?? 0);
      const filled = await this.embedMissing(db, embedder, dim);
      const embedded = filled.embedded;
      dim = filled.dim;

      const sessions = db
        .query<{ count: number }, []>("SELECT COUNT(*) AS count FROM sessions")
        .get()!.count;
      const chunks = db
        .query<{ count: number }, []>("SELECT COUNT(*) AS count FROM segments")
        .get()!.count;
      // A chunk without a vector is invisible to semantic search, so an index
      // that cannot answer for every chunk must not report itself as built.
      const unembedded = db
        .query<{ count: number }, []>(
          `SELECT COUNT(*) AS count FROM segments s
           LEFT JOIN vectors v ON v.segment_id = s.id
           WHERE v.segment_id IS NULL`,
        )
        .get()!.count;
      if (unembedded) {
        throw new Error(
          `${unembedded} of ${chunks} chunks have no vector; the index would be incomplete`,
        );
      }

      this.writeMeta(db, {
        schema: String(SCHEMA_VERSION),
        chunker: String(CHUNKER_VERSION),
        embedding_model: embedder.name,
        embedding_dim: dim ? String(dim) : meta.embedding_dim ?? "",
        built_at: new Date().toISOString(),
        sessions: String(sessions),
        chunks: String(chunks),
      });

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

  /**
   * Index one conversation that is already on disk: chunk it, embed the chunks,
   * append their vectors. Reads a single Markdown file instead of walking the
   * archive, so the cost does not grow with the size of the knowledge base.
   */
  async ingest(
    path: string,
    options: { embedder: EmbeddingSource },
  ): Promise<Record<string, unknown>> {
    const started = performance.now();
    const embedder = options.embedder;
    // Ingesting into an index that was never built would leave every earlier
    // conversation unsearchable while looking healthy, so refuse instead.
    if (!this.exists()) {
      throw new Error(`no search index at ${this.path}; run \`bun run index\` first`);
    }
    const entry = knowledgeBase.read(path);
    const db = this.connect();
    try {
      this.initSchema(db);
      const meta = this.meta(db);
      if (
        (meta.schema && meta.schema !== String(SCHEMA_VERSION)) ||
        (meta.chunker && meta.chunker !== String(CHUNKER_VERSION))
      ) {
        throw new Error(
          `search index at ${this.path} is stale; run \`bun run index\` to rebuild`,
        );
      }

      let dim = Number(meta.embedding_dim ?? 0);
      if (meta.embedding_model && meta.embedding_model !== embedder.name) {
        log.warn(
          `embedding model changed to ${embedder.name}; dropping stale vectors, ` +
            "run `bun run index` to re-embed every conversation",
        );
        db.transaction(() => db.query("DELETE FROM vectors").run()).immediate();
        this.vectors.reset();
        dim = 0;
      } else if (!this.vectorsConsistent(db, dim)) {
        log.warn("vector store does not match the index; dropping stale vectors");
        db.transaction(() => db.query("DELETE FROM vectors").run()).immediate();
        this.vectors.reset();
        dim = 0;
      }

      const segmentIds = db
        .transaction(() => this.storeSession(db, path, entry))
        .immediate();

      const filled = await this.embedMissing(db, embedder, dim, entry.id);
      const embedded = filled.embedded;
      dim = filled.dim;
      if (embedded !== segmentIds.length) {
        throw new Error(
          `embedded ${embedded} of ${segmentIds.length} chunks for ${entry.id}`,
        );
      }

      this.writeMeta(db, {
        schema: String(SCHEMA_VERSION),
        chunker: String(CHUNKER_VERSION),
        embedding_model: embedder.name,
        embedding_dim: dim ? String(dim) : meta.embedding_dim ?? "",
        built_at: new Date().toISOString(),
      });

      return {
        index: this.path,
        session: entry.id,
        chunks: segmentIds.length,
        embedded_chunks: embedded,
        seconds: Math.round((performance.now() - started) / 10) / 100,
      };
    } finally {
      db.close();
    }
  }

  /**
   * Embed chunks that have no vector yet — the whole index for a backfill, or
   * one conversation after ingest, so the hot path never scans the archive.
   * Bytes are appended to the store before the rows that name them, so a crash
   * can only ever leave unreferenced bytes behind — never a row pointing at a
   * slot that was never written.
   */
  private async embedMissing(
    db: Database,
    embedder: EmbeddingSource,
    dim: number,
    sessionId?: string,
  ): Promise<{ embedded: number; dim: number }> {
    const filter = sessionId ? "AND s.session_id = ?" : "";
    const missing = db
      .query<{ id: number; text: string }, string[]>(
        `SELECT s.id, s.text
         FROM segments s
         LEFT JOIN vectors v ON v.segment_id = s.id
         WHERE v.segment_id IS NULL ${filter}
         ORDER BY s.id`,
      )
      .all(...(sessionId ? [sessionId] : []));
    const insert = db.query(
      "INSERT INTO vectors (slot, segment_id) VALUES (?, ?)",
    );
    let current = dim;
    let embedded = 0;
    for (let offset = 0; offset < missing.length; offset += EMBED_BATCH) {
      const batch = missing.slice(offset, offset + EMBED_BATCH);
      const vectors = await embedder.encode(batch.map((row) => row.text));
      if (vectors.length !== batch.length) {
        throw new Error(
          `embedder returned ${vectors.length} vectors for ${batch.length} chunks`,
        );
      }
      for (const vector of vectors) {
        if (!current) current = vector.length;
        if (vector.length !== current) {
          throw new Error(
            `embedding dimension changed from ${current} to ${vector.length}`,
          );
        }
      }
      const slots = vectors.map((vector) => this.vectors.append(vector));
      db.transaction(() => {
        batch.forEach((row, index) => insert.run(slots[index]!, row.id));
      }).immediate();
      embedded += batch.length;
    }
    return { embedded, dim: current };
  }

  private hasVectors(db: Database): boolean {
    return (
      db
        .query<{ one: number }, []>("SELECT 1 AS one FROM vectors LIMIT 1")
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
    const range = dateRange(startDate, endDate, "session.started_at");
    const conditions = ["segments_fts MATCH ?"];
    const params: Array<string | number> = [expression, ...range.params];
    if (range.clause) conditions.push(range.clause);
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

  /**
   * Score the question against the mapped vector file and keep only the best
   * FTS_LIMIT chunk ids; the text of those few is then read from SQLite.
   * Nothing is copied per row and nothing is sorted beyond the shortlist.
   */
  private async semanticRows(
    db: Database,
    query: string,
    embedder: EmbeddingSource,
    startDate?: string | null,
    endDate?: string | null,
  ): Promise<SemanticRow[]> {
    const range = dateRange(startDate, endDate, "session.started_at");
    const conditions = ["1 = 1"];
    const params: string[] = [...range.params];
    if (range.clause) conditions.push(range.clause);
    const ids = db
      .query<{ slot: number; segment_id: number }, string[]>(
        `SELECT v.slot, v.segment_id
         FROM vectors v
         JOIN segments g ON g.id = v.segment_id
         JOIN sessions session ON session.id = g.session_id
         WHERE ${conditions.join(" AND ")}
         ORDER BY v.slot`,
      )
      .all(...params);
    if (!ids.length) return [];
    const queryVector = (await embedder.encode([query]))[0]!;
    const dim = queryVector.length;
    const all = this.vectors.load(dim);
    if (!all || all.length < (ids[ids.length - 1]!.slot + 1) * dim) {
      throw new Error(
        `vector store ${this.vectors.path} is missing or truncated; run \`bun run index\``,
      );
    }

    const scores = new Float32Array(ids.length);
    for (let i = 0; i < ids.length; i += 1) {
      scores[i] = dot(all.subarray(ids[i]!.slot * dim, (ids[i]!.slot + 1) * dim), queryVector);
    }
    const best = topK(scores, FTS_LIMIT, (index) => ids[index]!.segment_id);
    if (!best.length) return [];

    const placeholders = best.map(() => "?").join(",");
    const rows = new Map(
      db
        .query<Omit<SemanticRow, "semantic_score">, number[]>(
          `SELECT id AS segment_id, session_id, kind, seq, text,
                  char_start, char_end, start_s, end_s
           FROM segments WHERE id IN (${placeholders})`,
        )
        .all(...best.map((hit) => hit.index))
        .map((row) => [row.segment_id, row]),
    );
    return best.flatMap((hit) => {
      const row = rows.get(hit.index);
      return row ? [{ ...row, semantic_score: hit.score }] : [];
    });
  }

  async search(
    query: string,
    options: {
      limit?: number;
      embedder: EmbeddingSource;
      exact?: boolean;
      startDate?: string | null;
      endDate?: string | null;
    },
  ): Promise<SearchHit[]> {
    const text = query.trim();
    if (!text) return [];
    if (!this.exists()) {
      throw new Error(`search index missing: ${this.path}; run \`bun run index\``);
    }
    const embedder = options.embedder;
    const limit = Math.max(1, Math.min(50, options.limit ?? 10));
    const db = this.connect();
    try {
      const meta = this.meta(db);
      // Vectors from another model are not comparable, so they must never be
      // scored against this query vector.
      if (meta.embedding_model && meta.embedding_model !== embedder.name) {
        throw new Error(
          `index was built with ${meta.embedding_model}, not ${embedder.name}; ` +
            "run `bun run index` to re-embed",
        );
      }
      // A chunk without a vector cannot be scored, so a corpus that lost its
      // vectors would answer from the lexical arm alone. Only a populated
      // corpus makes that a failure; an empty index has nothing to miss.
      const chunks = db
        .query<{ count: number }, []>("SELECT COUNT(*) AS count FROM segments")
        .get()!.count;
      if (chunks > 0 && !this.hasVectors(db)) {
        throw new Error(
          `search index at ${this.path} has no embeddings; run \`bun run index\``,
        );
      }
      const lexical = this.lexical(db, text, options.startDate, options.endDate);
      // Semantic retrieval is part of every query: a keyword-only answer to a
      // question is a different product, so it must fail rather than pass.
      const semantic = await this.semanticRows(
        db,
        text,
        embedder,
        options.startDate,
        options.endDate,
      );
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
    const range = dateRange(startDate, endDate, "s.started_at");
    const where = range.clause ? `WHERE ${range.clause}` : "";
    const dateParams = range.params;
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

      const rowConditions = ["1 = 1"];
      const rowParams: string[] = [...dateParams];
      if (range.clause) rowConditions.push(range.clause);
      const rows = db
        .query<
          {
            segment_id: number;
            session_id: string;
            kind: string;
            seq: number;
            text: string;
            slot: number;
          },
          string[]
        >(
          `SELECT g.id AS segment_id, g.session_id, g.kind, g.seq,
                  g.text, v.slot
           FROM segments g
           JOIN vectors v ON v.segment_id = g.id
           JOIN sessions s ON s.id = g.session_id
           WHERE ${rowConditions.join(" AND ")}
           ORDER BY g.session_id, g.kind, g.seq`,
        )
        .all(...rowParams);

      // k-means needs a dense array per point; the sidecar is only mapped for
      // the duration of this call, so reading is a view, not a copy.
      const dim = Number(this.meta(db).embedding_dim ?? 0);
      const all = dim > 0 ? this.vectors.load(dim) : null;
      const vectors = rows.flatMap((row) => {
        if (!all || (row.slot + 1) * dim > all.length) return [];
        return [all.subarray(row.slot * dim, (row.slot + 1) * dim)];
      });
      if (vectors.length !== rows.length) {
        log.warn("vector store does not cover every chunk; run `bun run index`");
        return { nodes: [], links: [], clusters: [], days };
      }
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
