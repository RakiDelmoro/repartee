"""Hybrid search over the Markdown knowledge base.

Markdown is the source of truth.  This module keeps a disposable SQLite index
with two retrieval signals:

* FTS5/BM25 for exact words, names, and numbers;
* Granite embeddings for meaning when the wording differs.

Results are merged with reciprocal rank fusion.  The embedding model is loaded
for indexing and semantic queries only; lexical search remains available when
the model or its vectors are absent.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from . import knowledge_base

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1
CHUNKER_VERSION = 1
CHUNK_CHARS = 800
FTS_LIMIT = 50
RRF_K = 60
EMBED_BATCH = 16
EMBED_MAX_TOKENS = 512

_ASR_FILLERS = {
    "okay", "yeah", "yes", "right", "know", "think", "going", "gonna",
    "actually", "maybe", "thing", "things", "really", "well", "watching",
    "house", "patio", "guy", "guys", "like", "just", "so", "now", "only",
    "back", "one", "two", "out", "up", "down", "get", "got", "make",
    "made", "want", "need", "much", "could", "would", "should", "come", "don", "week", "speech", "phase",
    "january", "february", "march", "april", "may", "june", "july",
    "august", "september", "october", "november", "december",
}


@dataclass(frozen=True)
class Chunk:
    session_id: str
    kind: str
    seq: int
    text: str
    char_start: int
    char_end: int
    start_s: float | None
    end_s: float | None


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for match in re.finditer(r"[^.!?]+(?:[.!?]+|$)", text):
        raw = match.group()
        stripped = raw.strip()
        if not stripped:
            continue
        start = match.start() + (len(raw) - len(raw.lstrip()))
        spans.append((start, start + len(stripped)))
    return spans


def chunk_text(
    text: str,
    *,
    limit: int = CHUNK_CHARS,
    session_id: str = "",
    kind: str = "transcript",
    started_at_s: float = 0.0,
    duration_s: float | None = None,
) -> list[Chunk]:
    """Split text on sentence boundaries, then hard-split oversized sentences."""
    text = text.strip()
    if not text:
        return []

    spans = _sentence_spans(text)
    if not spans:
        spans = [(0, len(text))]

    groups: list[tuple[int, int]] = []
    start, end = spans[0]
    for next_start, next_end in spans[1:]:
        if next_end - start <= limit:
            end = next_end
        else:
            groups.append((start, end))
            start, end = next_start, next_end
    groups.append((start, end))

    pieces: list[tuple[int, int]] = []
    for start, end in groups:
        while end - start > limit:
            cut = start + limit
            space = text.rfind(" ", start + limit // 2, cut)
            if space > start:
                cut = space
            pieces.append((start, cut))
            start = cut
            while start < end and text[start].isspace():
                start += 1
        pieces.append((start, end))

    chunks: list[Chunk] = []
    total = len(text)
    for seq, (start, end) in enumerate(pieces):
        body = text[start:end].strip()
        if not body:
            continue
        if duration_s and total:
            chunk_start = started_at_s + duration_s * start / total
            chunk_end = started_at_s + duration_s * end / total
        else:
            chunk_start = chunk_end = None
        chunks.append(
            Chunk(
                session_id=session_id,
                kind=kind,
                seq=seq,
                text=body,
                char_start=start,
                char_end=end,
                start_s=chunk_start,
                end_s=chunk_end,
            )
        )
    return chunks


def chunks_for_entry(entry: knowledge_base.Entry) -> list[Chunk]:
    result: list[Chunk] = []
    if entry.summary.strip():
        result.extend(
            chunk_text(
                entry.summary,
                session_id=entry.id,
                kind="summary",
                duration_s=entry.duration_s,
            )
        )
    result.extend(
        chunk_text(
            entry.transcript,
            session_id=entry.id,
            kind="transcript",
            duration_s=entry.duration_s,
        )
    )
    return result


def content_hash(entry: knowledge_base.Entry) -> str:
    payload = {
        "id": entry.id,
        "started_at": entry.started_at,
        "ended_at": entry.ended_at,
        "duration_s": entry.duration_s,
        "device": entry.device,
        "model": entry.model,
        "status": entry.status,
        "summary": entry.summary,
        "transcript": entry.transcript,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def fts_query(query: str) -> str:
    """Build a safe FTS5 expression.  Quoted spans stay phrases."""
    phrases = re.findall(r'"([^"]+)"', query)
    bare = re.sub(r'"[^"]+"', " ", query)
    terms = [t for t in re.findall(r"[A-Za-z0-9_]+", bare) if t]
    parts = [f'"{p.replace(chr(34), chr(34) * 2)}"' for p in phrases if p.strip()]
    parts.extend(f'"{t}"' for t in terms)
    return " OR ".join(parts)


def reciprocal_rank_fusion(
    lexical: Sequence[dict[str, Any]],
    semantic: Sequence[dict[str, Any]],
    *,
    k: int = RRF_K,
    lexical_boost: float = 1.0,
) -> list[dict[str, Any]]:
    merged: dict[int, dict[str, Any]] = {}
    for rank, row in enumerate(lexical, 1):
        item = merged.setdefault(
            int(row["segment_id"]),
            {**row, "score": 0.0, "matched_by": set()},
        )
        item["score"] += lexical_boost / (k + rank)
        item["matched_by"].add("lexical")
    for rank, row in enumerate(semantic, 1):
        item = merged.setdefault(
            int(row["segment_id"]),
            {**row, "score": 0.0, "matched_by": set()},
        )
        item["score"] += 1.0 / (k + rank)
        item["matched_by"].add("semantic")
    result = list(merged.values())
    for item in result:
        item["matched_by"] = "+".join(sorted(item["matched_by"]))
    result.sort(key=lambda item: item["score"], reverse=True)
    return result


class Embedder:
    """Granite encoder: CLS pooling, L2 normalized, float32 on CPU."""

    def __init__(
        self,
        model_path: Path | str,
        *,
        device: str = "cpu",
        batch_size: int = EMBED_BATCH,
        max_tokens: int = EMBED_MAX_TOKENS,
    ) -> None:
        import numpy as np
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.np = np
        self.torch = torch
        candidate = Path(model_path)
        self.model_path = (
            str(candidate.resolve()) if candidate.exists() else str(model_path)
        )
        self.device = device
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModel.from_pretrained(
            self.model_path, dtype=torch.float32
        ).to(device)
        self.model.eval()
        self.dim = int(self.model.config.hidden_size)
        self.name = self.model_path

    def encode(self, texts: Sequence[str]) -> "Any":
        if not texts:
            return self.np.empty((0, self.dim), dtype=self.np.float32)
        vectors = []
        for offset in range(0, len(texts), self.batch_size):
            batch_texts = list(texts[offset : offset + self.batch_size])
            batch = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self.max_tokens,
                return_tensors="pt",
            )
            batch = {k: v.to(self.device) for k, v in batch.items()}
            with self.torch.inference_mode():
                output = self.model(**batch)
            emb = self.torch.nn.functional.normalize(
                output.last_hidden_state[:, 0], dim=1
            )
            vectors.append(emb.cpu().numpy().astype(self.np.float32))
        return self.np.vstack(vectors)


class Index:
    """SQLite index for hybrid search."""

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)

    def exists(self) -> bool:
        return self.path.is_file()

    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def _init_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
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
            CREATE INDEX IF NOT EXISTS segments_session
                ON segments(session_id);
            CREATE VIRTUAL TABLE IF NOT EXISTS segments_fts
                USING fts5(text, tokenize = 'porter unicode61');
            """
        )

    def _drop(self, conn: sqlite3.Connection) -> None:
        conn.executescript(
            """
            DROP TABLE IF EXISTS segments_fts;
            DROP TABLE IF EXISTS segments;
            DROP TABLE IF EXISTS sessions;
            DROP TABLE IF EXISTS meta;
            """
        )

    def _meta(self, conn: sqlite3.Connection) -> dict[str, str]:
        return {
            str(row["key"]): str(row["value"])
            for row in conn.execute("SELECT key, value FROM meta")
        }

    def _delete_session(self, conn: sqlite3.Connection, session_id: str) -> None:
        ids = [
            int(row["id"])
            for row in conn.execute(
                "SELECT id FROM segments WHERE session_id = ?", (session_id,)
            )
        ]
        for segment_id in ids:
            conn.execute("DELETE FROM segments_fts WHERE rowid = ?", (segment_id,))
        conn.execute("DELETE FROM segments WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))

    def _insert_chunk(self, conn: sqlite3.Connection, chunk: Chunk) -> int:
        cursor = conn.execute(
            """
            INSERT INTO segments
                (session_id, kind, seq, text, char_start, char_end, start_s, end_s)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                chunk.session_id,
                chunk.kind,
                chunk.seq,
                chunk.text,
                chunk.char_start,
                chunk.char_end,
                chunk.start_s,
                chunk.end_s,
            ),
        )
        segment_id = int(cursor.lastrowid)
        conn.execute(
            "INSERT INTO segments_fts (rowid, text) VALUES (?, ?)",
            (segment_id, chunk.text),
        )
        return segment_id

    def _embed(
        self,
        conn: sqlite3.Connection,
        embedder: Embedder,
        rows: Sequence[sqlite3.Row],
    ) -> int:
        if not rows:
            return 0
        import numpy as np

        texts = [str(row["text"]) for row in rows]
        vectors = embedder.encode(texts)
        for row, vector in zip(rows, vectors):
            conn.execute(
                """
                UPDATE segments
                SET embedding = ?, dim = ?, model = ?
                WHERE id = ?
                """,
                (
                    vector.astype(np.float32).tobytes(),
                    int(embedder.dim),
                    embedder.name,
                    int(row["id"]),
                ),
            )
        return len(rows)

    def build(
        self,
        root: Path,
        *,
        embedder: Embedder | None = None,
        rebuild: bool = False,
    ) -> dict[str, Any]:
        started = time.monotonic()
        conn = self._connect()
        try:
            self._init_schema(conn)
            meta = self._meta(conn)
            if meta.get("schema") not in (None, str(SCHEMA_VERSION)):
                log.info("index schema changed; rebuilding")
                rebuild = True
            if meta.get("chunker") not in (None, str(CHUNKER_VERSION)):
                log.info("chunker changed; rebuilding")
                rebuild = True
            if (
                embedder is not None
                and meta.get("embedding_model")
                and meta["embedding_model"] != embedder.name
            ):
                log.info("embedding model changed; rebuilding all embeddings")
                rebuild = True
            if rebuild:
                self._drop(conn)
                self._init_schema(conn)
                meta = {}

            entries: list[tuple[Path, knowledge_base.Entry]] = []
            for path in sorted(Path(root).glob("*/*.md")):
                try:
                    entries.append((path, knowledge_base.read(path)))
                except (OSError, ValueError, KeyError):
                    log.exception("ignoring malformed knowledge-base file %s", path)

            existing = {
                str(row["id"]): str(row["hash"])
                for row in conn.execute("SELECT id, hash FROM sessions")
            }
            removed = 0
            for row in conn.execute("SELECT id, path FROM sessions").fetchall():
                if not Path(str(row["path"])).exists():
                    self._delete_session(conn, str(row["id"]))
                    removed += 1
            updated = 0
            for path, entry in entries:
                digest = content_hash(entry)
                if not rebuild and existing.get(entry.id) == digest:
                    continue
                self._delete_session(conn, entry.id)
                conn.execute(
                    """
                    INSERT INTO sessions (id, path, hash, device, started_at, duration_s)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        entry.id,
                        str(path),
                        digest,
                        entry.device,
                        entry.started_at,
                        entry.duration_s,
                    ),
                )
                for chunk in chunks_for_entry(entry):
                    self._insert_chunk(conn, chunk)
                updated += 1
            conn.commit()

            embedded = 0
            if embedder is not None:
                missing = conn.execute(
                    "SELECT id, text FROM segments WHERE embedding IS NULL"
                ).fetchall()
                embedded = self._embed(conn, embedder, missing)
                conn.commit()

            chunk_count = int(
                conn.execute("SELECT COUNT(*) FROM segments").fetchone()[0]
            )
            session_count = int(
                conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
            )
            meta = {
                "schema": str(SCHEMA_VERSION),
                "chunker": str(CHUNKER_VERSION),
                "embedding_model": (
                    embedder.name
                    if embedder is not None
                    else meta.get("embedding_model", "")
                ),
                "embedding_dim": str(
                    embedder.dim if embedder is not None else meta.get("embedding_dim", "")
                ),
                "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                "sessions": str(session_count),
                "chunks": str(chunk_count),
            }
            for key, value in meta.items():
                conn.execute(
                    "INSERT INTO meta (key, value) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                    (key, value),
                )
            conn.commit()
            return {
                "index": str(self.path),
                "sessions": session_count,
                "chunks": chunk_count,
                "updated_sessions": updated,
                "removed_sessions": removed,
                "embedded_chunks": embedded,
                "seconds": round(time.monotonic() - started, 2),
            }
        finally:
            conn.close()

    def _has_embeddings(self, conn: sqlite3.Connection) -> bool:
        row = conn.execute(
            "SELECT 1 FROM segments WHERE embedding IS NOT NULL LIMIT 1"
        ).fetchone()
        return row is not None

    def _lexical(
        self,
        conn: sqlite3.Connection,
        query: str,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        expression = fts_query(query)
        if not expression:
            return []
        conditions = ["segments_fts MATCH ?"]
        params: list[Any] = [expression]
        if start_date:
            conditions.append("substr(session.started_at, 1, 10) >= ?")
            params.append(start_date)
        if end_date:
            conditions.append("substr(session.started_at, 1, 10) <= ?")
            params.append(end_date)
        params.append(FTS_LIMIT)
        try:
            rows = conn.execute(
                f"""
                SELECT s.id AS segment_id, s.session_id, s.kind, s.seq,
                       s.text, s.char_start, s.char_end, s.start_s, s.end_s,
                       bm25(segments_fts) AS bm
                FROM segments_fts
                JOIN segments s ON s.id = segments_fts.rowid
                JOIN sessions session ON session.id = s.session_id
                WHERE {' AND '.join(conditions)}
                ORDER BY bm
                LIMIT ?
                """,
                params,
            ).fetchall()
        except sqlite3.OperationalError:
            log.warning("invalid FTS query: %s", query, exc_info=True)
            return []
        return [dict(row) for row in rows]

    def _semantic(
        self,
        conn: sqlite3.Connection,
        query: str,
        embedder: Embedder,
        *,
        limit: int = FTS_LIMIT,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        import numpy as np

        conditions = ["g.embedding IS NOT NULL"]
        params: list[Any] = []
        if start_date:
            conditions.append("substr(session.started_at, 1, 10) >= ?")
            params.append(start_date)
        if end_date:
            conditions.append("substr(session.started_at, 1, 10) <= ?")
            params.append(end_date)
        rows = conn.execute(
            f"""
            SELECT g.id AS segment_id, g.session_id, g.kind, g.seq, g.text,
                   g.char_start, g.char_end, g.start_s, g.end_s, g.embedding
            FROM segments g
            JOIN sessions session ON session.id = g.session_id
            WHERE {' AND '.join(conditions)}
            """,
            params,
        ).fetchall()
        if not rows:
            return []
        matrix = np.vstack(
            [np.frombuffer(row["embedding"], dtype=np.float32) for row in rows]
        )
        query_vector = embedder.encode([query])[0]
        scores = matrix @ query_vector
        order = np.argsort(-scores)[:limit]
        result: list[dict[str, Any]] = []
        for index in order:
            row = dict(rows[int(index)])
            row.pop("embedding", None)
            row["semantic_score"] = float(scores[int(index)])
            result.append(row)
        return result

    def search(
        self,
        query: str,
        *,
        limit: int = 10,
        embedder: Embedder | None = None,
        lexical_only: bool = False,
        exact: bool = False,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[dict[str, Any]]:
        query = query.strip()
        if not query:
            return []
        if not self.exists():
            raise FileNotFoundError(
                f"search index missing: {self.path}; run `repartee index`"
            )
        conn = self._connect()
        try:
            meta = self._meta(conn)
            lexical = self._lexical(conn, query, start_date, end_date)
            semantic: list[dict[str, Any]] = []
            if not lexical_only and not exact and self._has_embeddings(conn):
                try:
                    if embedder is None and meta.get("embedding_model"):
                        embedder = Embedder(meta["embedding_model"])
                    if embedder is not None:
                        semantic = self._semantic(
                            conn,
                            query,
                            embedder,
                            start_date=start_date,
                            end_date=end_date,
                        )
                except Exception:
                    log.exception("semantic search unavailable; using lexical only")
            fused = reciprocal_rank_fusion(
                lexical,
                semantic,
                lexical_boost=2.0 if exact else 1.0,
            )[:limit]
            if not fused:
                return []
            session_ids = sorted({str(row["session_id"]) for row in fused})
            sessions = {
                str(row["id"]): dict(row)
                for row in conn.execute(
                    "SELECT id, path, device, started_at, duration_s "
                    f"FROM sessions WHERE id IN ({','.join('?' for _ in session_ids)})",
                    session_ids,
                )
            }
            result: list[dict[str, Any]] = []
            for row in fused:
                session = sessions.get(str(row["session_id"]), {})
                text = str(row["text"])
                result.append(
                    {
                        "id": row["session_id"],
                        "path": session.get("path"),
                        "device": session.get("device"),
                        "started_at": session.get("started_at"),
                        "duration_s": session.get("duration_s"),
                        "kind": row["kind"],
                        "seq": row["seq"],
                        "segment_id": row["segment_id"],
                        "start_s": row.get("start_s"),
                        "end_s": row.get("end_s"),
                        "snippet": text[:400] + ("…" if len(text) > 400 else ""),
                        "text": text,
                        "score": round(float(row["score"]), 6),
                        "matched_by": row["matched_by"],
                    }
                )
            return result
        finally:
            conn.close()

    def neural(
        self,
        *,
        max_clusters: int = 6,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        """Conversation neurons, topic hubs, and semantic links for the UI."""
        date_conditions: list[str] = []
        date_params: list[str] = []
        if start_date:
            date_conditions.append("substr(s.started_at, 1, 10) >= ?")
            date_params.append(start_date)
        if end_date:
            date_conditions.append("substr(s.started_at, 1, 10) <= ?")
            date_params.append(end_date)
        date_where = (
            "WHERE " + " AND ".join(date_conditions)
            if date_conditions
            else ""
        )
        import math

        import numpy as np
        from sklearn.cluster import KMeans
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        if not self.exists():
            raise FileNotFoundError(
                f"search index missing: {self.path}; run `repartee index`"
            )
        conn = self._connect()
        try:
            days = [
                str(row["day"])
                for row in conn.execute(
                    """
                    SELECT DISTINCT substr(started_at, 1, 10) AS day
                    FROM sessions
                    WHERE started_at IS NOT NULL
                    ORDER BY day
                    """
                )
            ]
            sessions = [
                dict(row)
                for row in conn.execute(
                    f"""
                    SELECT s.id, s.path, s.device, s.started_at, s.duration_s,
                           COUNT(g.id) AS segments,
                           MIN(CASE WHEN g.kind = 'summary' THEN g.text END) AS summary
                    FROM sessions s
                    LEFT JOIN segments g ON g.session_id = s.id
                    {date_where}
                    GROUP BY s.id
                    ORDER BY s.started_at, s.id
                    """,
                    date_params,
                )
            ]
            if not sessions:
                return {"nodes": [], "links": [], "clusters": [], "days": days}

            row_conditions = ["g.embedding IS NOT NULL"]
            row_params: list[str] = []
            if start_date:
                row_conditions.append("substr(s.started_at, 1, 10) >= ?")
                row_params.append(start_date)
            if end_date:
                row_conditions.append("substr(s.started_at, 1, 10) <= ?")
                row_params.append(end_date)
            rows = conn.execute(
                f"""
                SELECT g.id AS segment_id, g.session_id, g.kind, g.seq,
                       g.text, g.embedding
                FROM segments g
                JOIN sessions s ON s.id = g.session_id
                WHERE {' AND '.join(row_conditions)}
                ORDER BY g.session_id, g.kind, g.seq
                """,
                row_params,
            ).fetchall()
            if rows:
                vectors = np.vstack(
                    [np.frombuffer(row["embedding"], dtype=np.float32) for row in rows]
                )
                n = len(rows)
                if n >= 4:
                    k = min(max_clusters, max(2, round(n / 24)), n)
                    labels = KMeans(
                        n_clusters=k, random_state=42, n_init=10
                    ).fit_predict(vectors)
                else:
                    labels = np.zeros(n, dtype=int)
            else:
                labels = np.array([], dtype=int)

            stopwords = set(ENGLISH_STOP_WORDS) | _ASR_FILLERS
            cluster_tokens: dict[int, Counter[str]] = {}
            point_counts = Counter(int(label) for label in labels)
            for row, cluster in zip(rows, labels):
                tokens = [
                    token
                    for token in re.findall(r"[a-z0-9]+", str(row["text"]).lower())
                    if len(token) > 2 and token not in stopwords
                ]
                cluster_tokens.setdefault(int(cluster), Counter()).update(tokens)

            document_frequency: Counter[str] = Counter()
            for counter in cluster_tokens.values():
                document_frequency.update(counter.keys())

            cluster_count = max(1, len(cluster_tokens))
            average_terms = (
                sum(sum(counter.values()) for counter in cluster_tokens.values())
                / cluster_count
            )
            clusters: list[dict[str, Any]] = []
            for cluster_id, counter in sorted(cluster_tokens.items()):
                total = max(1, sum(counter.values()))
                scored = sorted(
                    (
                        (
                            term,
                            (count / total)
                            * math.log(
                                1 + average_terms / max(1, document_frequency[term])
                            ),
                            count,
                        )
                        for term, count in counter.items()
                    ),
                    key=lambda item: (item[1], item[2], item[0]),
                    reverse=True,
                )
                minimum = 3 if point_counts[cluster_id] >= 10 else 1
                terms = [term for term, _, count in scored if count >= minimum][:2]
                clusters.append(
                    {
                        "id": cluster_id,
                        "count": int(point_counts[cluster_id]),
                        "label": " / ".join(terms) if terms else "misc",
                    }
                )
            labels_by_cluster = {
                item["id"]: item["label"] for item in clusters
            }

            summaries: dict[str, list[np.ndarray]] = {}
            all_vectors: dict[str, list[np.ndarray]] = {}
            for row, cluster in zip(rows, labels):
                session_id = str(row["session_id"])
                vector = np.frombuffer(row["embedding"], dtype=np.float32)
                all_vectors.setdefault(session_id, []).append(vector)
                if row["kind"] == "summary":
                    summaries.setdefault(session_id, []).append(vector)

            session_cluster_counts: dict[str, Counter[int]] = {}
            for row, cluster in zip(rows, labels):
                session_cluster_counts.setdefault(
                    str(row["session_id"]), Counter()
                )[int(cluster)] += 1
            session_clusters = {
                session_id: counter.most_common(1)[0][0]
                for session_id, counter in session_cluster_counts.items()
            }

            nodes = [
                {
                    "id": str(session["id"]),
                    "label": (
                        str(session["started_at"])[:16].replace("T", " ")
                        if session["started_at"]
                        else str(session["id"])
                    ),
                    "started_at": session["started_at"],
                    "duration_s": session["duration_s"],
                    "segments": int(session["segments"]),
                    "summary": str(session["summary"] or "")[:180],
                    "cluster": session_clusters.get(str(session["id"]), 0),
                }
                for session in sessions
            ]

            vector_ids = [
                str(session["id"])
                for session in sessions
                if summaries.get(str(session["id"])) or all_vectors.get(str(session["id"]))
            ]
            links: list[dict[str, Any]] = []
            if len(vector_ids) > 1:
                session_vectors = {}
                for session_id in vector_ids:
                    candidates = summaries.get(session_id) or all_vectors[session_id]
                    vector = np.mean(np.vstack(candidates), axis=0)
                    norm = np.linalg.norm(vector)
                    if norm:
                        vector = vector / norm
                    session_vectors[session_id] = vector
                matrix = np.vstack([session_vectors[session_id] for session_id in vector_ids])
                similarity = matrix @ matrix.T
                candidates: list[tuple[float, str, str]] = []
                for i, left in enumerate(vector_ids):
                    for j in range(i + 1, len(vector_ids)):
                        score = float(similarity[i, j])
                        if score >= 0.45:
                            candidates.append((score, left, vector_ids[j]))
                candidates.sort(key=lambda item: item[0], reverse=True)
                degree = {session_id: 0 for session_id in vector_ids}
                for score, left, right in candidates:
                    if degree[left] >= 3 or degree[right] >= 3:
                        continue
                    links.append(
                        {
                            "source": left,
                            "target": right,
                            "weight": round(score, 4),
                            "kind": "semantic",
                        }
                    )
                    degree[left] += 1
                    degree[right] += 1
            return {
                "nodes": nodes,
                "links": links,
                "clusters": clusters,
                "days": days,
            }
        finally:
            conn.close()
