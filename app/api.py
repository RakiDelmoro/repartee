"""Local HTTP service for the knowledge-base UI.

Run with ``repartee serve``.  The service keeps the SQLite index and the
embedding model loaded between requests; the Bun UI proxies to it.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Sequence
from urllib.parse import parse_qs, unquote, urlparse

from . import config, knowledge_base
from .search import Embedder, Index

log = logging.getLogger(__name__)


_STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "where", "what",
    "when", "which", "who", "how", "did", "does", "was", "were", "are",
    "you", "your", "our", "about", "into", "over", "then", "than", "them",
    "they", "have", "has", "had", "not", "but", "can", "could", "would",
}


def _tokens(text: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[a-z0-9]+", text.lower())
        if len(token) > 2 and token not in _STOPWORDS
    }


def _segments(text: str) -> list[str]:
    pieces: list[str] = []
    for line in text.splitlines():
        line = line.strip().lstrip("-").strip()
        if not line:
            continue
        for part in re.split(r"(?<=[.!?])\s+", line):
            part = part.strip()
            if part:
                pieces.append(part)
    return pieces


def _best_excerpt(
    query: str, rows: list[dict[str, Any]], *, exact: bool
) -> tuple[str, dict[str, Any]]:
    query_tokens = _tokens(query)
    phrase = " ".join(query.strip().strip('"').lower().split())
    best = ("", rows[0] if rows else {})
    best_score = -1.0
    for row in rows[:8]:
        for segment in _segments(str(row.get("text") or row.get("snippet") or "")):
            lowered = segment.lower()
            if exact and phrase and phrase in lowered:
                score = 10.0
            else:
                segment_tokens = _tokens(segment)
                overlap = len(query_tokens & segment_tokens)
                score = overlap / max(1, len(query_tokens))
                if query_tokens and overlap == len(query_tokens):
                    score += 0.25
            if 40 <= len(segment) <= 360:
                score += 0.05
            if score > best_score:
                best_score = score
                best = (segment[:360], row)
    if not best[0] and rows:
        text = " ".join(str(rows[0].get("text") or "").split())
        best = (text[:360], rows[0])
    return best


def compose_answer(
    query: str,
    rows: list[dict[str, Any]],
    *,
    exact: bool = False,
) -> str:
    if not rows:
        return "I could not find that in the knowledge base."
    excerpt, top = _best_excerpt(query, rows, exact=exact)
    started = str(top.get("started_at") or "")[:16].replace("T", " ")
    if not excerpt:
        return "I found a matching conversation, but its text is empty."
    sessions = {str(row["id"]) for row in rows}
    lead = (
        f"I found the exact term in the conversation from {started}."
        if exact
        else f"The strongest match is in the conversation from {started}."
    )
    quote = f"“{excerpt}”"
    others = len(sessions) - 1
    tail = (
        f" I also found related moments in {others} other conversation"
        f"{'s' if others != 1 else ''}; the neural map highlights them."
        if others > 0
        else ""
    )
    return f"{lead} {quote}{tail}"


class SearchService:
    def __init__(
        self,
        index_path: Path,
        model_path: Path,
        *,
        lexical_only: bool = False,
    ) -> None:
        self.index = Index(index_path)
        if not self.index.exists():
            raise SystemExit(
                f"search index missing: {index_path}; run `repartee index`"
            )
        self.embedder: Embedder | None = None
        self.lock = threading.Lock()
        if not lexical_only:
            try:
                self.embedder = Embedder(model_path, device=config.EMBEDDING_DEVICE)
            except Exception:
                log.exception("embedding model unavailable; serving lexical only")

    def health(self) -> dict[str, Any]:
        return {
            "ok": True,
            "index": str(self.index.path),
            "semantic": self.embedder is not None,
            "model": self.embedder.name if self.embedder else None,
        }

    def search(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        query = str(payload.get("query") or "").strip()
        if not query:
            return []
        limit = max(1, min(50, int(payload.get("limit", 10))))
        with self.lock:
            return self.index.search(
                query,
                limit=limit,
                embedder=self.embedder,
                lexical_only=bool(payload.get("lexical_only", False)),
                exact=bool(payload.get("exact", False)),
                start_date=payload.get("start") or None,
                end_date=payload.get("end") or None,
            )

    def answer(self, payload: dict[str, Any]) -> dict[str, Any]:
        rows = self.search(payload)
        exact = bool(payload.get("exact", False))
        return {
            "answer": compose_answer(
                str(payload.get("query") or ""), rows, exact=exact
            ),
            "sources": rows,
            "sessions": sorted({str(row["id"]) for row in rows}),
        }

    def neural(
        self,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            return self.index.neural(
                start_date=start_date, end_date=end_date
            )


class Handler(BaseHTTPRequestHandler):
    service: SearchService
    server_version = "repartee-search/1"

    def log_message(self, fmt: str, *args: Any) -> None:
        log.info("%s %s", self.address_string(), fmt % args)

    def _send(self, status: int, body: Any) -> None:
        encoded = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "content-type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(encoded)

    def _body(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length <= 0:
            return {}
        try:
            return json.loads(self.rfile.read(length))
        except json.JSONDecodeError:
            return {}

    def do_OPTIONS(self) -> None:
        self._send(204, {})

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        try:
            if path in {"/health", "/api/health"}:
                self._send(200, self.service.health())
            elif path == "/api/neural":
                query = parse_qs(urlparse(self.path).query)
                start = (query.get("start") or [None])[0]
                end = (query.get("end") or [None])[0]
                if start and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", start):
                    self._send(400, {"error": "invalid start date"})
                    return
                if end and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", end):
                    self._send(400, {"error": "invalid end date"})
                    return
                self._send(200, self.service.neural(start, end))
            elif path.startswith("/api/conversation/"):
                session_id = unquote(path.rsplit("/", 1)[-1])
                row = knowledge_base.get(
                    config.KNOWLEDGE_BASE_DIR, session_id
                )
                if row is None:
                    self._send(404, {"error": "not found", "id": session_id})
                else:
                    self._send(200, row)
            else:
                self._send(404, {"error": "not found", "path": path})
        except FileNotFoundError as exc:
            self._send(404, {"error": str(exc)})
        except Exception:
            log.exception("GET %s failed", path)
            self._send(500, {"error": "internal error"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            if path == "/api/ask":
                self._send(200, self.service.answer(self._body()))
            else:
                self._send(404, {"error": "not found", "path": path})
        except FileNotFoundError as exc:
            self._send(404, {"error": str(exc)})
        except Exception:
            log.exception("POST %s failed", path)
            self._send(500, {"error": "internal error"})


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="repartee serve", description=__doc__)
    parser.add_argument("--host", default=config.API_HOST)
    parser.add_argument("--port", type=int, default=config.API_PORT)
    parser.add_argument("--index", type=Path, default=config.INDEX_PATH)
    parser.add_argument("--model", type=Path, default=config.EMBEDDING_MODEL)
    parser.add_argument("--lexical-only", action="store_true")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    service = SearchService(
        args.index, args.model, lexical_only=args.lexical_only
    )
    Handler.service = service
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    log.info("search API on http://%s:%d", args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0
