# Scaling the search index

Audit brief for making `src/search.ts` hold up as the knowledge base grows.
Written 2026-12-04 against commit `400afbb`. Nothing here is implemented.

Every number below was measured on this machine (12 cores, 62 GB RAM, Bun 1.4.5)
with synthetic data shaped like the real index: 768-dim vectors, ~780-char
chunks. Re-measure before trusting any of it — see "Reproducing".

## Why this matters

Growth rate from the real index (`data/kb.sqlite`, 12 sessions, 147.8 min audio,
183 chunks): **1.24 chunks per minute of audio, ~15.3 chunks per conversation.**

| Recording habit | 1 year | Chunks |
|---|---|---|
| 1 h/day | ~1,800 conversations | ~27,000 |
| 3 h/day | ~5,300 conversations | ~81,000 |
| 8 h/day | ~14,000 conversations | ~217,000 |

So the realistic ceiling is a few hundred thousand chunks, not millions. That
bounds the solution space: brute force over a contiguous buffer is viable; an
approximate vector index (HNSW / IVF / `sqlite-vec`) is not needed yet.

## Measured cost of one question, as built

`Index.search` → `semanticRows` (`src/search.ts:633`) loads **every** row with a
non-null embedding, then scores each with `dot` and sorts all of them.

| Chunks | Fetch from SQLite | Score | Total | RSS |
|---|---|---|---|---|
| 183 (real) | ~1 ms | ~0.2 ms | ~1 ms | negligible |
| 100,000 | 420–600 ms | 140–170 ms | ~750 ms | ~350 MB |
| 1,000,000 | 5,300 ms | — | >5 s | 3.4 → 6.7 GB |

Fetching costs ~4× the math: `bun:sqlite` allocates a `Uint8Array` per row and
copies 3 KB into each, so a query allocates the whole vector set as garbage.
Memory is the failure that is not graceful — 6.7 GB kills the process.

For contrast, the same vectors in one contiguous array:

| Chunks | float32 scan | int8 scan | float32 size | int8 size |
|---|---|---|---|---|
| 100,000 | 107 ms | 103–139 ms | 307 MB | 77 MB |
| 1,000,000 | 1,073 ms | 1,133 ms | 3.07 GB | 0.77 GB |

Scan time is memory-bandwidth bound, so int8 barely helps speed; it buys 4× less
memory. int8 with a per-vector scale kept **98% of the top-20 results identical**
to float32 on the real 183 chunks (5 real queries: 20/20, 20/20, 19/20, 20/20,
19/20). Re-check recall on a larger real corpus before relying on it.

## Fixes, in dependency order

### 1. Write embeddings in one transaction — 102× on backfill

`src/search.ts:540`: the `UPDATE segments SET embedding = …` loop runs **outside**
the transaction opened at `:495`, so every row is its own fsync'd commit.

| | Per row | 217,000 rows |
|---|---|---|
| Autocommit (as built) | 7.895 ms | ~28 min |
| One transaction | 0.077 ms | ~17 s |

Wrap the loop in `db.transaction(...)`. No semantic change.

### 2. Index the date, drop `substr()` — 5× on scoped queries

`src/search.ts:605`, `:609`, `:643`, `:647`, `:781`, `:785`, `:831`, `:835` all
filter with `substr(session.started_at, 1, 10) >= ?`. Wrapping the column in a
function makes it unusable for an index, so SQLite scans all segments and looks
up each session row (`EXPLAIN QUERY PLAN` → `SCAN g`).

There is no index on `sessions.started_at` at all.

| 100k segments, 1-month scope (8,340 rows) | Fetch + score |
|---|---|
| As built | 290 ms |
| `CREATE INDEX sessions_started ON sessions(started_at)` + plain range | 45–65 ms |

`started_at` is an ISO string, so a plain `started_at >= ? AND started_at <= ?`
range compares correctly lexicographically — compare against full timestamps,
not dates. Re-verify the plan shows `SEARCH sessions USING INDEX sessions_started`.

### 3. Bounded top-K instead of sorting every row — 54 ms → 4 ms

`src/search.ts:666` sorts all scored rows before `.slice(0, FTS_LIMIT)`.

| 100k rows | Time |
|---|---|
| Full sort | 54 ms |
| Bounded top-50 insert | 4 ms |

### 4. Stop re-reading the whole archive on every change

`Index.build` (`src/search.ts:485`) calls `knowledgeBase.walk(root)`, which reads
and YAML-parses **every** Markdown file. Measured 5–11 ms per entry warm.

| Conversations | Cost per `build` |
|---|---|
| 12 (now) | ~60 ms |
| 1,800 | ~9 s |
| 14,000 | ~70 s |

`build` runs after **every** stored recording (`src/cli.ts:74`) and at every
server start (`src/api.ts:153`, `src/api.ts:157`).

Options: add an incremental path that accepts the one stored entry; and/or cache
`(path, mtime, size)` in `sessions` and skip re-parsing unchanged files. Keep the
full walk as the repair path for `bun run index`.

### 5. Keep vectors in one contiguous buffer

Today vectors live in `segments.embedding` as a per-row BLOB, so every query
copies them all out. Move them to a flat int8 (or float32) buffer — a sidecar
file, or a `vectors` table with no text column — loaded once as a single typed
array.

This is the only fix that addresses the 6.7 GB cliff. Watch the existing
assumption in `vectorFromBlob` (`src/search.ts:275`): it reinterprets the blob's
`ArrayBuffer` as `Float32Array`, which requires 4-byte alignment. Anything that
changes the storage layout must keep vectors normalized — `EmbeddingClient.encode`
(`src/inference.ts:426`) is the only place that normalizes, so a new writer must
not bypass it.

### 6. Two-stage retrieval: conversations first, then chunks

Also called *candidate generation → ranking*, *coarse-to-fine search*, or
*hierarchical retrieval*.

**Problem it mitigates:** per-query work grows linearly with total chunks, and
chunks grow ~15× faster than conversations. Cost rises forever with no ceiling.

| | Grows with | At 14,000 conversations |
|---|---|---|
| As built | chunks | 217,000 comparisons |
| Two-stage | conversations | 14,000 + ~3,000 comparisons |

**Shape:** one vector per conversation (mean of its summary vectors, else mean
of all its chunks — already computed for the neural map at `src/search.ts:981`)
→ keep the top ~200 conversations → fetch and score only their chunks → top 50.
Also cuts peak memory, since only ~14,000 conversation vectors need to be
resident.

**Cost:** recall loss. A conversation whose average meaning is far from the
question but which contains one perfect paragraph can fall outside the
shortlist. Mitigate with a generous shortlist (200, not 20) and by storing both
the mean and a few distinctive chunk vectors per conversation.

**Gate:** measure recall@K against brute force on real data before adopting.
Brute force has perfect recall by definition; this trades a little of it for a
lot of speed.

## Known, not addressed here

- **Neural map is quadratic in conversations.** `Index.neural`
  (`src/search.ts:768`) does all-pairs dot products over session vectors.
  1,000 sessions = 550 ms; 1,779 → ~1.7 s; 5,336 → ~16 s; 14,228 → ~112 s. Needs
  its own fix (cap candidates, prefilter by cluster, or cache the graph).
- **k-means is linear but slow.** 169.5 µs/vector at k=6, 25 iterations:
  27k chunks ≈ 4.6 s, 81k ≈ 14 s, 217k ≈ 37 s. Per page load.
- **Lexical arm is vocabulary-dependent.** FTS5 on 200k synthetic rows with a
  30-word vocabulary took 320–390 ms for an `OR` of 2–3 common terms. That is a
  worst case; real transcripts are far more diverse. Measure on real data.
- **Embedding latency is not the bottleneck.** One query embed: median 18.1 ms.
  Batch of 16: 52.7 ms (3.3 ms/doc).

## Explicitly out of scope

An approximate vector index (HNSW, IVF, `sqlite-vec`). Brute force over a
contiguous int8 buffer answers a 1M-chunk query in ~1.1 s single-threaded;
sharding by date makes it less. Revisit only at millions of chunks, or if
sub-10 ms becomes a requirement.

## Reproducing

```bash
bun run typecheck   # clean at 400afbb
bun test            # 36 pass / 0 fail
```

Benchmarks were throwaway `bun -e` scripts: generate N rows with a deterministic
LCG, normalize each row, then time `stmt.all()` separately from the scoring loop
so the fetch cost and the math are visible apart. Vectors were written as raw
little-endian float32 in a `BLOB`, matching `blobFromVector`
(`src/search.ts:283`).

One caveat on threading: a 1M-vector scan across 1/4/8/12 workers measured
10.3 s / 2.8 s / 1.8 s / 1.3 s, but each worker regenerated its own slice inside
the timed region, so those numbers overstate the per-thread cost. Re-measure
with a shared read-only buffer before drawing conclusions about parallelism.

## Suggested order

1, 2, 3 first — contained, no semantic change, existing tests should still pass.
Then 5 (prevents the crash), then 4, then 6 behind a recall measurement.
