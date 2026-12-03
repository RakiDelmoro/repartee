"""Hybrid search: chunking, FTS, semantic fusion, and incremental indexing."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from app import knowledge_base
from app import search as search_mod
from app.api import compose_answer


class FakeEmbedder:
    name = "fake-embedder"
    dim = 4

    def encode(self, texts):
        rows = []
        for text in texts:
            lowered = text.lower()
            vector = np.array(
                [
                    float("anchor" in lowered or "i-beam" in lowered),
                    float(
                        "php" in lowered
                        or "6,000" in lowered
                        or "rebar" in lowered
                    ),
                    float("car" in lowered or "accident" in lowered),
                    float("led" in lowered or "wavelength" in lowered),
                ],
                dtype=np.float32,
            )
            norm = np.linalg.norm(vector)
            if norm:
                vector /= norm
            rows.append(vector)
        return np.vstack(rows).astype(np.float32)


def _entry(
    session_id: str,
    *,
    started_at: str = "2026-11-28T12:00:00",
    summary: str = "",
    transcript: str,
) -> knowledge_base.Entry:
    return knowledge_base.Entry(
        id=session_id,
        device="rep01",
        started_at=started_at,
        ended_at="2026-11-28T12:00:12",
        duration_s=12.5,
        language="English",
        model="fake",
        audio=f"data/recordings/{session_id}.wav",
        audio_bytes=1234,
        status="summarized" if summary else "transcribed",
        created_at="2026-11-28T12:00:13+00:00",
        summary=summary,
        transcript=transcript,
    )


def test_chunk_text_keeps_sentence_boundaries_and_offsets():
    text = "One sentence here. Another sentence follows. A third one ends here."

    chunks = search_mod.chunk_text(text, limit=35, session_id="s1")

    assert len(chunks) >= 2
    assert all(chunk.text for chunk in chunks)
    assert all(0 <= chunk.char_start < chunk.char_end <= len(text) for chunk in chunks)
    assert chunks[0].session_id == "s1"
    assert chunks[0].kind == "transcript"


def test_fts_query_handles_phrases_and_numbers():
    expression = search_mod.fts_query('PHP 6,000 "flat bar"')

    assert '"PHP"' in expression
    assert '"6"' in expression
    assert '"flat bar"' in expression


def test_rrf_prefers_a_segment_found_by_both_retrievers():
    lexical = [{"segment_id": 1, "session_id": "a", "text": "lex"}]
    semantic = [
        {"segment_id": 2, "session_id": "b", "text": "sem"},
        {"segment_id": 1, "session_id": "a", "text": "lex"},
    ]

    fused = search_mod.reciprocal_rank_fusion(lexical, semantic)

    assert fused[0]["segment_id"] == 1
    assert fused[0]["matched_by"] == "lexical+semantic"


def test_build_and_query_hybrid_index(tmp_path: Path):
    root = tmp_path / "knowledge-base"
    knowledge_base.write(
        root,
        _entry(
            "anchor-session",
            summary="We discussed anchoring the strap to the I-beam.",
            transcript="We discussed anchoring the strap to the I-beam with a washer.",
        ),
    )
    knowledge_base.write(
        root,
        _entry(
            "rebar-session",
            started_at="2026-11-29T12:00:00",
            summary="The rebar finder costs PHP 6,000.",
            transcript="The rebar finder costs PHP 6,000. We hit rebar in the slab.",
        ),
    )

    index = search_mod.Index(tmp_path / "kb.sqlite")
    stats = index.build(root, embedder=FakeEmbedder())

    assert stats["sessions"] == 2
    assert stats["chunks"] >= 2
    assert stats["embedded_chunks"] == stats["chunks"]

    exact = index.search("PHP 6,000", exact=True)
    hybrid = index.search("where did we discuss anchoring?", embedder=FakeEmbedder())
    lexical_only = index.search("rebar", lexical_only=True)

    assert exact[0]["id"] == "rebar-session"
    assert exact[0]["matched_by"] == "lexical"
    assert hybrid[0]["id"] == "anchor-session"
    assert "semantic" in hybrid[0]["matched_by"]
    assert lexical_only[0]["id"] == "rebar-session"

    neural = index.neural()
    assert {node["id"] for node in neural["nodes"]} == {
        "anchor-session",
        "rebar-session",
    }
    assert neural["clusters"]
    assert all("cluster" in node for node in neural["nodes"])
    for link in neural["links"]:
        assert link["source"] != link["target"]

    scoped = index.neural(start_date="2026-11-29", end_date="2026-11-29")
    assert {node["id"] for node in scoped["nodes"]} == {"rebar-session"}
    scoped_exact = index.search(
        "rebar",
        exact=True,
        start_date="2026-11-29",
        end_date="2026-11-29",
    )
    assert {row["id"] for row in scoped_exact} == {"rebar-session"}


def test_compose_answer_chooses_relevant_sentence():
    rows = [
        {
            "id": "s1",
            "started_at": "2026-11-28T07:11:47",
            "text": (
                "- Cost/effort: 50 m of I-beam and 200 bolts.\n"
                "- Conclusion: anchoring prefab steel to concrete is hard; "
                "use the existing bottom-floor column."
            ),
        },
        {
            "id": "s2",
            "started_at": "2026-11-28T06:41:47",
            "text": "Another conversation.",
        },
    ]

    answer = compose_answer("where did we discuss anchoring prefab steel?", rows)

    assert "existing bottom-floor column" in answer
    assert "Cost/effort" not in answer
    assert "1 other conversation" in answer


def test_compose_answer_exact_prefers_phrase():
    rows = [
        {
            "id": "s1",
            "started_at": "2026-11-28T07:42:04",
            "text": "The rebar finder costs PHP 6,000. Other text.",
        }
    ]

    answer = compose_answer("PHP 6,000", rows, exact=True)

    assert "PHP 6,000" in answer
    assert answer.startswith("I found the exact term")


def test_rebuild_updates_changed_session(tmp_path: Path):
    root = tmp_path / "knowledge-base"
    entry = _entry(
        "session-1",
        summary="Old topic.",
        transcript="We discussed the old topic.",
    )
    knowledge_base.write(root, entry)

    index = search_mod.Index(tmp_path / "kb.sqlite")
    index.build(root, embedder=FakeEmbedder())

    knowledge_base.write(
        root,
        _entry(
            "session-1",
            summary="Holiday memories.",
            transcript="The cat slept during the holiday.",
        ),
        force=True,
    )
    stats = index.build(root, embedder=FakeEmbedder())

    assert stats["updated_sessions"] == 1
    rows = index.search("holiday", exact=True)
    assert rows[0]["id"] == "session-1"
    assert "holiday" in rows[0]["text"].lower()


def test_build_prunes_deleted_markdown(tmp_path: Path):
    root = tmp_path / "knowledge-base"
    path = knowledge_base.write(
        root,
        _entry("session-1", transcript="We discussed the holiday."),
    )
    index = search_mod.Index(tmp_path / "kb.sqlite")
    index.build(root, embedder=FakeEmbedder())

    path.unlink()
    stats = index.build(root, embedder=FakeEmbedder())

    assert stats["removed_sessions"] == 1
    assert index.search("holiday", exact=True) == []
