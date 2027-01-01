"""Offline tests for the reranker and the evaluation metrics."""

import pytest

from src import rag_eval, rag_rerank


class StubScorer:
    """Scores a pair by how many query words the passage contains."""

    def predict(self, pairs, **kwargs):
        scores = []
        for query, passage in pairs:
            hits = 0
            for word in query.lower().split():
                if word in passage.lower():
                    hits = hits + 1
            scores.append(float(hits))
        return scores


def make_chunk(chunk_id, content):
    return {"id": chunk_id, "content": content}


def test_rerank_orders_by_cross_encoder_score():
    reranker = rag_rerank.CrossEncoderReranker(scorer=StubScorer())
    chunks = [
        make_chunk("a", "silver demand from solar panels"),
        make_chunk("b", "gold prices rose on rate cut bets"),
        make_chunk("c", "copper stocks fell"),
    ]
    ranked = reranker.rerank("gold rate cut", chunks, top_n=2)
    assert [chunk["id"] for chunk in ranked] == ["b", "a"]
    assert ranked[0]["rerank_score"] == 3.0


def test_rerank_returns_every_chunk_when_top_n_is_large():
    reranker = rag_rerank.CrossEncoderReranker(scorer=StubScorer())
    chunks = [make_chunk("a", "gold"), make_chunk("b", "oil")]
    assert len(reranker.rerank("gold", chunks, top_n=10)) == 2


def test_rerank_rejects_empty_query():
    reranker = rag_rerank.CrossEncoderReranker(scorer=StubScorer())
    with pytest.raises(ValueError):
        reranker.rerank("  ", [make_chunk("a", "gold")])


def test_rerank_returns_empty_for_no_chunks():
    reranker = rag_rerank.CrossEncoderReranker(scorer=StubScorer())
    assert reranker.rerank("gold", []) == []


def test_hit_at_k_and_reciprocal_rank():
    ranked = ["x", "y", "z"]
    assert rag_eval.hit_at_k(ranked, "y", 5) == 1
    assert rag_eval.hit_at_k(ranked, "y", 1) == 0
    assert rag_eval.reciprocal_rank(ranked, "y") == 0.5
    assert rag_eval.reciprocal_rank(ranked, "missing") == 0.0


def test_percentile_and_mean():
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert rag_eval.mean(values) == 30.0
    assert rag_eval.percentile(values, 50) == 30.0
    assert rag_eval.percentile(values, 95) == 50.0


def test_classify_closed_book_flags_invented_numbers():
    question = rag_eval.Question(
        id="q1",
        question="How much did gold rise?",
        commodity="Gold",
        target_chunk_id="c1",
        answer_quote="Gold rose 2 percent to 12,529 rupees.",
        answerable=True,
    )
    grounded = rag_eval.classify_closed_book("Gold rose 2 percent.", question)
    unsupported = rag_eval.classify_closed_book("Gold rose 9 percent on strong demand.", question)
    refused = rag_eval.classify_closed_book(rag_eval.STANDARD_REFUSAL, question)
    assert grounded == rag_eval.GROUNDED
    assert unsupported == rag_eval.UNSUPPORTED
    assert refused == rag_eval.REFUSED


def test_classify_rag_requires_valid_citations():
    question = rag_eval.Question("q1", "q", "Gold", "c1", "Gold rose 2 percent.", True)
    good = {"insufficient_evidence": False, "answer": "Gold rose 2 percent [c1].", "citations": ["c1"], "claims": [{"ok": True}], "invalid_citations": []}
    bad = {"insufficient_evidence": False, "answer": "Gold rose 2 percent.", "citations": [], "claims": [], "invalid_citations": []}
    assert rag_eval.classify_rag(good, question) == rag_eval.GROUNDED
    assert rag_eval.classify_rag(bad, question) == rag_eval.UNSUPPORTED


def test_summarise_answers_reports_rates():
    records = [
        {"closed_latency_ms": 10.0, "rag_latency_ms": 20.0, "closed_tokens": 5, "rag_tokens": 9,
         "closed_label": rag_eval.UNSUPPORTED, "rag_label": rag_eval.GROUNDED, "answerable": True},
        {"closed_latency_ms": 30.0, "rag_latency_ms": 40.0, "closed_tokens": 7, "rag_tokens": 11,
         "closed_label": rag_eval.UNSUPPORTED, "rag_label": rag_eval.REFUSED, "answerable": False},
    ]
    summary = rag_eval.summarise_answers(records)
    assert summary["closed_book_unsupported_rate"] == 1.0
    assert summary["rag_grounded_rate"] == 0.5
    assert summary["refusal_correctness"] == 1.0
    assert summary["rag_tokens"] == 20
