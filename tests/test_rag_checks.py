"""Checks that run against the real index in models/rag_index.

Skipped automatically when the index has not been built, so the suite still
runs on a clean checkout.
"""

import json
import os

import faiss
import pytest

from src import rag_engine, rag_query

INDEX_DIR = os.path.join("models", "rag_index")
DENSE_PATH = os.path.join(INDEX_DIR, "dense.faiss")
DOCS_PATH = os.path.join(INDEX_DIR, "docs.json")

pytestmark = pytest.mark.skipif(
    not (os.path.exists(DENSE_PATH) and os.path.exists(DOCS_PATH)),
    reason="real RAG index not built",
)


@pytest.fixture(scope="module")
def engine():
    return rag_engine.CommodityHybridRAG(index_dir=INDEX_DIR).load_index()


@pytest.fixture(scope="module")
def docs():
    with open(DOCS_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


def test_index_size_matches_docs(engine, docs):
    dense = faiss.read_index(DENSE_PATH)
    assert dense.ntotal == len(docs)
    assert engine.chunk_count() == len(docs)


def test_no_duplicate_chunk_ids(docs):
    ids = [chunk["id"] for chunk in docs]
    assert len(ids) == len(set(ids))


def test_every_chunk_carries_the_full_schema(docs):
    for chunk in docs:
        for key in rag_engine.CHUNK_KEYS + rag_engine.CHUNK_EXTRA_KEYS:
            assert key in chunk


def test_exact_keyword_query_is_won_by_bm25(engine):
    results = engine.search("Minimum Support Price wheat procurement", commodity="general", top_k=3)
    assert results
    assert results[0]["bm25_rank"] == 1
    assert results[0]["dense_rank"] != 1


def test_paraphrased_query_is_won_by_dense_retrieval(engine):
    results = engine.search("supply cuts by producer group and tanker attacks", commodity="Crude oil", top_k=3)
    assert results
    assert results[0]["dense_rank"] == 1
    assert results[0]["bm25_rank"] != 1


def test_commodity_without_news_abstains():
    pipeline = rag_query.AnswerPipeline(index_dir=INDEX_DIR)
    result = pipeline.answer("Why did nickel prices spike after Indonesia's export ban?", "Nickel")
    assert result["insufficient_evidence"] is True
    assert result["reason"] == "no_commodity_match"
    assert result["answer"] == rag_query.STANDARD_REFUSAL
