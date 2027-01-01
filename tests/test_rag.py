"""Offline tests for the RAG layer: no data/, no model download, no network."""

import hashlib
import json

import numpy as np
import pytest

from src import rag_engine, rag_ingest, rag_query


class StubEmbedder:
    """Deterministic hashing embedder so tests never touch HuggingFace."""

    def __init__(self, dimension: int = 64) -> None:
        self.dimension = dimension

    def encode(self, sentences, **kwargs):
        vectors = np.zeros((len(sentences), self.dimension), dtype="float32")
        for row, sentence in enumerate(sentences):
            for token in rag_engine.tokenize(sentence):
                bucket = int(hashlib.sha256(token.encode()).hexdigest()[:8], 16) % self.dimension
                vectors[row, bucket] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms


class StubHttp:
    """Offline stand-in for the HTTP layer."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def get_bytes(self, url: str) -> bytes:
        return self.payload


class DeadHttp:
    """HTTP layer that always fails, to exercise the per-source error path."""

    def get_bytes(self, url: str) -> bytes:
        raise ValueError(f"HTTP 403 for {url}")


def make_chunk(chunk_id, commodity, title, content, source, date="2026-12-30", **extras):
    record = {
        "id": chunk_id,
        "commodity": commodity,
        "title": title,
        "content": f"[{commodity} | {date} | {source}] {content}",
        "source": source,
        "date": date,
    }
    record.update(extras)
    return record


@pytest.fixture
def sample_chunks():
    return [
        make_chunk(
            "c1",
            "Gold",
            "Gold jumps on Fed cut bets",
            "Gold prices rallied in India as traders priced in a Fed rate cut and a weaker dollar.",
            "https://example.com/gold-rally",
            commodities=["Gold"],
            published_at="2026-12-30",
            source_name="Google News RSS",
            source_url="https://example.com/gold-rally",
        ),
        make_chunk(
            "c2",
            "Silver",
            "Silver slips on industrial demand worry",
            "Silver fell as factory demand weakened across China and solar installs slowed.",
            "https://example.com/silver-drop",
            commodities=["Silver"],
            published_at="2026-12-30",
            source_name="Google News RSS",
            source_url="https://example.com/silver-drop",
        ),
        make_chunk(
            "c3",
            "general",
            "Rupee hits record low",
            "The rupee weakened past 90 per dollar, lifting imported commodity prices across India.",
            "https://example.com/rupee",
            commodities=["general"],
            published_at="2026-12-30",
            source_name="Economic Times commodities RSS",
            source_url="https://example.com/rupee",
        ),
    ]


@pytest.fixture
def built_engine(tmp_path, sample_chunks):
    engine = rag_engine.CommodityHybridRAG(index_dir=str(tmp_path), embedder=StubEmbedder())
    engine.build_index(sample_chunks)
    return engine


# ------------------------------ engine ------------------------------


def test_tokenize_lowercases_and_splits():
    assert rag_engine.tokenize("Gold PRICES, 2.3% up!") == ["gold", "prices", "2", "3", "up"]


def test_validate_chunk_rejects_missing_key():
    with pytest.raises(ValueError, match="missing keys"):
        rag_engine.validate_chunk({"id": "a", "commodity": "Gold"}, 0)


def test_validate_chunk_rejects_unknown_key():
    bad = make_chunk("a", "Gold", "t", "c", "s")
    bad["score"] = 1.0
    with pytest.raises(ValueError, match="unexpected keys"):
        rag_engine.validate_chunk(bad, 0)


def test_validate_chunk_accepts_metadata_keys():
    good = make_chunk(
        "a",
        "Gold",
        "t",
        "c",
        "s",
        commodities=["Gold", "Silver"],
        hs_codes=["7108"],
        needs_ocr=False,
        page_number=3,
        chunk_index=0,
        total_chunks=2,
    )
    assert rag_engine.validate_chunk(good, 0)["page_number"] == 3


def test_validate_chunk_rejects_bad_list_field():
    bad = make_chunk("a", "Gold", "t", "c", "s", commodities="Gold")
    with pytest.raises(ValueError, match="must be a list"):
        rag_engine.validate_chunk(bad, 0)


def test_validate_chunk_rejects_empty_content():
    bad = make_chunk("a", "Gold", "t", "c", "s")
    bad["content"] = "   "
    with pytest.raises(ValueError, match="empty"):
        rag_engine.validate_chunk(bad, 0)


def test_build_index_rejects_duplicate_ids(sample_chunks):
    engine = rag_engine.CommodityHybridRAG(index_dir="unused", embedder=StubEmbedder())
    with pytest.raises(ValueError, match="duplicate chunk id"):
        engine.build_index([sample_chunks[0], sample_chunks[0]])


def test_build_index_writes_both_files(built_engine, tmp_path):
    assert (tmp_path / rag_engine.DENSE_INDEX_FILENAME).exists()
    assert (tmp_path / rag_engine.DOCS_FILENAME).exists()
    assert built_engine.chunk_count() == 3


def test_load_index_roundtrip_without_embedding(tmp_path, sample_chunks):
    builder = rag_engine.CommodityHybridRAG(index_dir=str(tmp_path), embedder=StubEmbedder())
    builder.build_index(sample_chunks)
    loader = rag_engine.CommodityHybridRAG(index_dir=str(tmp_path), embedder=StubEmbedder())
    loader.load_index()
    assert loader.chunk_count() == 3
    assert loader.is_loaded()


def test_load_index_fails_when_files_are_missing(tmp_path):
    engine = rag_engine.CommodityHybridRAG(index_dir=str(tmp_path), embedder=StubEmbedder())
    with pytest.raises(ValueError, match="dense index missing"):
        engine.load_index()


def test_search_returns_rrf_scores_and_metadata(built_engine):
    results = built_engine.search("gold price rally fed", commodity="Gold", top_k=2)
    assert results
    for chunk in results:
        assert set(rag_engine.CHUNK_KEYS).issubset(chunk.keys())
        assert 0.0 < chunk["rrf_score"] < 1.0
        assert "dense_rank" in chunk and "bm25_rank" in chunk


def test_search_filters_by_commodity_and_keeps_general(built_engine):
    results = built_engine.search("rupee dollar price", commodity="Gold", top_k=3)
    labels = set()
    for chunk in results:
        labels.add(chunk["commodity"])
        labels.update(chunk.get("commodities") or [])
    assert "Silver" not in labels
    assert labels.issubset({"Gold", "general"})


def test_search_returns_general_chunks_for_unknown_commodity(built_engine):
    results = built_engine.search("rupee weakens", commodity="Nickel", top_k=2)
    assert [chunk["commodity"] for chunk in results] == ["general"]


def test_search_returns_empty_when_index_has_no_match(tmp_path):
    only_silver = [
        make_chunk("s1", "Silver", "Silver falls", "Silver slipped on weak demand.", "https://x.test/s")
    ]
    engine = rag_engine.CommodityHybridRAG(index_dir=str(tmp_path), embedder=StubEmbedder())
    engine.build_index(only_silver)
    assert engine.search("nickel price", commodity="Nickel") == []


def test_search_rejects_empty_query(built_engine):
    with pytest.raises(ValueError):
        built_engine.search("   ")


def test_search_rejects_candidate_smaller_than_top_k(built_engine):
    with pytest.raises(ValueError):
        built_engine.search("gold", commodity="Gold", top_k=5, candidate_k=2)


# ------------------------------ ingest ------------------------------


def test_clean_text_drops_scripts_and_boilerplate():
    html = (
        "<html><head><title>Gold</title><script>var x = 1;</script></head>"
        "<body><nav>Skip to content</nav><p>Gold rose two percent.</p>"
        "<p>Subscribe to our newsletter</p><footer>All rights reserved</footer></body></html>"
    )
    cleaned = rag_ingest.clean_text(html)
    assert "Gold rose two percent." in cleaned
    assert "var x" not in cleaned
    assert "newsletter" not in cleaned


def test_chunker_respects_word_bounds():
    text = " ".join(f"word{index}" for index in range(1000))
    chunks = rag_ingest.Chunker().split(text)
    assert len(chunks) > 1
    for chunk in chunks:
        assert rag_ingest.CHUNK_MIN_WORDS <= len(chunk.split()) <= rag_ingest.CHUNK_MAX_WORDS


def test_chunker_overlaps_previous_window():
    text = " ".join(f"word{index}" for index in range(600))
    chunks = rag_ingest.Chunker().split(text)
    first_tail = chunks[0].split()[-rag_ingest.OVERLAP_WORDS :]
    second_head = chunks[1].split()[: rag_ingest.OVERLAP_WORDS]
    assert first_tail == second_head


def test_chunker_keeps_short_text_whole():
    assert rag_ingest.Chunker().split("short gold note") == ["short gold note"]


def test_chunker_rejects_out_of_range_overlap():
    with pytest.raises(ValueError):
        rag_ingest.Chunker(overlap_words=5)


def test_chunker_record_has_full_schema():
    source = rag_ingest.Source("Test RSS", "https://x.test/a", "Gold", "rss", "news_rss")
    document = rag_ingest.RawDocument(
        source=source,
        url="https://x.test/a",
        title="Gold rises",
        pages=[(0, "Gold rose 2 percent on safe haven demand.")],
        published_at="2026-12-30",
        parser_used="feedparser",
    )
    records = rag_ingest.Chunker().build(document)
    record = records[0]
    for key in rag_engine.CHUNK_KEYS:
        assert key in record
    for key in rag_engine.CHUNK_EXTRA_KEYS:
        assert key in record, key
    assert record["content"].startswith("[GOLD | 2026-12-30 | Test RSS]")
    assert record["commodities"] == ["Gold"]
    assert record["chunk_index"] == 0 and record["total_chunks"] == 1
    assert record["content_hash"] == hashlib.sha256(
        "Gold rose 2 percent on safe haven demand.".encode()
    ).hexdigest()
    assert record["needs_ocr"] is False
    assert record["page_number"] is None


def test_chunker_keeps_page_numbers_for_pdf_pages():
    source = rag_ingest.Source("Report", "https://x.test/r.pdf", "general", "pdf", "report_pdf")
    page_one = " ".join(["copper"] * 130)
    page_two = " ".join(["aluminium"] * 130)
    document = rag_ingest.RawDocument(
        source=source,
        url="https://x.test/r.pdf",
        title="Report",
        pages=[(1, page_one), (2, page_two)],
        published_at="2026-12-30",
        parser_used="pdfplumber",
        needs_ocr=True,
    )
    records = rag_ingest.Chunker().build(document)
    assert [record["page_number"] for record in records] == [1, 2]
    assert all(record["needs_ocr"] is True for record in records)
    assert all(record["parser_used"] == "pdfplumber" for record in records)


RSS_XML = """<?xml version="1.0" encoding="utf-8"?>
<rss version="2.0"><channel><title>Test</title>
<item><title>Gold up</title><link>https://example.com/1</link>
<description>Gold rose on safe haven demand.</description>
<pubDate>Mon, 29 Dec 2026 06:00:00 GMT</pubDate></item>
<item><title>Gold down</title><link>https://example.com/2</link>
<description>Gold slipped as the dollar firmed.</description>
<pubDate>Tue, 30 Dec 2026 06:00:00 GMT</pubDate></item>
</channel></rss>"""


def test_feed_fetcher_makes_one_chunk_per_entry():
    source = rag_ingest.Source("Test RSS", "https://example.com/rss", "Gold", "rss", "news_rss")
    fetcher = rag_ingest.FeedFetcher(StubHttp(RSS_XML.encode()))
    documents, skipped = fetcher.fetch(source, 10)
    assert len(documents) == 2 and skipped == 0
    assert documents[0].published_at == "2026-12-29"
    records = rag_ingest.Chunker().build(documents[0])
    assert len(records) == 1
    assert records[0]["source_url"] == "https://example.com/1"


def test_ingestor_drops_duplicate_documents():
    source = rag_ingest.Source("Test RSS", "https://example.com/rss", "Gold", "rss", "news_rss")
    ingestor = rag_ingest.RagIngestor(
        sources=[source, source], max_items=10, http=StubHttp(RSS_XML.encode())
    )
    chunks, reports = ingestor.run()
    assert len(chunks) == 2
    assert reports[1].duplicates == 2


def test_ingestor_raises_when_every_source_fails():
    source = rag_ingest.Source("Dead", "https://example.com/dead", "Gold", "rss", "news_rss")
    ingestor = rag_ingest.RagIngestor(sources=[source], max_items=5, http=DeadHttp())
    with pytest.raises(ValueError, match="zero chunks"):
        ingestor.run()


def test_ingestor_records_error_per_source():
    source = rag_ingest.Source("Dead", "https://example.com/dead", "Gold", "rss", "news_rss")
    ingestor = rag_ingest.RagIngestor(sources=[source], max_items=5, http=DeadHttp())
    _, reports = ingestor._documents_for(source)
    assert reports.errors and "403" in reports.errors[0]


def test_ingestor_summary_counts_sources():
    source = rag_ingest.Source("Test RSS", "https://example.com/rss", "Gold", "rss", "news_rss")
    ingestor = rag_ingest.RagIngestor(
        sources=[source], max_items=10, http=StubHttp(RSS_XML.encode())
    )
    chunks, reports = ingestor.run()
    summary = ingestor.summarize(chunks, reports)
    assert summary["chunks_kept"] == 2
    assert summary["sources_ok"] == 1
    assert summary["per_source"][0]["chunks"] == 2


# ------------------------------ query ------------------------------


def test_llm_config_lists_missing_variables(monkeypatch):
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="LLM_API_KEY"):
        rag_query.LlmConfig.from_env()


def test_normalise_forecast_requires_quantiles():
    with pytest.raises(ValueError, match="p50"):
        rag_query.normalise_forecast({"p10": 1.0, "p90": 3.0})


def test_context_block_labels_each_chunk(sample_chunks):
    pipeline = rag_query.AnswerPipeline()
    block = pipeline.context_block([sample_chunks[0]])
    assert block.startswith("[c1 | Google News RSS | 2026-12-30 | https://example.com/gold-rally]")


def test_build_messages_carries_citation_rule(sample_chunks):
    pipeline = rag_query.AnswerPipeline()
    messages = pipeline.build_messages(
        "why did gold rise?",
        "Gold",
        [sample_chunks[0]],
        {"p10": 100.0, "p50": 105.0, "p90": 110.0, "shap_drivers": ["usd_inr"]},
    )
    joined = json.dumps(messages)
    assert "c1" in joined
    assert rag_query.STANDARD_REFUSAL in joined
    assert "p50" in joined and "usd_inr" in joined


def test_gate_abstains_on_empty_chunks():
    pipeline = rag_query.AnswerPipeline()
    assert pipeline.gate("Gold", []) == "no_chunks"


def test_gate_abstains_on_low_rrf(sample_chunks):
    pipeline = rag_query.AnswerPipeline(min_rrf_score=0.9)
    chunk = dict(sample_chunks[0], rrf_score=0.01)
    assert pipeline.gate("Gold", [chunk]) == "low_relevance"


def test_gate_abstains_without_commodity_match(sample_chunks):
    pipeline = rag_query.AnswerPipeline()
    chunk = dict(sample_chunks[2], rrf_score=0.03)
    assert pipeline.gate("Nickel", [chunk]) == "no_commodity_match"


def test_gate_passes_with_commodity_match(sample_chunks):
    pipeline = rag_query.AnswerPipeline()
    chunk = dict(sample_chunks[0], rrf_score=0.03)
    assert pipeline.gate("Gold", [chunk]) is None


def test_abstain_payload_shape():
    payload = rag_query.AnswerPipeline().abstain("no_commodity_match")
    assert payload["insufficient_evidence"] is True
    assert payload["answer"] == rag_query.STANDARD_REFUSAL
    assert payload["evidence"] == []


def test_answer_abstains_without_calling_the_model(tmp_path, sample_chunks, monkeypatch):
    engine = rag_engine.CommodityHybridRAG(index_dir=str(tmp_path), embedder=StubEmbedder())
    engine.build_index(sample_chunks)
    pipeline = rag_query.AnswerPipeline(engine=engine)

    def forbidden(*args, **kwargs):
        raise AssertionError("LLM must not be called when the gate abstains")

    monkeypatch.setattr(rag_query.AnswerPipeline, "call_llm", staticmethod(forbidden))
    result = pipeline.answer("why did nickel spike?", "Nickel")
    assert result["insufficient_evidence"] is True
    assert result["reason"] == "no_commodity_match"
    assert result["answer"] == rag_query.STANDARD_REFUSAL


def test_answer_filters_by_date_window(tmp_path, sample_chunks):
    engine = rag_engine.CommodityHybridRAG(index_dir=str(tmp_path), embedder=StubEmbedder())
    engine.build_index(sample_chunks)
    pipeline = rag_query.AnswerPipeline(engine=engine)
    assert pipeline.retrieve("gold", "Gold", date_from="2026-12-31", date_to="2027-01-05") == []


def test_citation_verifier_drops_invented_ids(sample_chunks):
    verifier = rag_query.CitationVerifier([sample_chunks[0]])
    valid, invalid = verifier.cited_ids("Gold rose [c1] and silver fell [deadbeefdeadbeefdead].")
    assert valid == ["c1"]
    assert invalid == ["deadbeefdeadbeefdead"]


def test_citation_verifier_builds_evidence(sample_chunks):
    verifier = rag_query.CitationVerifier([sample_chunks[0]])
    evidence = verifier.evidence("Gold rose [c1].", ["c1"])
    assert evidence[0]["chunk_id"] == "c1"
    assert evidence[0]["source_url"] == "https://example.com/gold-rally"
    assert evidence[0]["quoted_span"]


def test_claim_checker_flags_missing_numbers(sample_chunks):
    checker = rag_query.ClaimChecker([sample_chunks[0]])
    checks = checker.check("Gold rose 2 percent [c1].")
    assert checks[0]["ok"] is False
    assert "2" in checks[0]["missing_tokens"]


def test_claim_checker_accepts_numbers_from_the_chunk(sample_chunks):
    chunk = dict(sample_chunks[0], content="[Gold] Gold rose 2 percent in December 2026.")
    checker = rag_query.ClaimChecker([chunk])
    checks = checker.check("Gold rose 2 percent [c1].")
    assert checks[0]["ok"] is True


def test_answer_returns_citations_and_evidence(tmp_path, sample_chunks, monkeypatch):
    engine = rag_engine.CommodityHybridRAG(index_dir=str(tmp_path), embedder=StubEmbedder())
    engine.build_index(sample_chunks)
    pipeline = rag_query.AnswerPipeline(engine=engine)

    def fake_llm(messages, config):
        return "Gold rallied on Fed cut bets [c1]."

    monkeypatch.setattr(rag_query.AnswerPipeline, "call_llm", staticmethod(fake_llm))
    result = pipeline.answer(
        "why did gold rise?",
        "Gold",
        llm_config=rag_query.LlmConfig(api_key="k", base_url="https://llm.test/v1", model="m"),
    )
    assert result["insufficient_evidence"] is False
    assert result["citations"] == ["c1"]
    assert result["evidence"][0]["chunk_id"] == "c1"
    assert result["sources"] == ["https://example.com/gold-rally"]


def test_rag_api_health_reports_index_state():
    from src import rag_api

    payload = rag_api.health()
    assert set(payload) == {"index_dir", "loaded", "chunks"}
    assert isinstance(payload["loaded"], bool)


class UrlMapHttp:
    """HTTP stand-in that answers each URL with its own payload."""

    def __init__(self, payloads: dict) -> None:
        self.payloads = payloads

    def get_bytes(self, url: str) -> bytes:
        return self.payloads[url]


def test_each_source_reports_its_own_chunk_count():
    first = rag_ingest.Source("Google News RSS", "https://example.com/a", "Gold", "rss", "news_rss")
    second = rag_ingest.Source("Google News RSS", "https://example.com/b", "Silver", "rss", "news_rss")
    second_feed = RSS_XML.replace("example.com/1", "example.com/3").replace("example.com/2", "example.com/4")
    http = UrlMapHttp(
        {"https://example.com/a": RSS_XML.encode(), "https://example.com/b": second_feed.encode()}
    )
    ingestor = rag_ingest.RagIngestor(sources=[first, second], max_items=10, http=http)
    chunks, reports = ingestor.run()
    assert [report.chunks for report in reports] == [2, 2]
    assert sum(report.chunks for report in reports) == len(chunks) == 4
    assert reports[0].url != reports[1].url


def test_summary_totals_match_per_source_rows():
    first = rag_ingest.Source("Google News RSS", "https://example.com/a", "Gold", "rss", "news_rss")
    second = rag_ingest.Source("Google News RSS", "https://example.com/b", "Silver", "rss", "news_rss")
    second_feed = RSS_XML.replace("example.com/1", "example.com/3").replace("example.com/2", "example.com/4")
    http = UrlMapHttp(
        {"https://example.com/a": RSS_XML.encode(), "https://example.com/b": second_feed.encode()}
    )
    ingestor = rag_ingest.RagIngestor(sources=[first, second], max_items=10, http=http)
    chunks, reports = ingestor.run()
    summary = ingestor.summarize(chunks, reports)
    assert summary["chunks_kept"] == sum(row["chunks"] for row in summary["per_source"])
    assert summary["documents_fetched"] == sum(row["documents"] for row in summary["per_source"])


# ------------------------------ source list ------------------------------


def test_every_configured_source_has_a_supported_kind_and_unique_url():
    sources = rag_ingest.build_sources()
    urls = [source.url for source in sources]
    assert len(urls) == len(set(urls))
    assert {source.kind for source in sources} <= {"rss", "html", "pdf", "pdf_index"}
    by_name = {source.name: source for source in sources}
    ppac = by_name["PPAC India oil and gas updates"]
    assert ppac.url == rag_ingest.PPAC_HOME_URL
    assert (ppac.commodity, ppac.kind, ppac.source_type, ppac.region) == (
        "general",
        "html",
        "report_html",
        "IN",
    )
    usgs = by_name["USGS Mineral Commodity Summaries 2026 - Copper"]
    assert usgs.url == rag_ingest.USGS_MCS_COPPER_2026_URL
    assert (usgs.commodity, usgs.kind, usgs.source_type, usgs.region) == (
        "Copper",
        "pdf",
        "report_pdf",
        "GLOBAL",
    )


WASDE_INDEX_HTML = """<html><body>
<a href="/sites/default/release-files/795855/wasde0426.pdf">April</a>
<a href="/sites/default/release-files/796099/wasde1026.pdf">October</a>
<a href="/sites/default/release-files/795813/wasde0326.pdf">March</a>
</body></html>"""


def test_newest_pdf_link_picks_the_highest_release_number():
    url = rag_ingest.newest_pdf_link(WASDE_INDEX_HTML, rag_ingest.WASDE_INDEX_URL)
    assert url == (
        "https://esmis.nal.usda.gov/sites/default/release-files/796099/wasde1026.pdf"
    )


def test_newest_pdf_link_falls_back_to_the_last_pdf():
    html = '<a href="a.pdf">one</a><a href="b.pdf">two</a>'
    assert (
        rag_ingest.newest_pdf_link(html, "https://example.com/page/")
        == "https://example.com/page/b.pdf"
    )


def test_newest_pdf_link_rejects_a_page_without_pdf():
    with pytest.raises(ValueError, match="no PDF link"):
        rag_ingest.newest_pdf_link('<a href="/news.html">news</a>', "https://example.com")


def test_pdf_index_source_follows_the_newest_release(monkeypatch):
    seen = {}

    def fake_parse_pdf(self, source):
        seen["url"] = source.url
        return rag_ingest.RawDocument(
            source=source,
            url=source.url,
            title=source.name,
            pages=[(0, "wheat " * 130)],
            published_at="2027-01-01",
            parser_used="pdfplumber",
        )

    monkeypatch.setattr(rag_ingest.DocumentParser, "parse_pdf", fake_parse_pdf)
    source = rag_ingest.Source(
        "USDA WASDE report", rag_ingest.WASDE_INDEX_URL, "general", "pdf_index", "report_pdf", "GLOBAL"
    )
    ingestor = rag_ingest.RagIngestor(sources=[source], http=StubHttp(WASDE_INDEX_HTML.encode()))
    documents, report = ingestor._documents_for(source)
    assert report.errors == []
    assert seen["url"].endswith("/796099/wasde1026.pdf")
    assert documents[0].url.endswith("/796099/wasde1026.pdf")


# ------------------------------ http retry ------------------------------


class StubResponse:
    """Minimal requests response for the retry tests."""

    def __init__(self, status_code: int, content: bytes = b"payload") -> None:
        self.status_code = status_code
        self.content = content


class StubSession:
    """Session stand-in that replays a fixed list of responses."""

    def __init__(self, responses) -> None:
        self.responses = list(responses)
        self.calls = 0
        self.headers = {}

    def get(self, url: str, timeout: int = 0):
        self.calls += 1
        return self.responses.pop(0)


def test_http_client_retries_a_throttled_response(monkeypatch):
    slept = []
    monkeypatch.setattr(rag_ingest.time, "sleep", lambda seconds: slept.append(seconds))
    client = rag_ingest.HttpClient()
    client.session = StubSession([StubResponse(503), StubResponse(200, b"ok")])
    assert client.get_bytes("https://example.com/feed") == b"ok"
    assert client.session.calls == 2
    assert slept == [rag_ingest.RETRY_BACKOFF_SECONDS]


def test_http_client_does_not_retry_a_refusal(monkeypatch):
    slept = []
    monkeypatch.setattr(rag_ingest.time, "sleep", lambda seconds: slept.append(seconds))
    client = rag_ingest.HttpClient()
    client.session = StubSession([StubResponse(404)])
    with pytest.raises(ValueError, match="HTTP 404"):
        client.get_bytes("https://example.com/gone")
    assert client.session.calls == 1
    assert slept == []


def test_http_client_reports_the_error_after_one_retry(monkeypatch):
    monkeypatch.setattr(rag_ingest.time, "sleep", lambda seconds: None)
    client = rag_ingest.HttpClient()
    client.session = StubSession([StubResponse(503), StubResponse(503)])
    with pytest.raises(ValueError, match="HTTP 503"):
        client.get_bytes("https://example.com/feed")
    assert client.session.calls == 2
