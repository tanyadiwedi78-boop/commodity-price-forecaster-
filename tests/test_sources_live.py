"""Live check of every configured ingest source: one request per source, no retries.

The rest of the suite is offline by design, so this runs only when asked:

    RUN_LIVE_SOURCE_CHECK=1 python -m pytest tests/test_sources_live.py -q

It fetches each source once, builds its chunks, and reports every source that fails
and why, so a 403, a moved URL or a dead host shows up in seconds instead of at the
end of a full ingest run.
"""

import os

import pytest

from src import rag_ingest

pytestmark = pytest.mark.skipif(
    os.environ.get("RUN_LIVE_SOURCE_CHECK") != "1",
    reason="live source check runs only with RUN_LIVE_SOURCE_CHECK=1",
)

REQUIRED_LIVE_SOURCE_NAMES = {
    "PPAC India oil and gas updates",
    "USGS Mineral Commodity Summaries 2026 - Copper",
}


def test_every_configured_source_answers_with_usable_text():
    ingestor = rag_ingest.RagIngestor(max_items=1)
    source_names = {source.name for source in ingestor.sources}
    assert REQUIRED_LIVE_SOURCE_NAMES <= source_names
    failures = []
    for source in ingestor.sources:
        documents, report = ingestor._documents_for(source)
        if report.errors:
            failures.append(f"{source.name} <{source.url}>: {report.errors}")
            continue
        if not documents:
            failures.append(f"{source.name} <{source.url}>: no documents")
            continue
        try:
            for document in documents:
                ingestor.chunker.build(document)
        except ValueError as error:
            failures.append(f"{source.name} <{source.url}>: {error}")
    assert not failures, "sources failed:\n" + "\n".join(failures)
