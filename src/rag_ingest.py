"""Fetch live commodity news and policy documents and build the RAG index."""

import argparse
import hashlib
import io
import json
import os
import re
import sys
import time
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urljoin

import feedparser
import requests
from bs4 import BeautifulSoup

sys.path.append(".")
sys.path.append("..")

from src.rag_engine import DEFAULT_INDEX_DIR, CommodityHybridRAG

CHUNK_MIN_WORDS = 120
CHUNK_MAX_WORDS = 220
OVERLAP_MIN_WORDS = 20
OVERLAP_MAX_WORDS = 30
OVERLAP_WORDS = 25
COMMODITY_LABELS = ("Gold", "Silver", "Crude oil", "Natural gas", "Copper")
GENERAL_COMMODITY = "general"
REQUEST_TIMEOUT_SECONDS = 25
MIN_PAGE_WORDS_FOR_TEXT = 20
# Several publishers reject non-browser agents, so the fetcher presents a browser UA.
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/120.0 Safari/537.36"
)
# A throttled or dropped response is usually momentary, so one short retry keeps a
# nightly run from reporting a source as broken when the site was only busy.
RETRY_STATUS_CODES = (429, 500, 502, 503, 504)
RETRY_BACKOFF_SECONDS = 2
# USDA moved the WASDE PDF off usda.gov/oce to one file per release; this index page
# lists every release, so the parser follows it to the current report.
WASDE_INDEX_URL = (
    "https://esmis.nal.usda.gov/publication/world-agricultural-supply-and-demand-estimates"
)
PPAC_HOME_URL = "https://ppac.gov.in/"
USGS_MCS_COPPER_2026_URL = "https://pubs.usgs.gov/periodicals/mcs2026/mcs2026-copper.pdf"

BOILERPLATE_PATTERNS = (
    "cookie",
    "subscribe",
    "newsletter",
    "sign in",
    "log in",
    "advertisement",
    "share this",
    "follow us",
    "read more",
    "download app",
    "all rights reserved",
    "terms of use",
    "privacy policy",
    "skip to content",
)

STRIP_TAGS = (
    "script",
    "style",
    "noscript",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    "iframe",
    "svg",
    "button",
)


@dataclass
class Source:
    """One fetchable data source."""

    name: str
    url: str
    commodity: str
    kind: str
    source_type: str
    region: str = "IN"


@dataclass
class RawDocument:
    """Text pulled from one source before chunking."""

    source: Source
    url: str
    title: str
    pages: List[Tuple[int, str]]
    published_at: str
    parser_used: str
    needs_ocr: bool = False


@dataclass
class SourceReport:
    """Per-source ingest counters."""

    source: str
    kind: str
    url: str = ""
    documents: int = 0
    chunks: int = 0
    duplicates: int = 0
    skipped: int = 0
    parser_used: str = ""
    errors: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "source": self.source,
            "url": self.url,
            "kind": self.kind,
            "documents": self.documents,
            "chunks": self.chunks,
            "duplicates": self.duplicates,
            "skipped": self.skipped,
            "parser_used": self.parser_used,
            "errors": self.errors,
        }


def today_iso() -> str:
    """Today's UTC date as YYYY-MM-DD."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def stable_hash(*parts: str) -> str:
    """Deterministic short hash used for ids and deduplication."""
    digest = hashlib.sha256()
    for part in parts:
        digest.update(str(part).encode("utf-8"))
        digest.update(b"\x1f")
    return digest.hexdigest()[:20]


def content_sha256(text: str) -> str:
    """Full SHA-256 of the cleaned chunk text."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def contains_boilerplate(line: str) -> bool:
    """True when a line is site furniture rather than article text."""
    for pattern in BOILERPLATE_PATTERNS:
        if pattern in line:
            return True
    return False


def clean_text(raw_html: str) -> str:
    """Strip tags, boilerplate lines and repeated lines from raw HTML."""
    if not isinstance(raw_html, str):
        raise ValueError(f"clean_text() expects str, got {type(raw_html).__name__}")
    soup = BeautifulSoup(raw_html, "lxml")
    for tag in soup(STRIP_TAGS):
        tag.decompose()
    text = soup.get_text(separator="\n")

    kept: List[str] = []
    previous = ""
    for raw_line in text.splitlines():
        line = " ".join(raw_line.split())
        if not line or line == previous:
            continue
        lowered = line.lower()
        if contains_boilerplate(lowered):
            continue
        if len(line) < 3:
            continue
        kept.append(line)
        previous = line
    return "\n".join(kept).strip()


def google_news_url(commodity: str) -> str:
    """Build the India Google News RSS search URL for one commodity."""
    query = f"{commodity}+price+India".replace(" ", "+")
    return f"https://news.google.com/rss/search?q={query}&hl=en-IN&gl=IN&ceid=IN:en"


def google_news_sources() -> List[Source]:
    """One Google News search feed per commodity."""
    sources: List[Source] = []
    for commodity in COMMODITY_LABELS:
        source = Source(
            "Google News RSS", google_news_url(commodity), commodity, "rss", "news_rss"
        )
        sources.append(source)
    return sources


def news_sources() -> List[Source]:
    """Indian news and press-release feeds that are not per commodity."""
    sources: List[Source] = []
    sources.append(
        Source(
            "Economic Times commodities RSS",
            "https://economictimes.indiatimes.com/markets/commodities/rssfeeds/1808152121.cms",
            GENERAL_COMMODITY,
            "rss",
            "news_rss",
        )
    )
    sources.append(
        Source(
            "Moneycontrol commodities RSS",
            "https://www.moneycontrol.com/rss/commodities.xml",
            GENERAL_COMMODITY,
            "rss",
            "news_rss",
        )
    )
    sources.append(
        Source(
            "PIB press releases RSS",
            "https://pib.gov.in/RssMain.aspx?ModId=6&Lang=2&Regid=3",
            GENERAL_COMMODITY,
            "rss",
            "policy_rss",
        )
    )
    return sources


def policy_sources() -> List[Source]:
    """Government policy pages and circulars."""
    sources: List[Source] = []
    sources.append(
        Source(
            "DGFT notifications",
            "https://www.dgft.gov.in/CP/?opt=notification",
            GENERAL_COMMODITY,
            "html",
            "policy_html",
        )
    )
    return sources


def report_sources() -> List[Source]:
    """PPAC energy updates and HTML market reports."""
    sources: List[Source] = []
    sources.append(
        Source(
            "PPAC India oil and gas updates",
            PPAC_HOME_URL,
            GENERAL_COMMODITY,
            "html",
            "report_html",
            "IN",
        )
    )
    sources.append(
        Source(
            "FAO food price index",
            "https://www.fao.org/worldfoodsituation/foodpricesindex/en/",
            GENERAL_COMMODITY,
            "html",
            "report_html",
            "GLOBAL",
        )
    )
    return sources


def pdf_report_sources() -> List[Source]:
    """PDF reports from the USGS, FAO and USDA."""
    sources: List[Source] = []
    sources.append(
        Source(
            "USGS Mineral Commodity Summaries 2026 - Copper",
            USGS_MCS_COPPER_2026_URL,
            "Copper",
            "pdf",
            "report_pdf",
            "GLOBAL",
        )
    )
    sources.append(
        Source(
            "FAO Food Outlook PDF",
            "https://www.fao.org/3/cc8569en/cc8569en.pdf",
            GENERAL_COMMODITY,
            "pdf",
            "report_pdf",
            "GLOBAL",
        )
    )
    sources.append(
        Source(
            "USDA WASDE report",
            WASDE_INDEX_URL,
            GENERAL_COMMODITY,
            "pdf_index",
            "report_pdf",
            "GLOBAL",
        )
    )
    return sources


def weather_sources() -> List[Source]:
    """Weather bulletins that move crop and energy demand.

    The IMD bulletin is not listed: mausam.imd.gov.in does not answer scripted
    clients at all (connection timeout on both http and https).
    """
    sources: List[Source] = []
    sources.append(
        Source(
            "NOAA Storm Prediction Center RSS",
            "https://www.spc.noaa.gov/products/spcrss.xml",
            GENERAL_COMMODITY,
            "rss",
            "weather_rss",
            "GLOBAL",
        )
    )
    sources.append(
        Source(
            "NOAA CPC 30-day outlook",
            "https://www.cpc.ncep.noaa.gov/products/predictions/30day/fxus05.html",
            GENERAL_COMMODITY,
            "html",
            "weather_html",
            "GLOBAL",
        )
    )
    return sources


def build_sources() -> List[Source]:
    """Every live source, grouped by kind."""
    sources: List[Source] = []
    groups = (
        google_news_sources(),
        news_sources(),
        policy_sources(),
        report_sources(),
        pdf_report_sources(),
        weather_sources(),
    )
    for group in groups:
        for source in group:
            sources.append(source)
    return sources


class HttpClient:
    """Fetch URLs over one pooled session."""

    def __init__(self, timeout: int = REQUEST_TIMEOUT_SECONDS) -> None:
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update({"User-Agent": USER_AGENT})

    def get_bytes(self, url: str) -> bytes:
        """Download a URL and fail loudly on any non-200 response.

        A throttled or server-side failure is retried once after a short pause; a
        refusal (403, 404) is reported straight away.
        """
        if not isinstance(url, str) or not url.startswith("http"):
            raise ValueError(f"not an absolute http(s) URL: {url!r}")
        last_error: Exception = ValueError(f"no request made for {url}")
        for attempt in range(2):
            try:
                response = self.session.get(url, timeout=self.timeout)
            except requests.RequestException as error:
                last_error = error
            else:
                if response.status_code == 200:
                    if not response.content:
                        raise ValueError(f"empty response body for {url}")
                    return response.content
                last_error = ValueError(f"HTTP {response.status_code} for {url}")
                if response.status_code not in RETRY_STATUS_CODES:
                    raise last_error
            if attempt == 0:
                time.sleep(RETRY_BACKOFF_SECONDS)
        raise last_error


class FeedFetcher:
    """Read RSS feeds into raw documents, one entry at a time."""

    def __init__(self, http: HttpClient) -> None:
        self.http = http

    def fetch(self, source: Source, max_items: int) -> Tuple[List[RawDocument], int]:
        """Return entry documents plus the count of unusable entries."""
        payload = self.http.get_bytes(source.url)
        parsed = feedparser.parse(payload)
        if not parsed.entries:
            raise ValueError(f"no RSS entries parsed from {source.url}")

        documents: List[RawDocument] = []
        skipped = 0
        for entry in parsed.entries[:max_items]:
            document = self._entry_document(source, entry)
            if document is None:
                skipped += 1
                continue
            documents.append(document)
        return documents, skipped

    def _entry_document(self, source: Source, entry: Any) -> Optional[RawDocument]:
        """Turn one feed entry into a document, fetching the body when needed."""
        title = clean_text(getattr(entry, "title", ""))
        summary = clean_text(getattr(entry, "summary", "") or getattr(entry, "description", ""))
        link = getattr(entry, "link", "") or source.url
        parser_used = "feedparser"
        if not summary and link:
            summary = self._article_text(link)  # PIB style feeds ship titles only
            parser_used = "feedparser+trafilatura"
        if not title or not summary:
            return None
        return RawDocument(
            source=source,
            url=link,
            title=title,
            pages=[(0, summary)],
            published_at=entry_date(entry),
            parser_used=parser_used,
        )

    def _article_text(self, url: str, max_words: int = 220) -> str:
        """Pull the readable body of a linked article when the feed carries none."""
        try:
            payload = self.http.get_bytes(url)
        except Exception:
            return ""
        text = DocumentParser.extract_article(payload)
        return " ".join(text.split()[:max_words])


def entry_date(entry: Any) -> str:
    """Read an RSS entry publish date as YYYY-MM-DD, falling back to today."""
    for attribute in ("published_parsed", "updated_parsed"):
        parsed = getattr(entry, attribute, None)
        if parsed:
            return datetime(*parsed[:6], tzinfo=timezone.utc).strftime("%Y-%m-%d")
    return today_iso()


PDF_HREF_PATTERN = re.compile(r"""href=["']([^"']+\.pdf)["']""", re.IGNORECASE)
RELEASE_ID_PATTERN = re.compile(r"/release-files/(\d+)/")


def newest_pdf_link(html: str, base_url: str) -> str:
    """Absolute URL of the newest PDF linked from an index page.

    USDA publishes each release under /release-files/<number>/, so the largest number
    is the newest report. Pages without release numbers fall back to the last PDF link
    in document order, which is how those indexes list their newest file.
    """
    links = PDF_HREF_PATTERN.findall(html or "")
    if not links:
        raise ValueError(f"no PDF link found on {base_url}")
    absolute = [urljoin(base_url, link) for link in links]
    numbered: List[Tuple[int, str]] = []
    for url in absolute:
        match = RELEASE_ID_PATTERN.search(url)
        if match:
            numbered.append((int(match.group(1)), url))
    if numbered:
        return max(numbered)[1]
    return absolute[-1]


class DocumentParser:
    """Parse webpages with trafilatura and PDFs with Docling, falling back to pdfplumber."""

    def __init__(self, http: HttpClient) -> None:
        self.http = http

    @staticmethod
    def extract_article(payload: bytes) -> str:
        """Readable article text through trafilatura, with a clean_text fallback."""
        html = payload.decode("utf-8", errors="replace")
        try:
            import trafilatura

            extracted = trafilatura.extract(html, include_comments=False, include_tables=True)
        except Exception:
            extracted = None
        if extracted and extracted.strip():
            return extracted.strip()
        return clean_text(html)

    def parse_html(self, source: Source) -> RawDocument:
        """Fetch and clean one webpage."""
        payload = self.http.get_bytes(source.url)
        text = self.extract_article(payload)
        if len(text.split()) < CHUNK_MIN_WORDS:
            raise ValueError(f"cleaned page is too short ({len(text.split())} words): {source.url}")
        title = source.name
        soup = BeautifulSoup(payload.decode("utf-8", errors="replace"), "lxml")
        if soup.title and soup.title.get_text(strip=True):
            title = " ".join(soup.title.get_text().split())
        return RawDocument(
            source=source,
            url=source.url,
            title=title,
            pages=[(0, text)],
            published_at=today_iso(),
            parser_used="trafilatura",
        )

    def parse_pdf(self, source: Source) -> RawDocument:
        """Fetch one PDF and extract page text, never returning an empty document."""
        payload = self.http.get_bytes(source.url)
        pages, parser_used = self._pdf_pages(payload, source.url)
        total_words = 0
        for _, page_text in pages:
            total_words = total_words + len(page_text.split())
        if total_words < CHUNK_MIN_WORDS:
            raise ValueError(
                f"PDF yielded only {total_words} words and needs OCR: {source.url}"
            )
        thin_pages: List[int] = []
        for number, page_text in pages:
            if len(page_text.split()) < MIN_PAGE_WORDS_FOR_TEXT:
                thin_pages.append(number)
        return RawDocument(
            source=source,
            url=source.url,
            title=source.name,
            pages=pages,
            published_at=today_iso(),
            parser_used=parser_used,
            needs_ocr=bool(thin_pages),
        )

    def parse_index_pdf(self, source: Source) -> RawDocument:
        """Follow an index page to its newest PDF and parse that file."""
        payload = self.http.get_bytes(source.url)
        pdf_url = newest_pdf_link(payload.decode("utf-8", errors="replace"), source.url)
        return self.parse_pdf(replace(source, url=pdf_url))

    def _pdf_pages(self, payload: bytes, url: str) -> Tuple[List[Tuple[int, str]], str]:
        """Try Docling first, then pdfplumber."""
        pages = self._docling_pages(payload)
        if pages:
            return pages, "docling"
        pages = self._pdfplumber_pages(payload)
        if not pages:
            raise ValueError(f"no PDF parser produced text for {url}")
        return pages, "pdfplumber"

    @staticmethod
    def _docling_pages(payload: bytes) -> List[Tuple[int, str]]:
        """Docling markdown export; empty list when Docling is unavailable."""
        try:
            from docling.datamodel.base_models import DocumentStream
            from docling.document_converter import DocumentConverter
        except Exception:
            return []
        try:
            converter = DocumentConverter()
            stream = DocumentStream(name="document.pdf", stream=io.BytesIO(payload))
            result = converter.convert(stream)
            markdown = result.document.export_to_markdown()
        except Exception:
            return []
        if not markdown or not markdown.strip():
            return []
        return [(0, markdown)]

    @staticmethod
    def _pdfplumber_pages(payload: bytes) -> List[Tuple[int, str]]:
        """Page-by-page text through pdfplumber."""
        import pdfplumber

        pages: List[Tuple[int, str]] = []
        with pdfplumber.open(io.BytesIO(payload)) as pdf:
            for number, page in enumerate(pdf.pages, start=1):
                text = " ".join((page.extract_text() or "").split())
                if text:
                    pages.append((number, text))
        return pages


class Chunker:
    """Turn raw documents into index records with the full metadata schema."""

    def __init__(
        self,
        min_words: int = CHUNK_MIN_WORDS,
        max_words: int = CHUNK_MAX_WORDS,
        overlap_words: int = OVERLAP_WORDS,
    ) -> None:
        if min_words < 1 or max_words <= min_words:
            raise ValueError(f"invalid word window: min={min_words} max={max_words}")
        if not OVERLAP_MIN_WORDS <= overlap_words <= OVERLAP_MAX_WORDS:
            raise ValueError(
                f"overlap_words must sit between {OVERLAP_MIN_WORDS} and {OVERLAP_MAX_WORDS}"
            )
        self.min_words = min_words
        self.max_words = max_words
        self.overlap_words = overlap_words

    def split(self, text: str) -> List[str]:
        """Split text into overlapping word windows of min..max words."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("split() needs non-empty text")
        words = text.split()
        if len(words) <= self.max_words:
            return [" ".join(words)]

        step = self.max_words - self.overlap_words
        chunks: List[str] = []
        start = 0
        while start < len(words):
            window = words[start : start + self.max_words]
            if len(window) < self.min_words:
                break  # trailing fragment shorter than the minimum is dropped
            chunks.append(" ".join(window))
            start += step
        return chunks

    def build(self, document: RawDocument) -> List[Dict[str, Any]]:
        """Build every chunk record for one document."""
        if not document.pages:
            raise ValueError(f"document has no pages: {document.url}")
        windows = self._window_pages(document)
        if not windows:
            raise ValueError(f"document produced no chunk window: {document.url}")

        doc_id = stable_hash(document.url, document.title)
        ingested_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        records: List[Dict[str, Any]] = []
        for index, (page_number, text) in enumerate(windows):
            records.append(
                self._record(
                    document=document,
                    doc_id=doc_id,
                    index=index,
                    total=len(windows),
                    page_number=page_number,
                    text=text,
                    ingested_at=ingested_at,
                )
            )
        return records

    def _window_pages(self, document: RawDocument) -> List[Tuple[Optional[int], str]]:
        """Window each page, buffering short pages so no chunk falls under the minimum."""
        windows: List[Tuple[Optional[int], str]] = []
        buffer: List[str] = []
        buffer_page: Optional[int] = None
        for page_number, text in document.pages:
            marker = page_number if page_number > 0 else None
            if buffer_page is None:
                buffer_page = marker
            buffer.append(text)
            buffered_words = len(" ".join(buffer).split())
            if buffered_words < self.min_words:
                continue
            for window in self.split(" ".join(buffer)):
                windows.append((buffer_page, window))
            buffer = []
            buffer_page = None
        if buffer:
            leftover = " ".join(buffer)
            if windows and len(leftover.split()) < self.min_words:
                merged = windows[-1][1] + " " + leftover
                windows[-1] = (windows[-1][0], merged)
            else:
                windows.append((buffer_page, leftover))
        return windows

    def _record(
        self,
        document: RawDocument,
        doc_id: str,
        index: int,
        total: int,
        page_number: Optional[int],
        text: str,
        ingested_at: str,
    ) -> Dict[str, Any]:
        """One chunk record: the six contract keys plus its metadata."""
        body = " ".join(text.split())
        record = self._contract_fields(document, doc_id, index, body)
        metadata = self._metadata(
            document, doc_id, index, total, page_number, body, ingested_at
        )
        for key, value in metadata.items():
            record[key] = value
        return record

    @staticmethod
    def _contract_fields(
        document: RawDocument, doc_id: str, index: int, body: str
    ) -> Dict[str, Any]:
        """The six keys every chunk must carry, with the metadata prefix."""
        source = document.source
        prefix = f"[{source.commodity.upper()} | {document.published_at} | {source.name}]"
        record: Dict[str, Any] = {}
        record["id"] = stable_hash(doc_id, str(index))
        record["commodity"] = source.commodity
        record["title"] = " ".join(document.title.split())
        record["content"] = f"{prefix} {body}"
        record["source"] = document.url
        record["date"] = document.published_at
        return record

    @staticmethod
    def _metadata(
        document: RawDocument,
        doc_id: str,
        index: int,
        total: int,
        page_number: Optional[int],
        body: str,
        ingested_at: str,
    ) -> Dict[str, Any]:
        """The provenance fields stored beside the contract keys."""
        source = document.source
        metadata: Dict[str, Any] = {}
        metadata["source_type"] = source.source_type
        metadata["source_name"] = source.name
        metadata["source_url"] = document.url
        metadata["doc_id"] = doc_id
        metadata["chunk_index"] = index
        metadata["total_chunks"] = total
        metadata["published_at"] = document.published_at
        metadata["effective_date"] = document.published_at
        metadata["ingested_at"] = ingested_at
        metadata["commodities"] = [source.commodity]
        metadata["region"] = source.region
        metadata["hs_codes"] = []
        metadata["content_hash"] = content_sha256(body)
        metadata["page_number"] = page_number
        metadata["parser_used"] = document.parser_used
        metadata["needs_ocr"] = document.needs_ocr
        return metadata


class RagIngestor:
    """Orchestrate fetching, parsing, chunking and deduplication."""

    def __init__(
        self,
        sources: Optional[List[Source]] = None,
        max_items: int = 12,
        http: Optional[HttpClient] = None,
    ) -> None:
        if not isinstance(max_items, int) or max_items < 1:
            raise ValueError("max_items must be a positive integer")
        self.sources = sources if sources is not None else build_sources()
        self.max_items = max_items
        self.http = http if http is not None else HttpClient()
        self.fetcher = FeedFetcher(self.http)
        self.parser = DocumentParser(self.http)
        self.chunker = Chunker()

    def run(self) -> Tuple[List[Dict[str, Any]], List[SourceReport]]:
        """Fetch every source, drop duplicates and return the surviving chunks."""
        seen: set = set()
        kept: List[Dict[str, Any]] = []
        reports: List[SourceReport] = []
        for source in self.sources:
            documents, report = self._documents_for(source)
            kept_here = 0
            for document in documents:
                try:
                    records = self.chunker.build(document)
                except ValueError as error:
                    report.errors.append(f"ValueError: {error}")
                    continue
                report.documents += 1
                report.parser_used = document.parser_used
                for record in records:
                    if record["id"] in seen:
                        report.duplicates += 1
                        continue
                    seen.add(record["id"])
                    kept.append(record)
                    kept_here += 1
            report.chunks = kept_here
            reports.append(report)
        if not kept:
            raise ValueError("ingest produced zero chunks; every source failed")
        return kept, reports

    def _documents_for(self, source: Source) -> Tuple[List[RawDocument], SourceReport]:
        """Fetch one source and capture any failure on its report."""
        report = SourceReport(source=source.name, kind=source.kind, url=source.url)
        try:
            if source.kind == "rss":
                documents, skipped = self.fetcher.fetch(source, self.max_items)
                report.skipped = skipped
                return documents, report
            if source.kind == "html":
                return [self.parser.parse_html(source)], report
            if source.kind == "pdf":
                return [self.parser.parse_pdf(source)], report
            if source.kind == "pdf_index":
                return [self.parser.parse_index_pdf(source)], report
            raise ValueError(f"unknown source kind: {source.kind}")
        except Exception as error:  # one dead feed must not kill the whole ingest
            report.errors.append(f"{type(error).__name__}: {error}")
            return [], report

    def summarize(self, chunks: List[Dict[str, Any]], reports: List[SourceReport]) -> Dict[str, Any]:
        """Roll per-source counters into one report."""
        documents = 0
        duplicates = 0
        for report in reports:
            documents = documents + report.documents
            duplicates = duplicates + report.duplicates

        per_source: List[Dict[str, Any]] = []
        for report in reports:
            per_source.append(report.as_dict())

        summary: Dict[str, Any] = {}
        summary["documents_fetched"] = documents
        summary["chunks_kept"] = len(chunks)
        summary["duplicates_dropped"] = duplicates
        summary["sources_ok"] = count_sources(reports, True)
        summary["sources_failed"] = count_sources(reports, False)
        summary["per_source"] = per_source
        return summary


def count_sources(reports: List[SourceReport], healthy: bool) -> int:
    """Count sources that succeeded, or that failed."""
    total = 0
    for report in reports:
        if healthy and not report.errors:
            total = total + 1
        if not healthy and report.errors:
            total = total + 1
    return total


def main() -> int:
    """CLI entry point: ingest live sources and rebuild the index."""
    parser = argparse.ArgumentParser(description="Ingest commodity news into the RAG index")
    parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, help="index output directory")
    parser.add_argument("--max-items", type=int, default=12, help="max RSS entries per feed")
    parser.add_argument("--no-build", action="store_true", help="ingest only, skip index build")
    args = parser.parse_args()

    ingestor = RagIngestor(max_items=args.max_items)
    chunks, reports = ingestor.run()
    summary = ingestor.summarize(chunks, reports)
    summary["index"] = None

    if not args.no_build:
        engine = CommodityHybridRAG(index_dir=args.index_dir)
        summary["index"] = engine.build_index(chunks)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
