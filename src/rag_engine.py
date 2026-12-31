"""Dense plus BM25 retrieval over commodity news chunks, fused with RRF."""

import json
import os
import re
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_INDEX_DIR = os.path.join("models", "rag_index")
DENSE_INDEX_FILENAME = "dense.faiss"
DOCS_FILENAME = "docs.json"
RRF_K = 60
GENERAL_COMMODITY = "general"
DENSE_DEPTH_FACTOR = 5
DENSE_DEPTH_MINIMUM = 50
SCORE_DECIMALS = 6

CHUNK_KEYS = ("id", "commodity", "title", "content", "source", "date")
CHUNK_EXTRA_KEYS = (
    "source_type",
    "source_name",
    "source_url",
    "doc_id",
    "chunk_index",
    "total_chunks",
    "published_at",
    "effective_date",
    "ingested_at",
    "commodities",
    "region",
    "hs_codes",
    "content_hash",
    "page_number",
    "parser_used",
    "needs_ocr",
)
LIST_EXTRA_KEYS = ("commodities", "hs_codes")
INT_EXTRA_KEYS = ("chunk_index", "total_chunks")

TOKEN_PATTERN = re.compile(r"[a-z0-9]+")


class Embedder(Protocol):
    """Anything that turns text into vectors, such as a sentence-transformer."""

    def encode(self, sentences: Sequence[str], **kwargs: Any) -> Any:
        """Return one vector per input sentence."""


def tokenize(text: str) -> List[str]:
    """Lowercase word tokens used by BM25."""
    if not isinstance(text, str):
        raise ValueError(f"tokenize() expects str, got {type(text).__name__}")
    return TOKEN_PATTERN.findall(text.lower())


def normalize_label(value: str) -> str:
    """Lowercase and squeeze a label so comparisons are stable."""
    return " ".join(value.lower().split())


def check_required_fields(chunk: Dict[str, Any], position: int) -> None:
    """Reject a chunk whose six contract fields are missing or empty."""
    for key in CHUNK_KEYS:
        if key not in chunk:
            raise ValueError(f"chunk {position} is missing keys: ['{key}']")
        value = chunk[key]
        if not isinstance(value, str):
            raise ValueError(f"chunk {position} has a non-string '{key}'")
        if not value.strip():
            raise ValueError(f"chunk {position} has an empty '{key}'")


def check_optional_fields(chunk: Dict[str, Any], position: int) -> None:
    """Reject metadata fields of the wrong type."""
    for key in LIST_EXTRA_KEYS:
        value = chunk.get(key)
        if value is not None and not isinstance(value, list):
            raise ValueError(f"chunk {position} field '{key}' must be a list")

    for key in INT_EXTRA_KEYS:
        value = chunk.get(key)
        if value is not None and not isinstance(value, int):
            raise ValueError(f"chunk {position} field '{key}' must be an int")

    needs_ocr = chunk.get("needs_ocr")
    if needs_ocr is not None and not isinstance(needs_ocr, bool):
        raise ValueError(f"chunk {position} field 'needs_ocr' must be a bool")

    page_number = chunk.get("page_number")
    if page_number is not None and not isinstance(page_number, int):
        raise ValueError(f"chunk {position} field 'page_number' must be an int or None")


def validate_chunk(chunk: Dict[str, Any], position: int) -> Dict[str, Any]:
    """Check one chunk against the full schema."""
    if not isinstance(chunk, dict):
        raise ValueError(f"chunk {position} is {type(chunk).__name__}, expected dict")

    check_required_fields(chunk, position)
    check_optional_fields(chunk, position)

    allowed = set(CHUNK_KEYS) | set(CHUNK_EXTRA_KEYS)
    unknown = sorted(set(chunk.keys()) - allowed)
    if unknown:
        raise ValueError(f"chunk {position} has unexpected keys: {unknown}")
    return dict(chunk)


def validate_chunks(chunks: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Validate a collection and reject duplicate ids."""
    if not isinstance(chunks, list):
        raise ValueError("build_index() expects a list of chunks")
    if not chunks:
        raise ValueError("build_index() needs a non-empty list of chunks")

    cleaned: List[Dict[str, Any]] = []
    seen: set = set()
    position = 0
    for chunk in chunks:
        record = validate_chunk(chunk, position)
        if record["id"] in seen:
            raise ValueError(f"duplicate chunk id: {record['id']}")
        seen.add(record["id"])
        cleaned.append(record)
        position = position + 1
    return cleaned


def fused_sort_key(item: Tuple[int, float]) -> Tuple[float, int]:
    """Sort fused hits by score, then by chunk position."""
    position = item[0]
    score = item[1]
    return (-score, position)


class CommodityHybridRAG:
    """Dense and sparse retrieval over one persisted chunk collection."""

    def __init__(
        self,
        index_dir: str = DEFAULT_INDEX_DIR,
        model_name: str = EMBEDDING_MODEL_NAME,
        embedder: Optional[Embedder] = None,
    ) -> None:
        if not isinstance(index_dir, str) or not index_dir.strip():
            raise ValueError("index_dir must be a non-empty string")
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")

        self.index_dir = index_dir
        self.model_name = model_name
        self.dense_path = os.path.join(index_dir, DENSE_INDEX_FILENAME)
        self.docs_path = os.path.join(index_dir, DOCS_FILENAME)
        self._embedder = embedder
        self._dense_index: Optional[faiss.Index] = None
        self._bm25: Optional[BM25Okapi] = None
        self._chunks: List[Dict[str, Any]] = []

    def get_embedder(self) -> Embedder:
        """Load the sentence-transformer once, lazily."""
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer

            self._embedder = SentenceTransformer(self.model_name)
        return self._embedder

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed texts into normalised float32 vectors."""
        if not texts:
            raise ValueError("embed_texts() needs at least one text")
        for text in texts:
            if not isinstance(text, str) or not text.strip():
                raise ValueError("embed_texts() received an empty text")

        raw = self.get_embedder().encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vectors = np.asarray(raw, dtype="float32")
        if vectors.ndim != 2:
            raise ValueError(f"embedder returned {vectors.ndim} dimensions, expected 2")
        if vectors.shape[0] != len(texts):
            raise ValueError(f"embedder returned {vectors.shape[0]} vectors for {len(texts)} texts")
        return vectors

    def build_index(self, chunks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Embed the chunks, write both index files and load them in memory."""
        cleaned = validate_chunks(list(chunks))
        contents: List[str] = []
        for chunk in cleaned:
            contents.append(chunk["content"])

        vectors = self.embed_texts(contents)
        faiss.normalize_L2(vectors)

        dense_index = faiss.IndexFlatIP(vectors.shape[1])
        dense_index.add(vectors)

        os.makedirs(self.index_dir, exist_ok=True)
        faiss.write_index(dense_index, self.dense_path)
        with open(self.docs_path, "w", encoding="utf-8") as handle:
            json.dump(cleaned, handle, ensure_ascii=False, indent=1)

        self._dense_index = dense_index
        self._chunks = cleaned
        self._bm25 = self._build_bm25(cleaned)

        stats: Dict[str, Any] = {}
        stats["chunks"] = len(cleaned)
        stats["dimension"] = int(vectors.shape[1])
        stats["dense_bytes"] = os.path.getsize(self.dense_path)
        stats["docs_bytes"] = os.path.getsize(self.docs_path)
        return stats

    def load_index(self) -> "CommodityHybridRAG":
        """Read the saved index from disk without embedding anything."""
        if not os.path.exists(self.dense_path):
            raise ValueError(f"dense index missing: {self.dense_path}")
        if not os.path.exists(self.docs_path):
            raise ValueError(f"chunk store missing: {self.docs_path}")

        with open(self.docs_path, "r", encoding="utf-8") as handle:
            stored = json.load(handle)
        chunks = validate_chunks(stored)

        dense_index = faiss.read_index(self.dense_path)
        if dense_index.ntotal != len(chunks):
            raise ValueError(
                f"index holds {dense_index.ntotal} vectors but docs.json holds {len(chunks)} chunks"
            )

        self._dense_index = dense_index
        self._chunks = chunks
        self._bm25 = self._build_bm25(chunks)
        return self

    @staticmethod
    def _build_bm25(chunks: Sequence[Dict[str, Any]]) -> BM25Okapi:
        """Tokenise every chunk for the sparse index."""
        tokenised: List[List[str]] = []
        for chunk in chunks:
            tokenised.append(tokenize(chunk["content"]))
        return BM25Okapi(tokenised)

    def is_loaded(self) -> bool:
        """True when an index is ready for search."""
        if self._dense_index is None:
            return False
        return self._bm25 is not None

    def chunk_count(self) -> int:
        """Number of searchable chunks."""
        return len(self._chunks)

    def _allowed_mask(self, commodity: Optional[str]) -> np.ndarray:
        """Mark the chunks that may answer this commodity, general ones included."""
        if commodity is None:
            return np.ones(len(self._chunks), dtype=bool)
        if not isinstance(commodity, str) or not commodity.strip():
            raise ValueError("commodity must be a non-empty string or None")

        wanted = normalize_label(commodity)
        flags: List[bool] = []
        for chunk in self._chunks:
            labels: List[str] = []
            labels.append(normalize_label(chunk["commodity"]))
            extra_labels = chunk.get("commodities") or []
            for label in extra_labels:
                labels.append(normalize_label(str(label)))
            allowed = wanted in labels
            allowed = allowed or GENERAL_COMMODITY in labels
            flags.append(allowed)
        return np.asarray(flags, dtype=bool)

    def _dense_ranking(
        self, query: str, allowed: np.ndarray, candidate_k: int
    ) -> List[Tuple[int, float]]:
        """Chunk positions and cosine scores, best first."""
        query_vector = self.embed_texts([query])
        faiss.normalize_L2(query_vector)

        depth = max(candidate_k * DENSE_DEPTH_FACTOR, DENSE_DEPTH_MINIMUM)
        depth = min(len(self._chunks), depth)
        scores, indices = self._dense_index.search(query_vector, depth)

        ranked: List[Tuple[int, float]] = []
        for score, position in zip(scores[0], indices[0]):
            if position < 0:
                continue
            if not allowed[position]:
                continue
            ranked.append((int(position), float(score)))
            if len(ranked) >= candidate_k:
                break
        return ranked

    def _bm25_ranking(self, query: str, allowed: np.ndarray, candidate_k: int) -> List[int]:
        """Chunk positions ordered by BM25 score."""
        scores = np.asarray(self._bm25.get_scores(tokenize(query)), dtype="float32")
        scores = np.where(allowed, scores, -np.inf)

        order = np.argsort(-scores)
        ranked: List[int] = []
        for position in order:
            if not allowed[position]:
                continue
            ranked.append(int(position))
            if len(ranked) >= candidate_k:
                break
        return ranked

    def _fuse(
        self,
        dense_ranked: Sequence[Tuple[int, float]],
        sparse_ranked: Sequence[int],
    ) -> Tuple[Dict[int, float], Dict[int, int], Dict[int, int], Dict[int, float]]:
        """Combine both rankings with reciprocal rank fusion."""
        fused: Dict[int, float] = {}
        dense_rank: Dict[int, int] = {}
        sparse_rank: Dict[int, int] = {}
        dense_score: Dict[int, float] = {}

        rank = 1
        for position, similarity in dense_ranked:
            fused[position] = fused.get(position, 0.0) + 1.0 / (RRF_K + rank)
            dense_rank[position] = rank
            dense_score[position] = similarity
            rank = rank + 1

        rank = 1
        for position in sparse_ranked:
            fused[position] = fused.get(position, 0.0) + 1.0 / (RRF_K + rank)
            sparse_rank[position] = rank
            rank = rank + 1
        return fused, dense_rank, sparse_rank, dense_score

    def _check_search_arguments(self, query: str, top_k: int, candidate_k: int) -> None:
        """Reject search arguments that cannot produce a ranking."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("search() needs a non-empty query string")
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not isinstance(candidate_k, int):
            raise ValueError("candidate_k must be an integer")
        if candidate_k < top_k:
            raise ValueError("candidate_k must be an integer >= top_k")

    def search(
        self,
        query: str,
        commodity: Optional[str] = None,
        top_k: int = 4,
        candidate_k: int = 15,
    ) -> List[Dict[str, Any]]:
        """Return the best chunks for a query, fused from both retrievers."""
        self._check_search_arguments(query, top_k, candidate_k)
        if not self.is_loaded():
            self.load_index()

        allowed = self._allowed_mask(commodity)
        if not bool(allowed.any()):
            return []

        dense_ranked = self._dense_ranking(query, allowed, candidate_k)
        sparse_ranked = self._bm25_ranking(query, allowed, candidate_k)
        fused, dense_rank, sparse_rank, dense_score = self._fuse(dense_ranked, sparse_ranked)

        ordered: List[Tuple[int, float]] = []
        for item in fused.items():
            ordered.append(item)
        ordered.sort(key=fused_sort_key)

        results: List[Dict[str, Any]] = []
        for position, score in ordered[:top_k]:
            chunk = dict(self._chunks[position])
            chunk["rrf_score"] = round(float(score), SCORE_DECIMALS)
            chunk["dense_score"] = round(dense_score.get(position, 0.0), SCORE_DECIMALS)
            chunk["dense_rank"] = dense_rank.get(position)
            chunk["bm25_rank"] = sparse_rank.get(position)
            results.append(chunk)
        return results
