"""Cross-encoder reranking for the chunks the hybrid retriever returns."""

from typing import Any, Dict, List, Optional, Protocol, Sequence

RERANK_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"
# Config A (50 candidates, top 5) is the default: config B is cheaper but loses
# 14 points of answer grounding in eval/results.json.
DEFAULT_CANDIDATES = 50
DEFAULT_TOP_N = 5
RERANK_SCORE_DECIMALS = 6


class Scorer(Protocol):
    """Anything that scores query and passage pairs, such as a cross encoder."""

    def predict(self, pairs: Sequence[Sequence[str]], **kwargs: Any) -> Any:
        """Return one relevance score per pair."""


class CrossEncoderReranker:
    """Score candidate chunks against the query with a small CPU cross encoder."""

    def __init__(self, model_name: str = RERANK_MODEL_NAME, scorer: Optional[Scorer] = None) -> None:
        if not isinstance(model_name, str) or not model_name.strip():
            raise ValueError("model_name must be a non-empty string")
        self.model_name = model_name
        self._scorer = scorer

    def get_scorer(self) -> Scorer:
        """Load the cross encoder once, lazily, so tests can inject a stub."""
        if self._scorer is None:
            from sentence_transformers import CrossEncoder

            self._scorer = CrossEncoder(self.model_name)
        return self._scorer

    def rerank(
        self, query: str, chunks: Sequence[Dict[str, Any]], top_n: int = DEFAULT_TOP_N
    ) -> List[Dict[str, Any]]:
        """Return the best chunks by cross-encoder score, best first."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("rerank() needs a non-empty query")
        if not isinstance(top_n, int) or top_n < 1:
            raise ValueError("top_n must be a positive integer")
        if not chunks:
            return []

        pairs: List[List[str]] = []
        for chunk in chunks:
            content = chunk.get("content")
            if not isinstance(content, str) or not content.strip():
                raise ValueError(f"chunk {chunk.get('id', '?')} has no content to rerank")
            pairs.append([query, content])

        raw_scores = self.get_scorer().predict(pairs, show_progress_bar=False)
        scores = list(raw_scores)
        if len(scores) != len(chunks):
            raise ValueError(f"scorer returned {len(scores)} scores for {len(chunks)} chunks")

        scored: List[Dict[str, Any]] = []
        for chunk, score in zip(chunks, scores):
            record = dict(chunk)
            record["rerank_score"] = round(float(score), RERANK_SCORE_DECIMALS)
            scored.append(record)

        scored.sort(key=rerank_sort_key)
        return scored[:top_n]


def rerank_sort_key(chunk: Dict[str, Any]) -> float:
    """Sort key that puts the highest cross-encoder score first."""
    return -float(chunk.get("rerank_score", 0.0))
