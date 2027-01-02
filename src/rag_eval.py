"""Evaluation harness for the RAG layer: retrieval quality and answer grounding."""

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

sys.path.append(".")
sys.path.append("..")

from src.rag_engine import DEFAULT_INDEX_DIR, CommodityHybridRAG
from src.rag_query import LAST_USAGE, STANDARD_REFUSAL, AnswerPipeline, LlmConfig
from src.rag_rerank import DEFAULT_CANDIDATES, DEFAULT_TOP_N, CrossEncoderReranker

DEFAULT_QUESTION_FILE = os.path.join("eval", "questions.json")
GROUNDED = "grounded"
UNSUPPORTED = "unsupported"
REFUSED = "refused"
PERCENTILE_MIDDLE = 50
PERCENTILE_TAIL = 95
MS_PER_SECOND = 1000.0

CLOSED_BOOK_PROMPT = (
    "You are a commodity analyst answering from memory with no documents. "
    "Give a direct answer in at most four sentences. "
    "If you do not know, say so in one sentence."
)


@dataclass
class Question:
    """One evaluation question tied to a chunk and a quote from it."""

    id: str
    question: str
    commodity: str
    target_chunk_id: str
    answer_quote: str
    answerable: bool

    def as_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "question": self.question,
            "commodity": self.commodity,
            "target_chunk_id": self.target_chunk_id,
            "answer_quote": self.answer_quote,
            "answerable": self.answerable,
        }


def load_questions(path: str) -> List[Question]:
    """Read the question set from disk."""
    if not os.path.exists(path):
        raise ValueError(f"question file missing: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        raw = json.load(handle)
    if not isinstance(raw, list) or not raw:
        raise ValueError("question file must hold a non-empty list")

    questions: List[Question] = []
    for item in raw:
        questions.append(
            Question(
                id=item["id"],
                question=item["question"],
                commodity=item["commodity"],
                target_chunk_id=item["target_chunk_id"],
                answer_quote=item["answer_quote"],
                answerable=bool(item["answerable"]),
            )
        )
    return questions


def save_questions(path: str, questions: Sequence[Question]) -> None:
    """Write the question set, creating the folder when needed."""
    directory = os.path.dirname(path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    payload: List[Dict[str, Any]] = []
    for question in questions:
        payload.append(question.as_dict())
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=1)


def hit_at_k(ranked_ids: Sequence[str], target_id: str, k: int) -> int:
    """1 when the target chunk sits in the top k, else 0."""
    return 1 if target_id in list(ranked_ids)[:k] else 0


def reciprocal_rank(ranked_ids: Sequence[str], target_id: str) -> float:
    """1 divided by the rank of the target chunk, 0 when it is absent."""
    for position, chunk_id in enumerate(ranked_ids, start=1):
        if chunk_id == target_id:
            return 1.0 / position
    return 0.0


def mean(values: Sequence[float]) -> float:
    """Arithmetic mean, 0.0 for an empty list."""
    if not values:
        return 0.0
    total = 0.0
    for value in values:
        total = total + float(value)
    return total / len(values)


def percentile(values: Sequence[float], fraction: float) -> float:
    """Nearest-rank percentile, 0.0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = int(round((fraction / 100.0) * (len(ordered) - 1)))
    return float(ordered[index])


class RetrievalScorer:
    """Measure hit@k and MRR with and without the reranker."""

    def __init__(
        self,
        engine: CommodityHybridRAG,
        reranker: Optional[CrossEncoderReranker],
        candidates: int = DEFAULT_CANDIDATES,
        top_n: int = DEFAULT_TOP_N,
    ) -> None:
        if candidates < top_n:
            raise ValueError("candidates must be at least top_n")
        self.engine = engine
        self.reranker = reranker
        self.candidates = candidates
        self.top_n = top_n

    def _candidates(self, question: Question) -> List[Dict[str, Any]]:
        return self.engine.search(
            question.question,
            commodity=question.commodity,
            top_k=self.candidates,
            candidate_k=self.candidates,
        )

    def ids_without_rerank(self, question: Question) -> List[str]:
        """Hybrid order, truncated to top_n."""
        ids: List[str] = []
        for chunk in self._candidates(question)[: self.top_n]:
            ids.append(chunk["id"])
        return ids

    def ids_with_rerank(self, question: Question) -> List[str]:
        """Cross-encoder order over the same candidates."""
        if self.reranker is None:
            return self.ids_without_rerank(question)
        reranked = self.reranker.rerank(question.question, self._candidates(question), self.top_n)
        ids: List[str] = []
        for chunk in reranked:
            ids.append(chunk["id"])
        return ids

    def score(self, questions: Sequence[Question]) -> Dict[str, Any]:
        """hit@k and MRR for both orderings."""
        answerable: List[Question] = []
        for question in questions:
            if question.answerable:
                answerable.append(question)

        plain_hits: List[float] = []
        plain_rr: List[float] = []
        rerank_hits: List[float] = []
        rerank_rr: List[float] = []
        for question in answerable:
            plain = self.ids_without_rerank(question)
            plain_hits.append(hit_at_k(plain, question.target_chunk_id, self.top_n))
            plain_rr.append(reciprocal_rank(plain, question.target_chunk_id))

            if self.reranker is not None:
                improved = self.ids_with_rerank(question)
                rerank_hits.append(hit_at_k(improved, question.target_chunk_id, self.top_n))
                rerank_rr.append(reciprocal_rank(improved, question.target_chunk_id))

        result: Dict[str, Any] = {}
        result["questions"] = len(answerable)
        result["top_n"] = self.top_n
        result["candidates"] = self.candidates
        result["hit_at_k_hybrid"] = round(mean(plain_hits), 4)
        result["mrr_hybrid"] = round(mean(plain_rr), 4)
        if self.reranker is not None:
            result["hit_at_k_reranked"] = round(mean(rerank_hits), 4)
            result["mrr_reranked"] = round(mean(rerank_rr), 4)
        return result


class RetrievalConfig:
    """One retrieval configuration: how many candidates, how many kept."""

    def __init__(self, name: str, candidates: int, top_n: int) -> None:
        if candidates < top_n:
            raise ValueError("candidates must be at least top_n")
        self.name = name
        self.candidates = candidates
        self.top_n = top_n


CONFIG_A = RetrievalConfig("A", 50, 5)
CONFIG_B = RetrievalConfig("B", DEFAULT_CANDIDATES, DEFAULT_TOP_N)


def score_configuration(
    engine: CommodityHybridRAG,
    reranker: CrossEncoderReranker,
    questions: Sequence[Question],
    config: RetrievalConfig,
) -> Dict[str, Any]:
    """hit@3, hit@5, MRR and retrieval latency for one configuration."""
    hybrid_hits_3: List[float] = []
    hybrid_hits_5: List[float] = []
    hybrid_rr: List[float] = []
    rerank_hits_3: List[float] = []
    rerank_hits_5: List[float] = []
    rerank_rr: List[float] = []
    hybrid_latency: List[float] = []
    rerank_latency: List[float] = []

    for question in questions:
        if not question.answerable:
            continue

        started = time.time()
        found = engine.search(
            question.question,
            commodity=question.commodity,
            top_k=config.candidates,
            candidate_k=config.candidates,
        )
        hybrid_latency.append((time.time() - started) * MS_PER_SECOND)
        hybrid_ids: List[str] = []
        for chunk in found:
            hybrid_ids.append(chunk["id"])
        hybrid_hits_3.append(hit_at_k(hybrid_ids, question.target_chunk_id, 3))
        hybrid_hits_5.append(hit_at_k(hybrid_ids, question.target_chunk_id, 5))
        hybrid_rr.append(reciprocal_rank(hybrid_ids, question.target_chunk_id))

        started = time.time()
        reranked = reranker.rerank(question.question, found, top_n=len(found))
        rerank_latency.append((time.time() - started) * MS_PER_SECOND)
        rerank_ids: List[str] = []
        for chunk in reranked:
            rerank_ids.append(chunk["id"])
        rerank_hits_3.append(hit_at_k(rerank_ids, question.target_chunk_id, 3))
        rerank_hits_5.append(hit_at_k(rerank_ids, question.target_chunk_id, 5))
        rerank_rr.append(reciprocal_rank(rerank_ids, question.target_chunk_id))

    result: Dict[str, Any] = {}
    result["config"] = config.name
    result["candidates"] = config.candidates
    result["top_n"] = config.top_n
    result["questions"] = len(hybrid_hits_5)
    result["hybrid_hit_at_3"] = round(mean(hybrid_hits_3), 4)
    result["hybrid_hit_at_5"] = round(mean(hybrid_hits_5), 4)
    result["hybrid_mrr"] = round(mean(hybrid_rr), 4)
    result["reranked_hit_at_3"] = round(mean(rerank_hits_3), 4)
    result["reranked_hit_at_5"] = round(mean(rerank_hits_5), 4)
    result["reranked_mrr"] = round(mean(rerank_rr), 4)
    result["retrieval_latency_ms_p50"] = round(percentile(hybrid_latency, PERCENTILE_MIDDLE), 1)
    result["retrieval_latency_ms_p95"] = round(percentile(hybrid_latency, PERCENTILE_TAIL), 1)
    result["rerank_latency_ms_p50"] = round(percentile(rerank_latency, PERCENTILE_MIDDLE), 1)
    result["rerank_latency_ms_p95"] = round(percentile(rerank_latency, PERCENTILE_TAIL), 1)
    return result


class AnswerEvaluator:
    """Run the same questions closed book and with RAG, then classify answers."""

    def __init__(self, pipeline: Optional[AnswerPipeline], config: LlmConfig) -> None:
        self.pipeline = pipeline
        self.config = config

    def closed_book(self, question: Question) -> Dict[str, Any]:
        """Answer from memory, with no documents in the prompt."""
        messages: List[Dict[str, str]] = []
        messages.append({"role": "system", "content": CLOSED_BOOK_PROMPT})
        messages.append({"role": "user", "content": question.question})

        started = time.time()
        answer = AnswerPipeline.call_llm(messages, self.config)
        elapsed = (time.time() - started) * MS_PER_SECOND
        tokens = LAST_USAGE.get("prompt_tokens", 0) + LAST_USAGE.get("completion_tokens", 0)
        return {"answer": answer, "latency_ms": elapsed, "tokens": tokens}

    def with_rag(self, question: Question) -> Dict[str, Any]:
        """Answer through the pipeline, keeping citations and claim checks."""
        started = time.time()
        result = self.pipeline.answer(question.question, question.commodity)
        elapsed = (time.time() - started) * MS_PER_SECOND
        result["latency_ms"] = elapsed
        if result.get("insufficient_evidence"):
            result["tokens"] = 0
        else:
            result["tokens"] = LAST_USAGE.get("prompt_tokens", 0) + LAST_USAGE.get(
                "completion_tokens", 0
            )
        return result


def classify_closed_book(answer: str, question: Question) -> str:
    """Grounded, unsupported or refused for an answer written without documents."""
    text = answer.strip().lower()
    if STANDARD_REFUSAL.lower() in text:
        return REFUSED
    if _says_unknown(text):
        return REFUSED
    if not question.answerable:
        return UNSUPPORTED
    if _quote_facts_present(answer, question.answer_quote):
        return GROUNDED
    return UNSUPPORTED


def classify_rag(result: Dict[str, Any], question: Question) -> str:
    """Grounded, unsupported or refused for an answer produced with documents."""
    if result.get("insufficient_evidence"):
        return REFUSED
    answer = str(result.get("answer", ""))
    if STANDARD_REFUSAL.lower() in answer.strip().lower():
        return REFUSED
    if not result.get("citations"):
        return UNSUPPORTED
    for claim in result.get("claims") or []:
        if not claim.get("ok"):
            return UNSUPPORTED
    if result.get("invalid_citations"):
        return UNSUPPORTED
    if question.answerable and not _quote_facts_present(answer, question.answer_quote):
        return UNSUPPORTED
    return GROUNDED


def _says_unknown(text: str) -> bool:
    """True when an answer admits it does not know."""
    markers = ("i don't know", "i do not know", "cannot answer", "can't answer", "no information")
    for marker in markers:
        if marker in text:
            return True
    return False


def _quote_facts_present(answer: str, quote: str) -> bool:
    """True when the answer repeats the numbers and codes of the reference quote."""
    from src.rag_query import CODE_PATTERN, NUMBER_PATTERN, normalise_number

    expected: List[str] = []
    for token in NUMBER_PATTERN.findall(quote):
        expected.append(normalise_number(token).lower())
    for code in CODE_PATTERN.findall(quote):
        expected.append(code.lower())
    if not expected:
        return True

    found = 0
    haystack = normalise_number(answer).lower()
    for token in expected:
        if token and token in haystack:
            found = found + 1
    return found > 0


def answer_configs(spec: str) -> List[RetrievalConfig]:
    """Turn "A", "B" or "A,B" into the matching configurations."""
    wanted = spec.replace(" ", "").upper().split(",")
    chosen: List[RetrievalConfig] = []
    for name in wanted:
        if name == "A":
            chosen.append(CONFIG_A)
        elif name == "B":
            chosen.append(CONFIG_B)
        elif name:
            raise ValueError(f"unknown config: {name}")
    if not chosen:
        raise ValueError("at least one config is required")
    return chosen


def summarise_by_config(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Summarise each configuration separately."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for record in records:
        grouped.setdefault(record["config"], []).append(record)
    summary: Dict[str, Any] = {}
    for name, rows in grouped.items():
        summary[name] = summarise_answers(rows)
    return summary


def summarise_answers(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate per-question outcomes into the headline numbers."""
    answerable = 0
    unanswerable = 0
    closed_counts = {GROUNDED: 0, UNSUPPORTED: 0, REFUSED: 0}
    rag_counts = {GROUNDED: 0, UNSUPPORTED: 0, REFUSED: 0}
    closed_latency: List[float] = []
    rag_latency: List[float] = []
    closed_tokens = 0
    rag_tokens = 0
    refusals_correct = 0

    for record in records:
        closed_latency.append(record["closed_latency_ms"])
        rag_latency.append(record["rag_latency_ms"])
        closed_tokens = closed_tokens + record["closed_tokens"]
        rag_tokens = rag_tokens + record["rag_tokens"]
        closed_counts[record["closed_label"]] += 1
        rag_counts[record["rag_label"]] += 1
        if record["answerable"]:
            answerable = answerable + 1
        else:
            unanswerable = unanswerable + 1
            if record["rag_label"] == REFUSED:
                refusals_correct = refusals_correct + 1

    summary: Dict[str, Any] = {}
    summary["questions"] = len(records)
    summary["answerable"] = answerable
    summary["unanswerable"] = unanswerable
    summary["closed_book"] = closed_counts
    summary["rag"] = rag_counts
    summary["closed_book_unsupported_rate"] = _rate(closed_counts[UNSUPPORTED], len(records))
    summary["rag_unsupported_rate"] = _rate(rag_counts[UNSUPPORTED], len(records))
    summary["closed_book_grounded_rate"] = _rate(closed_counts[GROUNDED], len(records))
    summary["rag_grounded_rate"] = _rate(rag_counts[GROUNDED], len(records))
    summary["refusal_correct"] = refusals_correct
    summary["refusal_correctness"] = _rate(refusals_correct, unanswerable)
    summary["closed_book_latency_ms_p50"] = round(percentile(closed_latency, PERCENTILE_MIDDLE), 1)
    summary["closed_book_latency_ms_p95"] = round(percentile(closed_latency, PERCENTILE_TAIL), 1)
    summary["rag_latency_ms_p50"] = round(percentile(rag_latency, PERCENTILE_MIDDLE), 1)
    summary["rag_latency_ms_p95"] = round(percentile(rag_latency, PERCENTILE_TAIL), 1)
    summary["closed_book_tokens"] = closed_tokens
    summary["rag_tokens"] = rag_tokens
    return summary


def _rate(count: int, total: int) -> float:
    """Share of total, 0.0 when total is 0."""
    if total == 0:
        return 0.0
    return round(float(count) / float(total), 4)


def main() -> int:
    """Run the retrieval and answer evaluation."""
    parser = argparse.ArgumentParser(description="Evaluate the RAG layer")
    parser.add_argument("--questions", default=DEFAULT_QUESTION_FILE)
    parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR)
    parser.add_argument(
        "--mode", default="retrieval", choices=("retrieval", "answers", "configs", "all")
    )
    parser.add_argument("--config", default="B", help="answer config: A, B or A,B")
    parser.add_argument("--limit", type=int, default=0, help="evaluate only N questions")
    parser.add_argument("--offset", type=int, default=0, help="skip the first N questions")
    parser.add_argument("--output", default=None, help="write the result JSON here")
    args = parser.parse_args()

    questions = load_questions(args.questions)
    if args.offset:
        questions = questions[args.offset :]
    if args.limit:
        questions = questions[: args.limit]

    engine = CommodityHybridRAG(index_dir=args.index_dir).load_index()
    reranker = CrossEncoderReranker()
    result: Dict[str, Any] = {}

    if args.mode in ("retrieval", "all"):
        scorer = RetrievalScorer(engine, reranker)
        result["retrieval"] = scorer.score(questions)

    if args.mode in ("configs", "all"):
        configs: List[Dict[str, Any]] = []
        for config in (CONFIG_A, CONFIG_B):
            configs.append(score_configuration(engine, reranker, questions, config))
        result["configs"] = configs

    if args.mode in ("answers", "all"):
        configs = answer_configs(args.config)
        evaluator = AnswerEvaluator(None, LlmConfig.from_env())
        records: List[Dict[str, Any]] = []
        for question in questions:
            closed = evaluator.closed_book(question)
            for config in configs:
                pipeline = AnswerPipeline(
                    index_dir=args.index_dir,
                    engine=engine,
                    reranker=reranker,
                    top_k=config.top_n,
                    candidate_k=config.candidates,
                )
                evaluator.pipeline = pipeline
                rag = evaluator.with_rag(question)
                record: Dict[str, Any] = {}
                record["id"] = question.id
                record["config"] = config.name
                record["answerable"] = question.answerable
                record["closed_answer"] = closed["answer"]
                record["closed_label"] = classify_closed_book(closed["answer"], question)
                record["closed_latency_ms"] = closed["latency_ms"]
                record["closed_tokens"] = closed.get("tokens", 0)
                record["rag_answer"] = rag.get("answer", "")
                record["rag_label"] = classify_rag(rag, question)
                record["rag_latency_ms"] = rag["latency_ms"]
                record["rag_tokens"] = rag.get("tokens", 0)
                record["rag_citations"] = rag.get("citations", [])
                records.append(record)
        result["answers"] = summarise_by_config(records)
        result["records"] = records

    print(json.dumps(result, indent=2, ensure_ascii=False))
    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
