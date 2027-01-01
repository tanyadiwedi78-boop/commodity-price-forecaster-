"""Grounded answers over the RAG index, with a retrieval gate and citation checks."""

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

sys.path.append(".")
sys.path.append("..")

from src.rag_engine import DEFAULT_INDEX_DIR, CommodityHybridRAG, Embedder
from src.rag_rerank import DEFAULT_CANDIDATES, DEFAULT_TOP_N, CrossEncoderReranker

STANDARD_REFUSAL = "No recent reports explain this move."
LLM_TIMEOUT_SECONDS = 90
DEFAULT_TOP_K = DEFAULT_TOP_N
DEFAULT_CANDIDATE_K = DEFAULT_CANDIDATES
LLM_TEMPERATURE = 0.1
GENERAL_COMMODITY = "general"
QUOTE_WINDOW_WORDS = 30
ERROR_BODY_CHARS = 300
# A chunk both retrievers place in their top ranks scores about 0.03; one that
# only a single retriever found below rank 40 scores under 0.02.
MIN_RRF_SCORE = 0.02
RRF_SCORE_MIN = 0.0
RRF_SCORE_MAX = 1.0
SIMILARITY_MIN = -1.0
SIMILARITY_MAX = 1.0

BRACKET_PATTERN = re.compile(r"\[([^\[\]]+)\]")
HEX_ID_PATTERN = re.compile(r"[0-9a-f]{20}")
POSITIONAL_PATTERN = re.compile(r"\d{1,2}")
NUMBER_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?\s?%?")
CODE_PATTERN = re.compile(r"\b[A-Z]{2,6}[-/]?\d{1,6}\b")
SENTENCE_PATTERN = re.compile(r"(?<=[.!?])\s+")

LLM_ENV_NAMES = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")
LAST_USAGE: Dict[str, int] = {}

SYSTEM_PROMPT = (
    "You are a commodity analyst. Answer only from the numbered reports supplied. "
    "Cite the chunk_id of every report you use in square brackets, for example [7f3c9a1b2d4e5f6a7b8c]. "
    f'If the reports do not explain the move, reply exactly: "{STANDARD_REFUSAL}" '
    "Do not use outside knowledge and do not invent sources."
)


@dataclass
class LlmConfig:
    """Endpoint and credentials for the hosted model."""

    api_key: str
    base_url: str
    model: str

    @classmethod
    def from_env(cls) -> "LlmConfig":
        """Build the config from the environment, failing loudly when a value is unset."""
        values: Dict[str, str] = {}
        missing: List[str] = []
        for name in LLM_ENV_NAMES:
            value = os.environ.get(name, "").strip()
            values[name] = value
            if not value:
                missing.append(name)
        if missing:
            raise ValueError(
                "missing LLM environment variables: "
                + ", ".join(missing)
                + " (set them in .env or the shell before asking a question)"
            )
        return cls(
            api_key=values["LLM_API_KEY"],
            base_url=values["LLM_BASE_URL"].rstrip("/"),
            model=values["LLM_MODEL"],
        )


def load_llm_config() -> Dict[str, str]:
    """The same settings as a plain dict, for callers that prefer one."""
    config = LlmConfig.from_env()
    settings: Dict[str, str] = {}
    settings["LLM_API_KEY"] = config.api_key
    settings["LLM_BASE_URL"] = config.base_url
    settings["LLM_MODEL"] = config.model
    return settings


def normalise_forecast(forecast_context: Dict[str, Any]) -> Dict[str, Any]:
    """Keep p10, p50, p90 and the SHAP drivers, rejecting anything else."""
    if not isinstance(forecast_context, dict):
        raise ValueError("forecast_context must be a dict")

    normalised: Dict[str, Any] = {}
    for key in ("p10", "p50", "p90"):
        if key not in forecast_context:
            raise ValueError(f"forecast_context is missing '{key}'")
        value = forecast_context[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"forecast_context['{key}'] must be a number")
        normalised[key] = value

    drivers = forecast_context.get("shap_drivers", forecast_context.get("drivers", []))
    if drivers is None:
        drivers = []
    if not isinstance(drivers, list):
        raise ValueError("forecast_context drivers must be a list")
    normalised["shap_drivers"] = drivers
    return normalised


def build_forecast_block(forecast_context: Optional[Dict[str, Any]]) -> str:
    """Render the optional forecast for the prompt."""
    if forecast_context is None:
        return "No model forecast was supplied."
    forecast = normalise_forecast(forecast_context)
    body = json.dumps(forecast, ensure_ascii=False)
    return "Model forecast (quantiles p10/p50/p90) with top SHAP drivers:\n" + body


def normalise_number(token: str) -> str:
    """Drop separators so 12,529 matches 12529."""
    return token.replace(",", "").replace(" ", "")


def sentence_list(answer: str) -> List[str]:
    """Split an answer into non-empty sentences."""
    parts = SENTENCE_PATTERN.split(answer.strip())
    sentences: List[str] = []
    for part in parts:
        cleaned = part.strip()
        if cleaned:
            sentences.append(cleaned)
    return sentences


def bracket_tokens(text: str) -> List[str]:
    """Every [...] token in the text, stripped of surrounding spaces."""
    tokens: List[str] = []
    for raw in BRACKET_PATTERN.findall(text):
        tokens.append(raw.strip())
    return tokens


class CitationVerifier:
    """Check that every cited id came from the retrieved chunks."""

    def __init__(self, chunks: Sequence[Dict[str, Any]]) -> None:
        self.chunks = list(chunks)
        self.by_id: Dict[str, Dict[str, Any]] = {}
        for chunk in self.chunks:
            self.by_id[chunk["id"]] = chunk

    def cited_ids(self, answer: str) -> Tuple[List[str], List[str]]:
        """Return the valid ids in order, plus ids the model invented."""
        valid: List[str] = []
        invalid: List[str] = []
        for token in bracket_tokens(answer):
            if token in self.by_id:
                if token not in valid:
                    valid.append(token)
                continue
            if HEX_ID_PATTERN.fullmatch(token):
                invalid.append(token)
                continue
            if POSITIONAL_PATTERN.fullmatch(token):
                chunk_id = self._id_at_position(token)
                if chunk_id is not None and chunk_id not in valid:
                    valid.append(chunk_id)
        return valid, invalid

    def _id_at_position(self, token: str) -> Optional[str]:
        """Map a [1] style citation onto the chunk at that position."""
        index = int(token) - 1
        if index < 0 or index >= len(self.chunks):
            return None
        return self.chunks[index]["id"]

    def evidence(self, answer: str, citations: Sequence[str]) -> List[Dict[str, Any]]:
        """One evidence record per citation."""
        sentences = sentence_list(answer)
        entries: List[Dict[str, Any]] = []
        for chunk_id in citations:
            chunk = self.by_id[chunk_id]
            sentence = self.sentence_for(chunk_id, sentences)
            entry: Dict[str, Any] = {}
            entry["chunk_id"] = chunk_id
            entry["doc_id"] = chunk.get("doc_id", "")
            entry["source_name"] = chunk.get("source_name", "")
            entry["source_url"] = chunk.get("source_url", chunk.get("source", ""))
            entry["published_at"] = chunk.get("published_at", chunk.get("date", ""))
            entry["page_number"] = chunk.get("page_number")
            entry["rrf_score"] = chunk.get("rrf_score")
            entry["quoted_span"] = self.quoted_span(chunk["content"], sentence)
            entries.append(entry)
        return entries

    @staticmethod
    def sentence_for(chunk_id: str, sentences: Sequence[str]) -> str:
        """The first answer sentence that cites this chunk."""
        marker = "[" + chunk_id + "]"
        for sentence in sentences:
            if marker in sentence:
                return sentence
        if sentences:
            return sentences[0]
        return ""

    @staticmethod
    def quoted_span(content: str, sentence: str) -> str:
        """The chunk window that best matches the citing sentence."""
        words = content.split()
        if not words:
            return ""

        anchors: List[str] = []
        for token in NUMBER_PATTERN.findall(sentence):
            anchors.append(normalise_number(token))
        for code in CODE_PATTERN.findall(sentence):
            anchors.append(code)

        for anchor in anchors:
            if not anchor:
                continue
            for position, word in enumerate(words):
                if anchor in normalise_number(word):
                    start = max(0, position - QUOTE_WINDOW_WORDS // 2)
                    return " ".join(words[start : start + QUOTE_WINDOW_WORDS])
        return " ".join(words[:QUOTE_WINDOW_WORDS])


class ClaimChecker:
    """Flag claims whose numbers, percentages or codes are missing from their chunk."""

    def __init__(self, chunks: Sequence[Dict[str, Any]]) -> None:
        self.by_id: Dict[str, Dict[str, Any]] = {}
        for chunk in chunks:
            self.by_id[chunk["id"]] = chunk

    @staticmethod
    def chunk_body(chunk: Dict[str, Any]) -> str:
        """Chunk text without the [COMMODITY | DATE | SOURCE] prefix."""
        content = str(chunk.get("content", ""))
        if content.startswith("[") and "] " in content:
            return content.split("] ", 1)[1]
        return content

    @staticmethod
    def token_in_bodies(token: str, bodies: Sequence[str]) -> bool:
        """True when the token appears in one of the chunk bodies."""
        needle = normalise_number(token).lower()
        if not needle:
            return True
        for body in bodies:
            if needle in normalise_number(body).lower():
                return True
        return False

    def check(self, answer: str) -> List[Dict[str, Any]]:
        """One record per answer sentence that carries a citation."""
        results: List[Dict[str, Any]] = []
        for sentence in sentence_list(answer):
            known = self.cited_chunks_in(sentence)
            if not known:
                continue
            bodies: List[str] = []
            for chunk_id in known:
                bodies.append(self.chunk_body(self.by_id[chunk_id]))
            tokens = self.claim_tokens(sentence)
            missing = self.missing_tokens(tokens, bodies)

            record: Dict[str, Any] = {}
            record["sentence"] = sentence
            record["chunk_ids"] = known
            record["checked_tokens"] = tokens
            record["missing_tokens"] = missing
            record["ok"] = not missing
            results.append(record)
        return results

    def cited_chunks_in(self, sentence: str) -> List[str]:
        """The chunk ids in this sentence that were actually retrieved."""
        known: List[str] = []
        for token in bracket_tokens(sentence):
            if token in self.by_id:
                known.append(token)
        return known

    @staticmethod
    def claim_tokens(sentence: str) -> List[str]:
        """The numbers, percentages and codes a sentence asserts."""
        prose = BRACKET_PATTERN.sub(" ", sentence)
        tokens: List[str] = []
        for token in NUMBER_PATTERN.findall(prose):
            tokens.append(token.strip())
        for code in CODE_PATTERN.findall(prose):
            tokens.append(code)
        return tokens

    def missing_tokens(self, tokens: Sequence[str], bodies: Sequence[str]) -> List[str]:
        """Asserted tokens that appear in none of the cited chunk bodies."""
        missing: List[str] = []
        for token in tokens:
            if not self.token_in_bodies(token, bodies):
                missing.append(token)
        return missing


def best_rrf_score(chunks: Sequence[Dict[str, Any]]) -> float:
    """The highest fused score in the candidate set."""
    best = 0.0
    for chunk in chunks:
        score = float(chunk.get("rrf_score", 0.0))
        if score > best:
            best = score
    return best


class AnswerPipeline:
    """Retrieve, gate, prompt, call the model and verify what came back."""

    def __init__(
        self,
        index_dir: str = DEFAULT_INDEX_DIR,
        top_k: int = DEFAULT_TOP_K,
        min_rrf_score: float = MIN_RRF_SCORE,
        engine: Optional[CommodityHybridRAG] = None,
        embedder: Optional[Embedder] = None,
        candidate_k: int = DEFAULT_CANDIDATE_K,
        reranker: Optional[CrossEncoderReranker] = None,
    ) -> None:
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k must be a positive integer")
        if not isinstance(candidate_k, int) or candidate_k < top_k:
            raise ValueError("candidate_k must be an integer >= top_k")
        if min_rrf_score < RRF_SCORE_MIN or min_rrf_score > RRF_SCORE_MAX:
            raise ValueError("min_rrf_score must sit between 0 and 1")

        self.index_dir = index_dir
        self.top_k = top_k
        self.min_rrf_score = min_rrf_score
        self.embedder = embedder
        self.candidate_k = candidate_k
        self.reranker = reranker
        self._engine = engine

    def engine(self) -> CommodityHybridRAG:
        """The loaded index, opened once."""
        if self._engine is None:
            self._engine = CommodityHybridRAG(
                index_dir=self.index_dir, embedder=self.embedder
            ).load_index()
        return self._engine

    def retrieve(
        self,
        query: str,
        commodity: str,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Search the index and keep only chunks inside the date window."""
        found = self.engine().search(
            query, commodity=commodity, top_k=self.candidate_k, candidate_k=self.candidate_k
        )
        chunks: List[Dict[str, Any]] = []
        for chunk in found:
            if self.in_window(chunk, date_from, date_to):
                chunks.append(chunk)
        if self.reranker is None:
            return chunks[: self.top_k]
        return self.reranker.rerank(query, chunks, top_n=self.top_k)

    @staticmethod
    def in_window(chunk: Dict[str, Any], date_from: Optional[str], date_to: Optional[str]) -> bool:
        """True when the chunk's published date sits inside the window."""
        published = str(chunk.get("published_at") or chunk.get("date") or "")
        if date_from and published < date_from:
            return False
        if date_to and published > date_to:
            return False
        return True

    def gate(self, commodity: str, chunks: Sequence[Dict[str, Any]]) -> Optional[str]:
        """The abstention reason, or None when the context can be used."""
        if not chunks:
            return "no_chunks"
        if best_rrf_score(chunks) < self.min_rrf_score:
            return "low_relevance"
        if not self._has_commodity_match(commodity, chunks):
            return "no_commodity_match"
        return None

    @staticmethod
    def _has_commodity_match(commodity: str, chunks: Sequence[Dict[str, Any]]) -> bool:
        """True when some retrieved chunk is tagged with the requested commodity."""
        wanted = commodity.strip().lower()
        for chunk in chunks:
            labels: List[str] = []
            labels.append(str(chunk.get("commodity", "")).lower())
            for label in chunk.get("commodities") or []:
                labels.append(str(label).lower())
            if wanted in labels:
                return True
        return False

    def context_block(self, chunks: Sequence[Dict[str, Any]]) -> str:
        """Render chunks as [chunk_id | source | date | url] blocks."""
        lines: List[str] = []
        for chunk in chunks:
            header = (
                "["
                + chunk["id"]
                + " | "
                + str(chunk.get("source_name", chunk["source"]))
                + " | "
                + str(chunk.get("published_at", chunk["date"]))
                + " | "
                + str(chunk.get("source_url", chunk["source"]))
                + "]"
            )
            lines.append(header)
            lines.append(chunk["content"])
            lines.append("")
        return "\n".join(lines).strip()

    def build_messages(
        self,
        query: str,
        commodity: str,
        chunks: Sequence[Dict[str, Any]],
        forecast_context: Optional[Dict[str, Any]],
    ) -> List[Dict[str, str]]:
        """The chat messages for one grounded question."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(commodity, str) or not commodity.strip():
            raise ValueError("commodity must be a non-empty string")

        user_prompt = (
            f"Commodity: {commodity}\n"
            f"Question: {query.strip()}\n\n"
            f"Reports:\n{self.context_block(chunks)}\n\n"
            f"{build_forecast_block(forecast_context)}\n\n"
            "Answer in at most four sentences and cite the chunk_id of every report you use. "
            f'If the reports do not explain the move, reply exactly: "{STANDARD_REFUSAL}"'
        )
        messages: List[Dict[str, str]] = []
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
        messages.append({"role": "user", "content": user_prompt})
        return messages

    @staticmethod
    def call_llm(messages: Sequence[Dict[str, str]], config: LlmConfig) -> str:
        """Post the messages to an OpenAI-compatible chat completions endpoint."""
        endpoint = config.base_url + "/chat/completions"
        payload = {"model": config.model, "messages": list(messages), "temperature": LLM_TEMPERATURE}
        headers = {
            "Authorization": "Bearer " + config.api_key,
            "Content-Type": "application/json",
        }
        response = requests.post(
            endpoint, json=payload, timeout=LLM_TIMEOUT_SECONDS, headers=headers
        )
        if response.status_code != 200:
            body = response.text[:ERROR_BODY_CHARS]
            raise ValueError(f"LLM request failed with HTTP {response.status_code}: {body}")

        answer = response.json()
        usage = answer.get("usage") or {}
        LAST_USAGE["prompt_tokens"] = int(usage.get("prompt_tokens", 0))
        LAST_USAGE["completion_tokens"] = int(usage.get("completion_tokens", 0))
        choices = answer.get("choices") or []
        if not choices:
            raise ValueError("LLM response carried no choices")
        content = choices[0].get("message", {}).get("content", "")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("LLM returned an empty answer")
        return content.strip()

    def abstain(self, reason: str) -> Dict[str, Any]:
        """The payload returned when the evidence does not support an answer."""
        payload: Dict[str, Any] = {}
        payload["insufficient_evidence"] = True
        payload["reason"] = reason
        payload["answer"] = STANDARD_REFUSAL
        payload["sources"] = []
        payload["chunks"] = []
        payload["citations"] = []
        payload["evidence"] = []
        payload["claims"] = []
        payload["invalid_citations"] = []
        return payload

    def _answer_sources(
        self, chunks: Sequence[Dict[str, Any]], citations: Sequence[str]
    ) -> List[str]:
        """Source URLs of the cited chunks, or of every chunk when none was cited."""
        cited: List[str] = []
        for chunk in chunks:
            if chunk["id"] in citations:
                cited.append(chunk.get("source_url", chunk["source"]))
        if cited:
            return cited

        everything: List[str] = []
        for chunk in chunks:
            everything.append(chunk.get("source_url", chunk["source"]))
        return everything

    def answer(
        self,
        query: str,
        commodity: str,
        forecast_context: Optional[Dict[str, Any]] = None,
        date_from: Optional[str] = None,
        date_to: Optional[str] = None,
        llm_config: Optional[LlmConfig] = None,
    ) -> Dict[str, Any]:
        """Answer one question, or abstain when the gate refuses it."""
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if not isinstance(commodity, str) or not commodity.strip():
            raise ValueError("commodity must be a non-empty string")

        chunks = self.retrieve(query, commodity, date_from=date_from, date_to=date_to)
        reason = self.gate(commodity, chunks)
        if reason is not None:
            return self.abstain(reason)

        config = llm_config
        if config is None:
            config = LlmConfig.from_env()
        messages = self.build_messages(query, commodity, chunks, forecast_context)
        text = self.call_llm(messages, config)
        return self.verify(text, chunks)

    def verify(self, text: str, chunks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        """Check the citations and claims, then assemble the result payload."""
        verifier = CitationVerifier(chunks)
        citations, invalid = verifier.cited_ids(text)

        payload: Dict[str, Any] = {}
        payload["insufficient_evidence"] = False
        payload["reason"] = None
        payload["answer"] = text
        payload["sources"] = self._answer_sources(chunks, citations)
        payload["chunks"] = list(chunks)
        payload["citations"] = citations
        payload["evidence"] = verifier.evidence(text, citations)
        payload["claims"] = ClaimChecker(chunks).check(text)
        payload["invalid_citations"] = invalid
        return payload


def get_engine(index_dir: str, embedder: Optional[Embedder] = None) -> CommodityHybridRAG:
    """Open the saved index for a directory."""
    return CommodityHybridRAG(index_dir=index_dir, embedder=embedder).load_index()


def answer_question(
    query: str,
    commodity: str,
    forecast_context: Optional[Dict[str, Any]] = None,
    index_dir: str = DEFAULT_INDEX_DIR,
    top_k: int = DEFAULT_TOP_K,
    embedder: Optional[Embedder] = None,
    date_from: Optional[str] = None,
    date_to: Optional[str] = None,
) -> Dict[str, Any]:
    """One-shot call around AnswerPipeline."""
    pipeline = AnswerPipeline(index_dir=index_dir, top_k=top_k, embedder=embedder)
    return pipeline.answer(
        query,
        commodity,
        forecast_context=forecast_context,
        date_from=date_from,
        date_to=date_to,
    )


def main() -> int:
    """Command line entry point for one question."""
    parser = argparse.ArgumentParser(description="Ask a grounded commodity question")
    parser.add_argument("--query", required=True, help="the question to answer")
    parser.add_argument("--commodity", required=True, help="commodity label, e.g. Gold")
    parser.add_argument("--forecast", default=None, help="path to a forecast JSON file")
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="chunks to retrieve")
    parser.add_argument("--index-dir", default=DEFAULT_INDEX_DIR, help="index directory")
    parser.add_argument("--date-from", default=None, help="earliest published date YYYY-MM-DD")
    parser.add_argument("--date-to", default=None, help="latest published date YYYY-MM-DD")
    args = parser.parse_args()

    forecast: Optional[Dict[str, Any]] = None
    if args.forecast:
        with open(args.forecast, "r", encoding="utf-8") as handle:
            forecast = json.load(handle)

    result = answer_question(
        args.query,
        args.commodity,
        forecast_context=forecast,
        index_dir=args.index_dir,
        top_k=args.top_k,
        date_from=args.date_from,
        date_to=args.date_to,
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
