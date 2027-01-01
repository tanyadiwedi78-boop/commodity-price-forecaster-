"""Build the machine-generated evaluation question set from the index.

Each question is written from one chunk by the model, then checked: the quoted
answer must appear verbatim in that chunk. Unanswerable questions target
commodities the corpus does not cover.
"""

import json
import os
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional, Sequence

import requests

sys.path.append(".")
sys.path.append("..")

from src.rag_engine import DEFAULT_INDEX_DIR
from src.rag_eval import DEFAULT_QUESTION_FILE, Question, load_questions, save_questions
from src.rag_query import LlmConfig

QUESTION_SEED = 20270101
WORKERS = 3
ASK_RETRIES = 2
ANSWERABLE_COUNT = 150
TARGET_ANSWERABLE = 25
EXCLUDED_CHUNK_IDS = (
    "ec75f14e650146c3cca7",
    "c37b55781df6c9bef830",
    "dd7cc942421c2d9b9754",
    "fe885cb6f350e750cff2",
    "503eb33478fe0a557b4b",
    "8874c6b704c4b0d8c7c3",
)
MIN_QUOTE_WORDS = 8
MAX_DIGIT_SHARE = 0.35
MIN_CHUNK_WORDS = 60
MIN_QUOTE_OVERLAP = 5
QUOTE_MAX_CHARS = 240
LLM_TIMEOUT_SECONDS = 60
LLM_TEMPERATURE = 0.2

UNANSWERABLE: List[Dict[str, str]] = [
    {
        "question": "Why did nickel prices spike after Indonesia's export ban last week?",
        "commodity": "Nickel",
    },
    {
        "question": "What drove lithium carbonate prices in India this month?",
        "commodity": "Lithium",
    },
    {
        "question": "How did cobalt spot prices react to the new Congo export quota?",
        "commodity": "Cobalt",
    },
    {
        "question": "Why did the RBI cut the repo rate by 50 basis points on Tuesday?",
        "commodity": "general",
    },
]

PROMPT = (
    "Read this commodity news chunk and write ONE factual question that it answers. "
    "The question must be answerable only from this text, must name the commodity or the event, "
    "and must not be yes/no. Then copy the single sentence from the chunk that answers it, word for word.\n\n"
    "Return JSON only: {\"question\": \"...\", \"quote\": \"...\"}\n\n"
    "CHUNK:\n"
)


def pick_chunks(index_dir: str, count: int) -> List[Dict[str, Any]]:
    """Deterministically sample chunks long enough to hold a quotable sentence."""
    path = os.path.join(index_dir, "docs.json")
    with open(path, "r", encoding="utf-8") as handle:
        chunks = json.load(handle)
    if not chunks:
        raise ValueError(f"no chunks in {path}")

    usable: List[Dict[str, Any]] = []
    for chunk in chunks:
        if len(chunk["content"].split()) >= MIN_CHUNK_WORDS:
            usable.append(chunk)
    usable.sort(key=lambda_chunk_id)
    if len(usable) < count:
        raise ValueError(f"only {len(usable)} usable chunks, need {count}")

    generator = random.Random(QUESTION_SEED)
    return generator.sample(usable, count)


def lambda_chunk_id(chunk: Dict[str, Any]) -> str:
    """Sort key on the chunk id, so sampling is stable between runs."""
    return str(chunk.get("id", ""))


def ask_model(config: LlmConfig, chunk_text: str) -> Dict[str, str]:
    """Ask the model for one question and its supporting quote."""
    payload = {
        "model": config.model,
        "messages": [{"role": "user", "content": PROMPT + chunk_text}],
        "temperature": LLM_TEMPERATURE,
        "response_format": {"type": "json_object"},
    }
    headers = {"Authorization": "Bearer " + config.api_key, "Content-Type": "application/json"}
    response = requests.post(
        config.base_url + "/chat/completions",
        json=payload,
        headers=headers,
        timeout=LLM_TIMEOUT_SECONDS,
    )
    if response.status_code != 200:
        raise ValueError(f"question model failed with HTTP {response.status_code}: {response.text[:200]}")
    content = response.json()["choices"][0]["message"]["content"]
    parsed = json.loads(content)
    return {"question": str(parsed["question"]).strip(), "quote": str(parsed["quote"]).strip()}


def lambda_ask(config: LlmConfig):
    """Build a worker that asks the model and swallows per-chunk failures."""

    def worker(chunk: Dict[str, Any]) -> Optional[Dict[str, str]]:
        attempt = 0
        while attempt < ASK_RETRIES:
            try:
                return ask_model(config, chunk["content"])
            except Exception:
                attempt = attempt + 1
        return None

    return worker


def answerable_count(questions: Sequence[Question]) -> int:
    """How many answerable questions the set already holds."""
    total = 0
    for question in questions:
        if question.answerable:
            total = total + 1
    return total


def is_clean_quote(quote: str) -> bool:
    """Reject table rows, footnotes and non-English fragments as answer quotes."""
    words = quote.split()
    if len(words) < MIN_QUOTE_WORDS:
        return False
    if not quote.isascii():
        return False
    digits = 0
    for character in quote:
        if character.isdigit():
            digits = digits + 1
    if float(digits) / float(max(len(quote), 1)) > MAX_DIGIT_SHARE:
        return False
    if quote[:3].strip().rstrip(".").isdigit():
        return False
    return True


def is_clean_question(question: str) -> bool:
    """Reject questions that are not English, not a question, or too short."""
    if not question.endswith("?"):
        return False
    if not question.isascii():
        return False
    return len(question.split()) >= 6


def quote_is_in_chunk(quote: str, chunk_text: str) -> bool:
    """True when the quoted sentence appears in the chunk, ignoring spacing."""
    def squeeze(text: str) -> str:
        return " ".join(text.split()).lower()

    return squeeze(quote) in squeeze(chunk_text)


def build_questions(
    index_dir: str,
    config: LlmConfig,
    count: int = ANSWERABLE_COUNT,
    existing: Optional[List[Question]] = None,
    path: str = DEFAULT_QUESTION_FILE,
) -> List[Question]:
    """Generate answerable questions plus the fixed unanswerable set."""
    questions: List[Question] = list(existing or [])
    done: List[str] = []
    for question in questions:
        done.append(question.target_chunk_id)

    pending: List[Dict[str, Any]] = []
    for chunk in pick_chunks(index_dir, count):
        if chunk["id"] in done:
            continue
        if chunk["id"] in EXCLUDED_CHUNK_IDS:
            continue
        pending.append(chunk)

    rejected = 0
    lock = threading.Lock()
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for chunk, produced in zip(pending, pool.map(lambda_ask(config), pending)):
            if produced is None:
                rejected = rejected + 1
                continue
            quote = produced["quote"].strip()
            if not quote_is_in_chunk(quote, chunk["content"]):
                rejected = rejected + 1
                continue
            if not is_clean_quote(quote) or not is_clean_question(produced["question"]):
                rejected = rejected + 1
                continue
            if answerable_count(questions) >= TARGET_ANSWERABLE:
                continue
            with lock:
                questions.append(
                    Question(
                        id=f"q{len(questions) + 1:02d}",
                        question=produced["question"],
                        commodity=chunk["commodity"],
                        target_chunk_id=chunk["id"],
                        answer_quote=quote[:QUOTE_MAX_CHARS],
                        answerable=True,
                    )
                )
                save_questions(path, questions)

    asked: List[str] = []
    for question in questions:
        asked.append(question.question)
    for entry in UNANSWERABLE:
        if entry["question"] in asked:
            continue
        questions.append(
            Question(
                id=f"u{len(questions) + 1:02d}",
                question=entry["question"],
                commodity=entry["commodity"],
                target_chunk_id="",
                answer_quote="",
                answerable=False,
            )
        )
    print(f"built {len(questions)} questions, rejected {rejected} chunks", file=sys.stderr)
    return questions


def main() -> int:
    """Write the question set to eval/questions.json, resuming an earlier run."""
    index_dir = os.environ.get("RAG_INDEX_DIR", DEFAULT_INDEX_DIR)
    config = LlmConfig.from_env()
    existing: List[Question] = []
    if os.path.exists(DEFAULT_QUESTION_FILE):
        existing = load_questions(DEFAULT_QUESTION_FILE)
    questions = build_questions(index_dir, config, existing=existing)
    save_questions(DEFAULT_QUESTION_FILE, questions)
    print(json.dumps([question.as_dict() for question in questions[:2]], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
