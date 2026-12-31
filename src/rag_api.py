"""Optional FastAPI router for the RAG layer; api/main.py stays untouched."""

# Mount with: app.include_router(rag_api.router); app.add_event_handler("startup", rag_api.warm_up)

import json
import os
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from src.rag_engine import DEFAULT_INDEX_DIR
from src.rag_query import DEFAULT_TOP_K, AnswerPipeline

INDEX_DIR = os.environ.get("RAG_INDEX_DIR", DEFAULT_INDEX_DIR)

_PIPELINE: Dict[str, AnswerPipeline] = {}


class ExplainRequest(BaseModel):
    """Payload for POST /explain."""

    query: str
    commodity: str
    forecast_context: Optional[Dict[str, Any]] = None
    top_k: int = DEFAULT_TOP_K
    date_from: Optional[str] = None
    date_to: Optional[str] = None


def get_pipeline() -> AnswerPipeline:
    """Load the index once and reuse it for later requests."""
    pipeline = _PIPELINE.get(INDEX_DIR)
    if pipeline is None:
        pipeline = AnswerPipeline(index_dir=INDEX_DIR)
        pipeline.engine()
        _PIPELINE[INDEX_DIR] = pipeline
    return pipeline


def warm_up() -> None:
    """Load the index at startup so the first question is fast."""
    get_pipeline()


router = APIRouter()


@router.post("/explain")
def explain(request: ExplainRequest) -> Dict[str, Any]:
    """Answer a commodity question with citations and evidence."""
    if not request.query.strip() or not request.commodity.strip():
        raise HTTPException(status_code=400, detail="query and commodity are required")
    try:
        result = get_pipeline().answer(
            request.query,
            request.commodity,
            forecast_context=request.forecast_context,
            date_from=request.date_from,
            date_to=request.date_to,
        )
    except ValueError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    return result


@router.get("/explain/health")
def health() -> Dict[str, Any]:
    """Report whether the index is loaded and how big it is."""
    pipeline = _PIPELINE.get(INDEX_DIR)
    loaded = pipeline is not None
    chunks = pipeline.engine().chunk_count() if loaded else 0
    return {"index_dir": INDEX_DIR, "loaded": loaded, "chunks": chunks}


if __name__ == "__main__":
    print(json.dumps(health()))
