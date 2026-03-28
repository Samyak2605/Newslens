from __future__ import annotations

from functools import lru_cache

from fastapi import FastAPI

from newslens.logging_utils import configure_logging
from newslens.schemas import ChatRequest, HealthResponse, SearchRequest, SearchResponse, SummaryRequest
from newslens.service import NewsLensService

configure_logging()
app = FastAPI(title="NewsLens", version="1.0.0")


@lru_cache(maxsize=1)
def get_service() -> NewsLensService:
    return NewsLensService()


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse()


@app.post("/search", response_model=SearchResponse)
def search(request: SearchRequest) -> SearchResponse:
    return get_service().search(
        query=request.query,
        retrieval_mode=request.retrieval_mode,
        top_k=request.top_k,
        category=request.category,
        start_date=request.start_date,
        end_date=request.end_date,
    )


@app.post("/summarize", response_model=SearchResponse)
def summarize(request: SummaryRequest) -> SearchResponse:
    return get_service().summarize(
        query=request.query,
        summary_style=request.summary_style,
        retrieval_mode=request.retrieval_mode,
        top_k=request.top_k,
        category=request.category,
        start_date=request.start_date,
        end_date=request.end_date,
    )


@app.post("/chat", response_model=SearchResponse)
def chat(request: ChatRequest) -> SearchResponse:
    return get_service().chat(
        query=request.query,
        messages=[message.model_dump() for message in request.messages],
        retrieval_mode=request.retrieval_mode,
        top_k=request.top_k,
        category=request.category,
        start_date=request.start_date,
        end_date=request.end_date,
    )
