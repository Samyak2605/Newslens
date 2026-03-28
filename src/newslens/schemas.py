from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str
    category: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    retrieval_mode: Literal["semantic", "hybrid", "hybrid_rerank"] = "hybrid_rerank"
    top_k: int = Field(default=6, ge=1, le=20)


class SummaryRequest(SearchRequest):
    summary_style: Literal["one_line", "short", "detailed"] = "short"


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatRequest(SearchRequest):
    messages: list[ChatMessage] = Field(default_factory=list)


class RetrievedDocument(BaseModel):
    doc_id: str
    headline: str
    text: str
    category: str
    authors: str
    date: str
    score: float
    source: str | None = None


class SearchResponse(BaseModel):
    query: str
    rewritten_query: str | None = None
    answer: str | None = None
    documents: list[RetrievedDocument]
    citations: list[str]
    latency_ms: dict[str, float]


class HealthResponse(BaseModel):
    status: str = "ok"
    project: str = "NewsLens"
    version: str = "1.0.0"


class EvalRow(BaseModel):
    query: str
    expected_answer: str
    category: str | None = None
    intent: Literal["search", "summary", "trend", "reasoning"] = "search"
    start_date: str | None = None
    end_date: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

