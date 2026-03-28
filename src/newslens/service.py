from __future__ import annotations

import logging
import time

from newslens.generation import GroundedGenerator
from newslens.retrieval import RetrievalPipeline
from newslens.schemas import RetrievedDocument, SearchResponse

logger = logging.getLogger(__name__)


class NewsLensService:
    def __init__(self) -> None:
        self.retrieval = RetrievalPipeline()
        self.generator = GroundedGenerator()

    def search(
        self,
        query: str,
        retrieval_mode: str,
        top_k: int,
        category: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> SearchResponse:
        hits, latency = self.retrieval.retrieve(
            query=query,
            mode=retrieval_mode,
            top_k=top_k,
            category=category,
            start_date=start_date,
            end_date=end_date,
        )
        return SearchResponse(
            query=query,
            documents=[to_retrieved_document(hit) for hit in hits],
            citations=[hit.metadata.get("headline", "Unknown headline") for hit in hits],
            latency_ms=latency,
        )

    def summarize(
        self,
        query: str,
        summary_style: str,
        retrieval_mode: str,
        top_k: int,
        category: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> SearchResponse:
        total_start = time.perf_counter()
        hits, latency = self.retrieval.retrieve(
            query=query,
            mode=retrieval_mode,
            top_k=top_k,
            category=category,
            start_date=start_date,
            end_date=end_date,
        )
        answer, citations, generation_ms = self.generator.generate(query=query, hits=hits, mode=summary_style)
        latency["generation_ms"] = generation_ms
        latency["end_to_end_ms"] = round((time.perf_counter() - total_start) * 1000, 2)
        return SearchResponse(
            query=query,
            answer=answer,
            documents=[to_retrieved_document(hit) for hit in hits],
            citations=citations,
            latency_ms=latency,
        )

    def chat(
        self,
        query: str,
        messages: list[dict],
        retrieval_mode: str,
        top_k: int,
        category: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> SearchResponse:
        total_start = time.perf_counter()
        rewritten_query, rewrite_ms = self.generator.rewrite_query(messages=messages, latest_query=query)
        hits, latency = self.retrieval.retrieve(
            query=rewritten_query,
            mode=retrieval_mode,
            top_k=top_k,
            category=category,
            start_date=start_date,
            end_date=end_date,
        )

        synthesis_mode = "trend" if "trend" in query.lower() else "reasoning"
        answer, citations, generation_ms = self.generator.generate(query=rewritten_query, hits=hits, mode=synthesis_mode)
        latency["query_rewrite_ms"] = rewrite_ms
        latency["generation_ms"] = generation_ms
        latency["end_to_end_ms"] = round((time.perf_counter() - total_start) * 1000, 2)
        return SearchResponse(
            query=query,
            rewritten_query=rewritten_query,
            answer=answer,
            documents=[to_retrieved_document(hit) for hit in hits],
            citations=citations,
            latency_ms=latency,
        )


def to_retrieved_document(hit) -> RetrievedDocument:
    return RetrievedDocument(
        doc_id=hit.doc_id,
        headline=hit.metadata.get("headline", "Unknown headline"),
        text=hit.text,
        category=hit.metadata.get("category", "Unknown"),
        authors=hit.metadata.get("authors", "Unknown"),
        date=hit.metadata.get("date", ""),
        score=round(float(hit.score), 4),
        source=hit.source,
    )
