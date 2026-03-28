from __future__ import annotations

import logging
import time
from typing import Iterable

from newslens.config import settings
from newslens.retrieval import SearchHit, deduplicate_by_headline

logger = logging.getLogger(__name__)


def format_citation(hit: SearchHit) -> str:
    return (
        f"{hit.metadata.get('headline', 'Unknown headline')} "
        f"(category={hit.metadata.get('category', 'Unknown')}, "
        f"authors={hit.metadata.get('authors', 'Unknown')}, "
        f"date={hit.metadata.get('date', 'Unknown')})"
    )


def build_context(hits: Iterable[SearchHit]) -> str:
    blocks = []
    for idx, hit in enumerate(hits, start=1):
        blocks.append(
            "\n".join(
                [
                    f"[Document {idx}]",
                    f"Headline: {hit.metadata.get('headline', 'Unknown')}",
                    f"Category: {hit.metadata.get('category', 'Unknown')}",
                    f"Authors: {hit.metadata.get('authors', 'Unknown')}",
                    f"Date: {hit.metadata.get('date', 'Unknown')}",
                    f"Text: {hit.text}",
                ]
            )
        )
    return "\n\n".join(blocks)


class GroundedGenerator:
    def __init__(self) -> None:
        if settings.groq_api_key:
            from groq import Groq

            self.client = Groq(api_key=settings.groq_api_key)
        else:
            self.client = None

    def rewrite_query(self, messages: list[dict], latest_query: str) -> tuple[str, float]:
        if not self.client or not messages:
            return latest_query, 0.0
        prompt = (
            "Rewrite the latest user query into a standalone news retrieval query. "
            "Keep it factual and concise. Return only the rewritten query."
        )
        start = time.perf_counter()
        try:
            completion = self.client.chat.completions.create(
                model=settings.groq_model_name,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": prompt},
                    *messages[-6:],
                    {"role": "user", "content": f"Latest query: {latest_query}"},
                ],
            )
            latency = round((time.perf_counter() - start) * 1000, 2)
            return completion.choices[0].message.content.strip(), latency
        except Exception as exc:
            logger.warning("Groq query rewrite failed, falling back to original query: %s", exc)
            return latest_query, round((time.perf_counter() - start) * 1000, 2)

    def generate(
        self,
        query: str,
        hits: list[SearchHit],
        mode: str,
    ) -> tuple[str, list[str], float]:
        hits = deduplicate_by_headline(hits)
        citations = [format_citation(hit) for hit in hits]
        if not self.client:
            return fallback_grounded_response(query=query, hits=hits, mode=mode), citations, 0.0

        context = build_context(hits)
        style_map = {
            "one_line": "Write exactly one sentence.",
            "short": "Write exactly 3 sentences.",
            "detailed": "Write a detailed grounded synthesis in 2-4 short paragraphs.",
            "trend": "Identify cross-document trends, recurring themes, changes over time, and notable caveats.",
            "reasoning": "Synthesize across documents and resolve overlaps or tensions between them.",
        }
        instruction = style_map.get(mode, "Write a grounded answer.")
        system_prompt = (
            "You are NewsLens, a grounded news intelligence assistant. "
            "Use only the provided context. Do not invent facts. "
            "When evidence is incomplete, say so. "
            "End with a 'Citations:' line containing bracketed document numbers you used."
        )
        user_prompt = (
            f"Question: {query}\n\n"
            f"Instruction: {instruction}\n\n"
            f"Context:\n{context}"
        )
        start = time.perf_counter()
        try:
            completion = self.client.chat.completions.create(
                model=settings.groq_model_name,
                temperature=0.1,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            )
            latency = round((time.perf_counter() - start) * 1000, 2)
            return completion.choices[0].message.content.strip(), citations, latency
        except Exception as exc:
            logger.warning("Groq generation failed, using grounded fallback response: %s", exc)
            latency = round((time.perf_counter() - start) * 1000, 2)
            return fallback_grounded_response(query=query, hits=hits, mode=mode), citations, latency


def fallback_grounded_response(query: str, hits: list[SearchHit], mode: str) -> str:
    if not hits:
        return "No grounded answer could be produced because no relevant articles were retrieved."

    if mode == "one_line":
        lead = hits[0]
        return f"{lead.metadata.get('headline', 'The top article')} is the strongest match for '{query}'."

    if mode == "short":
        snippets = [f"{idx + 1}. {hit.metadata.get('headline', 'Unknown headline')}" for idx, hit in enumerate(hits[:3])]
        return "Relevant coverage includes " + "; ".join(snippets) + "."

    lines = [f"Grounded synthesis for '{query}':"]
    for hit in hits[:5]:
        lines.append(f"- {format_citation(hit)}")
        lines.append(f"  {hit.text}")
    return "\n".join(lines)
