from __future__ import annotations

import json
import logging
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable

import numpy as np

from newslens.chunking import ChunkedDocument, chunk_documents
from newslens.config import settings
from newslens.data_processing import dataframe_to_documents, load_news_dataframe

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SearchHit:
    doc_id: str
    text: str
    metadata: dict
    score: float
    source: str


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


class EmbeddingService:
    def __init__(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer

        self.torch = torch
        self.device = "cpu"
        self.tokenizer = self._load_cached_first(AutoTokenizer, settings.embedding_model_name)
        self.model = self._load_cached_first(AutoModel, settings.embedding_model_name).to(self.device)
        self.model.eval()

    @staticmethod
    def _load_cached_first(loader, model_name: str):
        try:
            return loader.from_pretrained(model_name, local_files_only=True)
        except Exception:
            return loader.from_pretrained(model_name)

    def _prepare_texts(self, texts: list[str], is_query: bool) -> list[str]:
        if not is_query:
            return texts
        prefix = "Represent this sentence for searching relevant passages: "
        return [prefix + text for text in texts]

    def encode(self, texts: list[str], is_query: bool = False) -> list[list[float]]:
        texts = self._prepare_texts(texts, is_query=is_query)
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt",
        )
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        with self.torch.no_grad():
            outputs = self.model(**encoded)
            cls_embeddings = outputs.last_hidden_state[:, 0]
            normalized = self.torch.nn.functional.normalize(cls_embeddings, p=2, dim=1)
        return normalized.detach().cpu().numpy().tolist()

    def encode_query(self, text: str) -> list[float]:
        return self.encode([text], is_query=True)[0]


class VectorStore:
    def __init__(self, embedding_service: EmbeddingService) -> None:
        os.environ.setdefault("ANONYMIZED_TELEMETRY", "FALSE")
        os.environ.setdefault("POSTHOG_DISABLED", "1")
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.embedding_service = embedding_service
        self.client = chromadb.PersistentClient(
            path=str(settings.vectorstore_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        self.collection = self.client.get_or_create_collection(
            name=settings.chroma_collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()

    def build(self, docs: list[ChunkedDocument], batch_size: int = 256) -> None:
        current_count = self.count()
        if current_count == len(docs):
            logger.info("Chroma collection already contains %s chunks", current_count)
            return
        if current_count > 0 and current_count != len(docs):
            logger.warning(
                "Chroma collection count (%s) does not match expected chunks (%s). Rebuilding collection.",
                current_count,
                len(docs),
            )
            self.client.delete_collection(settings.chroma_collection_name)
            self.collection = self.client.get_or_create_collection(
                name=settings.chroma_collection_name,
                metadata={"hnsw:space": "cosine"},
            )

        logger.info("Building vector store with %s chunks", len(docs))
        for start in range(0, len(docs), batch_size):
            batch = docs[start : start + batch_size]
            ids = [doc.chunk_id for doc in batch]
            texts = [doc.text for doc in batch]
            metadatas = [doc.metadata for doc in batch]
            embeddings = self.embedding_service.encode(texts)
            self.collection.add(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)
        logger.info("Vector store build complete")

    def search(
        self,
        query: str,
        top_k: int,
        category: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[SearchHit]:
        where = build_chroma_filter(category=category, start_date=start_date, end_date=end_date)
        result = self.collection.query(
            query_embeddings=[self.embedding_service.encode_query(query)],
            n_results=top_k,
            where=where if where else None,
        )
        hits: list[SearchHit] = []
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]
        for doc_id, text, metadata, distance in zip(ids, docs, metadatas, distances):
            hits.append(
                SearchHit(
                    doc_id=doc_id,
                    text=text,
                    metadata=metadata,
                    score=1 - float(distance),
                    source="semantic",
                )
            )
        return hits


class BM25Retriever:
    def __init__(self, docs: list[ChunkedDocument]) -> None:
        from rank_bm25 import BM25Okapi

        self.docs = docs
        self.corpus = [_tokenize(doc.text) for doc in docs]
        self.bm25 = BM25Okapi(self.corpus)
        self.doc_lookup = {doc.chunk_id: doc for doc in docs}

    def search(
        self,
        query: str,
        top_k: int,
        category: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[SearchHit]:
        scores = self.bm25.get_scores(_tokenize(query))
        ranked_indices = np.argsort(scores)[::-1]
        hits: list[SearchHit] = []
        for idx in ranked_indices:
            if len(hits) >= top_k:
                break
            doc = self.docs[int(idx)]
            if not metadata_matches(doc.metadata, category, start_date, end_date):
                continue
            hits.append(
                SearchHit(
                    doc_id=doc.chunk_id,
                    text=doc.text,
                    metadata=doc.metadata,
                    score=float(scores[idx]),
                    source="bm25",
                )
            )
        return hits


class HybridRetriever:
    def __init__(self, vector_store: VectorStore, bm25: BM25Retriever) -> None:
        self.vector_store = vector_store
        self.bm25 = bm25

    def search(
        self,
        query: str,
        top_k: int,
        category: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> list[SearchHit]:
        semantic_hits = self.vector_store.search(
            query=query,
            top_k=settings.semantic_top_k,
            category=category,
            start_date=start_date,
            end_date=end_date,
        )
        bm25_hits = self.bm25.search(
            query=query,
            top_k=settings.bm25_top_k,
            category=category,
            start_date=start_date,
            end_date=end_date,
        )
        fused = reciprocal_rank_fusion({"semantic": semantic_hits, "bm25": bm25_hits}, top_k=top_k)
        return fused


class Reranker:
    def __init__(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = "cpu"
        self.tokenizer = EmbeddingService._load_cached_first(AutoTokenizer, settings.reranker_model_name)
        self.model = EmbeddingService._load_cached_first(
            AutoModelForSequenceClassification,
            settings.reranker_model_name,
        ).to(self.device)
        self.model.eval()

    def rerank(self, query: str, docs: list[SearchHit], top_k: int) -> list[SearchHit]:
        if not docs:
            return []
        scores = []
        batch_size = 16
        for start in range(0, len(docs), batch_size):
            batch = docs[start : start + batch_size]
            encoded = self.tokenizer(
                [query] * len(batch),
                [doc.text for doc in batch],
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with self.torch.no_grad():
                logits = self.model(**encoded).logits.squeeze(-1)
            scores.extend(logits.detach().cpu().numpy().tolist())
        reranked = []
        for doc, score in zip(docs, scores):
            normalized_score = float(score)
            if np.isnan(normalized_score) or np.isinf(normalized_score):
                normalized_score = float(doc.score)
            reranked.append(
                SearchHit(
                    doc_id=doc.doc_id,
                    text=doc.text,
                    metadata=doc.metadata,
                    score=normalized_score,
                    source=f"{doc.source}+rerank",
                )
            )
        reranked.sort(key=lambda item: item.score, reverse=True)
        return reranked[:top_k]


def reciprocal_rank_fusion(results: dict[str, Iterable[SearchHit]], top_k: int, k: int = 60) -> list[SearchHit]:
    scores: dict[str, float] = defaultdict(float)
    payload: dict[str, SearchHit] = {}
    for _, hits in results.items():
        for rank, hit in enumerate(hits, start=1):
            scores[hit.doc_id] += 1.0 / (k + rank)
            if hit.doc_id not in payload:
                payload[hit.doc_id] = hit
    fused = []
    for doc_id, score in scores.items():
        hit = payload[doc_id]
        fused.append(SearchHit(doc_id=doc_id, text=hit.text, metadata=hit.metadata, score=score, source="hybrid_rrf"))
    fused.sort(key=lambda item: item.score, reverse=True)
    return fused[:top_k]


def metadata_matches(metadata: dict, category: str | None, start_date: str | None, end_date: str | None) -> bool:
    if category and metadata.get("category", "").lower() != category.lower():
        return False
    date_value = metadata.get("date", "")
    if start_date and date_value and date_value < start_date:
        return False
    if end_date and date_value and date_value > end_date:
        return False
    return True


def build_chroma_filter(category: str | None, start_date: str | None, end_date: str | None) -> dict | None:
    clauses = []
    if category:
        clauses.append({"category": {"$eq": category}})
    if start_date:
        clauses.append({"date": {"$gte": start_date}})
    if end_date:
        clauses.append({"date": {"$lte": end_date}})
    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class RetrievalPipeline:
    def __init__(self) -> None:
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore(self.embedding_service)
        self.chunked_docs = self._load_or_prepare_chunks()
        self.bm25 = BM25Retriever(self.chunked_docs)
        self.hybrid = HybridRetriever(self.vector_store, self.bm25)
        self.reranker = Reranker()

    def _load_or_prepare_chunks(self) -> list[ChunkedDocument]:
        cache_path = settings.vectorstore_dir / "chunk_cache.json"
        if cache_path.exists():
            with cache_path.open() as handle:
                raw = json.load(handle)
            docs = [ChunkedDocument(**item) for item in raw]
        else:
            df = load_news_dataframe()
            docs = chunk_documents(dataframe_to_documents(df))
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("w") as handle:
                json.dump(
                    [
                        {"chunk_id": doc.chunk_id, "text": doc.text, "metadata": doc.metadata}
                        for doc in docs
                    ],
                    handle,
                )
        self.vector_store.build(docs)
        return docs

    def retrieve(
        self,
        query: str,
        mode: str = "hybrid_rerank",
        top_k: int = 6,
        category: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> tuple[list[SearchHit], dict[str, float]]:
        latency: dict[str, float] = {}
        start = time.perf_counter()

        if mode == "semantic":
            hits = self.vector_store.search(query, top_k, category, start_date, end_date)
        else:
            hits = self.hybrid.search(query, max(top_k, settings.fused_top_k), category, start_date, end_date)
        latency["retrieval_ms"] = round((time.perf_counter() - start) * 1000, 2)

        if mode == "hybrid_rerank":
            rerank_start = time.perf_counter()
            hits = self.reranker.rerank(query, hits, top_k)
            latency["rerank_ms"] = round((time.perf_counter() - rerank_start) * 1000, 2)
        else:
            hits = hits[:top_k]

        latency["total_retrieval_ms"] = round(sum(latency.values()), 2)
        return hits, latency


def deduplicate_by_headline(hits: list[SearchHit]) -> list[SearchHit]:
    seen: set[str] = set()
    unique_hits: list[SearchHit] = []
    for hit in hits:
        headline = hit.metadata.get("headline", "").strip().lower()
        if headline in seen:
            continue
        seen.add(headline)
        unique_hits.append(hit)
    return unique_hits
