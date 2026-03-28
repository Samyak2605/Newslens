from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(slots=True)
class Settings:
    project_name: str = "NewsLens"
    base_dir: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    raw_data_path: Path = field(init=False)
    vectorstore_dir: Path = field(init=False)
    eval_queries_path: Path = field(init=False)
    log_dir: Path = field(init=False)

    dataset_rows: int = 20_000
    min_description_length: int = 30
    chunk_size: int = 300
    chunk_overlap: int = 30
    embedding_model_name: str = "BAAI/bge-small-en-v1.5"
    reranker_model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    groq_model_name: str = "llama-3.1-8b-instant"
    groq_api_key: str | None = field(default_factory=lambda: os.getenv("GROQ_API_KEY"))

    semantic_top_k: int = 10
    bm25_top_k: int = 10
    fused_top_k: int = 10
    rerank_top_k: int = 6
    chroma_collection_name: str = "newslens_news"

    def __post_init__(self) -> None:
        self.raw_data_path = self.base_dir / "data" / "raw" / "news_dataset.json"
        self.vectorstore_dir = self.base_dir / "data" / "vectorstore" / "newslens"
        self.eval_queries_path = self.base_dir / "data" / "evaluation" / "queries.json"
        self.log_dir = self.base_dir / "logs"
        self.vectorstore_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)


settings = Settings()

