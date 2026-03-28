from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd

from newslens.config import settings

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class SourceDocument:
    source_id: str
    document: str
    metadata: dict


def load_news_dataframe() -> pd.DataFrame:
    logger.info("Loading dataset from %s", settings.raw_data_path)
    df = pd.read_json(settings.raw_data_path, lines=True, nrows=settings.dataset_rows)
    df["short_description"] = df["short_description"].fillna("").astype(str)
    df = df[df["short_description"].str.len() >= settings.min_description_length].copy()
    df["headline"] = df["headline"].fillna("").astype(str)
    df["authors"] = df["authors"].fillna("Unknown").astype(str)
    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df["date"] = df["date"].fillna("")
    df["category"] = df["category"].fillna("Unknown").astype(str)
    df["document"] = df["headline"] + " — " + df["short_description"]
    df = df.reset_index(drop=True)
    logger.info("Prepared %s usable rows", len(df))
    return df


def dataframe_to_documents(df: pd.DataFrame) -> list[SourceDocument]:
    docs: list[SourceDocument] = []
    for idx, row in df.iterrows():
        docs.append(
            SourceDocument(
                source_id=f"news-{idx}",
                document=row["document"],
                metadata={
                    "category": row["category"],
                    "authors": row["authors"],
                    "date": row["date"],
                    "headline": row["headline"],
                },
            )
        )
    return docs

