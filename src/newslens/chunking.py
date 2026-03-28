from __future__ import annotations

from dataclasses import dataclass

from newslens.config import settings
from newslens.data_processing import SourceDocument


@dataclass(slots=True)
class ChunkedDocument:
    chunk_id: str
    text: str
    metadata: dict


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(0, end - chunk_overlap)
    return [chunk for chunk in chunks if chunk]


def chunk_documents(documents: list[SourceDocument]) -> list[ChunkedDocument]:
    chunked_docs: list[ChunkedDocument] = []
    for doc in documents:
        pieces = chunk_text(doc.document, settings.chunk_size, settings.chunk_overlap)
        for i, piece in enumerate(pieces):
            metadata = dict(doc.metadata)
            metadata["source_id"] = doc.source_id
            metadata["chunk_index"] = i
            chunked_docs.append(
                ChunkedDocument(
                    chunk_id=f"{doc.source_id}-chunk-{i}",
                    text=piece,
                    metadata=metadata,
                )
            )
    return chunked_docs

