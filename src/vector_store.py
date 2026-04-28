"""Embedding and FAISS vector-store helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence


@dataclass(frozen=True)
class RetrievedContext:
    document: object
    relevance_score: float


def build_embeddings(model_name: str):
    """Create the local Hugging Face embedding model used for chunks and queries."""

    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(
        model_name=model_name,
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(documents: Sequence[object], embeddings: object):
    """Store chunk embeddings in FAISS."""

    if not documents:
        raise ValueError("Cannot build a FAISS index without documents.")

    from langchain_community.vectorstores import FAISS

    return FAISS.from_documents(list(documents), embeddings)


def retrieve_relevant_context(
    vector_store: object,
    question: str,
    top_k: int,
    min_relevance_score: float,
) -> list[RetrievedContext]:
    """Retrieve context chunks and apply a stable relevance threshold.

    FAISS returns smaller distances for better matches. The app converts those
    distances into a bounded score so the UI and fallback threshold are easier
    to reason about across embedding models.
    """

    if not question.strip():
        return []

    results = vector_store.similarity_search_with_score(question, k=top_k)
    return [
        RetrievedContext(document=document, relevance_score=_distance_to_relevance(distance))
        for document, distance in results
        if _distance_to_relevance(distance) >= min_relevance_score
    ]


def format_context_for_prompt(contexts: Sequence[RetrievedContext], max_chars: int = 6000) -> str:
    """Format retrieved chunks with source metadata for the LLM prompt."""

    sections: list[str] = []
    used_chars = 0

    for item in contexts:
        metadata = getattr(item.document, "metadata", {})
        source = metadata.get("source", "uploaded knowledge base")
        chunk_id = metadata.get("chunk_id", "unknown")
        page = metadata.get("page")
        page_label = f", page {page + 1}" if isinstance(page, int) else ""
        content = getattr(item.document, "page_content", "")
        section = (
            f"Source: {source}, chunk {chunk_id}{page_label}, "
            f"relevance {item.relevance_score:.2f}\n{content}"
        )

        if used_chars + len(section) > max_chars:
            break

        sections.append(section)
        used_chars += len(section)

    return "\n\n---\n\n".join(sections)


def _distance_to_relevance(distance: float) -> float:
    distance = max(float(distance), 0.0)
    return 1.0 / (1.0 + distance)
