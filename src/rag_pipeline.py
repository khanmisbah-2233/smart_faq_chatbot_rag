"""End-to-end RAG orchestration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from .config import AppSettings
from .llm_service import generate_answer
from .vector_store import RetrievedContext, format_context_for_prompt, retrieve_relevant_context


NO_CONTEXT_FALLBACK = (
    "I could not find that information in the provided knowledge base. "
    "Please upload a more relevant file or ask about content that exists in the current data."
)


@dataclass(frozen=True)
class RAGAnswer:
    answer: str
    contexts: Sequence[RetrievedContext]
    used_fallback: bool


def answer_question(question: str, vector_store: object | None, settings: AppSettings) -> RAGAnswer:
    """Retrieve relevant chunks and generate a grounded answer."""

    if vector_store is None:
        return RAGAnswer(
            answer="Please upload and process a knowledge base before asking questions.",
            contexts=[],
            used_fallback=True,
        )

    contexts = retrieve_relevant_context(
        vector_store=vector_store,
        question=question,
        top_k=settings.top_k,
        min_relevance_score=settings.min_relevance_score,
    )

    if not contexts:
        return RAGAnswer(answer=NO_CONTEXT_FALLBACK, contexts=[], used_fallback=True)

    formatted_context = format_context_for_prompt(contexts)
    answer = generate_answer(question=question, context=formatted_context, settings=settings)

    return RAGAnswer(answer=answer, contexts=contexts, used_fallback=False)

