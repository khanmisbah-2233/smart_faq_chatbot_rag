"""Groq LLM answer generation."""

from __future__ import annotations

import os

from .config import AppSettings


class MissingGroqApiKeyError(RuntimeError):
    """Raised when answer generation is requested without a Groq API key."""


def build_groq_llm(settings: AppSettings):
    """Create the Groq chat model through LangChain."""

    if not settings.groq_api_key:
        raise MissingGroqApiKeyError("GROQ_API_KEY is required to generate answers.")

    os.environ["GROQ_API_KEY"] = settings.groq_api_key

    from langchain_groq import ChatGroq

    return ChatGroq(
        model=settings.groq_model,
        temperature=settings.llm_temperature,
        max_retries=2,
    )


def generate_answer(question: str, context: str, settings: AppSettings) -> str:
    """Generate a grounded answer using retrieved context and the user question."""

    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.prompts import ChatPromptTemplate

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are a careful FAQ assistant. Answer using only the provided "
                    "knowledge-base context. If the context does not contain the answer, "
                    "say that the information is not found in the provided knowledge base. "
                    "Do not invent facts, policies, prices, dates, links, or procedures."
                ),
            ),
            (
                "human",
                "Knowledge-base context:\n{context}\n\nUser question:\n{question}",
            ),
        ]
    )

    chain = prompt | build_groq_llm(settings) | StrOutputParser()
    return chain.invoke({"context": context, "question": question}).strip()

