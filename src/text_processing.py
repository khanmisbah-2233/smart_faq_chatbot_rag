"""Text cleaning and chunking utilities."""

from __future__ import annotations

import re
from typing import Any


_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_HORIZONTAL_WHITESPACE = re.compile(r"[ \t]+")
_EXCESSIVE_NEWLINES = re.compile(r"\n\s*\n+")


def clean_text(text: str) -> str:
    """Normalize extracted text while preserving paragraph boundaries."""

    if not text:
        return ""

    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = _CONTROL_CHARS.sub(" ", normalized)
    normalized = _HORIZONTAL_WHITESPACE.sub(" ", normalized)
    normalized = _EXCESSIVE_NEWLINES.sub("\n\n", normalized)

    lines = [line.strip() for line in normalized.split("\n")]
    return "\n".join(lines).strip()


def split_text_into_documents(
    text: str,
    metadata: dict[str, Any],
    chunk_size: int,
    chunk_overlap: int,
):
    """Split cleaned text into LangChain documents suitable for vector search."""

    if not text.strip():
        raise ValueError("The knowledge base does not contain extractable text.")

    if chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than chunk size.")

    from langchain_text_splitters import RecursiveCharacterTextSplitter

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "? ", "! ", "; ", ", ", " ", ""],
        length_function=len,
        is_separator_regex=False,
    )

    documents = splitter.create_documents([text], metadatas=[metadata])
    for index, document in enumerate(documents, start=1):
        document.metadata["chunk_id"] = index
        document.metadata["total_chunks"] = len(documents)

    return documents

