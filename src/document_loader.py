"""Knowledge-base extraction for supported upload types."""

from __future__ import annotations

import io
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .text_processing import clean_text


SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


@dataclass(frozen=True)
class LoadedKnowledgeBase:
    file_name: str
    file_type: str
    text: str
    character_count: int
    page_count: int | None = None


def extract_text_from_upload(file_name: str, content: bytes) -> LoadedKnowledgeBase:
    """Extract and clean text from an uploaded PDF, text, Markdown, or DOCX file."""

    if not content:
        raise ValueError("The uploaded file is empty.")

    extension = Path(file_name).suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{extension}'. Supported types: {supported}.")

    page_count: int | None = None
    if extension == ".pdf":
        raw_text, page_count = _extract_pdf_text(file_name, content)
    elif extension == ".docx":
        raw_text = _extract_docx_text(content)
    else:
        raw_text = _decode_text(content)

    text = clean_text(raw_text)
    if not text:
        raise ValueError("No readable text was found in the uploaded file.")

    return LoadedKnowledgeBase(
        file_name=Path(file_name).name,
        file_type=extension.lstrip("."),
        text=text,
        character_count=len(text),
        page_count=page_count,
    )


def _extract_pdf_text(file_name: str, content: bytes) -> tuple[str, int]:
    from langchain_community.document_loaders import PyPDFLoader

    safe_name = Path(file_name).name or "knowledge_base.pdf"
    with tempfile.TemporaryDirectory() as temp_dir:
        pdf_path = Path(temp_dir) / safe_name
        pdf_path.write_bytes(content)

        loader = PyPDFLoader(str(pdf_path), mode="page")
        documents = loader.load()

    text = "\n\n".join(document.page_content for document in documents if document.page_content)
    return text, len(documents)


def _extract_docx_text(content: bytes) -> str:
    from docx import Document

    document = Document(io.BytesIO(content))
    paragraphs = [paragraph.text for paragraph in document.paragraphs if paragraph.text]

    table_cells: list[str] = []
    for table in document.tables:
        for row in table.rows:
            table_cells.extend(cell.text for cell in row.cells if cell.text)

    return "\n\n".join(paragraphs + table_cells)


def _decode_text(content: bytes) -> str:
    encodings = ("utf-8", "utf-8-sig", "cp1252", "latin-1")
    for encoding in encodings:
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue

    raise ValueError("Could not decode the text file with a supported encoding.")

