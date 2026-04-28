from __future__ import annotations

from dataclasses import replace

import streamlit as st

from src.config import AppSettings, load_settings
from src.document_loader import extract_text_from_upload
from src.llm_service import MissingGroqApiKeyError
from src.rag_pipeline import answer_question
from src.text_processing import split_text_into_documents
from src.vector_store import build_embeddings, build_vector_store


def main() -> None:
    st.set_page_config(
        page_title="Smart FAQ Chatbot",
        page_icon="?",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_styles()
    _initialize_state()

    base_settings = load_settings()
    settings = _render_sidebar(base_settings)

    st.title("Smart FAQ Chatbot")
    st.caption("RAG-powered answers grounded in your uploaded knowledge base.")

    if not settings.groq_api_key:
        st.warning("Add GROQ_API_KEY to your .env file before generating answers.")

    _render_index_status()
    _render_chat(settings)


def _initialize_state() -> None:
    st.session_state.setdefault("vector_store", None)
    st.session_state.setdefault("kb_summary", None)
    st.session_state.setdefault("messages", [])


def _render_sidebar(base_settings: AppSettings) -> AppSettings:
    with st.sidebar:
        st.header("Knowledge base")
        uploaded_file = st.file_uploader(
            "Upload PDF, TXT, Markdown, or DOCX",
            type=["pdf", "txt", "md", "docx"],
            accept_multiple_files=False,
        )

        st.header("Retrieval")
        chunk_size = st.slider("Chunk size", min_value=300, max_value=1800, value=base_settings.chunk_size, step=50)
        max_overlap = max(0, chunk_size - 50)
        chunk_overlap = st.slider(
            "Chunk overlap",
            min_value=0,
            max_value=max_overlap,
            value=min(base_settings.chunk_overlap, max_overlap),
            step=25,
        )
        top_k = st.slider("Retrieved chunks", min_value=1, max_value=8, value=base_settings.top_k)
        min_relevance_score = st.slider(
            "Minimum relevance",
            min_value=0.0,
            max_value=1.0,
            value=base_settings.min_relevance_score,
            step=0.05,
        )

        st.header("Models")
        groq_model = st.text_input("Groq model", value=base_settings.groq_model)
        embedding_model = st.text_input("Embedding model", value=base_settings.embedding_model_name)
        llm_temperature = st.slider(
            "LLM temperature",
            min_value=0.0,
            max_value=1.0,
            value=min(base_settings.llm_temperature, 1.0),
            step=0.05,
        )

        settings = replace(
            base_settings,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=top_k,
            min_relevance_score=min_relevance_score,
            groq_model=groq_model.strip() or base_settings.groq_model,
            embedding_model_name=embedding_model.strip() or base_settings.embedding_model_name,
            llm_temperature=llm_temperature,
        )

        if st.button("Build FAISS index", type="primary", use_container_width=True):
            _process_upload(uploaded_file, settings)

        if st.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    return settings


def _process_upload(uploaded_file, settings: AppSettings) -> None:
    if uploaded_file is None:
        st.error("Upload a knowledge base file first.")
        return

    try:
        with st.spinner("Extracting text and building the FAISS index..."):
            loaded = extract_text_from_upload(uploaded_file.name, uploaded_file.getvalue())
            documents = split_text_into_documents(
                text=loaded.text,
                metadata={"source": loaded.file_name, "file_type": loaded.file_type},
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
            )
            embeddings = build_embeddings(settings.embedding_model_name)
            vector_store = build_vector_store(documents, embeddings)

        st.session_state.vector_store = vector_store
        st.session_state.kb_summary = {
            "file_name": loaded.file_name,
            "file_type": loaded.file_type,
            "characters": loaded.character_count,
            "pages": loaded.page_count,
            "chunks": len(documents),
            "embedding_model": settings.embedding_model_name,
        }
        st.session_state.messages = []
        st.success("FAISS index built successfully.")
    except Exception as exc:
        st.session_state.vector_store = None
        st.session_state.kb_summary = None
        st.error(f"Could not process the knowledge base: {exc}")


def _render_index_status() -> None:
    summary = st.session_state.kb_summary
    if not summary:
        st.info("Upload a knowledge base from the sidebar and build the FAISS index to start.")
        return

    st.success(f"Knowledge base ready: {summary['file_name']}")
    columns = st.columns(4)
    columns[0].metric("Chunks", summary["chunks"])
    columns[1].metric("Characters", f"{summary['characters']:,}")
    columns[2].metric("Pages", summary["pages"] if summary["pages"] is not None else "N/A")
    columns[3].metric("Type", summary["file_type"].upper())


def _render_chat(settings: AppSettings) -> None:
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("contexts"):
                _render_contexts(message["contexts"])

    question = st.chat_input("Ask a question from the uploaded knowledge base")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Retrieving context and generating a grounded answer..."):
                result = answer_question(question, st.session_state.vector_store, settings)
            st.markdown(result.answer)
            if result.contexts:
                _render_contexts(result.contexts)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": result.answer,
                    "contexts": result.contexts,
                    "used_fallback": result.used_fallback,
                }
            )
        except MissingGroqApiKeyError as exc:
            st.error(str(exc))
        except Exception as exc:
            st.error(f"Could not generate an answer: {exc}")


def _render_contexts(contexts) -> None:
    with st.expander("Retrieved context", expanded=False):
        for item in contexts:
            metadata = getattr(item.document, "metadata", {})
            source = metadata.get("source", "uploaded knowledge base")
            chunk_id = metadata.get("chunk_id", "unknown")
            st.markdown(f"**{source} | Chunk {chunk_id} | Relevance {item.relevance_score:.2f}**")
            st.write(getattr(item.document, "page_content", ""))


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        .main .block-container {
            max-width: 1120px;
            padding-top: 2rem;
        }
        [data-testid="stSidebar"] {
            border-right: 1px solid #e5e7eb;
        }
        div[data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 0.85rem 1rem;
        }
        .stChatMessage {
            border-radius: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

