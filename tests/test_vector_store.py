from langchain_core.embeddings import Embeddings

from src.text_processing import split_text_into_documents
from src.vector_store import build_vector_store, retrieve_relevant_context


class TinyEmbeddings(Embeddings):
    def _embed(self, text: str) -> list[float]:
        lower = text.lower()
        return [
            float(lower.count("support")),
            float(lower.count("password")),
            float(lower.count("refund")),
        ]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def test_retrieve_relevant_context_returns_top_match():
    text = (
        "Password resets are available from the login page.\n\n"
        "Refunds are available within fourteen days."
    )
    documents = split_text_into_documents(text, {"source": "test.txt"}, 80, 0)
    vector_store = build_vector_store(documents, TinyEmbeddings())

    contexts = retrieve_relevant_context(vector_store, "How do I reset my password?", 1, 0.0)

    assert len(contexts) == 1
    assert "Password resets" in contexts[0].document.page_content
    assert 0.0 <= contexts[0].relevance_score <= 1.0

