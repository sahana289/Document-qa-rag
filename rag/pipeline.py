"""End-to-end RAG pipeline: PDF -> chunks -> embeddings -> FAISS -> Gemini."""

from __future__ import annotations

from dataclasses import dataclass

from .document import chunk_pages, extract_pages
from .embeddings import EmbeddingProvider, SentenceEmbeddings
from .generator import (
    DEFAULT_GEMINI_MODEL,
    NOT_FOUND_MESSAGE,
    AnswerGenerator,
    GeminiAnswerGenerator,
)
from .vectorstore import FAISSVectorStore, RetrievalResult

DEFAULT_TOP_K = 4
DEFAULT_MIN_SCORE = 0.32


@dataclass(frozen=True)
class AnswerResult:
    """Generated answer plus the passages and citations backing it."""

    answer: str
    sources: list[RetrievalResult]
    not_found: bool


class RAGPipeline:
    """In-memory pipeline shared across the Streamlit session."""

    def __init__(
        self,
        embeddings: EmbeddingProvider | None = None,
        generator: AnswerGenerator | None = None,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = DEFAULT_MIN_SCORE,
    ) -> None:
        self.embeddings = embeddings or SentenceEmbeddings()
        self.generator = generator
        self.vectorstore = FAISSVectorStore(self.embeddings.dimension)
        self.top_k = top_k
        self.min_score = min_score
        self.documents: dict[str, int] = {}

    @property
    def document_count(self) -> int:
        return len(self.documents)

    def add_document(self, pdf_bytes: bytes, filename: str) -> int:
        """Extract, chunk, embed and index one PDF; return the chunk count."""
        pages = extract_pages(pdf_bytes)
        chunks = chunk_pages(pages, source=filename)
        if not chunks:
            return 0
        vectors = self.embeddings.embed([chunk.text for chunk in chunks])
        self.vectorstore.add(vectors, chunks)
        self.documents[filename] = self.documents.get(filename, 0) + len(chunks)
        return len(chunks)

    def clear(self) -> None:
        """Remove all indexed documents."""
        self.vectorstore.clear()
        self.documents.clear()

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[RetrievalResult]:
        """Return passage matches at or above the relevance threshold."""
        if not question.strip() or not len(self.vectorstore):
            return []
        k = self.top_k if top_k is None else top_k
        threshold = self.min_score if min_score is None else min_score
        query_vector = self.embeddings.embed([question])[0]
        hits = self.vectorstore.search(query_vector, k=k)
        return [hit for hit in hits if hit.score >= threshold]

    def answer(
        self,
        question: str,
        api_key: str | None = None,
        model: str = DEFAULT_GEMINI_MODEL,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> AnswerResult:
        """Answer a question grounded in the indexed documents."""
        if not question.strip() or not len(self.vectorstore):
            return AnswerResult(NOT_FOUND_MESSAGE, [], True)

        k = self.top_k if top_k is None else top_k
        threshold = self.min_score if min_score is None else min_score
        query_vector = self.embeddings.embed([question])[0]
        hits = self.vectorstore.search(query_vector, k=k)
        relevant = [hit for hit in hits if hit.score >= threshold]

        # No sufficiently relevant passage: never call the model, so the app
        # cannot fabricate an answer from general knowledge.
        if not relevant:
            return AnswerResult(NOT_FOUND_MESSAGE, hits, True)

        generator = self.generator or GeminiAnswerGenerator(
            api_key=api_key or "", model_name=model
        )
        answer = generator.generate(question, relevant).strip()
        not_found = NOT_FOUND_MESSAGE.lower() in answer.lower()
        return AnswerResult(
            answer=NOT_FOUND_MESSAGE if not_found else answer,
            sources=relevant,
            not_found=not_found,
        )
