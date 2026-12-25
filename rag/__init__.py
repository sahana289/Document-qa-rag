"""Document-based question answering (RAG) package."""

from .document import Chunk, PageText, chunk_pages, extract_pages, split_text
from .embeddings import DEFAULT_EMBEDDING_MODEL, SentenceEmbeddings
from .generator import (
    DEFAULT_GEMINI_MODEL,
    NOT_FOUND_MESSAGE,
    GeminiAnswerGenerator,
    build_prompt,
)
from .pipeline import AnswerResult, RAGPipeline
from .vectorstore import FAISSVectorStore, RetrievalResult

__all__ = [
    "AnswerResult",
    "Chunk",
    "DEFAULT_EMBEDDING_MODEL",
    "DEFAULT_GEMINI_MODEL",
    "FAISSVectorStore",
    "GeminiAnswerGenerator",
    "NOT_FOUND_MESSAGE",
    "PageText",
    "RAGPipeline",
    "RetrievalResult",
    "SentenceEmbeddings",
    "build_prompt",
    "chunk_pages",
    "extract_pages",
    "split_text",
]
