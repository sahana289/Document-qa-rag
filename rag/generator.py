"""Grounded answer generation with the Gemini API."""

from __future__ import annotations

from typing import Protocol, Sequence

from .vectorstore import RetrievalResult

NOT_FOUND_MESSAGE = "The answer was not found in the provided documents."
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

SYSTEM_INSTRUCTION = (
    "You are a document-based question answering assistant. "
    "Answer the user's question using ONLY the numbered passages provided in the prompt. "
    "Never use general knowledge, never guess, and never invent facts. "
    "Include citation markers such as [1] or [2] next to each claim you make. "
    f"If the passages do not contain the answer, respond with exactly: {NOT_FOUND_MESSAGE}"
)


class AnswerGenerator(Protocol):
    """Minimal interface used by the pipeline (easy to stub in tests)."""

    def generate(
        self, question: str, passages: Sequence[RetrievalResult]
    ) -> str: ...


def build_prompt(question: str, passages: Sequence[RetrievalResult]) -> str:
    """Build a grounded prompt listing each passage with its source citation."""
    blocks = []
    for index, result in enumerate(passages, start=1):
        chunk = result.chunk
        blocks.append(
            f"[{index}] Source: {chunk.source}, Page {chunk.page}\n{chunk.text}"
        )
    context = "\n\n".join(blocks)
    return (
        "Passages from the provided documents:\n\n"
        f"{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the passages above, with [n] citations. "
        f"If the answer is not in the passages, reply with exactly: {NOT_FOUND_MESSAGE}"
    )


class GeminiAnswerGenerator:
    """Generate answers with Gemini, restricted to the retrieved passages."""

    def __init__(
        self, api_key: str, model_name: str = DEFAULT_GEMINI_MODEL
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError(
                "A Gemini API key is required. Set GEMINI_API_KEY in .env "
                "or enter it in the sidebar."
            )
        self.model_name = model_name
        self._client = None
        self._api_key = api_key.strip()

    @property
    def client(self):
        if self._client is None:
            from google import genai

            self._client = genai.Client(api_key=self._api_key)
        return self._client

    def generate(self, question: str, passages: Sequence[RetrievalResult]) -> str:
        if not passages:
            return NOT_FOUND_MESSAGE
        from google.genai import types

        response = self.client.models.generate_content(
            model=self.model_name,
            contents=build_prompt(question, passages),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.0,
            ),
        )
        return (response.text or "").strip()
