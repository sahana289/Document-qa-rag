"""Offline unit tests for extraction, chunking, FAISS retrieval and the pipeline."""

from __future__ import annotations

import unittest
from dataclasses import dataclass

import numpy as np

from rag import (
    Chunk,
    FAISSVectorStore,
    GeminiAnswerGenerator,
    NOT_FOUND_MESSAGE,
    RAGPipeline,
    build_prompt,
    chunk_pages,
    extract_pages,
    split_text,
)
from rag.document import PageText


def make_pdf(pages: list[list[str]]) -> bytes:
    """Build a small valid PDF with one text page per entry (for tests)."""
    out = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets = [0]

    def add(obj_num: int, body: str) -> None:
        offsets.append(len(out))
        out.extend(f"{obj_num} 0 obj\n{body}\nendobj\n".encode("latin-1"))

    page_ids = [4 + 2 * i for i in range(len(pages))]
    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    add(1, "<< /Type /Catalog /Pages 2 0 R >>")
    add(2, f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>")
    add(3, "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for index, lines in enumerate(pages):
        page_id = 4 + 2 * index
        content_id = page_id + 1
        add(
            page_id,
            "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            "/Resources << /Font << /F1 3 0 R >> >> "
            f"/Contents {content_id} 0 R >>",
        )
        parts = ["BT", "/F1 12 Tf", "50 750 Td"]
        for line_num, line in enumerate(lines):
            escaped = line.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
            if line_num:
                parts.append("0 -16 Td")
            parts.append(f"({escaped}) Tj")
        parts.append("ET")
        stream = "\n".join(parts)
        add(
            content_id,
            f"<< /Length {len(stream.encode('latin-1'))} >>\nstream\n{stream}\nendstream",
        )

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(offsets)}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    out.extend(
        f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


@dataclass
class KeywordEmbeddings:
    """Deterministic 3-D embeddings: [oop, python, weather]."""

    @property
    def dimension(self) -> int:
        return 3

    def embed(self, texts):
        vectors = []
        for text in texts:
            lower = text.lower()
            vec = np.array(
                [
                    1.0 if "oop" in lower or "object" in lower else 0.0,
                    1.0 if "python" in lower else 0.0,
                    1.0 if "weather" in lower or "rain" in lower else 0.0,
                ],
                dtype=np.float32,
            )
            if not vec.any():
                vec = np.array([0.1, 0.1, 0.1], dtype=np.float32)
            vec /= np.linalg.norm(vec)
            vectors.append(vec)
        return np.asarray(vectors, dtype=np.float32)


class StubGenerator:
    def __init__(self, response: str = "Encapsulation [1].") -> None:
        self.response = response
        self.calls = 0

    def generate(self, question, passages):
        self.calls += 1
        return self.response


class DocumentTests(unittest.TestCase):
    def test_extract_pages_preserves_page_numbers(self):
        pdf = make_pdf(
            [
                ["The four principles of OOP.", "Encapsulation and inheritance."],
                ["Python is a programming language."],
            ]
        )
        pages = extract_pages(pdf)
        self.assertEqual([p.page_number for p in pages], [1, 2])
        self.assertIn("four principles of OOP", pages[0].text)
        self.assertIn("Python", pages[1].text)

    def test_chunk_pages_keeps_document_and_page(self):
        pages = [PageText(page_number=1, text="word " * 40), PageText(page_number=3, text="other " * 40)]
        chunks = chunk_pages(pages, source="notes.pdf", chunk_size=60, overlap=10)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(c.source == "notes.pdf" for c in chunks))
        self.assertEqual({c.page for c in chunks}, {1, 3})
        self.assertTrue(all(len(c.text) <= 60 for c in chunks))

    def test_split_text_validation_and_overlap(self):
        with self.assertRaises(ValueError):
            split_text("hello", chunk_size=10, overlap=10)
        with self.assertRaises(ValueError):
            split_text("hello", chunk_size=0)
        pieces = split_text("alpha beta gamma delta epsilon", chunk_size=16, overlap=6)
        self.assertGreater(len(pieces), 1)
        self.assertTrue(all(piece.strip() for piece in pieces))
        self.assertIn("beta", pieces[0] + " " + pieces[1])


class VectorStoreTests(unittest.TestCase):
    def test_faiss_ranks_most_similar_chunk(self):
        store = FAISSVectorStore(dimension=3)
        chunks = [
            Chunk(text="weather", source="a.pdf", page=1),
            Chunk(text="python", source="b.pdf", page=2),
            Chunk(text="oop", source="c.pdf", page=3),
        ]
        embeddings = np.array(
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32
        )
        store.add(embeddings, chunks)
        hits = store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32), k=3)
        self.assertEqual(hits[0].chunk.text, "oop")
        self.assertEqual(hits[0].chunk.source, "c.pdf")
        self.assertEqual(hits[0].chunk.page, 3)
        self.assertAlmostEqual(hits[0].score, 1.0, places=5)
        store.clear()
        self.assertEqual(len(store), 0)
        self.assertEqual(store.search(np.array([1.0, 0.0, 0.0], dtype=np.float32)), [])


class PipelineTests(unittest.TestCase):
    def test_answer_uses_retrieved_context_and_citations(self):
        generator = StubGenerator("The four principles are encapsulation [1].")
        pipeline = RAGPipeline(embeddings=KeywordEmbeddings(), generator=generator)
        pdf = make_pdf([["The four principles of OOP are encapsulation, inheritance, polymorphism, abstraction."]])
        count = pipeline.add_document(pdf, "oop_notes.pdf")
        self.assertEqual(count, 1)

        result = pipeline.answer("What are the four principles of OOP?")
        self.assertFalse(result.not_found)
        self.assertIn("encapsulation", result.answer)
        self.assertEqual(generator.calls, 1)
        self.assertEqual(result.sources[0].chunk.source, "oop_notes.pdf")
        self.assertEqual(result.sources[0].chunk.page, 1)

    def test_missing_information_returns_exact_not_found_message(self):
        generator = StubGenerator("General knowledge answer that should never be used.")
        pipeline = RAGPipeline(embeddings=KeywordEmbeddings(), generator=generator)
        pdf = make_pdf([["Python is a programming language."]])
        pipeline.add_document(pdf, "notes.pdf")

        result = pipeline.answer("Will it rain in Paris tomorrow?")
        self.assertTrue(result.not_found)
        self.assertEqual(result.answer, NOT_FOUND_MESSAGE)
        self.assertEqual(generator.calls, 0)
        # Low-scoring passages are still returned for transparency.
        self.assertGreater(len(result.sources), 0)

    def test_generator_not_found_response_is_honored(self):
        generator = StubGenerator(NOT_FOUND_MESSAGE)
        pipeline = RAGPipeline(embeddings=KeywordEmbeddings(), generator=generator)
        pipeline.add_document(make_pdf([["Encapsulation is an OOP principle."]]), "notes.pdf")
        result = pipeline.answer("What is encapsulation?")
        self.assertTrue(result.not_found)
        self.assertEqual(result.answer, NOT_FOUND_MESSAGE)

    def test_empty_pipeline_returns_not_found(self):
        pipeline = RAGPipeline(embeddings=KeywordEmbeddings(), generator=StubGenerator())
        result = pipeline.answer("Anything?")
        self.assertTrue(result.not_found)
        self.assertEqual(result.answer, NOT_FOUND_MESSAGE)
        self.assertEqual(result.sources, [])

    def test_clear_removes_documents(self):
        pipeline = RAGPipeline(embeddings=KeywordEmbeddings(), generator=StubGenerator())
        pipeline.add_document(make_pdf([["OOP notes"]]), "notes.pdf")
        pipeline.clear()
        self.assertEqual(pipeline.document_count, 0)
        self.assertEqual(len(pipeline.vectorstore), 0)
        self.assertTrue(pipeline.answer("OOP?").not_found)

    def test_prompt_contains_sources_and_pages(self):
        pipeline = RAGPipeline(embeddings=KeywordEmbeddings(), generator=StubGenerator())
        pipeline.add_document(make_pdf([["Encapsulation hides internal state."]]), "oop.pdf")
        hits = pipeline.retrieve("What is OOP?")
        prompt = build_prompt("What is OOP?", hits)
        self.assertIn("oop.pdf", prompt)
        self.assertIn("Page 1", prompt)
        self.assertIn("[1]", prompt)
        self.assertIn(NOT_FOUND_MESSAGE, prompt)

    def test_gemini_requires_api_key(self):
        with self.assertRaises(ValueError):
            GeminiAnswerGenerator(api_key="")


if __name__ == "__main__":
    unittest.main()
