"""Streamlit UI for the Document-Based Question Answering System (RAG)."""

from __future__ import annotations

import hashlib
import os

import streamlit as st
from dotenv import load_dotenv

from rag import DEFAULT_GEMINI_MODEL, RAGPipeline

load_dotenv()

st.set_page_config(
    page_title="Document QA (RAG)",
    page_icon="📄",
    layout="wide",
)


def initial_api_key() -> str:
    try:
        secret = st.secrets.get("GEMINI_API_KEY", "")
    except Exception:
        secret = ""
    return os.getenv("GEMINI_API_KEY", "") or secret or ""


def get_pipeline() -> RAGPipeline:
    if "pipeline" not in st.session_state:
        st.session_state.pipeline = RAGPipeline()
        st.session_state.indexed_files: dict[str, str] = {}
    return st.session_state.pipeline


pipeline = get_pipeline()

with st.sidebar:
    st.header("Settings")
    if "api_key" not in st.session_state:
        st.session_state.api_key = initial_api_key()

    st.text_input(
        "Gemini API key",
        type="password",
        key="api_key",
        help="Get a key from https://aistudio.google.com/apikey or set GEMINI_API_KEY in .env",
    )
    model = st.text_input("Gemini model", value=os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL))
    top_k = st.slider("Passages to retrieve", min_value=1, max_value=8, value=4)
    min_score = st.slider(
        "Minimum relevance score",
        min_value=0.0,
        max_value=0.8,
        value=0.32,
        step=0.02,
        help="Lower = more permissive, higher = stricter. Raises the not-found rate.",
    )

    st.divider()
    st.caption("Indexed documents")
    if pipeline.documents:
        for name, count in pipeline.documents.items():
            st.write(f"- {name} ({count} chunks)")
    else:
        st.caption("None yet")

    if st.button("Clear documents", use_container_width=True):
        pipeline.clear()
        st.session_state.indexed_files.clear()
        st.session_state.pop("result", None)
        st.rerun()

st.title("📄 Document-Based Question Answering (RAG)")
st.write(
    "Upload PDF notes, then ask questions. Answers are generated only from the "
    "retrieved passages, with the source document and page number shown below."
)

uploaded_files = st.file_uploader(
    "Upload PDF documents",
    type=["pdf"],
    accept_multiple_files=True,
)

if uploaded_files:
    new_files = []
    for uploaded in uploaded_files:
        data = uploaded.getvalue()
        digest = hashlib.sha256(data).hexdigest()
        if st.session_state.indexed_files.get(uploaded.name) != digest:
            new_files.append((uploaded.name, data, digest))

    if new_files:
        with st.spinner("Extracting text, chunking and indexing..."):
            try:
                for name, data, digest in new_files:
                    count = pipeline.add_document(data, name)
                    st.session_state.indexed_files[name] = digest
                    if count == 0:
                        st.warning(f"No readable text found in {name}.")
                    else:
                        st.success(f"Indexed {name}: {count} chunks.")
            except Exception as exc:
                st.error(f"Could not process the uploaded PDF: {exc}")

st.caption(
    f"{pipeline.document_count} document(s), {len(pipeline.vectorstore)} indexed chunks."
)

question = st.text_input("Ask a question about your documents")

if st.button("Generate Answer", type="primary"):
    if not pipeline.document_count:
        st.warning("Please upload at least one PDF document first.")
    elif not question.strip():
        st.warning("Please enter a question.")
    elif not st.session_state.api_key.strip():
        st.warning(
            "Please enter your Gemini API key in the sidebar (or set GEMINI_API_KEY in .env)."
        )
    else:
        with st.spinner("Retrieving passages and generating answer..."):
            try:
                st.session_state.result = pipeline.answer(
                    question,
                    api_key=st.session_state.api_key,
                    model=model.strip() or DEFAULT_GEMINI_MODEL,
                    top_k=top_k,
                    min_score=min_score,
                )
            except Exception as exc:
                st.session_state.pop("result", None)
                st.error(f"Answer generation failed: {exc}")

result = st.session_state.get("result")
if result is not None:
    st.divider()
    if result.not_found:
        st.warning(result.answer)
        st.caption(
            "No retrieved passage was relevant enough to answer this question "
            "from the uploaded documents."
        )
    else:
        st.subheader("Answer")
        st.write(result.answer)

    st.subheader("Retrieved Passages")
    if not result.sources:
        st.info("No passages were retrieved.")
    for index, hit in enumerate(result.sources, start=1):
        label = (
            f"[{index}] {hit.chunk.source} — Page {hit.chunk.page} "
            f"(similarity: {hit.score:.3f})"
        )
        with st.expander(label, expanded=index == 1):
            st.write(hit.chunk.text)
