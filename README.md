# Document-Based Question Answering System (RAG)

A small web application that reads your own PDF documents, retrieves the most
relevant passages, and answers questions using **only** those passages — with source
document and page-number citations. It includes a standalone **HTML/CSS/JS frontend**
served by a lightweight Python server, plus an equivalent **Streamlit** UI. When the
documents do not contain the answer, it honestly replies:

> The answer was not found in the provided documents.

## How it works

```text
PDF upload
   -> pypdf extracts text (page by page)
   -> text is split into overlapping chunks, each tagged with document + page
   -> sentence-transformers (all-MiniLM-L6-v2) turns chunks into embeddings
   -> FAISS stores embeddings in memory and ranks passages by cosine similarity
   -> Gemini generates an answer grounded only in the top relevant passages
   -> UI shows the answer, cited passages, document names and page numbers
```

Two safeguards prevent hallucination:

1. **Relevance gate:** if no retrieved passage reaches the minimum similarity score
   (default `0.32`), Gemini is not called and the not-found message is returned.
2. **Grounded prompt:** Gemini is instructed to answer only from the numbered passages,
   cite them with `[1]`, `[2]`, ... and return the exact not-found message otherwise.

## Tech stack

| Component | Technology |
| --- | --- |
| Language | Python 3.10+ |
| Frontend | HTML, CSS, vanilla JavaScript (`frontend/`) |
| Web server | Python standard library (`http.server`, `server.py`) |
| Alternative UI | Streamlit (`app.py`) |
| PDF reading | pypdf |
| Embeddings | sentence-transformers (`all-MiniLM-L6-v2`) |
| Vector search | FAISS (`faiss-cpu`, in-memory) |
| Answer generation | Gemini API (`google-genai`, default `gemini-3.5-flash-lite`) |

## Setup

1. **Clone the repository and enter the project folder**

   ```bash
   git clone <your-repository-url>
   cd RAG
   ```

2. **Create and activate a virtual environment**

   Windows (PowerShell):

   ```bash
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   macOS / Linux:

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

   The first run also downloads the `all-MiniLM-L6-v2` embedding model (~90 MB)
   from Hugging Face into the local cache.

4. **Add a Gemini API key**

   Get a free key from [Google AI Studio](https://aistudio.google.com/apikey), then
   either:

   - copy `.env.example` to `.env` and set `GEMINI_API_KEY=...`, **or**
   - paste the key into the sidebar when the app is running.

   The key is never committed to Git (`.env` is in `.gitignore`).

## Running the HTML frontend (recommended)

**Windows, no terminal:** double-click **`start.bat`**. It starts the local server
silently in the background (no console window stays open) and opens
**http://localhost:8502** in your browser automatically. Double-click `stop.bat`
when you want to shut the server down.

Once that server is running, you can also double-click **`frontend/index.html`**
directly — it detects `file://` and calls `http://127.0.0.1:8502`, so the page works
the same way. If the server isn't running, the page tells you to start it with
`start.bat`.

**From a terminal** (any OS):

```bash
python server.py
```

Then open **http://localhost:8502**. Optional flags: `--host` and `--port`
(or `RAG_HOST` / `RAG_PORT` environment variables).

1. Drop or browse to one or more PDF files on the left and wait for the chunk count confirmation.
2. Paste your Gemini API key in **Settings** (or set `GEMINI_API_KEY` in `.env`).
3. Type a question and click **Generate Answer** (or press `Ctrl + Enter`).
4. Read the answer, then review **Retrieved Passages** for each passage's text,
   source document name, page number, and similarity score.

Adjust **Passages to retrieve** (default 4) and **Minimum relevance** (default 0.32;
raise it for stricter missing-information handling), or click **Clear all** to reset
the in-memory index. No frontend build step or external CDN is required.

## Running the Streamlit UI (alternative)

```bash
streamlit run app.py
```

Open `http://localhost:8501`. It uses the same `rag` package and features.

A ready-to-try sample is included at `sample_docs/oop_notes.pdf`:

| Question | Expected result |
| --- | --- |
| `What are the four principles of OOP?` | Answer with `[1]` citation, page 1 |
| `How is polymorphism achieved?` | Answer with `[2]` citation, page 2 |
| `Will it rain in Tokyo tomorrow?` | `The answer was not found in the provided documents.` |

## Running the tests

```bash
python -m unittest discover -s tests -v
```

The tests are fully offline (deterministic stub embeddings and generator) and cover
PDF extraction, chunking, page attribution, FAISS ranking, grounded answers,
citations, and missing-information behaviour.

## Project structure

```text
start.bat               Double-click launcher (silent server + opens browser)
stop.bat                Stops the background server
server.py               HTTP server for the HTML frontend + /api endpoints
frontend/
  index.html            Page layout
  style.css             Styling
  app.js                Upload, ask, and render logic
app.py                  Streamlit user interface
rag/
  document.py           PDF extraction and page-aware chunking
  embeddings.py         Sentence Transformers wrapper (normalized vectors)
  vectorstore.py        FAISS index with chunk metadata
  generator.py          Grounded Gemini prompt and not-found fallback
  pipeline.py           End-to-end orchestration
tests/
  test_rag.py           Offline unit tests
sample_docs/
  oop_notes.pdf         Small two-page demo document
requirements.txt
.env.example
```
