"""Lightweight HTTP server serving the HTML frontend and the RAG API.

Run with ``python server.py`` and open http://localhost:8502
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import urllib.request
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

from dotenv import load_dotenv

from rag import DEFAULT_GEMINI_MODEL, DEFAULT_MIN_SCORE, DEFAULT_TOP_K, RAGPipeline

load_dotenv()

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
DEFAULT_PORT = 8502
MAX_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB

_lock = threading.Lock()
_pipeline: RAGPipeline | None = None


def get_pipeline() -> RAGPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = RAGPipeline(top_k=DEFAULT_TOP_K, min_score=DEFAULT_MIN_SCORE)
    return _pipeline


def status_payload() -> dict:
    pipeline = get_pipeline()
    return {
        "documents": pipeline.documents,
        "chunk_count": len(pipeline.vectorstore),
    }


class RAGHandler(BaseHTTPRequestHandler):
    server_version = "DocumentRAG/1.0"

    def log_message(self, format: str, *args) -> None:
        # Keep console output clean; uncomment for request logs.
        pass

    def _cors_headers(self) -> None:
        # Allows frontend/index.html to talk to this server when double-clicked
        # directly from disk (file://).
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def _send_json(self, payload: dict, status: int = HTTPStatus.OK) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self._cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, name: str) -> None:
        content_types = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".svg": "image/svg+xml",
            ".ico": "image/x-icon",
        }
        path = (FRONTEND_DIR / name).resolve()
        if FRONTEND_DIR not in path.parents or not path.is_file():
            self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
            return
        data = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header(
            "Content-Type", content_types.get(path.suffix, "application/octet-stream")
        )
        self.send_header("Content-Length", str(len(data)))
        self._cors_headers()
        self.end_headers()
        self.wfile.write(data)

    def _read_body(self) -> bytes:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError as exc:
            raise ValueError("Invalid Content-Length header.") from exc
        if length < 0 or length > MAX_UPLOAD_BYTES:
            raise ValueError("Request body is too large (maximum 50 MB).")
        return self.rfile.read(length)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self._cors_headers()
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/status":
            with _lock:
                self._send_json(status_payload())
            return
        if parsed.path == "/":
            self._send_file("index.html")
            return
        if parsed.path in ("/index.html", "/style.css", "/app.js"):
            self._send_file(parsed.path.lstrip("/"))
            return
        if parsed.path == "/favicon.ico":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.end_headers()
            return
        self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/api/upload":
                self._handle_upload(parsed)
            elif parsed.path == "/api/ask":
                self._handle_ask()
            elif parsed.path == "/api/clear":
                with _lock:
                    get_pipeline().clear()
                self._send_json(status_payload())
            else:
                self._send_json({"error": "Not found"}, HTTPStatus.NOT_FOUND)
        except (ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            self._send_json({"error": str(exc)}, HTTPStatus.INTERNAL_SERVER_ERROR)

    def _handle_upload(self, parsed) -> None:
        query = parse_qs(parsed.query)
        filename = unquote(query.get("filename", [""])[0]).strip()
        if not filename:
            raise ValueError("Missing filename query parameter.")
        if not filename.lower().endswith(".pdf"):
            raise ValueError("Only PDF files are supported.")
        data = self._read_body()
        if not data:
            raise ValueError("Uploaded file is empty.")

        with _lock:
            count = get_pipeline().add_document(data, filename)
            payload = status_payload()
        payload["filename"] = filename
        payload["chunks"] = count
        if count == 0:
            payload["warning"] = f"No readable text found in {filename}."
        self._send_json(payload)

    def _handle_ask(self) -> None:
        body = json.loads(self._read_body().decode("utf-8"))
        question = str(body.get("question", "")).strip()
        if not question:
            raise ValueError("Please enter a question.")
        api_key = str(body.get("api_key", "") or os.getenv("GEMINI_API_KEY", "")).strip()
        model = str(body.get("model") or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL).strip()
        try:
            top_k = int(body.get("top_k", DEFAULT_TOP_K))
            min_score = float(body.get("min_score", DEFAULT_MIN_SCORE))
        except (TypeError, ValueError) as exc:
            raise ValueError("Invalid retrieval settings.") from exc

        with _lock:
            result = get_pipeline().answer(
                question,
                api_key=api_key,
                model=model,
                top_k=top_k,
                min_score=min_score,
            )
        self._send_json(
            {
                "answer": result.answer,
                "not_found": result.not_found,
                "sources": [
                    {
                        "text": hit.chunk.text,
                        "source": hit.chunk.source,
                        "page": hit.chunk.page,
                        "score": round(hit.score, 4),
                    }
                    for hit in result.sources
                ],
            }
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG HTML frontend server")
    parser.add_argument("--host", default=os.getenv("RAG_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("RAG_PORT", str(DEFAULT_PORT))))
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 0 if a server is already responding on this port, else exit 1.",
    )
    args = parser.parse_args()

    if args.check:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{args.port}/api/status", timeout=2
            ):
                sys.exit(0)
        except Exception:
            sys.exit(1)

    # Load the embedding model once at startup instead of on the first request.
    get_pipeline()
    server = ThreadingHTTPServer((args.host, args.port), RAGHandler)
    pid_file = Path(__file__).resolve().parent / ".server.pid"
    owns_pid_file = args.port == DEFAULT_PORT
    if owns_pid_file:
        pid_file.write_text(str(os.getpid()), encoding="utf-8")
    print(f"Document QA frontend: http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
    finally:
        server.server_close()
        if owns_pid_file:
            pid_file.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
