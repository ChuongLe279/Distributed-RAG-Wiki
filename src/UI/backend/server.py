"""Serve the local Wikipedia question form and its retrieval endpoint."""
import json
import logging
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from deltalake import DeltaTable

UI = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(UI.parent))
from online.retrieval import OnlineRetrieval, storage_options

ASSETS = {
    "/": ("page/user.html", "text/html"),
    "/user.html": ("page/user.html", "text/html"),
    "/dashboard.html": ("page/dashboard.html", "text/html"),
    "/frontend/js/dashboard.js": ("frontend/js/dashboard.js", "text/javascript"),
    "/style.css": ("frontend/css/style.css", "text/css"),
    "/app.js": ("frontend/js/app.js", "text/javascript"),
    "/frontend/css/style.css": ("frontend/css/style.css", "text/css"),
    "/frontend/js/app.js": ("frontend/js/app.js", "text/javascript"),
}

PREVIEW_ORIGINS = {"http://localhost:3000", "http://127.0.0.1:3000"}


class QuestionHandler(BaseHTTPRequestHandler):
    retrieval = OnlineRetrieval()
    model_lock = Lock()

    def end_headers(self):
        origin = self.headers.get("Origin")
        if self.path in ("/ask", "/stats") and origin in PREVIEW_ORIGINS:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
        super().end_headers()

    def do_OPTIONS(self):
        if self.path != "/ask" or self.headers.get("Origin") not in PREVIEW_ORIGINS:
            self.send_error(403)
            return
        self.send_response(204)
        self.send_header("Access-Control-Allow-Methods", "POST")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def reply(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def json_reply(self, status, payload):
        self.reply(status, "application/json", json.dumps(payload, ensure_ascii=False).encode())

    def do_GET(self):
        if self.path == "/stats":
            source = self.retrieval.parquet
            if source.startswith("s3://"):
                gold = source.rstrip("/").rpartition("/")[0]
                tables = {"articles": f"{gold}/full_article", "chunks": f"{gold}/chunks"}
                options = storage_options()
            else:
                delta_dir = Path(source).parent
                tables = {name: str(delta_dir / name) for name in ("articles", "chunks")}
                options = None
            try:
                counts = {name: DeltaTable(path, storage_options=options).to_pyarrow_dataset()
                          .count_rows() for name, path in tables.items()}
            except Exception:
                logging.exception("Could not read Delta counts")
                self.json_reply(503, {"error": "Không đọc được số liệu từ bảng Delta."})
                return
            self.json_reply(200, counts)
            return
        asset = ASSETS.get(self.path.partition("?")[0])
        if asset is None:
            self.send_error(404)
            return
        path, content_type = asset
        self.reply(200, content_type, (UI / path).read_bytes())

    def do_POST(self):
        if self.path != "/ask":
            self.send_error(404)
            return
        if self.headers.get_content_type() != "application/json":
            self.json_reply(415, {"error": "Yêu cầu phải dùng JSON."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 65536:
                raise ValueError
            payload = json.loads(self.rfile.read(size))
            question = payload.get("question") if isinstance(payload, dict) else None
            if not isinstance(question, str) or not 0 < len(question.strip()) <= 4000:
                raise ValueError
        except ValueError:
            self.json_reply(400, {"error": "Vui lòng nhập câu hỏi từ 1 đến 4000 ký tự."})
            return
        try:
            with self.model_lock:
                result = self.retrieval.answer_with_sources(question.strip())
        except Exception as exc:
            logging.exception("Retrieval failed")
            detail = str(exc)
            for name in ("GEMINI_API_KEY", "GEMINI_API", "GOOGLE_API_KEY", "HF_TOKEN"):
                secret = os.getenv(name)
                if secret:
                    detail = detail.replace(secret, "[đã ẩn]")
            self.json_reply(503, {"error": f"Tra cứu thất bại.\n{type(exc).__name__}: {detail}"})
            return
        self.json_reply(200, result)


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 8000), QuestionHandler) as server:
        print("Open http://127.0.0.1:8000", flush=True)
        server.serve_forever()
