"""
KnowBound Backend Pipeline CLI & Local HTTP Service.

Usage (CLI):
  python3 server.py --pdf sample_study_guide.pdf --count 6 --seed 42

Usage (HTTP Server for Godot 4.6 integration):
  python3 server.py --serve
"""

from __future__ import annotations

import argparse
from email.parser import BytesParser
from email.policy import default as email_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import tempfile
from typing import Any
from urllib.parse import urlparse

from config import (
    DEFAULT_QUESTION_COUNT,
    EXPORT_DIR,
    GODOT_DATA_PATH,
    SERVER_HOST,
    SERVER_PORT,
    get_api_key,
    is_placeholder_key,
)
from db import (
    create_run,
    export_run_json,
    get_existing_questions_for_document,
    get_latest_run_payload,
    get_run_payload,
    init_db,
    list_runs,
    save_document,
    save_questions,
)
from pdf_processor import PDFValidationError, validate_and_extract_pdf
from question_generator import generate_questions
from validator import validate_questions


def run_pipeline(
    pdf_path: str | Path,
    question_count: int = 0,
    seed: int = 42,
    extra_export_path: Path | None = None,
    sync_godot: bool = True,
) -> dict[str, Any]:
    init_db()
    extraction = validate_and_extract_pdf(pdf_path)

    doc_id = save_document(
        filename=extraction.filename,
        sha256=extraction.sha256,
        page_count=extraction.page_count,
        extracted_text=extraction.text,
    )

    # Load existing questions for this document to prevent duplicates
    existing = get_existing_questions_for_document(doc_id)
    excluded_prompts = [row["prompt"] for row in existing]

    raw_questions, mode, model_used = generate_questions(
        extracted_text=extraction.text,
        count=question_count,
        seed=seed,
        excluded_questions=excluded_prompts,
    )

    valid_questions, rejected_questions = validate_questions(
        raw_questions,
        source_text=extraction.text,
    )

    if not valid_questions:
        raise ValueError(
            "All generated questions failed content validation against the extracted PDF text."
        )

    latest_export = EXPORT_DIR / "questions.json"
    resolved_requested = len(raw_questions) if question_count <= 0 else question_count
    run_id = create_run(
        document_id=doc_id,
        seed=seed,
        model_used=model_used,
        mode=mode,
        requested_count=resolved_requested,
        validated_count=len(valid_questions),
        rejected_count=len(rejected_questions),
        export_path=str(latest_export),
    )

    save_questions(run_id, valid_questions, is_valid=True)
    if rejected_questions:
        save_questions(run_id, rejected_questions, is_valid=False)

    payload = get_run_payload(run_id)
    assert payload is not None

    targets = [latest_export, EXPORT_DIR / f"run_{run_id}.json"]
    if extra_export_path is not None:
        targets.append(extra_export_path)
    if sync_godot and GODOT_DATA_PATH.parent.exists():
        targets.append(GODOT_DATA_PATH)

    payload["exported_files"] = export_run_json(payload, targets)
    return payload


class KnowBoundRequestHandler(BaseHTTPRequestHandler):
    server_version = "KnowBoundHTTP/1.0"

    def _send_json(self, status: int, body: Any) -> None:
        raw = json.dumps(body, indent=2, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()
        self.wfile.write(raw)

    def do_OPTIONS(self) -> None:
        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path.rstrip("/") or "/"

        if path == "/health":
            key = get_api_key()
            self._send_json(
                HTTPStatus.OK,
                {
                    "status": "ok",
                    "ai_key_configured": not is_placeholder_key(key),
                    "mode": "offline_fallback" if is_placeholder_key(key) else "ai",
                },
            )
            return

        if path == "/api/questions/latest":
            payload = get_latest_run_payload()
            if payload is None:
                self._send_json(
                    HTTPStatus.NOT_FOUND,
                    {"error": "NO_RUNS", "message": "No processed PDF runs found yet."},
                )
                return
            self._send_json(HTTPStatus.OK, payload)
            return

        if path == "/api/runs":
            self._send_json(HTTPStatus.OK, {"runs": list_runs()})
            return

        if path.startswith("/api/runs/"):
            run_str = path.split("/")[-1]
            if not run_str.isdigit():
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "INVALID_RUN_ID"})
                return
            payload = get_run_payload(int(run_str))
            if payload is None:
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "RUN_NOT_FOUND"})
                return
            self._send_json(HTTPStatus.OK, payload)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND", "path": path})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path.rstrip("/") != "/api/process":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": "NOT_FOUND"})
            return

        content_length = int(self.headers.get("Content-Length", "0"))
        if content_length <= 0:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": "EMPTY_BODY", "message": "Request body is empty."},
            )
            return

        body_bytes = self.rfile.read(content_length)
        content_type = self.headers.get("Content-Type", "")

        try:
            if "multipart/form-data" in content_type:
                raw_msg = (
                    f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1")
                    + body_bytes
                )
                msg = BytesParser(policy=email_policy).parsebytes(raw_msg)
                pdf_bytes: bytes | None = None
                filename = "upload.pdf"
                q_count = 0
                seed = 42

                for part in msg.iter_parts():
                    name = part.get_param("name", header="content-disposition")
                    if name == "file":
                        pdf_bytes = part.get_payload(decode=True)
                        filename = part.get_filename() or filename
                    elif name == "question_count":
                        q_count = int(part.get_content().strip())
                    elif name == "seed":
                        seed = int(part.get_content().strip())

                if pdf_bytes is None:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "MISSING_FILE", "message": "Multipart form must include 'file'."},
                    )
                    return

                with tempfile.TemporaryDirectory() as tmpdir:
                    tmp_pdf = Path(tmpdir) / Path(filename).name
                    tmp_pdf.write_bytes(pdf_bytes)
                    payload = run_pipeline(tmp_pdf, question_count=q_count, seed=seed)
                    self._send_json(HTTPStatus.OK, payload)
                    return
            else:
                data = json.loads(body_bytes.decode("utf-8"))
                pdf_path = data.get("pdf_path")
                if not pdf_path:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "MISSING_PDF_PATH", "message": "Provide 'pdf_path' in JSON body."},
                    )
                    return
                q_count = int(data.get("question_count", 0))
                seed = int(data.get("seed", 42))
                payload = run_pipeline(pdf_path, question_count=q_count, seed=seed)
                self._send_json(HTTPStatus.OK, payload)
                return

        except PDFValidationError as exc:
            self._send_json(
                HTTPStatus.BAD_REQUEST,
                {"error": exc.code, "message": exc.message},
            )
        except Exception as exc:
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "PIPELINE_ERROR", "message": str(exc)},
            )


def serve(host: str = SERVER_HOST, port: int = SERVER_PORT) -> None:
    init_db()
    server = ThreadingHTTPServer((host, port), KnowBoundRequestHandler)
    key_status = "PLACEHOLDER (offline fallback active)" if is_placeholder_key() else "CONFIGURED (AI active)"
    print(f"KnowBound HTTP Service listening on http://{host}:{port}")
    print(f"AI API Key Status: {key_status}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down KnowBound HTTP Service.")
        server.server_close()


def main() -> int:
    parser = argparse.ArgumentParser(description="KnowBound Backend CLI & HTTP Server")
    parser.add_argument("--pdf", type=str, help="Path to a PDF file to process into questions JSON")
    parser.add_argument("--count", type=int, default=0, help="Number of questions (0 = Auto scale to PDF)")
    parser.add_argument("--seed", type=int, default=42, help="Seed passed into generation & dungeon JSON")
    parser.add_argument("--out", type=str, default=None, help="Optional extra JSON export path")
    parser.add_argument("--serve", action="store_true", help="Run the local HTTP service")
    parser.add_argument("--host", type=str, default=SERVER_HOST)
    parser.add_argument("--port", type=int, default=SERVER_PORT)
    args = parser.parse_args()

    if args.serve:
        serve(args.host, args.port)
        return 0

    if not args.pdf:
        parser.print_help()
        return 1

    try:
        payload = run_pipeline(
            pdf_path=args.pdf,
            question_count=args.count,
            seed=args.seed,
            extra_export_path=Path(args.out) if args.out else None,
        )
    except PDFValidationError as exc:
        print(f"[PDF Validation Failed] {exc.code}: {exc.message}", file=sys.stderr)
        return 2

    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
