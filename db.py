"""
SQLite Persistence Layer for KnowBound.

Stores:
  - documents: uploaded/processed PDF metadata and extracted reading-order text
  - generation_runs: seed, model/mode, validation counts, and JSON export path
  - questions: generated & validated Q&A items linked to each run
"""

from __future__ import annotations

import contextlib
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sqlite3
from typing import Any

from config import DB_PATH


def normalize_question_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def compute_question_hash(prompt: str) -> str:
    return hashlib.sha256(normalize_question_text(prompt).encode("utf-8")).hexdigest()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: Path | None = None) -> sqlite3.Connection:
    target = Path(db_path or DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: Path | None = None) -> None:
    with contextlib.closing(get_connection(db_path)) as conn, conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                sha256 TEXT NOT NULL UNIQUE,
                page_count INTEGER NOT NULL,
                char_count INTEGER NOT NULL,
                extracted_text TEXT NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS generation_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id INTEGER NOT NULL,
                seed INTEGER NOT NULL,
                model_used TEXT NOT NULL,
                mode TEXT NOT NULL,
                requested_count INTEGER NOT NULL,
                validated_count INTEGER NOT NULL,
                rejected_count INTEGER NOT NULL,
                export_path TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS questions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id INTEGER NOT NULL,
                document_id INTEGER,
                question_index INTEGER NOT NULL,
                q_type TEXT NOT NULL,
                room_type TEXT NOT NULL DEFAULT 'treasure_chamber',
                topic TEXT NOT NULL,
                prompt TEXT NOT NULL,
                question_hash TEXT,
                choices_json TEXT NOT NULL,
                answer_json TEXT NOT NULL,
                challenge_json TEXT NOT NULL DEFAULT '{}',
                explanation TEXT NOT NULL,
                source_excerpt TEXT NOT NULL,
                source_quote TEXT NOT NULL DEFAULT '',
                relevance_score REAL NOT NULL,
                is_valid INTEGER NOT NULL,
                validation_notes TEXT NOT NULL,
                FOREIGN KEY (run_id) REFERENCES generation_runs(id) ON DELETE CASCADE,
                FOREIGN KEY (document_id) REFERENCES documents(id) ON DELETE CASCADE
            );
            """
        )
        # Lightweight column migration if upgrading an older database file
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(questions)").fetchall()
        }
        if "room_type" not in cols:
            conn.execute(
                "ALTER TABLE questions ADD COLUMN room_type TEXT NOT NULL DEFAULT 'treasure_chamber'"
            )
        if "challenge_json" not in cols:
            conn.execute(
                "ALTER TABLE questions ADD COLUMN challenge_json TEXT NOT NULL DEFAULT '{}'"
            )
        if "document_id" not in cols:
            conn.execute("ALTER TABLE questions ADD COLUMN document_id INTEGER")
        if "question_hash" not in cols:
            conn.execute("ALTER TABLE questions ADD COLUMN question_hash TEXT")
        if "source_quote" not in cols:
            conn.execute(
                "ALTER TABLE questions ADD COLUMN source_quote TEXT NOT NULL DEFAULT ''"
            )

        # Backfill document_id from generation_runs
        conn.execute(
            """
            UPDATE questions
            SET document_id = (
                SELECT r.document_id FROM generation_runs r WHERE r.id = questions.run_id
            )
            WHERE document_id IS NULL
            """
        )

        # Backfill question_hash from prompt
        missing_hash_rows = conn.execute(
            "SELECT id, prompt FROM questions WHERE question_hash IS NULL OR question_hash = ''"
        ).fetchall()
        for row in missing_hash_rows:
            conn.execute(
                "UPDATE questions SET question_hash = ? WHERE id = ?",
                (compute_question_hash(row["prompt"]), row["id"]),
            )

        # Backfill source_quote from source_excerpt
        conn.execute(
            """
            UPDATE questions
            SET source_quote = source_excerpt
            WHERE source_quote = '' AND source_excerpt != ''
            """
        )

        # Deduplicate any pre-existing valid rows with identical (document_id, question_hash),
        # keeping the lowest id and marking newer duplicates invalid so unique index creation succeeds.
        conn.execute(
            """
            UPDATE questions
            SET is_valid = 0,
                validation_notes = CASE
                    WHEN validation_notes = '' OR validation_notes = 'ok' THEN 'duplicate_migrated'
                    ELSE validation_notes || '; duplicate_migrated'
                END
            WHERE is_valid = 1
              AND document_id IS NOT NULL
              AND question_hash IS NOT NULL
              AND id NOT IN (
                  SELECT MIN(id)
                  FROM questions
                  WHERE is_valid = 1
                    AND document_id IS NOT NULL
                    AND question_hash IS NOT NULL
                  GROUP BY document_id, question_hash
              )
            """
        )

        conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_questions_doc_hash
            ON questions(document_id, question_hash)
            WHERE is_valid = 1 AND question_hash IS NOT NULL
            """
        )


def save_document(
    filename: str,
    sha256: str,
    page_count: int,
    extracted_text: str,
    db_path: Path | None = None,
) -> int:
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn, conn:
        existing = conn.execute(
            "SELECT id FROM documents WHERE sha256 = ?", (sha256,)
        ).fetchone()
        if existing:
            return int(existing["id"])

        cur = conn.execute(
            """
            INSERT INTO documents (filename, sha256, page_count, char_count, extracted_text, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (filename, sha256, page_count, len(extracted_text), extracted_text, _utc_now()),
        )
        return int(cur.lastrowid)


def create_run(
    document_id: int,
    seed: int,
    model_used: str,
    mode: str,
    requested_count: int,
    validated_count: int,
    rejected_count: int,
    export_path: str,
    db_path: Path | None = None,
) -> int:
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn, conn:
        cur = conn.execute(
            """
            INSERT INTO generation_runs (
                document_id, seed, model_used, mode,
                requested_count, validated_count, rejected_count,
                export_path, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                document_id,
                seed,
                model_used,
                mode,
                requested_count,
                validated_count,
                rejected_count,
                export_path,
                _utc_now(),
            ),
        )
        return int(cur.lastrowid)


def save_questions(
    run_id: int,
    questions: list[dict[str, Any]],
    is_valid: bool,
    db_path: Path | None = None,
    document_id: int | None = None,
) -> None:
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn, conn:
        resolved_doc_id = document_id
        if resolved_doc_id is None:
            run_row = conn.execute(
                "SELECT document_id FROM generation_runs WHERE id = ?", (run_id,)
            ).fetchone()
            if run_row:
                resolved_doc_id = int(run_row["document_id"])

        for idx, q in enumerate(questions):
            prompt = str(q.get("prompt", ""))
            q_hash = compute_question_hash(prompt)
            source_quote = str(q.get("source_quote") or q.get("source_excerpt") or "")
            source_excerpt = str(q.get("source_excerpt") or source_quote)
            challenge_meta = {
                "match_prompt": q.get("match_prompt", ""),
                "match_pairs": q.get("match_pairs", []),
                "sequence_steps": q.get("sequence_steps", []),
                "boss_rounds": q.get("boss_rounds", []),
            }
            conn.execute(
                """
                INSERT INTO questions (
                    run_id, document_id, question_index, q_type, room_type, topic, prompt,
                    question_hash, choices_json, answer_json, challenge_json, explanation,
                    source_excerpt, source_quote, relevance_score, is_valid, validation_notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    resolved_doc_id,
                    int(q.get("index", idx)),
                    str(q.get("type", "identification")),
                    str(q.get("room_type", "treasure_chamber")),
                    str(q.get("topic", "General")),
                    prompt,
                    q_hash,
                    json.dumps(q.get("choices", []), ensure_ascii=False),
                    json.dumps(q.get("answer", ""), ensure_ascii=False),
                    json.dumps(challenge_meta, ensure_ascii=False),
                    str(q.get("explanation", "")),
                    source_excerpt,
                    source_quote,
                    float(q.get("relevance_score", 0.0)),
                    1 if is_valid else 0,
                    str(q.get("validation_notes", "ok" if is_valid else "rejected")),
                ),
            )


def get_existing_questions_for_document(
    document_id: int,
    db_path: Path | None = None,
) -> list[dict[str, Any]]:
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn, conn:
        rows = conn.execute(
            """
            SELECT id, prompt, question_hash, topic, source_quote
            FROM questions
            WHERE document_id = ? AND is_valid = 1
            ORDER BY id ASC
            """,
            (document_id,),
        ).fetchall()
        return [dict(row) for row in rows]


def get_run_payload(run_id: int, db_path: Path | None = None) -> dict[str, Any] | None:
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn, conn:
        run_row = conn.execute(
            """
            SELECT r.*, d.filename, d.sha256, d.page_count, d.char_count
            FROM generation_runs r
            JOIN documents d ON d.id = r.document_id
            WHERE r.id = ?
            """,
            (run_id,),
        ).fetchone()
        if not run_row:
            return None

        q_rows = conn.execute(
            """
            SELECT * FROM questions
            WHERE run_id = ? AND is_valid = 1
            ORDER BY question_index ASC, id ASC
            """,
            (run_id,),
        ).fetchall()

        questions_out = []
        for idx, row in enumerate(q_rows):
            challenge_meta = json.loads(row["challenge_json"] or "{}")
            source_quote = row["source_quote"] or row["source_excerpt"]
            q_item: dict[str, Any] = {
                "id": f"q_{run_id}_{idx + 1}",
                "index": idx,
                "type": row["q_type"],
                "room_type": row["room_type"],
                "topic": row["topic"],
                "prompt": row["prompt"],
                "choices": json.loads(row["choices_json"]),
                "answer": json.loads(row["answer_json"]),
                "explanation": row["explanation"],
                "source_excerpt": row["source_excerpt"],
                "source_quote": source_quote,
                "relevance_score": round(float(row["relevance_score"]), 3),
            }
            if challenge_meta.get("match_prompt"):
                q_item["match_prompt"] = challenge_meta["match_prompt"]
            if challenge_meta.get("match_pairs"):
                q_item["match_pairs"] = challenge_meta["match_pairs"]
            if challenge_meta.get("sequence_steps"):
                q_item["sequence_steps"] = challenge_meta["sequence_steps"]
            if challenge_meta.get("boss_rounds"):
                q_item["boss_rounds"] = challenge_meta["boss_rounds"]
            questions_out.append(q_item)

        return {
            "schema_version": "1.0",
            "run_id": int(run_row["id"]),
            "seed": int(run_row["seed"]),
            "generated_at": run_row["created_at"],
            "mode": run_row["mode"],
            "model": run_row["model_used"],
            "source_document": {
                "filename": run_row["filename"],
                "sha256": run_row["sha256"],
                "page_count": int(run_row["page_count"]),
                "char_count": int(run_row["char_count"]),
            },
            "dungeon_config": {
                "question_count": len(questions_out),
                "recommended_challenge_rooms": max(0, len(questions_out) - 1),
                "has_boss_room": len(questions_out) >= 1,
                "total_rooms": 1 + len(questions_out) if len(questions_out) >= 1 else 2,
            },
            "validation_summary": {
                "requested": int(run_row["requested_count"]),
                "validated": int(run_row["validated_count"]),
                "rejected": int(run_row["rejected_count"]),
            },
            "questions": questions_out,
        }


def get_latest_run_payload(db_path: Path | None = None) -> dict[str, Any] | None:
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn, conn:
        row = conn.execute(
            "SELECT id FROM generation_runs ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        return get_run_payload(int(row["id"]), db_path)


def list_runs(limit: int = 25, db_path: Path | None = None) -> list[dict[str, Any]]:
    init_db(db_path)
    with contextlib.closing(get_connection(db_path)) as conn, conn:
        rows = conn.execute(
            """
            SELECT r.id, r.seed, r.mode, r.model_used, r.requested_count,
                   r.validated_count, r.rejected_count, r.export_path,
                   r.created_at, d.filename, d.page_count
            FROM generation_runs r
            JOIN documents d ON d.id = r.document_id
            ORDER BY r.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]


def export_run_json(payload: dict[str, Any], target_paths: list[Path]) -> list[str]:
    written: list[str] = []
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    for path in target_paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(serialized, encoding="utf-8")
        written.append(str(path))
    return written
