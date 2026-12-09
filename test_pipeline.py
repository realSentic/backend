"""
Self-contained unit tests for the KnowBound Python backend.
Run with: python3 -m unittest test_pipeline.py -v
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest

import config
from create_sample_pdf import generate_sample_pdf
import db
from pdf_processor import PDFValidationError, validate_and_extract_pdf
from question_generator import generate_questions
from validator import validate_questions


class KnowBoundBackendTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_dir = Path(self.tmp.name)
        self.sample_pdf = generate_sample_pdf(self.tmp_dir / "valid_notes.pdf")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_rejects_non_pdf_extension(self) -> None:
        txt = self.tmp_dir / "notes.txt"
        txt.write_text("Hello world", encoding="utf-8")
        with self.assertRaises(PDFValidationError) as ctx:
            validate_and_extract_pdf(txt)
        self.assertEqual(ctx.exception.code, "INVALID_EXTENSION")

    def test_rejects_corrupted_pdf(self) -> None:
        bad = self.tmp_dir / "corrupt.pdf"
        bad.write_bytes(b"%PDF-1.4\nbroken stream without eof")
        with self.assertRaises(PDFValidationError) as ctx:
            validate_and_extract_pdf(bad)
        self.assertEqual(ctx.exception.code, "CORRUPTED_PDF")

    def test_rejects_password_protected_pdf(self) -> None:
        enc = self.tmp_dir / "locked.pdf"
        enc.write_bytes(
            b"%PDF-1.4\n1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
            b"trailer << /Root 1 0 R /Encrypt 3 0 R >>\n%%EOF"
        )
        with self.assertRaises(PDFValidationError) as ctx:
            validate_and_extract_pdf(enc)
        self.assertEqual(ctx.exception.code, "PASSWORD_PROTECTED")

    def test_rejects_image_only_scanned_pdf(self) -> None:
        img_pdf = self.tmp_dir / "scan.pdf"
        img_pdf.write_bytes(
            b"%PDF-1.4\n"
            b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n"
            b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n"
            b"3 0 obj << /Type /Page /Parent 2 0 R >> endobj\n"
            b"4 0 obj << /Subtype /Image /Length 4 >>\nstream\n1234\nendstream\nendobj\n"
            b"trailer << /Root 1 0 R >>\n%%EOF"
        )
        with self.assertRaises(PDFValidationError) as ctx:
            validate_and_extract_pdf(img_pdf)
        self.assertEqual(ctx.exception.code, "IMAGE_ONLY_SCANNED")

    def test_extracts_valid_pdf_and_generates_validated_questions(self) -> None:
        extracted = validate_and_extract_pdf(self.sample_pdf)
        self.assertEqual(extracted.page_count, 2)
        self.assertIn("Operating System", extracted.text)
        self.assertIn("Virtual Memory", extracted.text)

        os.environ["GEMINI_API_KEY"] = config.AI_API_KEY_PLACEHOLDER
        self.assertTrue(config.is_placeholder_key())

        raw_qs, mode, _ = generate_questions(extracted.text, count=5, seed=101)
        self.assertEqual(mode, "offline_fallback")
        self.assertEqual(len(raw_qs), 5)

        valid, rejected = validate_questions(raw_qs, extracted.text)
        self.assertEqual(len(valid), 5)
        types = {q["type"] for q in valid}
        self.assertTrue(types.issubset({"multiple_choice", "enumeration", "identification"}))
        room_types = [q["room_type"] for q in valid]
        self.assertEqual(room_types[-1], "boss_chamber")
        self.assertEqual(
            set(room_types[:4]),
            {"monster_arena", "treasure_chamber", "ancient_trial", "archers_trial"},
        )

        # Verify different seeds produce randomized challenge room orderings
        raw_qs_alt, _, _ = generate_questions(extracted.text, count=8, seed=202)
        alt_types = [q["room_type"] for q in raw_qs_alt]
        raw_qs_other, _, _ = generate_questions(extracted.text, count=8, seed=909)
        other_types = [q["room_type"] for q in raw_qs_other]
        self.assertEqual(alt_types[-1], "boss_chamber")
        self.assertNotEqual(alt_types, other_types)

        # Verify count=0 (Auto) scales question count dynamically based on PDF text length
        short_text = (
            "Chapter 1: Basics\n"
            "An Algorithm is a finite sequence of well-defined instructions.\n"
            "Core traits include clarity, finiteness, and determinism."
        )
        short_qs, _, _ = generate_questions(short_text, count=0, seed=42)
        long_text = (extracted.text + "\n") * 3
        long_qs, _, _ = generate_questions(long_text, count=0, seed=42)
        self.assertLess(len(short_qs), len(long_qs))

        db_file = self.tmp_dir / "test.db"
        doc_id = db.save_document(
            extracted.filename, extracted.sha256, extracted.page_count, extracted.text, db_file
        )
        run_id = db.create_run(
            doc_id, 101, "deterministic-fallback", mode, 5, len(valid), len(rejected), "out.json", db_file
        )
        db.save_questions(run_id, valid, is_valid=True, db_path=db_file)
        payload = db.get_run_payload(run_id, db_file)
        self.assertIsNotNone(payload)
        self.assertEqual(payload["dungeon_config"]["question_count"], len(valid))
        self.assertTrue("boss_rounds" in payload["questions"][-1])
        json.dumps(payload)

    def test_validator_rejects_ungrounded_or_broken_questions(self) -> None:
        source = "Photosynthesis converts light energy into chemical energy inside chloroplasts."
        bad_qs = [
            {
                "type": "multiple_choice",
                "topic": "Biology",
                "prompt": "Where does photosynthesis occur?",
                "choices": ["Chloroplasts", "Mitochondria", "Ribosomes", "Nucleus"],
                "answer": "NotInChoices",
                "explanation": "Bad answer key.",
                "source_excerpt": source,
            },
            {
                "type": "identification",
                "topic": "Astronomy",
                "prompt": "Identify the largest moon of Saturn.",
                "choices": [],
                "answer": "Titan",
                "explanation": "Irrelevant to source.",
                "source_excerpt": "Saturn has moons.",
            },
        ]
        valid, rejected = validate_questions(bad_qs, source)
        self.assertEqual(len(valid), 0)
        self.assertEqual(len(rejected), 2)


if __name__ == "__main__":
    unittest.main()
