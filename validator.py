"""
Content Validation Pipeline for KnowBound.

Validates generated Q&A pairs against the extracted PDF text before DB storage
and JSON export:
  1. Structural schema check (valid type, non-empty prompt/topic/explanation)
  2. Answer consistency check (MC answer must exist in choices; enumeration must
      contain >= 2 distinct answers; identification must be non-empty)
  3. Source relevance check (keyword overlap against extracted PDF text)
  4. Strict PDF-only source_quote grounding (source_excerpt/source_quote must appear
      as a substring in source_text; rejects ungrounded/fake quotes).
"""

from __future__ import annotations

import difflib
import re
from typing import Any

from config import MIN_RELEVANCE_SCORE
from db import normalize_question_text
from pdf_processor import normalize_for_grounding

VALID_TYPES = {"multiple_choice", "enumeration", "identification"}

STOPWORDS = {
    "the", "and", "that", "this", "with", "from", "into", "their", "there",
    "which", "these", "those", "have", "has", "had", "were", "was", "are",
    "for", "not", "but", "about", "what", "when", "where", "who", "whom",
    "identify", "list", "enumerate", "term", "statement", "passage", "option",
}


def _keywords(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]{3,}", text.lower())
    return {t for t in tokens if t not in STOPWORDS}


def compute_relevance_score(question: dict[str, Any], source_text: str) -> float:
    source_tokens = _keywords(source_text)
    if not source_tokens:
        return 0.0

    answer = question.get("answer", "")
    answer_text = " ".join(answer) if isinstance(answer, list) else str(answer)
    probe = " ".join(
        [
            str(question.get("prompt", "")),
            answer_text,
            str(question.get("source_excerpt", "")),
        ]
    )
    probe_tokens = _keywords(probe)
    if not probe_tokens:
        return 0.0

    overlap = probe_tokens.intersection(source_tokens)
    score = len(overlap) / len(probe_tokens)

    # Bonus if verbatim excerpt appears in source text
    excerpt = str(question.get("source_excerpt", "")).strip()
    if len(excerpt) >= 15 and excerpt.lower() in source_text.lower():
        score = min(1.0, score + 0.25)

    return round(score, 3)


def validate_questions(
    questions: list[dict[str, Any]],
    source_text: str,
    min_relevance: float = MIN_RELEVANCE_SCORE,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    valid: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []

    for idx, raw in enumerate(questions):
        item = dict(raw)
        item.setdefault("index", idx)
        q_type = str(item.get("type", "")).strip()
        prompt = str(item.get("prompt", "")).strip()
        topic = str(item.get("topic", "")).strip()
        explanation = str(item.get("explanation", "")).strip()
        excerpt = str(item.get("source_excerpt", "")).strip()
        choices = item.get("choices", [])
        answer = item.get("answer")

        reasons: list[str] = []

        if q_type not in VALID_TYPES:
            reasons.append(f"Unsupported question type '{q_type}'.")
        if len(prompt) < 8:
            reasons.append("Prompt is missing or too short.")
        if not topic:
            reasons.append("Topic is empty.")
        if not explanation:
            reasons.append("Explanation is empty.")

        if q_type == "multiple_choice":
            if not isinstance(choices, list) or len(choices) < 3:
                reasons.append("Multiple choice requires at least 3 distinct choices.")
            else:
                clean_choices = [str(c).strip() for c in choices if str(c).strip()]
                if len(set(c.lower() for c in clean_choices)) < 3:
                    reasons.append("Multiple choice contains duplicate or empty options.")
                ans_str = str(answer or "").strip()
                matched = next(
                    (c for c in clean_choices if c.lower() == ans_str.lower()),
                    None,
                )
                if matched is None:
                    reasons.append("Multiple choice answer does not match any choice.")
                else:
                    item["choices"] = clean_choices
                    item["answer"] = matched

        elif q_type == "enumeration":
            if isinstance(answer, str):
                ans_list = [a.strip() for a in re.split(r"[,;\n]+", answer) if a.strip()]
            elif isinstance(answer, list):
                ans_list = [str(a).strip() for a in answer if str(a).strip()]
            else:
                ans_list = []

            if len(ans_list) < 2:
                reasons.append("Enumeration must include at least 2 answer items.")
            else:
                item["answer"] = ans_list
                if isinstance(choices, list) and len(choices) >= len(ans_list):
                    item["choices"] = [str(c).strip() for c in choices if str(c).strip()]
                else:
                    item["choices"] = list(ans_list)

        elif q_type == "identification":
            ans_str = str(answer or "").strip()
            if not ans_str:
                reasons.append("Identification answer cannot be empty.")
            else:
                item["answer"] = ans_str
                item["choices"] = []

        relevance = compute_relevance_score(item, source_text)
        item["relevance_score"] = relevance
        if relevance < min_relevance:
            reasons.append(
                f"Low source relevance ({relevance:.2f} < {min_relevance:.2f})."
            )

        # Strict PDF-only source_quote grounding check
        excerpt = str(item.get("source_excerpt", "")).strip()
        source_quote = str(item.get("source_quote", "")).strip()
        grounding_source = source_quote if source_quote else excerpt
        if grounding_source:
            grounding_source_normalized = grounding_source.strip().lower()
            source_text_normalized = source_text.strip().lower()
            if grounding_source_normalized not in source_text_normalized:
                reasons.append(
                    "Source quote not found in extracted PDF text."
                )

        if not excerpt:
            item["source_excerpt"] = source_text[:180].strip()

        if reasons:
            item["validation_notes"] = "; ".join(reasons)
            rejected.append(item)
        else:
            item["index"] = len(valid)
            item["validation_notes"] = "ok"
            valid.append(item)

    return valid, rejected
