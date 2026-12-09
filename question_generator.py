"""
AI Question & Answer Generator for KnowBound.

Generates educational questions grounded in extracted PDF text across the
Chapter 1 assessment types and maps them to KnowBound's 5 reusable dungeon rooms:
1. monster_arena    (Match the Following — monster drops orb for 1 of 3 holes)
2. treasure_chamber (Choose the Correct Chest — multiple-choice chest trap trial)
3. ancient_trial    (Solve the Sequence — ordered floor pressure plates)
4. archers_trial    (Hit the Correct Answer — bow/projectile targets)
5. boss_chamber     (Guardian's Chamber — multi-round educational boss battle)

API KEY USAGE:
  Reads `GEMINI_API_KEY` via `config.get_api_key()`. When the key is still
  `YOUR_AI_API_KEY_HERE` (or blank), automatically runs the deterministic
  source-grounded offline fallback generator.
"""

from __future__ import annotations

import difflib
import json
import random
import re
from typing import Any
import urllib.error
import urllib.request

from config import GEMINI_MODEL, get_api_key, is_placeholder_key

SUPPORTED_TYPES = ("multiple_choice", "enumeration", "identification")
CHALLENGE_ROOM_ROTATION = (
    "monster_arena",
    "treasure_chamber",
    "ancient_trial",
    "archers_trial",
)

STOPWORDS = {
    "the", "and", "that", "this", "with", "from", "into", "their", "there",
    "which", "these", "those", "have", "has", "had", "were", "was", "are",
    "for", "not", "but", "about", "such", "also", "when", "where", "they",
    "them", "been", "being", "more", "most", "some", "each", "many", "only",
    "than", "then", "over", "under", "between", "through", "during", "while",
    "used", "using", "called", "known", "refers", "system", "process",
}


def _build_random_room_sequence(total_count: int, seed: int) -> list[str]:
    """Build a seeded random sequence of challenge rooms ending with boss_chamber."""
    if total_count <= 1:
        return ["boss_chamber"]
    rng = random.Random(seed)
    seq: list[str] = []
    needed_challenges = total_count - 1
    while len(seq) < needed_challenges:
        batch = list(CHALLENGE_ROOM_ROTATION)
        rng.shuffle(batch)
        if seq and batch[0] == seq[-1] and len(batch) > 1:
            batch[0], batch[1] = batch[1], batch[0]
        seq.extend(batch)
    return seq[:needed_challenges] + ["boss_chamber"]


def estimate_question_count(extracted_text: str, seed: int = 42) -> int:
    """Scale question count (3..12) from PDF length, sentence density, and topics."""
    sentences = _split_sentences(extracted_text)
    headings, _ = _extract_topic_and_terms(extracted_text)
    char_based = len(extracted_text.strip()) // 220
    sent_based = round(len(sentences) * 0.75) + max(0, len(headings) - 1)
    base = max(char_based, sent_based)
    rng = random.Random(seed)
    jitter = rng.choice([-1, 0, 1]) if base >= 5 else 0
    return max(3, min(12, int(base + jitter)))


def _build_gemini_prompt(
    extracted_text: str,
    count: int,
    excluded_questions: list[str] | None = None,
) -> str:
    clipped = extracted_text[:18000]
    if count <= 0:
        count_instruction = (
            "Determine an appropriate number of grounded study challenges between 3 and 12 "
            "proportional to the length and concept density of the source text "
            "(short 1-page notes: 3-4 items; medium chapters: 5-7 items; dense chapters: 8-12 items)."
        )
    else:
        count_instruction = (
            f"Generate {count} grounded study challenges strictly based on the source text below."
        )

    exclusion_block = ""
    if excluded_questions:
        unique_excluded = list(dict.fromkeys(q.strip() for q in excluded_questions if q and q.strip()))
        if unique_excluded:
            bullets = "\n".join(f"  - {q}" for q in unique_excluded[:100])
            exclusion_block = (
                "\nSTRICT EXCLUSION LIST (DO NOT REPEAT OR REPHRASE):\n"
                "The following questions already exist for this document. You MUST NOT repeat, "
                "rephrase, or ask about the exact same fact in a nearly identical way:\n"
                f"{bullets}\n"
            )

    return (
        "You are an educational game level designer for KnowBound.\n"
        f"{count_instruction}\n"
        "STRICT CLOSED-BOOK GROUNDING: Use ONLY facts explicitly stated in SOURCE TEXT below. "
        "Do NOT use outside knowledge, assumptions, inferences, or unstated facts. "
        "Every question, answer, and explanation must be directly supported by SOURCE TEXT.\n"
        "ANTI-GENERIC WORDING & VARIETY RULES:\n"
        "- NEVER start `prompt` with generic textbook openers like 'What is...', 'What are...', "
        "'Which of the following...', 'Define...', or 'Identify the...'.\n"
        "- Vary the cognitive framing across items in the batch: use mini-scenarios/applications, "
        "cause-and-effect outcomes, contrasts/exceptions between concepts, and step-by-step mechanisms "
        "grounded strictly in the text.\n"
        "- Make every `prompt` specific, concrete, and distinct in structure from the others.\n"
        "Randomize challenge room_type choices across: 'monster_arena', 'treasure_chamber', "
        "'ancient_trial', and 'archers_trial', and use 'boss_chamber' for the final item.\n"
        "Return ONLY valid JSON as an array of objects with these exact keys:\n"
        "  - type: 'multiple_choice' | 'enumeration' | 'identification'\n"
        "  - room_type: 'monster_arena' | 'treasure_chamber' | 'ancient_trial' | 'archers_trial' | 'boss_chamber'\n"
        "  - topic: short topic label from the text\n"
        "  - prompt: non-generic question or puzzle instruction string\n"
        "  - choices: array of 3-4 distinct option strings (for ancient_trial pressure plates, provide shuffled steps)\n"
        "  - answer: exact matching option string (or ordered array of 3 strings for ancient_trial/enumeration)\n"
        "  - explanation: 1-2 sentence explanation citing the source text\n"
        "  - source_quote: exact verbatim excerpt (>= 15 characters) copied character-for-character from SOURCE TEXT supporting the question and answer\n"
        "  - source_excerpt: same verbatim excerpt copied from SOURCE TEXT\n"
        f"{exclusion_block}\n"
        "SOURCE TEXT:\n"
        f"{clipped}"
    )


def _call_gemini_api(
    extracted_text: str,
    count: int,
    api_key: str,
    excluded_questions: list[str] | None = None,
) -> list[dict[str, Any]]:
    prompt = _build_gemini_prompt(extracted_text, count, excluded_questions=excluded_questions)

    # Prefer official google-genai SDK when installed
    try:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                temperature=0.75,
                top_p=0.9,
            ),
        )
        raw_json = response.text or "[]"
        parsed = json.loads(raw_json)
        if isinstance(parsed, dict) and "questions" in parsed:
            parsed = parsed["questions"]
        if isinstance(parsed, list):
            return parsed
    except ImportError:
        pass

    # Stdlib HTTPS fallback so real Gemini API calls work without extra SDK installs
    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{GEMINI_MODEL}:generateContent?key={api_key}"
    )
    body = json.dumps(
        {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.75,
                "topP": 0.9,
            },
        }
    ).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Gemini API HTTP {exc.code}: {detail}") from exc

    candidates = payload.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini API returned no candidates.")

    text_out = (
        candidates[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "[]")
    )
    parsed = json.loads(text_out)
    if isinstance(parsed, dict) and "questions" in parsed:
        parsed = parsed["questions"]
    if not isinstance(parsed, list):
        raise RuntimeError("Gemini API response did not contain a JSON list.")
    return parsed


def _split_sentences(text: str) -> list[str]:
    raw = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [s.strip() for s in raw if len(s.strip()) >= 25]


def _extract_topic_and_terms(text: str) -> tuple[list[str], list[str]]:
    headings: list[str] = []
    for match in re.finditer(r"Chapter\s+\d+\s*:\s*([A-Z][A-Za-z0-9\s,&-]{3,52})", text):
        headings.append(match.group(1).strip())
    for line in text.splitlines():
        clean = line.strip()
        if 4 <= len(clean) <= 64 and not clean.endswith(".") and clean[0].isupper():
            if clean not in headings:
                headings.append(clean)

    words = re.findall(r"\b[A-Za-z][A-Za-z0-9_-]{3,}\b", text)
    freq: dict[str, int] = {}
    canonical: dict[str, str] = {}
    for w in words:
        low = w.lower()
        if low in STOPWORDS:
            continue
        freq[low] = freq.get(low, 0) + 1
        if low not in canonical or w[0].isupper():
            canonical[low] = w

    ranked = sorted(freq.keys(), key=lambda k: (-freq[k], k))
    terms = [canonical[k] for k in ranked]
    return headings or ["Core Concepts"], terms


def _norm_prompt(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _is_duplicate_prompt(
    prompt: str,
    seen_normalized: list[str],
    threshold: float = 0.82,
) -> bool:
    norm = _norm_prompt(prompt)
    if not norm:
        return True
    for prev in seen_normalized:
        if norm == prev:
            return True
        if difflib.SequenceMatcher(None, norm, prev).ratio() >= threshold:
            return True
    return False


def _build_mc_from_source(
    idx: int,
    sentences: list[str],
    def_items: list[tuple[str, str, str]],
    pool_terms: list[str],
    rng: random.Random,
    choice_count: int = 4,
    prompt_prefix: str = "",
    variant: int = 0,
) -> dict[str, Any]:
    use_def = bool(def_items) and (variant % 3 == 0)
    if use_def:
        term, desc, sent = def_items[(idx + variant // 3) % len(def_items)]
        clean_desc = desc[0].lower() + desc[1:] if desc else ""
        if (variant // 3) % 2 == 0:
            prompt = f"{prompt_prefix}Which concept is defined as: {clean_desc}?"
        else:
            prompt = f"{prompt_prefix}Which term in the guide refers to {clean_desc}?"
        answer = term
        excerpt = sent
    else:
        sent_idx = (idx + variant) % len(sentences)
        sent = sentences[sent_idx]
        cand_words: list[str] = []
        for w in re.findall(r"\b[A-Za-z][A-Za-z0-9-]{4,}\b", sent):
            if w.lower() not in STOPWORDS and w.lower() not in [c.lower() for c in cand_words]:
                cand_words.append(w)
        if cand_words:
            term_pick = (variant // len(sentences) + idx) % len(cand_words)
            answer = cand_words[term_pick]
        else:
            answer = pool_terms[(idx + variant) % len(pool_terms)]
        masked = re.sub(rf"\b{re.escape(answer)}\b", "______", sent, count=1)
        templates = [
            f'{prompt_prefix}Complete the concept: "{masked}"',
            f'{prompt_prefix}Fill in the missing term from the text: "{masked}"',
            f'{prompt_prefix}Which term completes this statement: "{masked}"?',
        ]
        prompt = templates[(variant + idx) % len(templates)]
        excerpt = sent

    distractors = [t for t in pool_terms if t.lower() != answer.lower()]
    rng.shuffle(distractors)
    choices = [answer] + distractors[: max(2, choice_count - 1)]
    while len(choices) < choice_count:
        choices.append(f"Option {len(choices) + 1}")
    rng.shuffle(choices)

    return {
        "prompt": prompt,
        "choices": choices,
        "answer": answer,
        "explanation": f'Directly supported by the source text: "{excerpt}"',
        "source_excerpt": excerpt,
        "source_quote": excerpt,
    }


def _enrich_room_metadata(
    items: list[dict[str, Any]],
    extracted_text: str,
    seed: int,
) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    sentences = _split_sentences(extracted_text) or [extracted_text.strip()]
    headings, key_terms = _extract_topic_and_terms(extracted_text)

    def_items: list[tuple[str, str, str]] = []
    for sent in sentences:
        m = re.match(
            r"^([A-Z][A-Za-z0-9\s-]{2,42}?)\s+(?:is|are|refers to|means|represents)\s+(.+)$",
            sent,
        )
        if m:
            raw_term = m.group(1).strip()
            term = re.sub(r"^(?:The|An|A)\s+", "", raw_term).strip()
            desc = m.group(2).strip().rstrip(".")
            if 2 <= len(term) <= 45 and len(desc) >= 12:
                def_items.append((term, desc, sent))

    pool_terms = list(
        dict.fromkeys(
            [t for t, _, _ in def_items]
            + [t for t in key_terms if t[0].isupper() and len(t) >= 4]
            + [t for t in key_terms if len(t) >= 5]
        )
    )
    while len(pool_terms) < 8:
        pool_terms.extend(["Validation", "Pipeline", "Extraction", "Architecture", "Dungeon", "Schema"])

    total = len(items)
    room_seq = _build_random_room_sequence(total, seed)
    enriched: list[dict[str, Any]] = []
    for idx, raw in enumerate(items):
        item = dict(raw)
        room_type = item.get("room_type") or (
            room_seq[idx] if idx < len(room_seq) else "boss_chamber"
        )
        item["room_type"] = room_type
        item.setdefault("topic", headings[idx % len(headings)])

        if room_type == "monster_arena":
            choices = [str(c).strip() for c in item.get("choices", []) if str(c).strip()]
            ans = str(item.get("answer", "")).strip()
            if len(choices) < 3 or ans not in choices:
                mc = _build_mc_from_source(idx, sentences, def_items, pool_terms, rng, choice_count=3)
                choices = mc["choices"]
                ans = mc["answer"]
                item.setdefault("prompt", mc["prompt"])
                item.setdefault("explanation", mc["explanation"])
                item.setdefault("source_excerpt", mc["source_excerpt"])
                item.setdefault("source_quote", mc["source_quote"])
            else:
                choices = choices[:3]
            if not item.get("match_prompt"):
                item["match_prompt"] = item.get("prompt", "Match the monster's dropped core to the right pedestal:")
            if not item.get("match_pairs"):
                pairs = [{"term": ans, "clue": item.get("prompt", ans)}]
                for opt in choices:
                    if opt != ans:
                        pairs.append({"term": opt, "clue": f"Distractor concept: {opt}"})
                item["match_pairs"] = pairs
            item["choices"] = choices
            item["answer"] = ans
            item["type"] = "multiple_choice"

        elif room_type == "ancient_trial":
            steps = item.get("sequence_steps") or item.get("answer")
            if isinstance(steps, str):
                steps = [s.strip() for s in re.split(r"[,;\n]+", steps) if s.strip()]
            if not isinstance(steps, list) or len(steps) < 2:
                steps = pool_terms[:3]
            clean_steps = [str(s).strip() for s in steps[:4] if str(s).strip()]
            shuffled = list(clean_steps)
            rng.shuffle(shuffled)
            if shuffled == clean_steps and len(shuffled) >= 2:
                shuffled[0], shuffled[1] = shuffled[1], shuffled[0]
            item["sequence_steps"] = clean_steps
            item["answer"] = clean_steps
            item["choices"] = shuffled
            item["type"] = "enumeration"

        elif room_type == "boss_chamber":
            rounds = item.get("boss_rounds")
            if not isinstance(rounds, list) or len(rounds) < 2:
                rounds = []
                for r_idx in range(3):
                    mc_round = _build_mc_from_source(
                        idx + r_idx + 1,
                        sentences,
                        def_items,
                        pool_terms,
                        rng,
                        choice_count=4,
                        prompt_prefix=f"Boss Strike {r_idx + 1}: ",
                    )
                    rounds.append(mc_round)
            item["boss_rounds"] = rounds
            item["prompt"] = item.get("prompt") or rounds[0]["prompt"]
            item["choices"] = item.get("choices") or rounds[0]["choices"]
            item["answer"] = item.get("answer") or rounds[0]["answer"]
            item["explanation"] = item.get("explanation") or rounds[0]["explanation"]
            item["source_excerpt"] = item.get("source_excerpt") or rounds[0]["source_excerpt"]
            item["source_quote"] = item.get("source_quote") or rounds[0].get("source_quote") or item["source_excerpt"]
            item["type"] = "multiple_choice"

        else:
            # treasure_chamber & archers_trial -> 4 distinct choice options
            choices = [str(c).strip() for c in item.get("choices", []) if str(c).strip()]
            ans = str(item.get("answer", "")).strip()
            if len(choices) < 3 or ans not in choices:
                mc = _build_mc_from_source(idx, sentences, def_items, pool_terms, rng, choice_count=4)
                item["prompt"] = item.get("prompt") or mc["prompt"]
                item["choices"] = mc["choices"]
                item["answer"] = mc["answer"]
                item["explanation"] = item.get("explanation") or mc["explanation"]
                item["source_excerpt"] = item.get("source_excerpt") or mc["source_excerpt"]
                item["source_quote"] = item.get("source_quote") or mc["source_quote"]
            item["type"] = "multiple_choice"

        quote = str(item.get("source_quote") or item.get("source_excerpt") or "").strip()
        if quote:
            item["source_quote"] = quote
            if not item.get("source_excerpt"):
                item["source_excerpt"] = quote

        enriched.append(item)
    return enriched


def _generate_offline_fallback(
    extracted_text: str,
    count: int,
    seed: int,
    excluded_questions: list[str] | None = None,
    attempt_offset: int = 0,
) -> list[dict[str, Any]]:
    rng = random.Random(seed + attempt_offset * 37)
    sentences = _split_sentences(extracted_text)
    headings, key_terms = _extract_topic_and_terms(extracted_text)

    if not sentences:
        sentences = [extracted_text.strip()]

    # Discover definition sentences ("X is ...", "X refers to ...")
    def_items: list[tuple[str, str, str]] = []
    for sent in sentences:
        m = re.match(
            r"^([A-Z][A-Za-z0-9\s-]{2,42}?)\s+(?:is|are|refers to|means|represents)\s+(.+)$",
            sent,
        )
        if m:
            raw_term = m.group(1).strip()
            term = re.sub(r"^(?:The|An|A)\s+", "", raw_term).strip()
            desc = m.group(2).strip().rstrip(".")
            if 2 <= len(term) <= 45 and len(desc) >= 12:
                def_items.append((term, desc, sent))

    # Discover list/enumeration sentences ("include A, B, and C")
    enum_items: list[tuple[str, list[str], str]] = []
    for sent in sentences:
        m = re.search(
            r"(?:include|includes|consist of|consists of|stages|steps|components|types|phases)\s*:?\s+([^.]+)",
            sent,
            flags=re.IGNORECASE,
        )
        if m:
            raw_list = m.group(1)
            parts = [
                re.sub(r"^(?:and|or)\s+", "", p.strip(), flags=re.IGNORECASE).strip(" .:;()")
                for p in re.split(r",|\band\b", raw_list)
            ]
            items = [p for p in parts if 2 <= len(p) <= 45]
            if len(items) >= 2:
                enum_items.append((sent, items[:3], sent))

    defined_terms = [t for t, _, _ in def_items]
    cap_terms = [t for t in key_terms if t[0].isupper() and len(t) >= 4]
    pool_terms = list(dict.fromkeys(defined_terms + cap_terms + [t for t in key_terms if len(t) >= 5]))
    while len(pool_terms) < 8:
        pool_terms.extend(["Validation", "Pipeline", "Extraction", "Architecture", "Dungeon", "Schema"])

    effective_count = count if count > 0 else estimate_question_count(extracted_text, seed)
    room_seq = _build_random_room_sequence(effective_count, seed)

    seen_normalized: list[str] = [
        _norm_prompt(q) for q in (excluded_questions or []) if str(q).strip()
    ]

    generated: list[dict[str, Any]] = []
    max_variants = max(32, len(sentences) * 8)

    for idx in range(effective_count):
        room_type = room_seq[idx]
        topic = headings[(idx + attempt_offset) % len(headings)]
        chosen_item: dict[str, Any] | None = None

        for v in range(max_variants):
            variant = attempt_offset * effective_count + v

            if room_type == "monster_arena":
                mc = _build_mc_from_source(
                    idx + attempt_offset,
                    sentences,
                    def_items,
                    pool_terms,
                    rng,
                    choice_count=3,
                    prompt_prefix="Match the Fallen Monster's Core: ",
                    variant=variant,
                )
                candidate = {
                    "index": idx,
                    "type": "multiple_choice",
                    "room_type": "monster_arena",
                    "topic": topic,
                    "prompt": mc["prompt"],
                    "match_prompt": mc["prompt"],
                    "choices": mc["choices"],
                    "answer": mc["answer"],
                    "explanation": mc["explanation"],
                    "source_excerpt": mc["source_excerpt"],
                    "source_quote": mc["source_quote"],
                }

            elif room_type == "ancient_trial":
                if enum_items and v < len(enum_items) * 2:
                    sent, items, excerpt = enum_items[(idx + variant) % len(enum_items)]
                    lead = sent.split(items[0])[0].strip(" :,-")
                    if v % 2 == 0:
                        prompt = f"Step on the plates in the exact order mentioned ({lead}):"
                    else:
                        prompt = f"Arrange these {topic} elements in the order listed ({lead}):"
                    answer_list = items[:3]
                else:
                    sent = sentences[(idx + variant) % len(sentences)]
                    cand_words = []
                    for w in re.findall(r"\b[A-Za-z][A-Za-z0-9-]{4,}\b", sent):
                        if w.lower() not in STOPWORDS and w.lower() not in [c.lower() for c in cand_words]:
                            cand_words.append(w)
                    shift = variant % max(1, len(cand_words))
                    rotated = cand_words[shift:] + cand_words[:shift]
                    answer_list = rotated[:3] if len(rotated) >= 3 else pool_terms[:3]
                    prompt_templates = [
                        f"Activate these {len(answer_list)} '{topic}' concepts in reading order (excerpt #{(idx + variant) % len(sentences) + 1}):",
                        f"Order the following '{topic}' terms as they appear in the guide (section #{(idx + variant) % len(sentences) + 1}):",
                    ]
                    prompt = prompt_templates[variant % len(prompt_templates)]
                    excerpt = sent

                shuffled = list(answer_list)
                rng.shuffle(shuffled)
                candidate = {
                    "index": idx,
                    "type": "enumeration",
                    "room_type": "ancient_trial",
                    "topic": topic,
                    "prompt": prompt,
                    "choices": shuffled,
                    "sequence_steps": answer_list,
                    "answer": answer_list,
                    "explanation": f'These steps appear in sequence in the source material: "{excerpt}"',
                    "source_excerpt": excerpt,
                    "source_quote": excerpt,
                }

            elif room_type == "boss_chamber":
                rounds = []
                for r_idx in range(3):
                    mc_round = _build_mc_from_source(
                        idx + r_idx + attempt_offset,
                        sentences,
                        def_items,
                        pool_terms,
                        rng,
                        choice_count=4,
                        prompt_prefix=f"Boss Phase {r_idx + 1}: ",
                        variant=variant + r_idx,
                    )
                    rounds.append(mc_round)
                candidate = {
                    "index": idx,
                    "type": "multiple_choice",
                    "room_type": "boss_chamber",
                    "topic": topic,
                    "prompt": rounds[0]["prompt"],
                    "choices": rounds[0]["choices"],
                    "answer": rounds[0]["answer"],
                    "boss_rounds": rounds,
                    "explanation": rounds[0]["explanation"],
                    "source_excerpt": rounds[0]["source_excerpt"],
                    "source_quote": rounds[0]["source_quote"],
                }

            else:  # treasure_chamber or archers_trial
                prefix = (
                    "Open the Chest Matching: "
                    if room_type == "treasure_chamber"
                    else "Shoot the Target Matching: "
                )
                mc = _build_mc_from_source(
                    idx + attempt_offset,
                    sentences,
                    def_items,
                    pool_terms,
                    rng,
                    choice_count=4,
                    prompt_prefix=prefix,
                    variant=variant,
                )
                candidate = {
                    "index": idx,
                    "type": "multiple_choice",
                    "room_type": room_type,
                    "topic": topic,
                    "prompt": mc["prompt"],
                    "choices": mc["choices"],
                    "answer": mc["answer"],
                    "explanation": mc["explanation"],
                    "source_excerpt": mc["source_excerpt"],
                    "source_quote": mc["source_quote"],
                }

            if not _is_duplicate_prompt(candidate["prompt"], seen_normalized):
                chosen_item = candidate
                seen_normalized.append(_norm_prompt(candidate["prompt"]))
                break

        if chosen_item is not None:
            generated.append(chosen_item)

    return _enrich_room_metadata(generated, extracted_text, seed=seed)


def generate_questions(
    extracted_text: str,
    count: int = 0,
    seed: int = 42,
    excluded_questions: list[str] | None = None,
    attempt_offset: int = 0,
) -> tuple[list[dict[str, Any]], str, str]:
    """
    Returns (questions, mode, model_used).
    When `count <= 0`, scales dynamically to PDF content length (or AI output count).
    `mode` is either 'ai' or 'offline_fallback'.
    """
    api_key = get_api_key()
    if is_placeholder_key(api_key):
        items = _generate_offline_fallback(
            extracted_text,
            count=count,
            seed=seed,
            excluded_questions=excluded_questions,
            attempt_offset=attempt_offset,
        )
        return items, "offline_fallback", "deterministic-fallback"

    try:
        items = _call_gemini_api(
            extracted_text,
            count=count,
            api_key=api_key,
            excluded_questions=excluded_questions,
        )
        if not items:
            raise RuntimeError("Gemini returned empty question list.")
        return _enrich_room_metadata(items, extracted_text, seed=seed), "ai", GEMINI_MODEL
    except Exception as exc:
        # Preserve pipeline testability while surfacing reason in explanation/logs
        print(f"[KnowBound] AI call failed ({exc}); using offline fallback.", flush=True)
        items = _generate_offline_fallback(
            extracted_text,
            count=count,
            seed=seed,
            excluded_questions=excluded_questions,
            attempt_offset=attempt_offset,
        )
        return items, "offline_fallback", f"fallback-after-error:{GEMINI_MODEL}"