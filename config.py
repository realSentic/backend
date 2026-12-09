"""
KnowBound Configuration & Explicit AI API Key Placeholder.

WHERE TO PUT YOUR AI API KEY:
  1. Copy `backend/.env.example` to `backend/.env` and replace
     `YOUR_AI_API_KEY_HERE` with your actual Gemini API key, OR
  2. Export `GEMINI_API_KEY="your-real-key"` in your shell before running
     `python3 server.py`.

Never commit a live API key to Git. While `GEMINI_API_KEY` is empty or equals
`AI_API_KEY_PLACEHOLDER`, `question_generator.py` cleanly falls back to the
deterministic source-grounded offline generator.
"""

from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Explicit placeholder checked at runtime:
AI_API_KEY_PLACEHOLDER = "YOUR_AI_API_KEY_HERE"


def _load_dotenv_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    try:
        from dotenv import load_dotenv  # type: ignore
        load_dotenv(dotenv_path=env_path, override=False)
        return
    except ImportError:
        pass

    # Lightweight stdlib .env fallback if python-dotenv is not installed
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


_load_dotenv_file(BASE_DIR / ".env")

GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", AI_API_KEY_PLACEHOLDER).strip()
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip()

DB_PATH: Path = (BASE_DIR / os.getenv("KNOWBOUND_DB_PATH", "data/knowbound.db")).resolve()
EXPORT_DIR: Path = (BASE_DIR / os.getenv("KNOWBOUND_EXPORT_DIR", "exports")).resolve()
GODOT_DATA_PATH: Path = (
    BASE_DIR / os.getenv("KNOWBOUND_GODOT_DATA_PATH", "../godot_project/data/questions.json")
).resolve()

SERVER_HOST: str = os.getenv("KNOWBOUND_HOST", "127.0.0.1")
SERVER_PORT: int = int(os.getenv("KNOWBOUND_PORT", "8000"))

MIN_EXTRACTED_CHARS: int = 80
DEFAULT_QUESTION_COUNT: int = 5
MIN_RELEVANCE_SCORE: float = 0.20


def get_api_key() -> str:
    return os.getenv("GEMINI_API_KEY", GEMINI_API_KEY).strip()


def is_placeholder_key(api_key: str | None = None) -> bool:
    key = (api_key if api_key is not None else get_api_key()).strip()
    return not key or key == AI_API_KEY_PLACEHOLDER or "YOUR_AI_API_KEY" in key
