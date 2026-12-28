import logging
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = PROJECT_ROOT / "backend"
HISTORY_DIR = PROJECT_ROOT / "history"

# Load project env files without overwriting explicit process environment vars.
load_dotenv(PROJECT_ROOT / ".env", override=False)
load_dotenv(BACKEND_DIR / ".env", override=False)
load_dotenv(HISTORY_DIR / ".env", override=False)


def configure_logging() -> logging.Logger:
    level_name = os.getenv("LOG_LEVEL", "INFO").upper()
    level = getattr(logging, level_name, logging.INFO)

    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    return logging.getLogger("sago")


logger = configure_logging()


def is_production() -> bool:
    env = (os.getenv("APP_ENV") or os.getenv("ENV") or "development").strip().lower()
    return env in {"prod", "production"}


def get_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "")
    if raw.strip():
        origins = [item.strip() for item in raw.split(",") if item.strip()]
        if origins:
            return origins

    return [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


def get_gemini_model() -> str:
    return os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite"


def get_gemini_timeout_ms() -> int:
    raw = os.getenv("GEMINI_TIMEOUT_MS", "30000").strip()
    try:
        value = int(raw)
        return max(1000, value)
    except ValueError:
        return 30000
