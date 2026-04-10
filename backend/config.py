"""
config.py — Centralized Configuration
======================================
Single source of truth for all application settings.
Loaded from environment variables via .env file.

Usage:
    from backend.config import settings
    conn = psycopg2.connect(**settings.db_config)
"""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Application settings loaded from environment variables."""

    # ── Database ──────────────────────────────────────────────
    DB_HOST: str = os.getenv("DB_HOST", "localhost")
    DB_PORT: int = int(os.getenv("DB_PORT", "5432"))
    DB_NAME: str = os.getenv("DB_NAME", "sas_translator")
    DB_USER: str = os.getenv("DB_USER", "postgres")
    DB_PASSWORD: str = os.getenv("DB_PASSWORD", "")
    DB_POOL_SIZE: int = int(os.getenv("DB_POOL_SIZE", "10"))

    @property
    def db_config(self) -> dict:
        """Return database connection parameters as a dict."""
        return {
            "host": self.DB_HOST,
            "port": self.DB_PORT,
            "dbname": self.DB_NAME,
            "user": self.DB_USER,
            "password": self.DB_PASSWORD,
        }

    # ── API ───────────────────────────────────────────────────
    API_HOST: str = os.getenv("API_HOST", "0.0.0.0")
    API_PORT: int = int(os.getenv("API_PORT", "8000"))

    # ── Frontend ──────────────────────────────────────────────
    SAS2PY_API: str = os.getenv("SAS2PY_API", "http://localhost:8000")
    UI_PORT: int = int(os.getenv("UI_PORT", "8501"))

    # ── Model ─────────────────────────────────────────────────
    DEFAULT_MODEL: str = os.getenv("DEFAULT_MODEL", "qwen-1.5b-v6-merged")
    EMBEDDINGS_MODEL: str = os.getenv("EMBEDDINGS_MODEL", "all-mpnet-base-v2")

    # ── RAG ───────────────────────────────────────────────────
    RAG_TOP_K: int = int(os.getenv("RAG_TOP_K", "3"))
    RAG_SIMILARITY_THRESHOLD: float = float(os.getenv("RAG_SIMILARITY_THRESHOLD", "0.5"))

    # ── Logging ───────────────────────────────────────────────
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    # ── Feature Flags ─────────────────────────────────────────
    ENABLE_CORS: bool = os.getenv("ENABLE_CORS", "true").lower() == "true"
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"


# Singleton instance — import this everywhere
settings = Settings()
