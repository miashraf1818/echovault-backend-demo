"""Application configuration.

Settings are loaded from environment variables (or a local `.env` file in dev)
via Pydantic Settings. The fields here mirror `.env.example` and the env block
in the design document for the `mvp-live-demo` spec.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for the EchoVault demo backend."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- LLM (Groq) ---------------------------------------------------------
    groq_api_key: str = Field(default="", alias="GROQ_API_KEY")
    groq_model: str = Field(default="llama-3.1-8b-instant", alias="GROQ_MODEL")

    # --- Vector store (Qdrant local / embedded) -----------------------------
    qdrant_path: str = Field(default="./.qdrant", alias="QDRANT_PATH")

    # --- Metadata store (SQLite, file-backed) -------------------------------
    # Relational mirror of chunk metadata + session rows. Defaults to a file
    # in the project root so a fresh checkout works without configuration.
    metadata_db_path: str = Field(default="./.metadata.db", alias="METADATA_DB_PATH")

    # --- Embedding model ----------------------------------------------------
    embed_model: str = Field(default="BAAI/bge-small-en-v1.5", alias="EMBED_MODEL")

    # --- Embedding provider -------------------------------------------------
    # `local`       — runs `sentence-transformers` in-process (~130 MB
    #                 model download, ~250 MB RAM). Default for dev.
    # `huggingface` — calls HuggingFace's hosted Inference API. Drops the
    #                 RAM footprint to ~50 MB (no torch); needed on free
    #                 hosts like Render that cap at 512 MB.
    # The string is lower-cased on read so `Local` / `HuggingFace` work too.
    embedding_provider: str = Field(
        default="local", alias="EMBEDDING_PROVIDER"
    )
    huggingface_api_key: str = Field(default="", alias="HUGGINGFACE_API_KEY")

    # --- Frontend / CORS ----------------------------------------------------
    frontend_origin: str = Field(default="http://localhost:8080", alias="FRONTEND_ORIGIN")

    # --- Demo session lifecycle --------------------------------------------
    session_ttl_hours: int = Field(default=1, alias="SESSION_TTL_HOURS", ge=1)

    # --- Upload limits ------------------------------------------------------
    max_upload_mb: int = Field(default=5, alias="MAX_UPLOAD_MB", ge=1)

    # --- Auto-seed (free-host bootstrap) ------------------------------------
    # When True, the FastAPI lifespan rebuilds the demo seed session on
    # every cold boot. Required on free hosts (Render etc.) that have no
    # persistent disk; harmful on dev where `make seed` already ran.
    auto_seed_on_boot: bool = Field(default=False, alias="AUTO_SEED_ON_BOOT")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached `Settings` instance.

    Using `lru_cache` ensures we parse the environment exactly once per process,
    which keeps tests fast and avoids re-reading `.env` on every request.
    """
    return Settings()
