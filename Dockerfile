# syntax=docker/dockerfile:1.6
#
# EchoVault AI — MVP Live Demo backend image.
#
# Single-stage build on the official slim Python 3.11 image. We install the
# project (and its dependencies) via `pip install .`, which reads
# `pyproject.toml`. The embedded Qdrant store and SQLite metadata DB live on
# a mounted volume — see `docker-compose.yml` (local) or `fly.toml` (prod)
# for the volume wiring.
#
# Caching note: dependency installation reads `pyproject.toml` AND the
# `app` package (hatchling needs it to build the wheel), so source changes
# rebuild the deps layer. For a demo container this is acceptable; a
# production image would split deps and source into separate layers using a
# lockfile-based workflow (uv / pip-tools).

FROM python:3.11-slim

# Stable, predictable Python runtime behavior inside the container.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Make the working directory importable even though the package is also
    # installed via `pip install .`. Belt-and-braces against ambiguity.
    PYTHONPATH=/app

WORKDIR /app

# Minimal system packages. `curl` is used by the docker-compose healthcheck
# against /api/v1/health and the Fly.io HTTP service check. `ca-certificates`
# keeps outbound TLS to Groq + HuggingFace working in fresh-image cold starts.
# sentence-transformers / torch / qdrant-client all ship manylinux wheels so
# build toolchains are not required.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy the metadata files needed for `pip install .` plus the application
# source. Hatchling's wheel target (`packages = ["app"]`) requires the
# `app/` directory to exist at install time.
COPY pyproject.toml README.md ./
COPY app ./app
COPY scripts ./scripts

# Install the project and its runtime dependencies (FastAPI, uvicorn,
# sentence-transformers, qdrant-client, groq, sqlmodel, ...). Dev extras
# (pytest, hypothesis) are intentionally excluded from the runtime image.
RUN pip install --no-cache-dir .

# Default location for the embedded Qdrant store, matching `QDRANT_PATH`
# in `.env.example`. Compose / Fly remap this to a persistent volume so
# the embedded vectors survive container restarts.
RUN mkdir -p /app/.qdrant

EXPOSE 8000

# Bind to 0.0.0.0 so the port is reachable from the host and sibling
# containers (uvicorn defaults to 127.0.0.1, which would be invisible).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
