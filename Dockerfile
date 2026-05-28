# syntax=docker/dockerfile:1.6
#
# EchoVault AI — MVP Live Demo backend image.
#
# Single-stage build on the official slim Python 3.11 image. We install the
# project (and its dependencies) via `pip install`, which reads
# `pyproject.toml`. The embedded Qdrant store and SQLite metadata DB live on
# a mounted volume — see `docker-compose.yml` (local) or `render.yaml` (prod
# free tier) for the wiring.
#
# Why an INSTALL_EXTRAS build arg?
#   The default install is the slim "core" set (FastAPI + Qdrant + Groq +
#   requests for the HF Inference API). Local dev that wants to run the
#   sentence-transformers BGE model in-process must build with
#   --build-arg INSTALL_EXTRAS=local — that pulls torch, transformers and
#   sentence-transformers (~1 GB on disk, ~250 MB RAM at import).
#
#   Render's free tier (512 MB) cannot afford the local stack even when
#   it isn't actively loaded — just importing torch costs ~250 MB. So the
#   production image must NOT include the local extra.

FROM python:3.11-slim

# Stable, predictable Python runtime behavior inside the container.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    # Make the working directory importable even though the package is also
    # installed via `pip install`. Belt-and-braces against ambiguity.
    PYTHONPATH=/app

WORKDIR /app

# Minimal system packages. `curl` is used by docker-compose / Render
# health checks. `ca-certificates` keeps outbound TLS to Groq + HuggingFace
# working from a fresh image cold start. The torch / qdrant-client wheels
# all ship pre-built for manylinux x86_64 + arm64, so build toolchains are
# not required.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Default to the slim install. Override with `--build-arg INSTALL_EXTRAS=local`
# to pull the torch + sentence-transformers stack for in-process embeddings.
ARG INSTALL_EXTRAS=""

# Copy metadata + source. Hatchling's wheel target requires `app/` at
# install time; copying the seed scripts here lets Render auto-seed run
# from the container without a second mount.
COPY pyproject.toml README.md ./
COPY app ./app
COPY scripts ./scripts

# Install the project. The `if/else` keeps `pip install ".[]"` from
# expanding to a syntax error when no extras are requested.
RUN if [ -n "$INSTALL_EXTRAS" ]; then \
        pip install --no-cache-dir ".[${INSTALL_EXTRAS}]"; \
    else \
        pip install --no-cache-dir .; \
    fi

# Default location for the embedded Qdrant store, matching `QDRANT_PATH`
# in `.env.example`. Compose / Render remap this to a mount or /tmp so
# the embedded vectors survive container lifecycle as appropriate.
RUN mkdir -p /app/.qdrant

EXPOSE 8000

# Bind to 0.0.0.0 so the port is reachable from the host and sibling
# containers (uvicorn defaults to 127.0.0.1, which would be invisible).
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
