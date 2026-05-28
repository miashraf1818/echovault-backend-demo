# EchoVault AI — MVP Live Demo backend.
#
# Convenience targets for local development. See README.md for the
# end-to-end two-terminal startup instructions.

# Use bash and fail fast inside recipes.
SHELL := /bin/bash
.SHELLFLAGS := -eu -o pipefail -c

# Pick whichever Python entrypoint exists (`uv run` if available, else
# the active interpreter). This keeps the targets working whether the
# user is on `uv`, `pip`, or a virtualenv.
PYTHON ?= python
RUN ?= $(if $(shell command -v uv 2>/dev/null),uv run,)

PORT ?= 8000
HOST ?= 0.0.0.0

.PHONY: help dev seed docker docker-down test

help:
	@echo "Available targets:"
	@echo "  make dev      — run uvicorn with --reload on :$(PORT)"
	@echo "  make seed     — build the synthetic demo dataset on disk"
	@echo "  make docker   — bring up the backend + qdrant via docker compose"
	@echo "  make test     — run the pytest suite"

# Hot-reloading dev server. The frontend (running on :8080) talks to this.
dev:
	$(RUN) uvicorn app.main:app --reload --host $(HOST) --port $(PORT)

# Idempotent seed: runs the full pipeline over the bundled sample assets
# and caches the enriched output so repeat runs skip the LLM. Implemented
# in `scripts/seed_demo.py`.
seed:
	$(RUN) $(PYTHON) scripts/seed_demo.py

# Docker compose stack: backend + qdrant with a persistent volume.
docker:
	docker compose up --build

docker-down:
	docker compose down

# Full test suite (unit + property + integration). The `smoke` marker
# (real Groq) is excluded from the default run via pyproject.toml.
test:
	$(RUN) pytest
