# echovault-backend-demo

FastAPI backend for the EchoVault AI MVP Live Demo. Implements the Temporal
Emotional RAG pipeline (parser → chunker → enricher → embedder → vector store)
behind a versioned `/api/v1` REST surface.

This is the sibling repo to `echo-vault-intelligence` (the TanStack Start
frontend). The two repos communicate over HTTPS with CORS and are run as two
local processes during development.

```
~/Demo for EchoVaultAI/
├── echo-vault-intelligence/    # frontend  (TanStack Start, :8080)
└── echovault-backend-demo/     # backend   (FastAPI,        :8000)   ← you are here
```

## Prerequisites

- Python 3.11+
- A Groq API key (https://console.groq.com/keys) for the enricher and
  reflection chat. Without it, those endpoints return `UPSTREAM_LLM_ERROR`;
  the rest of the API still works.
- Docker (optional, only for `make docker`).

## Local setup

```bash
# 1. Install dependencies. `uv` is recommended; pip works too.
uv pip install -e ".[dev]"

# 2. Copy the env template and fill in your Groq key.
cp .env.example .env
$EDITOR .env

# 3. (Optional) Pre-build the synthetic demo dataset so the first
#    /api/v1/demo/initialize call is instant.
make seed
```

## Two-terminal local run

The frontend and backend each run in their own terminal.

**Terminal 1 — backend (this repo)**

```bash
cd ~/Demo\ for\ EchoVaultAI/echovault-backend-demo
make dev
# → uvicorn serves on http://localhost:8000
# → OpenAPI docs at http://localhost:8000/docs
# → health at      http://localhost:8000/api/v1/health
```

**Terminal 2 — frontend**

```bash
cd ~/Demo\ for\ EchoVaultAI/echo-vault-intelligence
bun install        # or: npm install
bun dev            # or: npm run dev
# → vite serves on http://localhost:8080
# → demo page at   http://localhost:8080/demo
```

The frontend reads `VITE_BACKEND_URL` (defaults to `http://localhost:8000`).
The backend allow-lists `FRONTEND_ORIGIN` (defaults to `http://localhost:8080`)
on its CORS middleware. If you change either port, update both env vars.

## Make targets

| Target | What it does |
| --- | --- |
| `make dev` | Run uvicorn with `--reload` on port 8000. |
| `make seed` | Build / refresh the synthetic demo dataset on disk via `scripts/seed_demo.py`. Idempotent. |
| `make docker` | `docker compose up --build` — runs backend + Qdrant together. |
| `make test` | Run the pytest suite (unit + property + integration). The real-Groq `smoke` marker is excluded by default. |

## Configuration

All settings live in `.env` (see `.env.example` for the full list and defaults).
The most important ones:

| Variable | Default | Purpose |
| --- | --- | --- |
| `GROQ_API_KEY` | — | Required for enrichment and reflection. |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Groq model id used by enricher and reflector. |
| `QDRANT_PATH` | `./.qdrant` | Filesystem path for the embedded Qdrant store. |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-transformers model for 384-dim embeddings. |
| `FRONTEND_ORIGIN` | `http://localhost:8080` | Origin allowed by CORS. Must match the frontend dev port. |
| `SESSION_TTL_HOURS` | `1` | Demo sessions and uploaded data are swept after this many hours. |
| `MAX_UPLOAD_MB` | `5` | Upload size cap enforced by `/api/v1/memories/upload`. |

## Project layout

```
app/
├── main.py             FastAPI app, CORS, router registration
├── config.py           Pydantic settings (loads .env)
├── api/v1/             REST endpoints (health, memories, chat, demo)
├── domain/             Pydantic models + enums
├── services/           parser, chunker, enricher, embedder, reflector, validator
├── infrastructure/     Qdrant + SQLite + Groq + session manager wrappers
└── data/seed/          Synthetic seed assets (WhatsApp, journals, voice note)
scripts/
└── seed_demo.py        Builds and caches the demo session on disk
tests/
├── unit/               Parser, chunker, validator unit + property tests
└── integration/        FastAPI TestClient end-to-end checks
```

See `~/Demo for EchoVaultAI/echo-vault-intelligence/.kiro/specs/mvp-live-demo/`
for the full requirements, design, and task breakdown.
