<div align="center">

# EchoVault AI · Backend

**Temporal Emotional RAG pipeline. Memories chunked by feeling, not tokens. Every claim cited.**

[![Live Demo](https://img.shields.io/badge/Live_Demo-echovaultai.me-0ea5e9?style=for-the-badge)](https://echovaultai.me/demo)
[![Frontend](https://img.shields.io/badge/Frontend-echo--vault--intelligence-7c3aed?style=for-the-badge&logo=github)](https://github.com/miashraf1818/echo-vault-intelligence)

[![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.136-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Qdrant](https://img.shields.io/badge/Qdrant-1.18-DC382D?logo=qdrant&logoColor=white)](https://qdrant.tech/)
[![Groq](https://img.shields.io/badge/Groq-LLaMA--3-F55036)](https://groq.com/)
[![Tests](https://img.shields.io/badge/tests-124_passing-22c55e)]()
[![License](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

</div>

---

## See it in action

<table>
  <tr>
    <td width="50%"><img src="docs/screenshots/echovault-hero.png" alt="EchoVault marketing home — Preserving memories through ethical AI" /></td>
    <td width="50%"><img src="docs/screenshots/echovault-principles.png" alt="Five ethical commitments — privacy first, encryption, user-owned, no impersonation, right to delete" /></td>
  </tr>
  <tr>
    <td><sub><b>Marketing site.</b> Premium, calm, mobile-first.</sub></td>
    <td><sub><b>Five ethical commitments.</b> Privacy, encryption, ownership, no impersonation, right to delete.</sub></td>
  </tr>
  <tr>
    <td width="50%"><img src="docs/screenshots/echovault-demo.png" alt="Live demo route — see EchoVault AI in action" /></td>
    <td width="50%"><img src="docs/screenshots/echovault-dashboard.png" alt="Memory dashboard — semantic search, emotional timeline, AES-256 encrypted vault" /></td>
  </tr>
  <tr>
    <td><sub><b>Live demo.</b> Three-step guided pipeline (Initialize → Explore → Reflect) running the real backend.</sub></td>
    <td><sub><b>Memory dashboard.</b> Semantic search, emotional timeline, AES-256 encrypted vault.</sub></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><img src="docs/screenshots/echovault-founder.png" alt="A companion, not a clone — founder note" width="70%" /></td>
  </tr>
  <tr>
    <td colspan="2" align="center"><sub><b>A companion, not a clone.</b> Built solo by Mohammed Ikram Ashrafi.</sub></td>
  </tr>
</table>

---

## What is this

EchoVault is an **emotional memory intelligence system** — not another chatbot. It ingests your WhatsApp exports, journals, and voice notes; chunks them by emotional continuity and time proximity (not by tokens); embeds them into a per-user vector space; and answers questions about your past as a **grounded analytical companion** that cites every claim back to a real memory chunk.

This repo is the **FastAPI backend** that powers the live demo at [echovaultai.me/demo](https://echovaultai.me/demo). The TanStack Start frontend lives in [echo-vault-intelligence](https://github.com/miashraf1818/echo-vault-intelligence).

> **Why not ChatGPT?** ChatGPT is a thinking partner. EchoVault is a memory partner. ChatGPT chunks by tokens; EchoVault chunks by emotion. ChatGPT can hallucinate; EchoVault refuses claims below 0.7 confidence. Different category.

---

## The pipeline

```
                   ┌───────────────────────────────────────────────────┐
WhatsApp .txt  →   │  Parser  →  Temporal Emotional Chunker  →         │
journal entries→   │  Emotional Enricher (Groq · LLaMA-3)    →         │
voice note     →   │  Embedder (BGE-small-en-v1.5, 384-dim)  →         │
                   │  Qdrant vector store + SQLite metadata             │
                   └───────────────────────────────────────────────────┘
                                          ↓
       user query  →   Hybrid retrieval  →   Reflection Engine  →   Grounding Validator
                                                                    (drops claims < 0.7 confidence)
                                          ↓
                              answer + cited memory chunks
```

End-to-end pipeline runs in ~2 seconds for a 5MB WhatsApp export. Every reflection cites every claim.

---

## Highlights

- **Temporal Emotional Chunker.** Groups messages by mood continuity + 30-minute time gaps. The week you grieved stays one chunk, even if 7 messages spanned 14 seconds. *This is the IP.*
- **Grounding Validator.** Every sentence in the answer is checked against retrieved chunks. Sub-0.7 confidence → either dropped or marked `[INFERENCE]`. No silent hallucinations.
- **Ethical guardrails.** System prompt explicitly forbids impersonating any person referenced in the memories. Refusals are categorical, not negotiable.
- **Property-based testing.** 11 correctness properties verified with Hypothesis (parser round-trip, chunker invariants, embedding dimensionality, score ordering, citation grounding, session expiry, etc.).
- **Per-user namespace isolation.** Vector queries always filter by `session_id`. No cross-session leakage.
- **Pluggable embeddings.** Local `sentence-transformers` for dev, HuggingFace Inference Router in production (saves ~250 MB RAM).

---

## Live demo

| | |
|---|---|
| 🌐 Frontend | https://echovaultai.me |
| 🎯 Demo page | https://echovaultai.me/demo |
| ⚙️ Backend API | https://echovault-backend-demo.onrender.com |
| 📚 Health | https://echovault-backend-demo.onrender.com/api/v1/health |

Drop a WhatsApp `.txt` export, watch the pipeline run end-to-end, then ask the analytical companion a question. Sample data option works without any upload.

---

## Tech stack

| Layer | Tools |
|---|---|
| API | FastAPI, Pydantic v2, Uvicorn |
| Vector store | Qdrant (embedded local in dev, file-backed in prod) |
| Metadata | SQLite via SQLModel |
| Embeddings | BGE-small-en-v1.5 (384-dim) — local in dev, HF Inference Router in prod |
| LLM | Groq · LLaMA-3.1-8b-instant (enricher + reflector) |
| Tests | pytest, Hypothesis (property-based) |
| Deploy | Docker · Render free tier · auto-seed on boot |

---

## REST surface

All endpoints return the envelope `{ status, data, error }`.

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/api/v1/health` | Liveness + dependency check (Qdrant, Groq, embedder) |
| `POST` | `/api/v1/demo/initialize` | Spin up a pre-seeded demo session |
| `POST` | `/api/v1/memories/upload` | Run the full pipeline on a `.txt` upload |
| `POST` | `/api/v1/memories/search` | Hybrid retrieval (vector + emotional/temporal filters) |
| `POST` | `/api/v1/chat/reflect` | Reflection chat with grounded answer + citations |

Full OpenAPI schema served at `/docs` when running locally.

---

## Local setup

This is the sibling repo to `echo-vault-intelligence` (the TanStack Start frontend). The two repos communicate over HTTPS with CORS and run as two local processes during development.

```
~/Demo for EchoVaultAI/
├── echo-vault-intelligence/    # frontend  (TanStack Start, :8080)
└── echovault-backend-demo/     # backend   (FastAPI,        :8000)   ← you are here
```

### Prerequisites

- Python 3.11+ (3.13 used in production)
- A Groq API key (https://console.groq.com/keys) for the enricher and reflection chat. Without it, those endpoints return `UPSTREAM_LLM_ERROR`; the rest of the API still works.
- Docker (optional, only for `make docker`).

### Install + configure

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

### Two-terminal local run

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
npm install
npm run dev
# → vite serves on http://localhost:8080
# → demo page at   http://localhost:8080/demo
```

The frontend reads `VITE_BACKEND_URL` (defaults to `http://localhost:8000`).
The backend allow-lists `FRONTEND_ORIGIN` (defaults to `http://localhost:8080`) on its CORS middleware. If you change either port, update both env vars.

---

## Make targets

| Target | What it does |
|---|---|
| `make dev` | Run uvicorn with `--reload` on port 8000. |
| `make seed` | Build / refresh the synthetic demo dataset on disk via `scripts/seed_demo.py`. Idempotent. |
| `make docker` | `docker compose up --build` — runs backend + Qdrant together. |
| `make test` | Run the pytest suite (unit + property + integration). The real-Groq `smoke` marker is excluded by default. |

---

## Configuration

All settings live in `.env` (see `.env.example` for the full list and defaults).

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — | Required for enrichment and reflection. |
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Groq model id used by enricher and reflector. |
| `EMBEDDING_PROVIDER` | `local` | `local` for sentence-transformers, `huggingface` for HF Inference Router (production). |
| `HUGGINGFACE_API_KEY` | — | Required when `EMBEDDING_PROVIDER=huggingface`. |
| `QDRANT_PATH` | `./.qdrant` | Filesystem path for the embedded Qdrant store. |
| `EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | Sentence-transformers model for 384-dim embeddings. |
| `FRONTEND_ORIGIN` | `http://localhost:8080` | Origin allowed by CORS. Multi-origin supported via comma separation. |
| `SESSION_TTL_HOURS` | `1` | Demo sessions and uploaded data are swept after this many hours. |
| `MAX_UPLOAD_MB` | `5` | Upload size cap enforced by `/api/v1/memories/upload`. |
| `AUTO_SEED_ON_BOOT` | `false` | Auto-runs `seed_demo.py` on app startup. Used in production where `/tmp` is ephemeral. |

---

## Project layout

```
app/
├── main.py             FastAPI app, CORS, router registration, lifespan with auto-seed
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
└── integration/        FastAPI TestClient end-to-end checks (124 tests pass)
```

Full requirements, design doc, and 47-task DAG are in the frontend repo at `.kiro/specs/mvp-live-demo/`.

---

## Roadmap

What's in the demo today:
- Single anonymous session (no auth)
- WhatsApp parser only
- File-backed Qdrant + SQLite (`/tmp/*` paths in prod)
- Synchronous pipeline
- LLaMA-3.1-8b reflector

What's next (separate specs in progress):
- Phase 1: Identity (Clerk auth, per-user Qdrant collections, managed Postgres)
- Phase 2: Knowledge graph (entity linking, relationship strength, graph reranking)
- Phase 3: Multi-agent system (orchestration, retrieval, reflection, timeline, safety agents)
- Phase 4: Event-driven workers (Celery + Redis, async fan-out)
- Phase 5: Multi-source ingestion (Telegram, iMessage, audio via Whisper) + streaming chat (SSE)

See [the full roadmap analysis](https://github.com/miashraf1818/echo-vault-intelligence) for context.

---

## License

[MIT](LICENSE) © 2026 Mohammed Ikram Ashrafi

Built solo. Open to feedback, PRs, and conversation. Find me on [LinkedIn](https://www.linkedin.com/in/mohammed-ikram-ashrafi/) or [the portfolio site](https://www.mohammed-ikram-ashrafi.in/).
