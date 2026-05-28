# EchoVault AI — MVP Live Demo Smoke Test

End-to-end manual QA checklist for the `mvp-live-demo` spec. Walk through
this document on a fresh machine after pulling both repos. Every step has
a checkbox plus a Pass / Fail / Notes line so a tester can record the run.

> Validates Requirements **9.1, 9.2, 9.4, 10.1, 10.4, 11.5** from
> `~/Demo for EchoVaultAI/echo-vault-intelligence/.kiro/specs/mvp-live-demo/requirements.md`.

**Tester:** ___________________________  **Date:** ___________  **Build / commit:** ___________

---

## 0. Prerequisites

Confirm each item before starting. None of these should require code changes.

- [ ] Python 3.11+ is on the `PATH` (`python --version`)
- [ ] `bun` is installed (`bun --version`) — `npm` or `yarn` work as fallbacks
- [ ] A valid `GROQ_API_KEY` is set in `~/Demo for EchoVaultAI/echovault-backend-demo/.env`
      (copy from `.env.example` if missing). Without it, enrichment and reflection
      return `UPSTREAM_LLM_ERROR`.
- [ ] Backend deps installed: from `echovault-backend-demo/`, run
      `uv pip install -e ".[dev]"` (or `pip install -e ".[dev]"`)
- [ ] Frontend deps installed: from `echo-vault-intelligence/`, run `bun install`
- [ ] `VITE_BACKEND_URL=http://localhost:8000` is set in the frontend
      `.env.local` (copy from `.env.example`)
- [ ] Demo seed has been built once: from `echovault-backend-demo/`, run
      `make seed`. Re-running is idempotent and should report cached output.
- [ ] (Optional) Docker is available if you want to run `make docker` instead
      of `make dev`

**Pass / Fail:** ☐ Pass  ☐ Fail  
**Notes:** ___________________________________________________________

---

## 1. Two-terminal startup

Open two terminals. Keep both visible during the run so you can scan the
backend log for the expiry sweep messages near the end of the test.

### Terminal 1 — backend

```bash
cd ~/Demo\ for\ EchoVaultAI/echovault-backend-demo
make dev
```

- [ ] Uvicorn boots without tracebacks
- [ ] Final log line shows `Application startup complete` (or equivalent)
- [ ] Log line `background sweep loop started (interval=300.0s)` appears
- [ ] `curl -s http://localhost:8000/api/v1/health | jq` returns
      `status: "ok"` with `dependencies.qdrant`, `dependencies.groq`,
      and `dependencies.embedder` all reporting a status string

**Pass / Fail:** ☐ Pass  ☐ Fail  
**Notes:** ___________________________________________________________

### Terminal 2 — frontend

```bash
cd ~/Demo\ for\ EchoVaultAI/echo-vault-intelligence
bun dev
```

- [ ] Vite reports `Local: http://localhost:8080/`
- [ ] No TypeScript errors in the dev console
- [ ] Visiting `http://localhost:8080/` renders the marketing site

**Pass / Fail:** ☐ Pass  ☐ Fail  
**Notes:** ___________________________________________________________

---

## 2. Smoke test checklist

Use a fresh browser tab in incognito / private mode for each full run so
`sessionStorage` starts empty. DevTools open on Network + Console is
recommended.

---

### Step 1 — Open the demo route

**Action:** Navigate to `http://localhost:8080/demo`.

**Expected:**
- `DemoHero` renders with the heading and subhead
- Two CTAs are visible: **"Try with sample data"** and **"Upload your own"**
- No global `ErrorState` banner
- DevTools Network shows a successful `GET /api/v1/health` (200)

**Validates:** Requirements 9.1, 9.2, 9.4

- [ ] Demo page loads
- [ ] Both CTAs visible
- [ ] Health check succeeded
- [ ] No error banner

**Pass / Fail:** ☐ Pass  ☐ Fail  
**Notes:** ___________________________________________________________

---

### Step 2 — Confirm the navigation link

**Action:** Inspect the top-level site nav (`site-shell`).

**Expected:** A `Demo` link sits between `Reflect` and `Waitlist`, styled
to match the other nav items, and shows the active-state indicator while
on `/demo`.

**Validates:** Requirement 9.1

- [ ] `Demo` link appears between `Reflect` and `Waitlist`
- [ ] Active-state indicator shows on `/demo`

**Pass / Fail:** ☐ Pass  ☐ Fail  
**Notes:** ___________________________________________________________

---

### Step 3 — Initialize with sample data

**Action:** Click **"Try with sample data"**.

**Expected:**
- DevTools Network shows `POST /api/v1/demo/initialize` returning 200
- Response body contains `session_id`, `expires_at`, `chunk_count > 0`,
  `sources[]`, and `suggested_questions[]`
- `sessionStorage` now has `evd:session_id` set to the returned UUID
- The chunk list populates with 3+ memory chunks
- Each `MemoryChunkCard` renders:
  - chunk text excerpt
  - primary tone badge (e.g. `reflective`, `encouraging`, `uncertain`)
  - intensity meter (Progress component, value 0–1)
  - one or more theme tags
  - time span

**Validates:** Requirements 4.5, 5.5, 9.2, 10.1

- [ ] `/demo/initialize` returned 200
- [ ] `session_id` stored in `sessionStorage`
- [ ] Chunks render with tone, intensity, themes, and time span

**Pass / Fail:** ☐ Pass  ☐ Fail  
**Notes:** ___________________________________________________________

---

### Step 4 — Verify the before/after view

**Action:** Switch the `BeforeAfterCompare` view between raw messages and
emotional chunks.

**Expected:**
- Raw view shows individual messages with senders and timestamps
- Chunked view shows grouped chunks
- Each chunk boundary is annotated with its `boundary_reason`
  (`time_gap`, `emotional_shift`, `size_limit`, or `end_of_stream`)

**Validates:** Requirement 10.1

- [ ] Both views render
- [ ] Boundary reasons are visible

**Pass / Fail:** ☐ Pass  ☐ Fail  
**Notes:** ___________________________________________________________

---

### Step 5 — Ask a starter question

**Action:** Click one of the 3–4 suggested starter question chips in the
`ReflectionChat` surface and send it.

**Expected:**
- The "Analytical Companion Mode" indicator is visible above or near the
  chat composer (Requirement 11.2)
- Send button is **disabled** while the request is pending
- DevTools Network shows `POST /api/v1/chat/reflect` returning 200
- The answer renders below the user message
- Inline `CitationBadge`s appear next to grounded claims, color-coded:
  - `≥ 0.9` → emerald
  - `0.7–0.9` → cobalt
  - `< 0.7` → muted (rare; usually surfaces as `[INFERENCE]` instead)
- Hovering / clicking a badge reveals source description, date, and excerpt
- Any ungrounded sentences are visibly marked `[INFERENCE]`

**Validates:** Requirements 7.7, 7.8, 10.4, 11.2

- [ ] "Analytical Companion Mode" indicator is visible
- [ ] Send button disabled while pending
- [ ] Answer renders with citation badges
- [ ] Confidence percentages show on badges
- [ ] At least one badge shows the high-confidence color
- [ ] `[INFERENCE]` markers preserved (if any)

**Pass / Fail:** ☐ Pass  ☐ Fail  
**Notes:** ___________________________________________________________

---

### Step 6 — Upload `whatsapp_sample.txt` manually

**Action:** Reload `/demo`, click **"Upload your own"**, and drop in
`echovault-backend-demo/app/data/seed/whatsapp_sample.txt`. (Any small
WhatsApp `.txt` export under 5 MB also works.)

**Expected:**
- Inline rejection logic is **not** triggered (file is `.txt` and < 5 MB)
- DevTools Network shows `POST /api/v1/memories/upload` (multipart) returning 200
- Response body matches the `upload` shape: `parsed`, `chunks[]`, `pipeline`
- `pipeline` includes `parse_ms`, `chunk_ms`, `enrich_ms`, `embed_ms`, `store_ms`
- The `PipelineStages` visualizer animates each stage in order:
  parsing → chunking → enrichment → embedding → storage
- New chunks render in the chunk list, replacing or appending to the
  sample-data chunks per the demo design

**Validates:** Requirements 2.6, 3.4, 5.5, 9.5, 10.1

- [ ] Upload accepted (no inline error)
- [ ] Upload network call returned 200
- [ ] All five pipeline stages animated in order
- [ ] Per-stage timing values present in the response

**Pass / Fail:** ☐ Pass  ☐ Fail  
**Notes:** ___________________________________________________________

---

### Step 7 — Verify chat works against uploaded data

**Action:** In the same session, send a free-form question through the
reflection chat (e.g., "What themes show up most often in these messages?").

**Expected:**
- `POST /api/v1/chat/reflect` returns 200
- Citations now reference chunks that came from the upload (compare
  `Citation.source` and `chunk_id` values to the chunks listed under the
  uploaded file)
- Confidence badges still color-code correctly
- Send button disables while the mutation is pending

**Validates:** Requirements 7.7, 9.5, 10.4

- [ ] Reflection succeeds against uploaded data
- [ ] Citations point at uploaded chunks (not seed chunks)
- [ ] Confidence badges render correctly

**Pass / Fail:** ☐ Pass  ☐ Fail  
**Notes:** ___________________________________________________________

---

### Step 8 — Trigger / wait for the session expiry sweep

The background sweep runs every 5 minutes (`SWEEP_INTERVAL_SECONDS = 300`)
and deletes every session whose `expires_at` is in the past.
`SESSION_TTL_HOURS` defaults to **1 hour**, so a real-time wait would take
over an hour. Use one of the two paths below.

**Path A — wait for natural expiry (slow):**

1. Set `SESSION_TTL_HOURS=0` in `.env`, restart `make dev`, then re-run
   Steps 3 and 6 to create a fresh session that expires immediately.
2. Wait at most 5 minutes for the next sweep tick.

**Path B — manual sweep (fast):**

In a third terminal, force the sweep with a far-future timestamp:

```bash
cd ~/Demo\ for\ EchoVaultAI/echovault-backend-demo
python - <<'PY'
from datetime import datetime, timedelta, timezone
from app.api.v1.dependencies import get_session_manager
sm = get_session_manager()
swept = sm.sweep_expired(now=datetime.now(timezone.utc) + timedelta(days=1))
print(f"swept {swept} session(s)")
PY
```

> Note: Path B uses the same Python process state only for the helper
> call; the running uvicorn process holds its own state. To exercise the
> sweep against the **server's** state, set `SESSION_TTL_HOURS=0`,
> restart, re-init, then either wait up to 5 minutes for the next sweep
> tick or send `SIGTERM` (Ctrl-C) to trigger the shutdown flush.

**Expected:**
- Backend log shows either `background sweep removed N session(s)` or
  `flushed N non-seed session(s) during shutdown`
- The seed session is **not** swept (only `kind == "user"` sessions are)

**Validates:** Requirement 11.5

- [ ] Sweep ran (log line observed)
- [ ] At least one user session was removed
- [ ] Seed session survived

**Pass / Fail:** ☐ Pass  ☐ Fail  
**Notes:** ___________________________________________________________

---

### Step 9 — Verify search returns empty for the expired session

**Action:** With the expired `session_id` from Step 8 still in
`sessionStorage` (or set manually via DevTools), call the search endpoint.

```bash
curl -i \
  -H 'Content-Type: application/json' \
  -H "X-Session-Id: <expired-session-uuid>" \
  -d '{"query": "growth"}' \
  http://localhost:8000/api/v1/memories/search
```

**Expected:** one of these two outcomes (both satisfy the requirement):

- `404` with `error.code == "SESSION_NOT_FOUND"`, **or**
- `200` with `data.results == []`

In the frontend, navigating back to `/demo` should clear
`sessionStorage` (the `useDemoSession` hook handles `SESSION_NOT_FOUND`)
and prompt the user to re-initialize.

**Validates:** Requirement 11.5

- [ ] Search returned `SESSION_NOT_FOUND` or empty results
- [ ] Frontend cleared `sessionStorage` and prompted to re-init

**Pass / Fail:** ☐ Pass  ☐ Fail  
**Notes:** ___________________________________________________________

---

## 3. Sanity checks (sweep through after the main flow)

A short list of cross-cutting checks to run once at the end.

- [ ] `GET /api/v1/health` still returns `status: "ok"` after the run
- [ ] `/demo` is responsive at the three breakpoints: 320px, 768px, 1024px
- [ ] No uncaught exceptions in the backend log
- [ ] No red errors in the browser DevTools console (warnings are okay)
- [ ] Stopping the backend with Ctrl-C produces a clean shutdown
      (sweep task cancellation + `flushed N non-seed session(s)` line)

**Pass / Fail:** ☐ Pass  ☐ Fail  
**Notes:** ___________________________________________________________

---

## 4. Run summary

| Step | Pass / Fail | Notes |
| ---- | ----------- | ----- |
| 0. Prerequisites | ☐ ☐ | |
| 1. Two-terminal startup | ☐ ☐ | |
| 2. `/demo` loads | ☐ ☐ | |
| 3. Nav link present | ☐ ☐ | |
| 4. Initialize sample data | ☐ ☐ | |
| 5. Before/after view | ☐ ☐ | |
| 6. Starter question + citations | ☐ ☐ | |
| 7. Manual upload + animated pipeline | ☐ ☐ | |
| 8. Chat against uploaded data | ☐ ☐ | |
| 9. Expiry sweep observed | ☐ ☐ | |
| 10. Search empty after expiry | ☐ ☐ | |
| 11. Sanity checks | ☐ ☐ | |

**Overall:** ☐ Pass  ☐ Fail  
**Sign-off:** ___________________________  **Date:** ___________
