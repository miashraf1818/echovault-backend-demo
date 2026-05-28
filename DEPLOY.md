# Deploying EchoVault AI

Two repos, two deploys. Frontend → Vercel (already connected to
`echovaultai.me`). Backend → **Render free tier** (this repo). They
communicate over HTTPS with CORS.

This guide is a copy-pasteable runbook. Do the backend first so you have
its public URL before configuring Vercel.

> **Free-tier reality check.** Render's free web service plan is 512 MB
> RAM, no persistent disk, and the container sleeps after 15 minutes of
> idle. To fit in that budget we:
>
> * route embeddings through **HuggingFace's free Inference API** instead
>   of running `sentence-transformers` in-process (~130 MB saved),
> * **auto-seed on every boot** since `/tmp` is wiped between cold starts.
>
> Cold start after sleep takes ~30-60s. Subsequent requests are instant
> until the next sleep.

---

## 0. Prerequisites

- A [Groq API key](https://console.groq.com/keys). Your local key works
  fine; you can also create a separate prod key.
- A [HuggingFace account](https://huggingface.co) and a **Read** access
  token. Settings → Access Tokens → New token. Format `hf_xxxxxxx…`.
- A [Render account](https://render.com). Free, no credit card required.
- The backend GitHub repo: `github.com/miashraf1818/echovault-backend-demo`
  (you already created this).

---

## 1. Backend → Render

### 1a. Push this repo to GitHub

From the backend repo root:

```bash
cd ~/Demo\ for\ EchoVaultAI/echovault-backend-demo

# The .gitignore excludes .env, .qdrant/, *.db, .venv etc., so this is
# safe. Run `git status` first if you want to double-check.
git status
git add .
git commit -m "Render-ready: HF embeddings + auto-seed + render.yaml"

git remote add origin https://github.com/miashraf1818/echovault-backend-demo.git
# (or git@github.com:miashraf1818/echovault-backend-demo.git over SSH)
git push -u origin main
```

### 1b. Create the Render service from the blueprint

The repo ships a `render.yaml` blueprint, so Render wires the service in
a single click:

1. Go to https://dashboard.render.com/blueprints → **New Blueprint Instance**
2. Connect the GitHub repo `echovault-backend-demo`
3. Render reads `render.yaml`, shows you a one-service plan, and asks for
   the two secrets it can't infer:
   - `GROQ_API_KEY` — paste your `gsk_…` key
   - `HUGGINGFACE_API_KEY` — paste your `hf_…` token
4. Click **Apply**. Render builds the Docker image and deploys.

The first build takes ~3-4 minutes (PyTorch wheels are big even though we
don't actually load the model in production). Subsequent deploys are ~1 min.

### 1c. Watch the boot logs

Open the service → **Logs**. Within ~10s of the container starting you
should see:

```
INFO     uvicorn.error: Application startup complete.
INFO     app.main: background sweep loop started (interval=300.0s)
INFO     app.services.embedder: Using HuggingFace Inference API for embeddings (BAAI/bge-small-en-v1.5)
INFO     app.main: Auto-seed: building demo seed session at boot…
INFO     app.main: Auto-seed: complete in 7.3s.
```

If you see `Auto-seed: skipping (seed session already present, …)` after
a redeploy, that means the container reused a warm volume — fine.

### 1d. Capture the URL + verify

Render assigns `https://echovault-backend-demo.onrender.com` (or similar
based on your service name). Confirm it via:

```bash
curl -s https://echovault-backend-demo.onrender.com/api/v1/health | jq
# Expect: { "status": "ok", "data": { "status": "ok", "dependencies": { ... } }, "error": null }

curl -s -X POST https://echovault-backend-demo.onrender.com/api/v1/demo/initialize \
  -H "Content-Type: application/json" -d '{}' | jq '.data.chunk_count'
# Expect: 13
```

If `/demo/initialize` returns `DEPENDENCY_DOWN`, the auto-seed step
hasn't finished yet (free-tier cold starts can take 60s) or HF didn't
authenticate. Wait 30s and retry, or scroll the logs for
`HUGGINGFACE_API_KEY` errors.

---

## 2. Frontend → Vercel

### 2a. Set environment variables

In the Vercel dashboard for the `echo-vault-intelligence` project:

**Settings → Environment Variables → Add**

| Key | Value | Environments |
|---|---|---|
| `VITE_BACKEND_URL` | `https://echovault-backend-demo.onrender.com` (use the URL Render gave you) | Production (and Preview) |
| `VITE_FORMSPREE_ID` | `xaqkaayp` | Production, Preview, Development |

`VITE_FORMSPREE_ID` is optional — the app falls back to the same id from
`src/services/waitlist.ts`. Setting it explicitly makes prod swappable.

Don't put `localhost` in the production environment.

### 2b. Push the frontend

```bash
cd ~/Demo\ for\ EchoVaultAI/echo-vault-intelligence
git add .
git status        # double-check no .env / .env.local appear
git commit -m "feat: live demo route, waitlist Formspree integration, polish"
git push origin main
```

Vercel auto-deploys on push to `main`. Watch the build at
https://vercel.com/dashboard.

### 2c. Smoke test live

After the Vercel deploy goes green:

1. Open https://echovaultai.me/demo (and https://www.echovaultai.me/demo).
2. **Cold-start warning.** If the Render service has been idle, the first
   request will take ~30-60 seconds. The page will show the `ErrorState`
   banner briefly while `/health` times out, then succeed on retry. The
   "Retry" button is wired for exactly this.
3. Click **Try with sample data** → 13 chunks render → ask a question →
   verify a grounded answer with citation badges.
4. Click **Upload your own** → drop the bundled
   `app/data/seed/whatsapp_sample.txt` → pipeline animates → chat works.
5. Open https://echovaultai.me/waitlist → submit a real email → check
   your Formspree dashboard for the new submission.

If any step fails, the runbook in `SMOKE_TEST.md` has the per-stage
diagnostics.

---

## 3. Day-2 operations

### Deploy a new backend version

```bash
cd ~/Demo\ for\ EchoVaultAI/echovault-backend-demo
git push origin main
```

`autoDeploy: true` in `render.yaml` triggers a fresh build on every push.

### Rotate the Groq or HF key

Render dashboard → Service → **Environment** → edit the value → **Save**.
Render redeploys the service automatically.

### Tail logs

Render dashboard → Service → **Logs** (live tail, free).

### Free-tier sleep

Render's free web service stops the container after 15 minutes of
inactivity. The first request after sleep takes ~30-60s while the
container warms up and the auto-seed rebuilds. If that's too slow:

- Upgrade to the **Starter** plan (~$7/month) to stay always-on.
- Or use a free uptime ping (e.g.
  [UptimeRobot](https://uptimerobot.com)) to hit `/api/v1/health` every
  5 minutes. Render explicitly disallows this for keeping free services
  alive — it's a TOS gray area, weigh accordingly.

### Memory limits

The free tier caps at 512 MB RAM. With `EMBEDDING_PROVIDER=huggingface`
the steady-state footprint is ~150-200 MB. If you ever flip back to
`local`, the BGE model alone needs ~250 MB more and you'll OOM under
load.

---

## 4. Quick reference: env / secrets

### Backend (Render)

| Var | Set via | Purpose |
|---|---|---|
| `GROQ_API_KEY` | Render dashboard | Required. Enrichment + reflection. |
| `HUGGINGFACE_API_KEY` | Render dashboard | Required when `EMBEDDING_PROVIDER=huggingface`. |
| `EMBEDDING_PROVIDER` | `render.yaml` | `huggingface` in prod, `local` in dev. |
| `FRONTEND_ORIGIN` | `render.yaml` | CORS allow-list. Comma-separated for apex + www. |
| `QDRANT_PATH` | `render.yaml` | `/tmp/qdrant` (ephemeral on free tier). |
| `METADATA_DB_PATH` | `render.yaml` | `/tmp/metadata.db` (ephemeral on free tier). |
| `EMBED_MODEL`, `GROQ_MODEL` | `render.yaml` | Pinned at deploy time. |
| `SESSION_TTL_HOURS`, `MAX_UPLOAD_MB` | `render.yaml` | Demo lifecycle + upload cap. |
| `AUTO_SEED_ON_BOOT` | `render.yaml` | `true` on free hosts so `/demo/initialize` works after sleep. |

### Frontend (Vercel)

| Var | Where | Purpose |
|---|---|---|
| `VITE_BACKEND_URL` | Vercel dashboard | Public Render URL. Required in production. |
| `VITE_FORMSPREE_ID` | Vercel dashboard | Optional. Defaults to `xaqkaayp`. |

That's the entire surface. No other secrets cross either boundary.
