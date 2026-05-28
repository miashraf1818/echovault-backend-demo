# Deploying EchoVault AI

Two repos, two deploys. Frontend → Vercel (already connected to
`echovaultai.me`). Backend → Fly.io (this repo). They communicate over
HTTPS with CORS.

This guide is a copy-pasteable runbook. Do the backend first so you have
its public URL before configuring Vercel.

---

## 0. Prerequisites

- A Groq API key (https://console.groq.com/keys). The dev value in your
  local `.env` is fine to reuse, but you can also create a separate prod
  key and rotate it independently.
- An empty GitHub repo for the backend. You said you created
  `github.com/miashraf1818/echovault-backend-demo` — that's the one.
- A Fly.io account. Sign in at https://fly.io and verify your email + add
  a credit card (free tier still requires it).
- The `flyctl` CLI:
  ```bash
  brew install flyctl    # macOS
  # or: curl -L https://fly.io/install.sh | sh
  flyctl version
  ```

---

## 1. Backend → Fly.io

### 1a. Initialize the git repo and push to GitHub

From the backend repo root:

```bash
cd ~/Demo\ for\ EchoVaultAI/echovault-backend-demo

# Sanity-check what's about to be committed. The .gitignore already
# excludes .env, .qdrant/, *.db, .venv, .pytest_cache, etc. — but
# verify before pushing.
git init -b main
git add .
git status        # confirm no .env, .qdrant/, *.db, .venv files appear
git commit -m "Initial commit: EchoVault AI demo backend"

git remote add origin git@github.com:miashraf1818/echovault-backend-demo.git
git push -u origin main
```

If `git@…` SSH fails, use the HTTPS URL from GitHub instead.

### 1b. Authenticate `flyctl`

```bash
flyctl auth login    # opens a browser
```

### 1c. First deploy — `flyctl launch` (one time only)

```bash
cd ~/Demo\ for\ EchoVaultAI/echovault-backend-demo
flyctl launch --no-deploy --copy-config --region bom
```

Walk through the prompts:

- **App name:** pick something like `echovault-backend-demo` (must be globally
  unique on Fly). Note the URL Fly assigns — typically
  `https://<your-app-name>.fly.dev`. You'll need it for the frontend.
- **Postgres / Redis:** No to both. The backend uses embedded Qdrant +
  SQLite on a Fly volume.
- **Deploy now?:** No. We need to set secrets and create the volume first.

Fly writes your app name into `fly.toml` and creates the app on its end.

### 1d. Create the persistent volume

```bash
flyctl volumes create echovault_data --region bom --size 1
```

(`bom` = Mumbai. Use whatever region you set in `fly.toml`. 1 GB is
plenty for the demo dataset.)

### 1e. Set production secrets

The only true secret is the Groq key. Everything else is non-secret env
configured in `[env]` inside `fly.toml`.

```bash
flyctl secrets set GROQ_API_KEY="gsk_••••••"
```

(Optional: rotate later with the same command. `flyctl secrets list` to
see what's set, `flyctl secrets unset GROQ_API_KEY` to clear.)

### 1f. Deploy

```bash
flyctl deploy
```

The first deploy will:

1. Build the Docker image (~2-3 minutes; sentence-transformers + torch
   are heavy).
2. Push it to Fly's registry.
3. Boot one machine in your region with the volume mounted at `/data`.
4. Run the HTTP healthcheck against `/api/v1/health`.

When it's green:

```bash
curl -s https://<your-app-name>.fly.dev/api/v1/health | jq
# Expect: { "status": "ok", "data": { "status": "ok", "dependencies": { ... } }, "error": null }
```

### 1g. Build the demo seed (one-time, runs on the production VM)

The seed script populates the Qdrant store with the synthetic sample
data so `/demo/initialize` has something to clone. Run it once on the
deployed VM:

```bash
flyctl ssh console -C "python /app/scripts/seed_demo.py"
```

This downloads the BGE model into the volume's `HF_HOME` cache (one
time) and writes 13 enriched chunks to `/data/qdrant` + `/data/metadata.db`.
Subsequent restarts are instant — the volume keeps both stores warm.

Verify:

```bash
curl -s -X POST https://<your-app-name>.fly.dev/api/v1/demo/initialize \
  -H "Content-Type: application/json" -d '{}' | jq '.data.chunk_count'
# Expect: 13
```

If you ever need to wipe and reseed:

```bash
flyctl ssh console -C "rm -rf /data/qdrant /data/metadata.db && python /app/scripts/seed_demo.py"
```

### 1h. Capture the backend URL

You'll need it for Vercel. It's:

```
https://<your-app-name>.fly.dev
```

Confirm it on the Fly dashboard or via `flyctl info`.

---

## 2. Frontend → Vercel

### 2a. Set environment variables

In the Vercel dashboard for the `echo-vault-intelligence` project:

**Settings → Environment Variables → Add**

| Key | Value | Environments |
|---|---|---|
| `VITE_BACKEND_URL` | `https://<your-app-name>.fly.dev` | Production (and Preview if you want demos on PR builds) |
| `VITE_FORMSPREE_ID` | `xaqkaayp` | Production, Preview, Development |

`VITE_FORMSPREE_ID` is optional — the app falls back to that same id from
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

1. Open https://echovaultai.me/demo (and https://www.echovaultai.me/demo)
2. The DemoHero should render. The health check on mount should succeed
   — if you see the `ErrorState` banner, `VITE_BACKEND_URL` is wrong or
   the Fly app is down.
3. Click **Try with sample data** → 13 chunks render → ask a question →
   verify a grounded answer with citation badges.
4. Click **Upload your own** → drop the bundled
   `app/data/seed/whatsapp_sample.txt` → pipeline animates → chat works.
5. Open https://echovaultai.me/waitlist → submit your real email → check
   your Formspree dashboard for the new submission.

If any step fails, the runbook in `SMOKE_TEST.md` has the per-stage
diagnostics.

---

## 3. Day-2 operations

### Deploy a new backend version

```bash
cd ~/Demo\ for\ EchoVaultAI/echovault-backend-demo
git push origin main   # GitHub copy stays in sync
flyctl deploy          # actually pushes to Fly
```

GitHub-driven auto-deploy is **not** wired up by default. If you want it,
the Fly side ships an Action — see https://fly.io/docs/launch/continuous-deployment-with-github-actions/.

### Rotate the Groq key

```bash
flyctl secrets set GROQ_API_KEY="gsk_new_key"
```

Fly redeploys the machine automatically.

### Tail logs

```bash
flyctl logs        # follow the live tail
flyctl status      # machine health
```

### Cold-start timing

The `auto_stop_machines = "stop"` setting in `fly.toml` lets the VM go
to sleep when idle. First request after sleep takes ~5-15 seconds (the
HuggingFace cache is on the volume, so the BGE model loads from local
disk rather than re-downloading). If that's too slow for your demo
audience, switch to `auto_stop_machines = false` and pay for the always-on
machine — Fly's free tier covers ~720 hours/month of `shared-cpu-1x`,
which is one always-on machine.

### Free-tier cost

Mumbai is **not** in Fly's free-tier region list. The smallest
`shared-cpu-1x` 1 GB machine is roughly $5/month always-on. Use
`auto_stop_machines = "stop"` (the default in `fly.toml`) to drop that to
near-zero when there's no traffic — you only pay for actual seconds of
machine runtime.

---

## 4. Quick reference: env / secrets

### Backend (Fly.io)

| Var | Set via | Purpose |
|---|---|---|
| `GROQ_API_KEY` | `flyctl secrets set` | Required. Enrichment + reflection. |
| `FRONTEND_ORIGIN` | `fly.toml [env]` | CORS allow-list. Comma-separated for apex + www. |
| `QDRANT_PATH` | `fly.toml [env]` | `/data/qdrant`. Lives on the volume. |
| `METADATA_DB_PATH` | `fly.toml [env]` | `/data/metadata.db`. Lives on the volume. |
| `EMBED_MODEL`, `GROQ_MODEL` | `fly.toml [env]` | Pinned at deploy time. |
| `SESSION_TTL_HOURS`, `MAX_UPLOAD_MB` | `fly.toml [env]` | Demo lifecycle + upload cap. |
| `HF_HOME`, `TRANSFORMERS_CACHE`, `SENTENCE_TRANSFORMERS_HOME` | `fly.toml [env]` | Send the BGE model cache to the volume. |

### Frontend (Vercel)

| Var | Where | Purpose |
|---|---|---|
| `VITE_BACKEND_URL` | Vercel dashboard | Public Fly URL. Required in production. |
| `VITE_FORMSPREE_ID` | Vercel dashboard | Optional. Defaults to `xaqkaayp`. |

That's the entire surface. No other secrets cross either boundary.
