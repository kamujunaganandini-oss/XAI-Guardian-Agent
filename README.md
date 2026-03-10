# CADEN — Explainable Anomaly Intelligence · Web App

> Agentic AI for anomaly detection, causal reasoning, and executive narrative generation.
> Upload any CSV → get a full analysis, chat with the assistant, download a slide deck.

---

## 🚀 One-Click Deploy (Render — Free Tier)

### Step 1 — Push to GitHub

```bash
git init
git add .
git commit -m "CADEN web app"
git branch -M main
git remote add origin https://github.com/<YOU>/caden-demo.git
git push -u origin main
```

### Step 2 — Deploy on Render

1. Go to **https://render.com** → New → **Web Service**
2. Connect your GitHub repo
3. Render auto-detects `render.yaml` — no manual config needed
4. In **Environment Variables**, add:
   - `ANTHROPIC_API_KEY` → your Anthropic key (`sk-ant-...`)
   - `SECRET_KEY` → any random string (or let Render generate it)
5. Click **Create Web Service**

Your app will be live at: `https://caden-demo.onrender.com`

> **Free tier note:** Render spins down after 15 min of inactivity. First request takes ~30s to wake up. Upgrade to Starter ($7/mo) for always-on.

---

## 🚂 Alternative: Railway

```bash
# Install Railway CLI
npm i -g @railway/cli
railway login
railway init
railway up
```

Set `ANTHROPIC_API_KEY` in the Railway dashboard → Variables.

---

## ✈️ Alternative: Fly.io

```bash
fly auth login
fly launch --name caden-demo
fly secrets set ANTHROPIC_API_KEY=sk-ant-...
fly deploy
```

---

## 💻 Run Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set API key
export ANTHROPIC_API_KEY=sk-ant-...

# 3. Start server
python app.py
# → http://localhost:5050
```

---

## 🏗 Architecture

```
caden_web/
├── app.py                      # Flask backend — all API routes, session cookie
├── requirements.txt
├── render.yaml                 # Render.com deploy config
├── Procfile                    # Railway / Fly.io
├── cleanup.py                  # Standalone session expiry script
├── agents/
│   ├── orchestrator.py         # Coordinates all agents + RAG memory
│   ├── data_agent.py           # Stage 1+2: CSV ingestion + semantic discovery
│   ├── anomaly_agent.py        # Stage 3+4+5: anomaly detection + charts
│   ├── narrative_agent.py      # GenAI executive narrative (LLM-gated)
│   ├── qa_agent.py             # Business Q&A with RAG context
│   ├── vector_store.py         # TF-IDF cosine similarity RAG (no FAISS needed)
│   └── session_store.py        # SQLite session persistence (user-scoped)
├── caden/core/                 # Core pipeline stages
│   ├── stage1_ingestion.py
│   ├── stage2_discovery.py
│   ├── stage3_anomaly.py
│   ├── stage4_hypotheses.py
│   └── stage5_charts.py
└── web/templates/index.html    # Full-stack single-file frontend
```

---

## 🔒 Security & Session Isolation

- Each browser gets a **UUID cookie** (`caden_uid`) on first visit
- All data (uploads, chat, analysis) is scoped to that UUID
- Users **cannot see** other users' sessions, chat history, or results
- SQLite stores sessions with `user_id` column enforcing isolation
- Sessions **expire after 24 hours** (see cleanup below)
- Uploaded files stored at `/tmp/caden_uploads/<uid>_<filename>.csv`

---

## ⏰ Session Cleanup (24-hour expiry)

Sessions auto-expire via the `/api/cleanup` endpoint or the standalone script.

**Option A — Uptime monitor (recommended for Render free tier)**

Add a monitor (e.g. UptimeRobot, BetterUptime) to POST to:
```
https://your-app.onrender.com/api/cleanup
```
Schedule: every 60 minutes. This also keeps the dyno awake.

**Option B — Standalone cron**

```bash
# Add to crontab: run every hour
0 * * * * python3 /app/cleanup.py >> /var/log/caden-cleanup.log 2>&1
```

**Option C — System cron on Render (paid plan)**

```yaml
# In render.yaml, add a cron service:
  - type: cron
    name: cleanup
    env: python
    schedule: "0 * * * *"
    buildCommand: pip install -r requirements.txt
    startCommand: python cleanup.py
```

---

## 📋 Pre-Deployment Checklist

- [x] Session-scoped storage (UUID cookie → SQLite rows)
- [x] 24-hour session expiry with cleanup script
- [x] 10 MB upload limit (`MAX_CONTENT_LENGTH`)
- [x] CSV-only validation (server + client side)
- [x] Slide-based downloadable HTML presentation (8 slides, keyboard nav)
- [x] Secure filename handling (`werkzeug.utils.secure_filename`)
- [x] Per-user orchestrator isolation (no global shared state)
- [x] ANTHROPIC_API_KEY via environment variable (never hardcoded)
- [x] Sample dataset available (no upload required to demo)
- [x] Gunicorn WSGI server (production-ready, not Flask dev server)

---

## 🎯 CADEN KPIs

| KPI | Full Name | Range | Meaning |
|-----|-----------|-------|---------|
| NCI | Narrative Confidence Index | 0–1.0 | Confidence in the generated narrative |
| DER | Decision Entropy Reduction | 0–1.0 | Uncertainty reduction achieved by detection |
| CDS | Causal Directedness Score | 0–1.0 | Strength of single dominant causal driver |

---

## 🌐 Live Demo

Expected URL after Render deployment:
```
https://caden-demo.onrender.com
```

Users can:
1. Open the link
2. Upload a CSV dataset **or** click "Try Sample Dataset"
3. View the executive narrative, KPIs, anomaly charts
4. Chat with the analytical assistant
5. Click "Finish Analysis & Download" → interactive 8-slide HTML report
6. All session data expires automatically after 24 hours

