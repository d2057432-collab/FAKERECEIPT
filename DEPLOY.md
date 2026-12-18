# Deployment & AI API Key Setup Guide — FakeReceipt AI v2

## 1. Enable the Gemini AI Key (Local `.env`)

1. Open [Google AI Studio — API Keys](https://aistudio.google.com/apikey) and sign in with your Google account.
2. Click **Create API key** and copy it.
3. Open `.env` inside `C:\Users\hHP\.gemini\antigravity\scratch\FakeReceipt\.env` and replace the placeholder:
   ```env
   GEMINI_API_KEY=AIzaSy...your_real_key...
   GEMINI_MODEL=gemini-2.5-flash
   ```
4. Restart the app (`python app.py`). The header pill will switch from **`Gemini: Off (Local)`** to **`Gemini: Active`**, enabling both automatic crop explanations and the interactive **Ask AI** Q&A bar!

> **Security:** `.env` is already ignored by `.gitignore` and `.dockerignore` so your key is never committed or baked into a Docker image.

*(When left as a placeholder or empty, FakeReceipt cleanly skips all Gemini calls and runs 100% locally.)*

---

## 2. Deploy Free on Render (Recommended — Includes Real Tesseract OCR!)

This repo includes a production `Dockerfile` (with **Tesseract OCR**, **Gunicorn**, **8 pre-built samples**, and the **trained ML model**) plus a 1-click `render.yaml` blueprint.

1. Push the `FakeReceipt` folder to a **GitHub** repository (make sure `.env` is NOT pushed — `.gitignore` handles this automatically).
2. Go to [render.com](https://render.com) → **New +** → **Blueprint** (or **Web Service** → select your repo → Runtime: **Docker**).
3. Render detects `render.yaml` automatically and sets `/healthz` as the health check.
4. When prompted for `GEMINI_API_KEY`, paste your real Gemini key (or leave blank to deploy offline-only).
5. Click **Deploy** — after ~2–3 minutes you get a public HTTPS URL!

> *Note:* Free-tier containers sleep when idle and reset ephemeral SQLite history (`data/history.db`) on redeploy; attach a small persistent disk if you need permanent history in production.

---

## 3. Deploy on Railway

1. Connect your GitHub repo on [railway.app](https://railway.app).
2. Railway auto-detects `Dockerfile` (or `Procfile` if running Python buildpack).
3. Add environment variable `GEMINI_API_KEY` (optional) and `GEMINI_MODEL=gemini-2.5-flash`.
4. Generate a public domain under **Settings → Networking**.

---

## 4. Run with Docker Locally

```powershell
cd C:\Users\hHP\.gemini\antigravity\scratch\FakeReceipt
docker build -t fakereceipt-ai .
docker run -p 5000:5000 --env-file .env fakereceipt-ai
```

Open **http://127.0.0.1:5000** (now with real Tesseract OCR inside the container!).

---

## 5. Production WSGI Check (Without Docker)

```powershell
python -c "from app import app; print('WSGI ready:', app.name)"
```
On Linux/cloud hosts, `Procfile` uses:
```text
gunicorn app:app --bind 0.0.0.0:$PORT --workers 1 --threads 4 --timeout 120
```
*(One worker with 4 threads keeps RAM usage low and shares the in-memory JSON/CSV export cache across requests.)*
