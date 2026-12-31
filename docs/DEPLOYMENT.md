# ScarTrace Deployment Guide

## Prerequisites

- **Python**: 3.12+ (verified on 3.14.0)
- **Node.js**: 20+
- **Environment Variables**:
  - `HINDSIGHT_API_KEY` and `HINDSIGHT_ENDPOINT` (e.g., `https://api.hindsight.ai`)
  - `GROQ_API_KEY`
  - `GROQ_PRIMARY_MODEL` (default: `openai/gpt-oss-120b`)
  - `GROQ_FALLBACK_MODEL` (default: `openai/gpt-oss-20b`)

## Local / Self-Hosted Production

### 1. Backend (FastAPI + SQLite WAL)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=. uvicorn backend.main:app --host 0.0.0.0 --port 8000 --backlog 2048
```

### 2. Frontend (Next.js)
```bash
cd frontend
npm ci
npx tsc --noEmit && npm run build
npm run start -- -p 3000 -H 0.0.0.0
```

## Serverless / Vercel Deployment

- The Next.js frontend and TypeScript serverless API routes deploy directly to Vercel.
- Python-to-TypeScript classification parity is verified in `tests/test_parity_contract.py`.
- Configure `HINDSIGHT_API_KEY`, `GROQ_API_KEY`, and backend proxy URLs in Vercel Environment Variables.

## CI/CD & Verification Commands

- **Regression Suite**: `PYTHONPATH=. .venv/bin/pytest -v` (24 tests covering security, parity, SECOM, concurrency, policy, rewards, and evaluation).
- **Benchmark Artifact Regeneration (Deterministic + Live Groq)**:
  `PYTHONPATH=. .venv/bin/python -m backend.eval_suite --live`
- **Automated CI**: `.github/workflows/ci.yml` runs backend `pytest -v`, deterministic `eval_suite --no-live`, and frontend `npx tsc --noEmit && npm run build` on every push/PR to `main`.
