# ScarTrace — Autonomous Multi-Agent Supply-Chain Quality & Memory Intelligence

ScarTrace prevents silent quality escapes by pairing **Hindsight Cloud multi-hop persistent memory** (`retain`, `recall`, `reflect`, Knowledge Pages, Memory Defense) with **calibrated entity resolution**, **real UCI SECOM wafer telemetry drift scoring**, a **deterministic temporal policy gate**, **semantic + fact-grounded hallucination detection**, **idempotent Q-learning**, **Groq dual-model evaluation** (`openai/gpt-oss-120b` → `openai/gpt-oss-20b`), and a **human-gated 5-agent Band AI mesh**.

---

## Core Architecture

![ScarTrace — Autonomous Supply-Chain Quality & Memory Architecture](docs/architecture.jpg)

### Key Engineering & Safety Safeguards
- **Strict Boundary Validation & Sanitization (`/ingest-doc`)**: Rejects unrelated non-shipment PDFs/CSVs immediately with `HTTP 400 Invalid file`, scrubs PII, API secrets, and prompt/tool-smuggling injections via `sanitize_for_memory()`, and computes a canonical **SHA-256 `input_hash`** before parallel evaluation.
- **Calibrated Entity Resolution (`backend/entity_resolution.py`)**: Combines exact, corporate-suffix-normalized, fuzzy (`SequenceMatcher` + token Jaccard), and document-evidence matching with calibrated confidence thresholds (`>= 0.88` auto-resolved, `0.62–0.88` uncertain escalation to `REVIEW`).
- **Hallucination & Claim Verification (`backend/hallucination.py`)**: Validates cited SCARs, policies, canonical sites, unit quantities, semantic thermal-pass paraphrases, and verdict polarity into `VERIFIED`, `UNSUPPORTED`, and `UNCERTAIN` claims.
- **Security, RBAC & Circuit Breaking (`backend/security.py`, `backend/observability.py`)**: Enforces least-privilege `AGENT_PERMISSIONS`, strict Pydantic output schema validation (`LLMVerdictSchema`), tenant-isolated `_RECALL_CACHE` keys, and a thread-safe `CircuitBreaker` over external LLM calls.
- **Fail-Closed Degradation**: Unreachable Hindsight memory (`MEMORY_UNAVAILABLE`) or uncertain entity matches never silently return `RELEASE`—clean-looking lots escalate to safe `REVIEW`. Stopping/removing Band Desktop reports `BAND_UNAVAILABLE`.
- **Human Sign-Off Lock & Interactive Stress Screen**: Step 2 supports live `Not Performed` / `PASS` / `FAIL` Extended Stress Test updates across `/compare` and `/band/run`, while Step 3 locks the 5-agent verification band until **Final Human Sign-Off** is recorded.
- **Idempotent Q-Learning**: `Q_new = Q_old + 0.25 × (R - Q_old)` updates atomically in SQLite (`BEGIN IMMEDIATE`), rejects duplicate `event_id`s (`409 Conflict`), suppresses strategies below `-0.35`, and syncs outcomes to Hindsight via `hindsight_outbox`.

---

## Evaluation & Benchmark Summary

Full methodology, splits, ablations, and reproducibility details are documented in [docs/EVALUATION_REPORT.md](docs/EVALUATION_REPORT.md). *(Synthetic splits and real public UCI SECOM telemetry are reported separately; deterministic latency is separated from live LLM inference.)*

| Evaluation Benchmark | Precision | Recall | F1-Score | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Held-Out 5-Agent ScarTrace (`240` synthetic)** | **`0.9818`** | **`1.0000`** | **`0.9908`** | Det. `P50=1.985 ms`, `P95=2.377 ms`, `1015.1` est. tokens (`$0.000222`/run) |
| Held-Out Fair Single-Agent (`240` synthetic) | `0.9806` | `0.9383` | `0.9590` | Same evidence context; misses subtle policy-override conflicts |
| Held-Out Rule-Based Only (`240` synthetic) | `0.9779` | `0.8210` | `0.8926` | Zero LLM/graph cost, misses `29` alias/policy traps |
| **UCI SECOM Real Public (`25` wafer profiles)** | **`1.0000`** | **`1.0000`** | **`1.0000`** | `synthetic: false` (`15` fail / `10` pass wafers, `P50=0.001 ms`) |
| Hallucination Detector (`120` scenarios) | `1.0000` | `0.8333` | `0.9091` | Catches `75/90` across 6 categories (`0/30` clean FPs) |
| Security, Reliability & Duplicate Guard | — | — | `1.0000` | `4/4` injections blocked · `100/100` concurrent duplicates blocked |

- **Live Provider Telemetry Probe (`openai/gpt-oss-120b`):** `llm_inference_ms=1800.71 ms`, actual usage `501` prompt + `256` completion = `757` total tokens (`billing_source: PROVIDER_ACTUAL`, `$0.000229`).

---

## Quick Start

### 1. Configure Environment
```bash
cp .env.example .env
# Add your HINDSIGHT_API_KEY and GROQ_API_KEY in .env
```

### 2. Backend Setup, Evaluation & Testing
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r backend/requirements.txt

# Seed Hindsight Cloud bank (scartrace-prod) + Knowledge Pages
PYTHONPATH=. python backend/seed_loader.py

# Run Full Pytest Suite (21 tests) & 540-Scenario + UCI SECOM Audit Benchmark
PYTHONPATH=. pytest -v
PYTHONPATH=. python -m backend.eval_suite --live

# Start FastAPI backend on :8000
PYTHONPATH=. uvicorn backend.main:app --reload --port 8000
```

### 3. Frontend Console (Next.js 14)
```bash
cd frontend
npm install
npm run dev
# Open http://localhost:3000
```

---

## API Endpoints
- `GET /health` — Backend, Hindsight Cloud, Groq, Band Desktop 5-agent mesh, SECOM, and SQLite status
- `GET /shipments` — 25 calibrated shipments + SECOM & NASA IGBT public telemetry summaries
- `POST /compare` — Identical SHA-256 input counterfactual Memory OFF vs. Memory ON evaluation with `agent_trace` observability and `extended_screen_status` override
- `POST /ingest-doc` — Strict CoC PDF/CSV extraction (`HTTP 400` on non-shipment files) + Memory Defense redaction
- `GET /graph/{supplier}` — Calibrated entity resolution + normalized 3-hop ownership & SCAR graph
- `GET /policies` & `POST /policies` — Temporal policy registry & live directive creation (`SQLite + Hindsight retain`)
- `GET /strategies` & `POST /feedback` — Contextual bandit Q-scores & atomic idempotent outcome updates
- `GET /knowledge-pages` — Hindsight living Knowledge Pages
- `GET /benchmark` — 25-case counterfactual calibration report
- `GET /evaluation-suite` — 540-scenario synthetic evaluation, architecture comparison, reliability & duplicate-protection metrics
- `GET /band/status` & `POST /band/run` — 5-agent Band AI room status & live `@mention` handoff execution
- `POST /decisions/{decision_id}/human-review` — Human reviewer final sign-off

---

## Dataset Attribution
- **UCI SECOM Semiconductor Manufacturing Dataset**: https://archive.ics.uci.edu/dataset/179/secom (`1,567` rows, `590` sensors)
- **NASA PCoE IGBT Accelerated Aging Dataset**: https://data.nasa.gov/dataset/insulated-gate-bipolar-transistor-igbt-accelerated-aging
- All supplier names (`DeltaPack Technologies`, `Kestrel`, `NovaChip`, `SiliconMint Precision`, etc.), SCARs, policies, and shipments in `data/synthetic/` and the `540`-scenario synthetic evaluation suite are fictional demonstration fixtures.
