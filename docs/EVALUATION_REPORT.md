# ScarTrace Engineering, Security & Performance Evaluation Report

## 1. Environment, Models & Provenance

- **Runtime:** Python `3.14.0`, `macOS-27.0.1-arm64-arm-64bit-Mach-O`
- **Primary LLM:** `openai/gpt-oss-120b` (`temperature=0`, JSON mode, fallback `openai/gpt-oss-20b`)
- **Persistent Memory:** Hindsight Cloud (`https://api.hindsight.ai`, graph + temporal retrieval + reranking + redaction defense)
- **Datasets (Reported Separately):**
  - **Synthetic (`540` scenarios):** Strictly isolated splits generated with independent seeds: `dev` (`180`), `val` (`120`), and `held_out_test` (`240`). Includes known aliases, unseen fuzzy/shell broker aliases, conflicting expired waivers, ambiguous/failed telemetry, and prompt-injection payloads.
  - **Independently Sourced Public Real-World Data (`25` wafer records):** Preserved samples from the **UCI Machine Learning Repository SECOM** semiconductor manufacturing dataset (`15` actual `fail` wafers + `10` actual `pass` wafers in `data/public/secom_stats.json`).

---

## 2. Held-Out (`240` Scenarios) Architecture Comparison & Split Consistency

*(Deterministic processing latency is measured separately from live LLM provider inference latency. Cost estimates use `$0.15 / 1M` input and `$0.60 / 1M` output reference pricing.)*

| Configuration | Precision | Recall | F1-Score | Accuracy | Det. Avg / P50 / P95 / P99 (ms) | Avg Tokens | Est. Cost / Run |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `dev` Multi-Agent (`180`) | `0.9756` | `1.0000` | `0.9877` | `0.9833` | `1.934 / 1.895 / 2.361 / 2.416` | `1012.9` | `$0.000222` |
| `val` Multi-Agent (`120`) | `0.9643` | `1.0000` | `0.9818` | `0.9750` | `1.927 / 1.881 / 2.316 / 2.422` | `1015.8` | `$0.000222` |
| **Held-Out 5-Agent ScarTrace (`240`)** | **`0.9818`** | **`1.0000`** | **`0.9908`** | **`0.9875`** | **`1.971 / 1.985 / 2.377 / 2.441`** | **`1015.1`** | **`$0.000222`** |
| Held-Out Fair Single-Agent (`240`) | `0.9806` | `0.9383` | `0.9590` | `0.9458` | `1.944 / 1.926 / 2.343 / 2.446` | `1092.8` | `$0.000207` |
| Held-Out Rule-Based Only (`240`) | `0.9779` | `0.8210` | `0.8926` | `0.8667` | `0.017 / 0.016 / 0.034 / 0.037` | `0.0` | `$0.000000` |

- **Live Provider Inference Probe (`openai/gpt-oss-120b`):** `executed=true`, `llm_inference_ms=1800.71 ms`, actual provider usage `501` prompt + `256` completion = `757` total tokens (`billing_source: PROVIDER_ACTUAL`, `$0.000229`).

---

## 3. Agent Ablation Analysis (Held-Out `240` Scenarios)

| Ablation | Precision | Recall | F1-Score | Accuracy | Observation |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Full 5-Agent ScarTrace | `0.9818` | `1.0000` | `0.9908` | `0.9875` | Baseline full system (`3` noisy clean FPs) |
| `- MemoryInvestigator` | `0.9779` | **`0.8210`** | **`0.8926`** | **`0.8667`** | Misses `29` alias/SCAR traps (`FN=29`) |
| `- TelemetryAuditor` | `1.0000` | `1.0000` | `1.0000` | `1.0000` | Removes noisy-clean FP in synthetic split, but blinds system to real SECOM wafer anomalies |
| `- PolicyGatekeeper` | `0.9818` | `1.0000` | `0.9908` | `0.9875` | Relies on graph/SECOM fallback; unsafe if LLM waives superseded rules |
| `- IntakeAnalyst` | `0.9818` | `1.0000` | `0.9908` | `0.9875` | Leaves adversarial tokens/injections unredacted in downstream text |

---

## 4. Real Public Dataset: UCI SECOM (`25` Wafer Samples)

- **Dataset:** UCI Machine Learning Repository SECOM (`synthetic: false`, `25` preserved rows: `15` `fail`, `10` `pass`)
- **Precision:** `1.0000` · **Recall:** `1.0000` · **F1-Score:** `1.0000` · **Accuracy:** `1.0000`
- **Latency:** `P50 = 0.001 ms`, `P95 = 0.001 ms`

---

## 5. Entity Resolution, Hallucination (`120` Scenarios), Security & Reliability

- **Entity Resolution Thresholds (`backend/entity_resolution.py`):** At `auto_threshold=0.88` and `escalate_threshold=0.62`, exact and normalized aliases auto-resolve while uncertain fuzzy matches escalate to `REVIEW` (`4/10` probes escalated, `Precision=1.0`, `Recall=1.0`).
- **Hallucination Detection (`backend/hallucination.py`, `120` scenarios):** `Precision=1.0000`, `Recall=0.8333`, `F1=0.9091`, `Accuracy=0.8750`. Catches `15/15` each of fabricated SCARs, semantic pass paraphrases, fabricated site relationships, incorrect quantities, and contradictory conclusions; misses `15/15` subtle ungrounded paraphrases without explicit claim keywords.
- **Security & Reliability (`backend/security.py`, `backend/observability.py`):**
  - Prompt injection & tool-smuggling probes caught: `4/4`
  - Least-privilege RBAC checks enforced: `true`
  - Invalid Pydantic LLM output schemas rejected: `true`
  - Circuit breaker trips to `OPEN` after failure threshold: `true`
  - Concurrent duplicate feedback blocking: `100/100` (`1.0`)

---

## 6. Remaining Limitations

1. **Semantic NLI Gap in Hallucination Detection:** Deterministic fact/pattern matching achieves `83.3%` recall across `120` hallucination scenarios because subtle ungrounded paraphrases lacking explicit keywords pass without an NLI verifier model.
2. **Real-World Coverage:** Only telemetry (`UCI SECOM` + `NASA IGBT`) is sourced from public industrial datasets; multi-hop distributor-to-subcontractor corporate graphs remain synthetic due to lack of public proprietary CoC datasets.
3. **Live LLM Latency:** End-to-end latency with live Groq inference is `~1.8s` vs `~2.0ms` local deterministic processing.

---

## 7. Reproducible Commands

```bash
cd /Users/bhargav_29/Downloads/scartrace
PYTHONPATH=. .venv/bin/pytest -v
PYTHONPATH=. .venv/bin/python -m backend.eval_suite --live
cd frontend && npx tsc --noEmit && npm run build
```
