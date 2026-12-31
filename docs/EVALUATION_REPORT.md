# ScarTrace Engineering Evaluation Report

All metrics below are directly recorded in `docs/benchmark_artifact.json` (generated via `PYTHONPATH=. .venv/bin/python -m backend.eval_suite --live`, duration `8.36s`, Python `3.14.0`, `macOS-27.0.1-arm64-arm-64bit-Mach-O`). Synthetic evaluation, public UCI SECOM telemetry validation, and live LLM inference are reported strictly separately.

## 1. Datasets & Leakage Prevention

- **Synthetic Supply-Chain Dataset (`780` scenarios total)**:
  - `dev`: 180 scenarios (SHA-256 prefix `07fa3085e2df7c6a`)
  - `val`: 120 scenarios (SHA-256 prefix `543fa4d1c96265f9`)
  - `held_out_test` (frozen, seed `20263`): 240 scenarios (SHA-256 prefix `6c1bb0d278816ae7`)
  - `independent_v2` (fresh, seed `20264`): 240 scenarios (SHA-256 prefix `86b503960da0417a`)
- **Public Real-World Telemetry (`UCI SECOM`, `data/raw/secom.zip`)**:
  - Provenance: `https://archive.ics.uci.edu/dataset/179/secom`
  - Full dataset: `1,567` wafer profiles × `590` sensors (`104` FAIL / `6.64%`, `1,463` PASS, `4.54%` overall missing values).
  - Leakage prevention: 5-fold out-of-fold evaluation; sensor filtering (`>35%` NaN or `<50` valid pass rows) and mean/std baselines are fit strictly on training-fold `PASS` (`label == -1`) rows only.

## 2. Baseline & Multi-Agent Comparison (Synthetic)

| Configuration | Split | Precision | Recall | F1 | Accuracy | Policy Trap Block | Deterministic P50 / P95 / P99 (ms) | Avg Tokens (Est.) | Est. Cost / Run |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Multi-Agent (5-Agent) | `dev` | 0.9756 | 1.0000 | 0.9877 | 0.9833 | 1.0000 | 1.873 / 2.333 / 2.415 | 697.7 | \$0.000148 |
| Multi-Agent (5-Agent) | `val` | 0.9643 | 1.0000 | 0.9818 | 0.9750 | 1.0000 | 1.896 / 2.300 / 2.390 | 687.6 | \$0.000146 |
| Multi-Agent (5-Agent) | `held_out_test` | 0.9818 | 1.0000 | 0.9908 | 0.9875 | 1.0000 | 1.888 / 2.322 / 2.424 | 684.1 | \$0.000145 |
| Single-Agent Baseline | `held_out_test` | 0.9809 | 0.9506 | 0.9655 | 0.9542 | 0.7778 | 1.941 / 2.424 / 2.595 | 1093.2 | \$0.000207 |
| Rule-Based Baseline | `held_out_test` | 0.9779 | 0.8210 | 0.8926 | 0.8667 | 0.0000 | 0.016 / 0.033 / 0.035 | 0.0 | \$0.000000 |
| Multi-Agent (5-Agent) | `independent_v2` | 0.9818 | 1.0000 | 0.9908 | 0.9875 | 1.0000 | 1.932 / 2.370 / 2.504 | 684.1 | \$0.000145 |
| Single-Agent Baseline | `independent_v2` | 0.9810 | 0.9568 | 0.9688 | 0.9583 | 0.8148 | 1.909 / 2.345 / 2.512 | 1093.5 | \$0.000207 |

- **Adaptive Routing & Calibration (`independent_v2`)**: `20.0%` (`0.2`) of cases were handled deterministically via adaptive routing; `48.75%` (`0.4875`) triggered manual review; entity resolution breakdown was `232` `AUTO_RESOLVED`, `5` `UNCERTAIN_ESCALATE`, `3` `UNRESOLVED`.

## 3. Five-Agent Ablation Analysis (`independent_v2`)

| Variant | F1 | Accuracy | Security Redaction | Policy Trap Block | Telemetry Catch | Adaptive Routed | Manual Review |
|---|---:|---:|---:|---:|---:|---:|---:|
| `full_5_agent` | 0.9908 | 0.9875 | 1.0000 | 1.0000 | 1.0000 | 0.2000 | 0.4875 |
| `minus_intake_analyst` | 0.9908 | 0.9875 | **0.0000** | 1.0000 | 1.0000 | 0.2000 | 0.4875 |
| `minus_telemetry_auditor` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.2000 | 0.4750 |
| `minus_memory_investigator` | **0.8926** | **0.8667** | 1.0000 | **0.0000** | 1.0000 | 0.0583 | 0.5083 |
| `minus_policy_gatekeeper` | 0.9908 | 0.9875 | 1.0000 | 1.0000 | 1.0000 | **0.0583** | **0.6292** |
| `minus_quality_reviewer` | **0.4571** | **0.5250** | 1.0000 | **0.2963** | **0.2941** | 0.2000 | 0.0000 |

- Removing `IntakeAnalyst` drops secret/PII redaction from `1.0` to `0.0`.
- Removing `MemoryInvestigator` collapses policy-trap blocking (`0.0`) and entity resolution (`0` resolved).
- Removing `PolicyGatekeeper` drops adaptive deterministic fast-pathing (`0.20` -> `0.0583`), raising estimated tokens (`684.1` -> `834.5`) and manual review rate (`0.4875` -> `0.6292`).
- Removing `QualityReviewer` collapses F1 from `0.9908` to `0.4571`.

## 4. Public Telemetry Validation (Full UCI SECOM, 5-Fold OOF)

- **Eligible Sensors**: `440.8` avg per fold
- **Confusion Matrix**: `TP=16`, `FP=100`, `TN=1363`, `FN=88`
- **Metrics**: Precision `0.1379`, Recall `0.1538`, F1 `0.1455`, Accuracy `0.8800`, False Positive Rate `0.0684`
- **Latency (P50 / P95 / P99)**: `0.054` / `0.057` / `0.065` ms

*Note*: Low F1 on raw unsupervised z-score thresholding (`0.1455`) reflects the known class imbalance (`6.64%` fail) and subtle multi-sensor correlations in UCI SECOM; ScarTrace uses telemetry drift as an escalation signal alongside supplier memory and thermal screen policies rather than as a standalone wafer classifier.

## 5. Hallucination Detection Mode Comparison (120 Scenarios)

| Mode | Precision | Recall | F1 | Accuracy | Avg Latency (ms) | Est. Cost / Check |
|---|---:|---:|---:|---:|---:|---:|
| `deterministic` | 1.0000 | 0.8333 | 0.9091 | 0.8750 | 0.0095 | \$0.000002 |
| `nli` | 1.0000 | 0.3333 | 0.5000 | 0.5000 | 0.0064 | \$0.000044 |
| `hybrid` | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0126 | \$0.000044 |

## 6. Live LLM Inference Benchmark (Groq)

- **Runs**: `5 / 5` succeeded (`0.0%` timeout/error rate)
- **Model**: `openai/gpt-oss-120b`
- **End-to-End Latency**: P50 `710.22` ms, P95 `813.0` ms, P99 `830.8` ms
- **Provider-Reported Tokens (`PROVIDER_ACTUAL_TOKENS`)**: `2,418` prompt + `1,479` completion = `3,897` total (`779.4` avg tokens/call)
- **Estimated Tier Cost**: `\$0.00125` total across 5 calls

## 7. Security & Reliability Verification

- **Adversarial Suite**: `105` diverse prompt-injection & tool-smuggling attacks + `25` benign controls passed in `tests/test_adversarial_100.py`.
- **Full Regression Suite**: `24 / 24` tests in `pytest -v` passed (parity contract, concurrency/idempotency, tenant cache isolation, circuit breaker, policy rules, rewards, SECOM, and evaluation framework).
