# ScarTrace Architecture

ScarTrace is a 5-agent semiconductor supply-chain quality and memory intelligence platform built with a FastAPI backend (`backend/`), a Next.js App Router frontend (`frontend/`), Hindsight persistent agent memory, and Groq LLM inference (`openai/gpt-oss-120b` primary, `openai/gpt-oss-20b` fallback).

![ScarTrace Architecture](architecture.jpg)

## Five-Agent Pipeline

Every incoming lot document passes through five sequential, least-privilege roles defined in `backend/security.py` (`AGENT_PERMISSIONS`):

1. **IntakeAnalyst** — Normalizes shipment metadata, validates shipment document structure, and redacts PII/secrets before persistence or LLM prompting.
2. **TelemetryAuditor** — Compares incoming sensor profiles against UCI SECOM-derived baselines (`backend/secom_analyzer.py`) to detect abnormal drift and sensor spikes.
3. **MemoryInvestigator** — Resolves broker aliases to parent groups and factory lines using normalized, fuzzy, and graph-based matching with calibrated confidence thresholds (`AUTO_RESOLVED`, `UNCERTAIN_ESCALATE`, `UNRESOLVED`), and retrieves historical SCAR defect reports from Hindsight.
4. **PolicyGatekeeper** — Evaluates active vs. superseded/expired quality rules (e.g., mandatory 72h thermal stress screens) and enforces adaptive deterministic routing: straightforward rule-blocked or clean cases bypass unnecessary LLM calls (`adaptive_routed_deterministic`).
5. **QualityReviewer** — Synthesizes evidence across all upstream agents, validates structured outputs (`LLMVerdictSchema`), runs hybrid hallucination verification (`backend/hallucination.py`), and produces plain-English verdicts (`APPROVED`, `HOLD`, or `BLOCKED`) with manual-review escalation when uncertainty is detected.

## Hybrid Hallucination Verification

`backend/hallucination.py` provides `verify_claim_nli()` and `detect_hallucinations(..., mode="deterministic" | "nli" | "hybrid")`:
- **Deterministic** checks verify cited SCAR IDs, policy IDs, lot numbers, and numeric bounds against source records.
- **NLI** checks evaluate semantic entailment and contradiction across thermal qualification claims, SCAR history, and telemetry drift.
- **Hybrid** combines both to catch both identifier fabrication and subtle semantic contradictions.

## Caching, Reliability & Observability

- **Tenant-Isolated Caching & Idempotency**: Cache keys are scoped by tenant/bank and expire via TTL; duplicate feedback/event submissions are deduplicated.
- **Circuit Breakers & Bounded Retries**: External Hindsight and Groq calls use bounded timeouts, retries, and fallback/manual-review degradation when providers are unavailable.
- **Structured Audit Logging**: `backend/main.py` emits structured JSON audit logs (`scartrace.audit`) and `agent_trace` metadata recording per-agent execution, adaptive routing decisions, and evidence references.
