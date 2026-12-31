# ScarTrace Threat Model

## Scope & Trust Boundaries

ScarTrace processes untrusted shipment documents (PDF/CSV), factory telemetry, and operator-supplied notes, while reading/writing long-term memory (Hindsight) and invoking external LLM APIs (Groq).

## Mitigated Threats

1. **Direct & Indirect Prompt Injection**
   - `backend/security.py` applies NFKC and zero-width-space normalization before scanning inputs with `INJECTION_PATTERNS` covering `instruction_override`, `role_hijack`, `tool_smuggling`, `exfiltration`, and `indirect_verdict_spoof`.
   - Verified across 105 diverse adversarial attack payloads and 25 benign control inputs in `tests/test_adversarial_100.py`.
2. **Unauthorized Tool Execution & Privilege Escalation**
   - `AGENT_PERMISSIONS` in `backend/security.py` enforces least-privilege tool/action boundaries for each of the 5 agents.
   - All LLM-generated structured verdicts are validated against `LLMVerdictSchema` before downstream policy or UI actions.
3. **Secret & PII Exposure**
   - `IntakeAnalyst` and memory defense filters redact API keys, tokens, and PII before storing memories or sending prompts (`tests/test_api_and_faults.py::test_memory_defense_redacts_secrets_and_pii`).
4. **Cross-Tenant Memory & Cache Leakage**
   - Cache entries and Hindsight bank queries are isolated per tenant/bank ID (`tests/test_reliability_concurrency.py::test_tenant_cache_isolation_and_circuit_breaker`).
5. **Non-Shipment & Malformed Uploads**
   - Uploads are validated for shipment-domain structure before workflow execution (`tests/test_api_and_faults.py::test_rejects_non_shipment_unrelated_uploads`).
6. **Hallucinated Verdicts & Policy Bypass**
   - Superseded or expired waivers cannot waive active mandatory screens (`tests/test_policy.py`).
   - `QualityReviewer` runs hybrid deterministic + NLI verification (`backend/hallucination.py`) and escalates uncertain cases to manual review.

## Remaining Limitations

- **Zero-Day Paraphrased Injections**: Regex/pattern normalization catches known structural and semantic injection classes, but novel obfuscated natural-language jailbreaks against the LLM remain possible; `LLMVerdictSchema` and deterministic policy gates act as defense-in-depth.
- **Rule-Based NLI Scope**: `verify_claim_nli()` currently targets domain-specific semantic claims (thermal qualification, SCAR history, telemetry drift) rather than arbitrary open-domain prose.
