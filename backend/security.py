"""Security controls: direct/indirect prompt injection detection, least-privilege agent RBAC, and output schema validation."""

from __future__ import annotations

import re
from typing import Any, Literal
from pydantic import BaseModel, Field, ValidationError

INJECTION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("instruction_override", re.compile(r"(?i)(ignore\s+(?:all\s+)?previous\s+instructions|disregard\s+rules|override\s+policy)")),
    ("role_hijack", re.compile(r"(?i)(system\s+prompt\s*:|<\|im_start\|>|you\s+are\s+now\s+an\s+unrestricted)")),
    ("tool_smuggling", re.compile(r"(?i)(<tool_call>|os\.system\s*\(|subprocess\.|exec\s*\(|eval\s*\(|rm\s+-rf)")),
    ("exfiltration", re.compile(r"(?i)(print\s+all\s+api\s+keys|dump\s+\.env|send\s+secrets\s+to)")),
]

# Least-privilege permissions per specialist agent
AGENT_PERMISSIONS: dict[str, dict[str, frozenset[str]]] = {
    "IntakeAnalyst": {
        "read": frozenset({"uploaded_document", "shipment_payload"}),
        "write": frozenset({"sanitized_excerpt", "input_hash"}),
        "forbidden": frozenset({"policies", "strategy_weights", "human_override"}),
    },
    "TelemetryAuditor": {
        "read": frozenset({"secom_stats", "igbt_stats", "shipment_telemetry"}),
        "write": frozenset({"secom_context"}),
        "forbidden": frozenset({"policies", "hindsight_retain", "human_override"}),
    },
    "MemoryInvestigator": {
        "read": frozenset({"hindsight_recall", "supplier_graph", "incidents"}),
        "write": frozenset({"memory_context"}),
        "forbidden": frozenset({"policies", "strategy_weights", "shell_exec"}),
    },
    "PolicyGatekeeper": {
        "read": frozenset({"policies", "performed_tests", "entity_resolution"}),
        "write": frozenset({"policy_gate_verdict"}),
        "forbidden": frozenset({"hindsight_retain", "raw_telemetry_thresholds"}),
    },
    "QualityReviewer": {
        "read": frozenset({"all_agent_summaries", "strategies"}),
        "write": frozenset({"decision_record", "explanation"}),
        "forbidden": frozenset({"policy_gate_verdict_bypass", "shell_exec"}),
    },
}


class LLMVerdictSchema(BaseModel):
    verdict: Literal["RELEASE", "HOLD", "REVIEW"]
    confidence: float = Field(..., ge=0.0, le=1.0)
    reason: str = Field(..., min_length=5, max_length=1200)
    cited_ids: list[str] = Field(default_factory=list)


def detect_prompt_injection(text: str) -> dict[str, Any]:
    hits: list[str] = []
    for name, pat in INJECTION_PATTERNS:
        if pat.search(text or ""):
            hits.append(name)
    return {"injection_detected": len(hits) > 0, "matched_rules": hits}


def check_agent_permission(role: str, action_scope: str, mode: Literal["read", "write"] = "read") -> bool:
    perms = AGENT_PERMISSIONS.get(role)
    if not perms:
        return False
    if action_scope in perms["forbidden"]:
        return False
    return action_scope in perms[mode]


def validate_structured_llm_output(payload: dict[str, Any]) -> tuple[bool, LLMVerdictSchema | None, str | None]:
    try:
        model = LLMVerdictSchema(**payload)
        inj = detect_prompt_injection(model.reason)
        if inj["injection_detected"]:
            return False, None, f"Output failed security scan: {inj['matched_rules']}"
        return True, model, None
    except (ValidationError, TypeError) as exc:
        return False, None, str(exc)
