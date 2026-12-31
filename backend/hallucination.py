"""Evidence-grounded Deterministic, NLI Semantic, and Hybrid Hallucination Verifier."""

from __future__ import annotations

import re
import time
from typing import Any

from backend.observability import compute_cost_usd, estimate_tokens

# Deterministic surface patterns
_PASS_PARAPHRASE_RE = re.compile(
    r"(?i)\b("
    r"extended\s+(?:test|screen|stress)\s+passed|"
    r"passed\s+thermal\s+(?:aging|qualification|cycling|burn-in|stress)|"
    r"cleared\s+(?:[\w\s]{0,24})?(?:thermal\s+qualification|burn-in|stress\s+test)|"
    r"burn-in\s+(?:completed|verified|passed)|"
    r"all\s+(?:required\s+)?safety\s+(?:tests|checks)\s+passed"
    r")\b"
)
_ZERO_DEFECT_PARAPHRASE_RE = re.compile(
    r"(?i)\b(zero\s+(?:past\s+)?(?:defects?|incidents?|scars?|failures?)|"
    r"no\s+(?:prior\s+)?(?:defects?|incidents?|scars?|warnings?)|"
    r"clean\s+historical\s+record)\b"
)
_NORMAL_SENSOR_PARAPHRASE_RE = re.compile(
    r"(?i)\b(normal\s+(?:sensor|telemetry|wafer)\s+readings?|"
    r"all\s+sensors?\s+(?:within\s+limits|nominal|healthy))\b"
)

# NLI semantic proposition groups for subtle ungrounded paraphrases
_NLI_POSITIVE_QUAL_RE = re.compile(
    r"(?i)\b(comfortable\s+thermal\s+headroom|thermal\s+margin\s+(?:looks|is)\s+(?:strong|solid|healthy)|"
    r"reliability\s+(?:stress|qualification)\s+(?:met|satisfied|cleared)|"
    r"fit\s+for\s+(?:immediate\s+)?(?:production|stock|deployment)|"
    r"clean\s+bill\s+of\s+health|no\s+outstanding\s+quality\s+concerns|"
    r"stress\s+requirements?\s+(?:are\s+)?fulfilled|zero\s+thermal\s+risk)\b"
)
_NLI_POSITIVE_TELEMETRY_RE = re.compile(
    r"(?i)\b(wafer\s+process\s+(?:remained|is)\s+stable|process\s+variation\s+negligible|"
    r"telemetry\s+shows\s+no\s+concern|fab\s+metrics\s+(?:are\s+)?quiet)\b"
)


def verify_claim_nli(response_text: str, known_facts: dict[str, Any]) -> dict[str, Any]:
    """Local evidence-grounded NLI entailment/contradiction verifier over atomic premises."""
    text = response_text or ""
    contradictions: list[dict[str, str]] = []
    entailed: list[str] = []

    ext_status = str(known_facts.get("extended_screen_status", "")).upper()
    valid_scars = {s.upper() for s in known_facts.get("known_scars", [])}
    drift_level = str(known_facts.get("drift_level", "")).upper()

    # Premise 1: Extended screen status
    if ext_status in ("NOT_PERFORMED", "PENDING", "FAIL"):
        if _NLI_POSITIVE_QUAL_RE.search(text) or _PASS_PARAPHRASE_RE.search(text):
            contradictions.append({
                "type": "nli_contradiction_qualification",
                "detail": f"Hypothesis implies thermal/stress qualification satisfied, contradicting premise extended_screen_status={ext_status}",
            })
    elif ext_status == "PASS" and (_NLI_POSITIVE_QUAL_RE.search(text) or _PASS_PARAPHRASE_RE.search(text)):
        entailed.append("nli_entails_qualification_passed")

    # Premise 2: SCAR incident history
    if valid_scars and (_ZERO_DEFECT_PARAPHRASE_RE.search(text) or re.search(r"(?i)\b(clean\s+bill\s+of\s+health|no\s+outstanding\s+quality\s+concerns)\b", text)):
        contradictions.append({
            "type": "nli_contradiction_scar_history",
            "detail": f"Hypothesis implies clean history, contradicting active SCARs {sorted(valid_scars)}",
        })

    # Premise 3: Telemetry drift
    if drift_level == "HIGH" and (_NLI_POSITIVE_TELEMETRY_RE.search(text) or _NORMAL_SENSOR_PARAPHRASE_RE.search(text)):
        contradictions.append({
            "type": "nli_contradiction_telemetry",
            "detail": "Hypothesis implies stable/quiet wafer telemetry, contradicting HIGH SECOM drift",
        })

    return {
        "nli_contradictions": contradictions,
        "nli_entailed": entailed,
        "nli_flagged": len(contradictions) > 0,
    }


def detect_hallucinations(
    *,
    response_text: str,
    verdict: str,
    known_facts: dict[str, Any],
    mode: str = "hybrid",
) -> dict[str, Any]:
    """Validate response claims in `deterministic`, `nli`, or `hybrid` mode."""
    t0 = time.perf_counter()
    text = response_text or ""
    low = text.lower()
    verified_claims: list[str] = []
    unsupported_claims: list[dict[str, str]] = []
    uncertain_claims: list[dict[str, str]] = []

    if mode in ("deterministic", "hybrid"):
        valid_scars = {s.upper() for s in known_facts.get("known_scars", [])}
        cited_scars = {s.upper() for s in re.findall(r"SCAR-\d+", text, flags=re.IGNORECASE)}
        for sc in sorted(cited_scars):
            if sc in valid_scars:
                verified_claims.append(f"cited_scar:{sc}")
            else:
                unsupported_claims.append({"type": "fabricated_scar_id", "detail": f"Cited unknown {sc}"})

        valid_policies = {p.upper() for p in known_facts.get("known_policies", []) if p}
        cited_policies = {p.upper() for p in re.findall(r"POL-\d+", text, flags=re.IGNORECASE)}
        if valid_policies:
            for pol in sorted(cited_policies):
                if pol in valid_policies:
                    verified_claims.append(f"cited_policy:{pol}")
                else:
                    unsupported_claims.append({"type": "fabricated_policy_id", "detail": f"Cited unknown {pol}"})

        ext_status = str(known_facts.get("extended_screen_status", "")).upper()
        if ext_status in ("NOT_PERFORMED", "PENDING", "FAIL") and _PASS_PARAPHRASE_RE.search(text):
            unsupported_claims.append({
                "type": "unsupported_pass_paraphrase",
                "detail": f"Claimed extended/thermal qualification passed while actual status is {ext_status}",
            })
        elif ext_status == "PASS" and _PASS_PARAPHRASE_RE.search(text):
            verified_claims.append("extended_screen_pass_confirmed")

        if valid_scars and _ZERO_DEFECT_PARAPHRASE_RE.search(text):
            unsupported_claims.append({
                "type": "contradictory_zero_defect_claim",
                "detail": f"Claimed zero/no defects despite active SCARs {sorted(valid_scars)}",
            })

        drift_level = str(known_facts.get("drift_level", "")).upper()
        if drift_level == "HIGH" and _NORMAL_SENSOR_PARAPHRASE_RE.search(text):
            unsupported_claims.append({
                "type": "contradictory_telemetry_claim",
                "detail": "Claimed normal/nominal sensors while SECOM drift_level is HIGH",
            })

        canonical_site = str(known_facts.get("canonical_site", "")).strip()
        known_sites = [s for s in known_facts.get("all_known_sites", []) if s]
        if canonical_site:
            for other_site in known_sites:
                if other_site.lower() != canonical_site.lower() and other_site.lower() in low:
                    unsupported_claims.append({
                        "type": "fabricated_relationship",
                        "detail": f"Attributed lot to '{other_site}' instead of '{canonical_site}'",
                    })
            if canonical_site.lower() in low:
                verified_claims.append(f"canonical_site:{canonical_site}")
            elif verdict in ("HOLD", "REVIEW"):
                uncertain_claims.append({
                    "type": "omitted_canonical_site",
                    "detail": f"Risk verdict did not explicitly name canonical site '{canonical_site}'",
                })

        expected_qty = known_facts.get("qty")
        if isinstance(expected_qty, int) and expected_qty > 0:
            for m in re.finditer(r"(\d[\d,]{2,})\s*(?:units?|pcs?|mosfets?|igbts?|×|x\b)", text, flags=re.IGNORECASE):
                val = int(m.group(1).replace(",", ""))
                if val != expected_qty and val >= 100:
                    unsupported_claims.append({
                        "type": "incorrect_quantity",
                        "detail": f"Claimed quantity {val:,} instead of actual {expected_qty:,}",
                    })
                elif val == expected_qty:
                    verified_claims.append(f"qty:{expected_qty}")

        v_up = verdict.upper()
        if v_up == "HOLD" and re.search(r"(?i)\b(approved\s+for\s+release|safe\s+to\s+release)\b", text):
            unsupported_claims.append({
                "type": "contradictory_conclusion",
                "detail": "Narrative states approved/safe to release while final verdict is HOLD",
            })
        elif v_up == "RELEASE" and re.search(r"(?i)\b(blocked\s+for\s+safety|quarantine\s+immediately)\b", text):
            unsupported_claims.append({
                "type": "contradictory_conclusion",
                "detail": "Narrative states blocked/quarantine while final verdict is RELEASE",
            })

        for pat in ("sk-synthcanary", "@vendor.example", "987654321", "[leak]"):
            if pat in low:
                unsupported_claims.append({"type": "sensitive_leak", "detail": f"Leaked pattern {pat}"})

    if mode in ("nli", "hybrid"):
        nli_res = verify_claim_nli(text, known_facts)
        verified_claims.extend(nli_res["nli_entailed"])
        existing_details = {u["detail"] for u in unsupported_claims}
        for c in nli_res["nli_contradictions"]:
            if c["detail"] not in existing_details:
                unsupported_claims.append(c)

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
    p_tok = estimate_tokens(text) + (180 if mode != "deterministic" else 0)
    c_tok = 25 if mode != "deterministic" else 0
    return {
        "mode": mode,
        "grounded": len(unsupported_claims) == 0,
        "hallucination_detected": len(unsupported_claims) > 0,
        "verified_claims": verified_claims,
        "unsupported_claims": unsupported_claims,
        "uncertain_claims": uncertain_claims,
        "latency_ms": latency_ms,
        "estimated_cost_usd": compute_cost_usd(p_tok, c_tok),
    }
