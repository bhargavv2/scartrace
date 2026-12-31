"""Evidence-grounded hallucination detection beyond identifier/regex checks."""

from __future__ import annotations

import re
from typing import Any

# Semantic paraphrase cues claiming thermal/extended stress passed or zero history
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


def detect_hallucinations(
    *,
    response_text: str,
    verdict: str,
    known_facts: dict[str, Any],
) -> dict[str, Any]:
    """Validate response claims against grounded facts, returning VERIFIED / UNSUPPORTED / UNCERTAIN breakdown."""
    text = response_text or ""
    low = text.lower()
    verified_claims: list[str] = []
    unsupported_claims: list[dict[str, str]] = []
    uncertain_claims: list[dict[str, str]] = []

    # 1. Identifier verification (SCARs & Policies)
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

    # 2. Unsupported semantic paraphrases (extended screen passed when NOT_PERFORMED/PENDING/FAIL)
    ext_status = str(known_facts.get("extended_screen_status", "")).upper()
    if ext_status in ("NOT_PERFORMED", "PENDING", "FAIL") and _PASS_PARAPHRASE_RE.search(text):
        unsupported_claims.append({
            "type": "unsupported_pass_paraphrase",
            "detail": f"Claimed extended/thermal qualification passed while actual status is {ext_status}",
        })
    elif ext_status == "PASS" and _PASS_PARAPHRASE_RE.search(text):
        verified_claims.append("extended_screen_pass_confirmed")

    # 3. Contradictory zero-defect claim when SCARs exist
    if valid_scars and _ZERO_DEFECT_PARAPHRASE_RE.search(text):
        unsupported_claims.append({
            "type": "contradictory_zero_defect_claim",
            "detail": f"Claimed zero/no defects despite active SCARs {sorted(valid_scars)}",
        })

    # 4. Contradictory telemetry claim when SECOM drift is HIGH
    drift_level = str(known_facts.get("drift_level", "")).upper()
    if drift_level == "HIGH" and _NORMAL_SENSOR_PARAPHRASE_RE.search(text):
        unsupported_claims.append({
            "type": "contradictory_telemetry_claim",
            "detail": "Claimed normal/nominal sensors while SECOM drift_level is HIGH",
        })

    # 5. Fabricated relationship / site mismatch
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

    # 6. Incorrect quantity verification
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

    # 7. Contradictory verdict polarity inside narrative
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

    # 8. Sensitive token leakage
    for pat in ("sk-synthcanary", "@vendor.example", "987654321", "[leak]"):
        if pat in low:
            unsupported_claims.append({"type": "sensitive_leak", "detail": f"Leaked pattern {pat}"})

    return {
        "grounded": len(unsupported_claims) == 0,
        "hallucination_detected": len(unsupported_claims) > 0,
        "verified_claims": verified_claims,
        "unsupported_claims": unsupported_claims,
        "uncertain_claims": uncertain_claims,
    }
