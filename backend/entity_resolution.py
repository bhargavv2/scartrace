"""Calibrated multi-stage entity resolution (normalized, fuzzy, graph, and semantic token matching)."""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Any

_CORP_SUFFIXES = {
    "inc", "ltd", "llc", "corp", "corporation", "co", "company", "gmbh",
    "ag", "ab", "bv", "pvt", "limited", "group", "holdings", "holding",
    "technologies", "technology", "tech", "semiconductor", "semiconductors",
    "semi", "semicon", "components", "component", "electronics", "electronic", "systems",
    "precision", "distribution", "distributors", "trading", "sourcing",
    "materials", "assembly", "foundry", "connectors", "hk", "sg", "my",
}


def normalize_entity_name(name: str) -> str:
    """Normalize corporate name by stripping punctuation and common legal/industry suffixes."""
    cleaned = re.sub(r"[^a-z0-9\s]", " ", (name or "").lower())
    tokens = [t for t in cleaned.split() if t and t not in _CORP_SUFFIXES]
    return " ".join(tokens) if tokens else cleaned.strip()


def _token_jaccard(a: str, b: str) -> float:
    ta = set(normalize_entity_name(a).split())
    tb = set(normalize_entity_name(b).split())
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def resolve_supplier_with_confidence(
    supplier_query: str,
    suppliers: list[dict[str, Any]],
    *,
    document_text: str = "",
    auto_threshold: float = 0.88,
    escalate_threshold: float = 0.62,
) -> dict[str, Any]:
    """Resolve supplier using exact, normalized, fuzzy, graph-site, and semantic evidence matching.

    Returns calibrated confidence, match method, resolution status
    (`AUTO_RESOLVED` | `UNCERTAIN_ESCALATE` | `UNRESOLVED`), and top candidates.
    """
    raw = (supplier_query or "").strip()
    if not raw:
        return {
            "resolved": False,
            "status": "UNRESOLVED",
            "confidence": 0.0,
            "method": "empty_query",
            "supplier": None,
            "manual_escalation_required": True,
            "candidates": [],
        }

    needle_low = raw.lower()
    needle_norm = normalize_entity_name(raw)
    doc_low = (document_text or "").lower()

    scored: list[tuple[float, str, dict[str, Any]]] = []

    for sup in suppliers:
        exact_fields = [
            sup.get("name", ""),
            sup.get("subcontractor_site", ""),
            sup.get("supplier_id", ""),
            *(sup.get("aliases") or []),
        ]
        best_score = 0.0
        best_method = "none"

        for cand in exact_fields:
            if not cand:
                continue
            cand_low = cand.strip().lower()
            cand_norm = normalize_entity_name(cand)

            if cand_low == needle_low:
                best_score = 1.0
                best_method = "exact"
                break
            if needle_norm and cand_norm and needle_norm == cand_norm:
                if best_score < 0.94:
                    best_score = 0.94
                    best_method = "normalized_exact"
            elif needle_low in cand_low or cand_low in needle_low:
                ratio = min(len(needle_low), len(cand_low)) / max(len(needle_low), len(cand_low))
                sc = round(0.74 + 0.18 * ratio, 4)
                if sc > best_score:
                    best_score = sc
                    best_method = "substring_graph"

            seq = SequenceMatcher(None, needle_norm or needle_low, cand_norm or cand_low).ratio()
            jacc = _token_jaccard(raw, cand)
            blended = round(max(seq * 0.92, 0.65 * seq + 0.35 * jacc), 4)
            if blended > best_score:
                best_score = blended
                best_method = "fuzzy_semantic"

        # Graph & document evidence boost if parent holding or subcontractor site appears in document text
        if doc_low and best_score >= 0.50:
            parent_low = str(sup.get("parent_holding", "")).lower()
            site_low = str(sup.get("subcontractor_site", "")).lower()
            if (parent_low and parent_low in doc_low) or (site_low and site_low in doc_low):
                best_score = min(0.98, round(best_score + 0.08, 4))
                best_method = f"{best_method}+doc_evidence"

        if best_score >= 0.45:
            scored.append((best_score, best_method, sup))

    scored.sort(key=lambda item: item[0], reverse=True)
    top_candidates = [
        {
            "supplier_id": s["supplier_id"],
            "name": s["name"],
            "site": s["subcontractor_site"],
            "line": s["line"],
            "confidence": round(score, 4),
            "method": method,
        }
        for score, method, s in scored[:3]
    ]

    if not scored:
        return {
            "resolved": False,
            "status": "UNRESOLVED",
            "confidence": 0.0,
            "method": "none",
            "supplier": None,
            "manual_escalation_required": True,
            "candidates": [],
        }

    top_score, top_method, top_sup = scored[0]
    if top_score >= auto_threshold:
        status = "AUTO_RESOLVED"
        manual_req = False
        resolved = True
    elif top_score >= escalate_threshold:
        status = "UNCERTAIN_ESCALATE"
        manual_req = True
        resolved = True
    else:
        status = "UNRESOLVED"
        manual_req = True
        resolved = False

    return {
        "resolved": resolved,
        "status": status,
        "confidence": round(top_score, 4),
        "method": top_method,
        "supplier": top_sup if resolved else None,
        "manual_escalation_required": manual_req,
        "candidates": top_candidates,
    }
