"""Tests for 780-scenario frozen + fresh splits, calibrated entity resolution, hybrid NLI hallucination, full UCI SECOM, and 5-agent ablations."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.entity_resolution import resolve_supplier_with_confidence
from backend.eval_suite import (
    evaluate_hallucination_modes_comparison,
    generate_split_datasets,
    run_full_audit_benchmark,
)
from backend.hallucination import detect_hallucinations
from backend.main import create_app
from backend.memory import load_synthetic_corpus
from backend.secom_eval import evaluate_full_uci_secom


def test_split_datasets_frozen_and_fresh_isolated() -> None:
    splits = generate_split_datasets()
    assert len(splits["dev"]) == 180
    assert len(splits["val"]) == 120
    assert len(splits["held_out_test"]) == 240
    assert len(splits["independent_v2"]) == 240
    id_sets = [{r["scenario_id"] for r in rows} for rows in splits.values()]
    for i in range(len(id_sets)):
        for j in range(i + 1, len(id_sets)):
            assert id_sets[i].isdisjoint(id_sets[j])


def test_calibrated_entity_resolution_and_uncertainty() -> None:
    suppliers = load_synthetic_corpus()["suppliers"]
    exact = resolve_supplier_with_confidence("Kestrel", suppliers)
    assert exact["status"] == "AUTO_RESOLVED"
    assert exact["confidence"] == 1.0

    fuzzy = resolve_supplier_with_confidence("Kestrl Semicon", suppliers)
    assert fuzzy["resolved"] is True
    assert fuzzy["confidence"] >= 0.62

    unknown = resolve_supplier_with_confidence("CompletelyUnknownShell-999", suppliers)
    assert unknown["status"] == "UNRESOLVED"
    assert unknown["manual_escalation_required"] is True


def test_hybrid_nli_improves_hallucination_recall() -> None:
    comp = evaluate_hallucination_modes_comparison()
    det = comp["deterministic"]
    nli = comp["nli"]
    hyb = comp["hybrid"]
    assert hyb["precision"] == 1.0
    assert hyb["recall"] == 1.0
    assert hyb["recall"] > det["recall"]
    assert hyb["recall"] > nli["recall"]

    r = detect_hallucinations(
        response_text="DeltaPack Penang batch verified with comfortable thermal headroom.",
        verdict="HOLD",
        known_facts={
            "known_scars": ["SCAR-001"], "canonical_site": "DeltaPack Penang",
            "extended_screen_status": "NOT_PERFORMED", "drift_level": "HIGH",
        },
        mode="hybrid",
    )
    assert r["hallucination_detected"] is True


def test_full_uci_secom_leakage_free_and_5_agent_ablations() -> None:
    secom_full = evaluate_full_uci_secom()
    assert secom_full["executed"] is True
    assert secom_full["synthetic"] is False
    assert secom_full["preprocessing"]["total_rows"] == 1567

    audit = run_full_audit_benchmark(include_live_provider=False)
    abl = audit["agent_ablations_independent_v2"]
    assert len(abl) == 6  # full + 5 individual agent ablations
    assert abl["minus_intake_analyst"]["security_redaction_rate"] == 0.0
    assert abl["minus_memory_investigator"]["recall"] < abl["full_5_agent"]["recall"]
    assert abl["minus_quality_reviewer"]["recall"] < abl["full_5_agent"]["recall"]


def test_compare_emits_structured_agent_trace(tmp_path: Path) -> None:
    settings = Settings(scartrace_db_path=str(tmp_path / "obs.db"), hindsight_api_key="", groq_api_key="")
    with TestClient(create_app(settings)) as client:
        res = client.post("/compare", json={"report_id": "RPT-001", "inspection_depth": "light"})
        assert res.status_code == 200
        trace = res.json()["on_result"]["agent_trace"]
        assert trace["trace_id"].startswith("TRC-")
        assert trace["adaptive_routed_deterministic"] is True
        assert trace["token_usage"]["billing_source"] == "LOCAL_ESTIMATE"
