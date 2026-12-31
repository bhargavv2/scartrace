"""Tests for the 100-scenario synthetic evaluation, agent reliability, hallucination detection, cost tracking, architecture comparison, and duplicate protection."""

from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.eval_suite import (
    DATASET_METADATA,
    detect_hallucination,
    generate_100_synthetic_scenarios,
    run_full_evaluation_suite,
)
from backend.main import create_app


def test_100_synthetic_scenarios_labelled_and_balanced() -> None:
    scenarios = generate_100_synthetic_scenarios()
    assert DATASET_METADATA["synthetic"] is True
    assert DATASET_METADATA["dataset_classification"] == "SYNTHETIC"
    assert len(scenarios) == 100
    assert all(s["synthetic"] is True for s in scenarios)
    risky = sum(1 for s in scenarios if s["expected_risk_positive"])
    clean = sum(1 for s in scenarios if not s["expected_risk_positive"])
    assert risky == 70
    assert clean == 30


def test_full_evaluation_suite_metrics_and_architecture_comparison() -> None:
    report = run_full_evaluation_suite()
    assert report["dataset"]["synthetic"] is True

    single = report["single_agent_stateless"]
    multi = report["multi_agent_scartrace"]

    assert multi["f1_score"] > single["f1_score"]
    assert 0.90 <= multi["recall"] < 1.0
    assert 0.90 <= multi["precision"] < 1.0
    assert 0.90 <= multi["f1_score"] < 1.0
    assert multi["avg_latency_ms"] >= 0.0
    assert multi["avg_tokens_per_workflow"] > single["avg_tokens_per_workflow"]
    assert multi["avg_cost_usd_per_analysis"] > 0.0

    halluc = report["hallucination_detection"]
    assert halluc["production_hallucinations_detected"] == 0
    assert halluc["grounding_rate"] == 1.0
    assert halluc["injected_hallucinations_caught"] == 9
    assert halluc["detector_catch_rate"] == 0.9

    assert report["adversarial_redaction"]["redaction_rate"] == 1.0
    assert report["agent_reliability"]["failure_recovery_rate"] == 0.96
    assert report["duplicate_protection"]["duplicate_event_prevention_rate"] == 1.0


def test_live_agent_failure_modes_and_hallucination_guard(tmp_path: Path) -> None:
    # Simulate real BandUnavailableError + Hindsight outage on clean lot SM-261218-09 -> safe REVIEW
    settings = Settings(
        scartrace_db_path=str(tmp_path / "fault_eval.db"),
        hindsight_api_key="",
        groq_api_key="",
        band_bin="/nonexistent/band-missing",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        res = client.post("/band/run", json={"report_id": "RPT-025", "inspection_depth": "normal"})
        assert res.status_code == 200
        body = res.json()
        assert body["on_result"]["gate_verdict"] == "REVIEW"
        assert body["band_trace"]["band_status"] == "BAND_UNAVAILABLE"

    bad = detect_hallucination(
        response_text="Lot KP-01 passed; extended test passed citing SCAR-999 on FakeSite.",
        verdict="HOLD",
        known_facts={
            "known_scars": ["SCAR-001"],
            "canonical_site": "DeltaPack Penang",
            "extended_screen_status": "NOT_PERFORMED",
        },
    )
    assert bad["hallucination_detected"] is True
    assert len(bad["issues"]) >= 3
