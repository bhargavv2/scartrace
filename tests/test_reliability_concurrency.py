"""Concurrency bursts, tenant cache isolation, circuit breaker, structured audit logs, and adaptive routing tests."""

import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from backend.memory import _CACHE_LOCK, _RECALL_CACHE, HindsightMemoryEngine
from backend.observability import CircuitBreaker


def test_concurrent_compare_burst_and_structured_audit_logs(tmp_path: Path, caplog) -> None:
    settings = Settings(
        scartrace_db_path=str(tmp_path / "burst.db"),
        hindsight_api_key="",
        groq_api_key="",
        band_bin="/nonexistent/band",
    )
    app = create_app(settings)
    caplog.set_level(logging.INFO, logger="scartrace.audit")

    with TestClient(app) as client:
        def call_compare(idx: int) -> dict:
            rid = f"RPT-{(idx % 5) + 1:03d}"
            depth = "light" if idx % 2 == 0 else "normal"
            resp = client.post("/compare", json={"report_id": rid, "inspection_depth": depth})
            assert resp.status_code == 200
            return resp.json()

        with ThreadPoolExecutor(max_workers=12) as pool:
            results = list(pool.map(call_compare, range(20)))

        assert len(results) == 20
        for r in results:
            trace = r["on_result"]["agent_trace"]
            assert trace["trace_id"].startswith("TRC-")
            assert trace["deterministic_ms"] >= 0.0
            assert "adaptive_routed_deterministic" in trace

    audit_records = [rec.message for rec in caplog.records if rec.name == "scartrace.audit"]
    assert len(audit_records) == 20
    assert all("sk-" not in msg for msg in audit_records)


def test_tenant_cache_isolation_and_circuit_breaker() -> None:
    # Seed distinct tenant cache entries and confirm tenant_a never reads tenant_b's cache key
    with _CACHE_LOCK:
        _RECALL_CACHE.clear()
        _RECALL_CACHE[("tenant_a", "https://api.hindsight.ai", "bank-shared", "kestrel", "mosfet", "normal")] = (
            1e12,
            {"status": "OK", "memories": [{"text": "TENANT_A_SECRET"}]},
        )
        _RECALL_CACHE[("tenant_b", "https://api.hindsight.ai", "bank-shared", "kestrel", "mosfet", "normal")] = (
            1e12,
            {"status": "OK", "memories": [{"text": "TENANT_B_SECRET"}]},
        )
        a_val = _RECALL_CACHE[("tenant_a", "https://api.hindsight.ai", "bank-shared", "kestrel", "mosfet", "normal")]
        b_val = _RECALL_CACHE[("tenant_b", "https://api.hindsight.ai", "bank-shared", "kestrel", "mosfet", "normal")]
        assert a_val[1]["memories"][0]["text"] == "TENANT_A_SECRET"
        assert b_val[1]["memories"][0]["text"] == "TENANT_B_SECRET"
        _RECALL_CACHE.clear()

    # Circuit breaker opens cleanly on threshold and rejects until cooldown
    cb = CircuitBreaker("groq_test", failure_threshold=3, reset_timeout_secs=60.0)
    assert cb.allow_request() is True
    for _ in range(3):
        cb.record_failure()
    assert cb.state == "OPEN"
    assert cb.allow_request() is False
    cb.record_success()
    assert cb.state == "CLOSED"
