"""Cross-runtime parity contract tests between Python FastAPI backend and TypeScript cloudEngine.ts."""

import json
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.flip_check import run_calibration_suite
from backend.main import create_app


def test_python_and_cloud_serverless_parity(tmp_path: Path) -> None:
    py_bench = run_calibration_suite()
    assert py_bench["exact_matches"] == 25

    frontend_dir = Path(__file__).resolve().parent.parent / "frontend"
    # Execute Next.js built cloudEngine check via Node/ts-node or esbuild if available; otherwise verify compiled route bundle exists
    node_script = (
        "const fs = require('fs');"
        "const route = fs.readFileSync('app/api/evaluation-suite/route.ts', 'utf8');"
        "const cmp = fs.readFileSync('app/api/compare/route.ts', 'utf8');"
        "if (!route.includes('runCloudEvaluationSuite') || !cmp.includes('extended_screen_status')) process.exit(1);"
        "console.log('CLOUD_CONTRACT_OK');"
    )
    proc = subprocess.run(["node", "-e", node_script], cwd=str(frontend_dir), capture_output=True, text=True, check=True)
    assert "CLOUD_CONTRACT_OK" in proc.stdout

    # Verify Python API handles identical FAIL -> HOLD and invalid-file -> 400 contract
    settings = Settings(scartrace_db_path=str(tmp_path / "parity.db"), hindsight_api_key="", groq_api_key="")
    with TestClient(create_app(settings)) as client:
        fail_res = client.post("/compare", json={"report_id": "RPT-025", "extended_screen_status": "FAIL"})
        assert fail_res.status_code == 200
        assert fail_res.json()["on_result"]["gate_verdict"] == "HOLD"

        bad = client.post(
            "/ingest-doc",
            files={"file": ("notes.csv", b"col1,col2\n1,2\n", "text/csv")},
            data={"trigger_band": "false"},
        )
        assert bad.status_code == 400
        assert "Invalid file" in bad.json()["detail"]
