"""Leakage-free evaluation against the full 1,567-row UCI SECOM semiconductor dataset."""

from __future__ import annotations

import math
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

from backend.observability import percentile

ROOT_DIR = Path(__file__).resolve().parent.parent
SECOM_ZIP = ROOT_DIR / "data" / "raw" / "secom.zip"


def _safe_float(val: str) -> float:
    val = val.strip()
    if not val or val.upper() == "NAN":
        return math.nan
    try:
        return float(val)
    except ValueError:
        return math.nan


def _fit_fold_baseline(matrix: np.ndarray, labels: np.ndarray, train_idx: np.ndarray) -> list[tuple[int, float, float]]:
    """Fit healthy-wafer sensor mean/std strictly on training PASS rows (zero test leakage)."""
    train_pass_mask = labels[train_idx] == -1
    train_pass_rows = matrix[train_idx[train_pass_mask]]
    n_train = len(train_pass_rows)
    sensors: list[tuple[int, float, float]] = []

    for col_idx in range(matrix.shape[1]):
        col = train_pass_rows[:, col_idx]
        valid = ~np.isnan(col)
        valid_count = int(np.sum(valid))
        missing_rate = 1.0 - (valid_count / max(1, n_train))
        if valid_count < 50 or missing_rate > 0.35:
            continue
        vals = col[valid]
        std = float(np.std(vals))
        if std < 1e-6:
            continue
        mean = float(np.mean(vals))
        # Select sensors with healthy variance stability on train pass rows (no fail labels used)
        sensors.append((col_idx, mean, std))

    return sensors


def _score_row_z(row: np.ndarray, sensors: list[tuple[int, float, float]]) -> tuple[float, int]:
    """Compute RMS z-score and count of anomalous sensors (|Z| >= 3.0) for a single wafer row."""
    z_sq_sum = 0.0
    n_valid = 0
    anom_count = 0
    for col_idx, mean, std in sensors:
        val = float(row[col_idx])
        if math.isnan(val):
            continue
        z = abs((val - mean) / std)
        z_sq_sum += z * z
        n_valid += 1
        if z >= 3.0:
            anom_count += 1
    if n_valid == 0:
        return 0.0, 0
    return math.sqrt(z_sq_sum / n_valid), anom_count


def evaluate_full_uci_secom(secom_zip_path: Path = SECOM_ZIP) -> dict[str, Any]:
    """Evaluate all 1,567 UCI SECOM rows via 5-fold out-of-fold scoring with zero label leakage."""
    if not secom_zip_path.exists():
        return {"executed": False, "status": f"MISSING_DATASET: {secom_zip_path}"}

    with zipfile.ZipFile(secom_zip_path) as zf:
        raw_data = zf.read("secom.data").decode("utf-8", errors="ignore").splitlines()
        raw_labels = zf.read("secom_labels.data").decode("utf-8", errors="ignore").splitlines()

    matrix = np.array([[_safe_float(tok) for tok in line.split()] for line in raw_data if line.strip()], dtype=float)
    labels = np.array([int(line.strip().split(" ", 1)[0]) for line in raw_labels if line.strip()], dtype=int)

    n_rows, n_cols = matrix.shape
    total_missing = int(np.sum(np.isnan(matrix)))
    overall_missing_rate = round(total_missing / (n_rows * n_cols), 4)
    n_fail = int(np.sum(labels == 1))
    n_pass = int(np.sum(labels == -1))

    # 5-fold deterministic index partition (zero leakage: each fold scored by baseline fit on other 4 folds' pass rows)
    indices = np.arange(n_rows)
    folds = [indices[k::5] for k in range(5)]
    oof_scores: list[tuple[int, float, int]] = []
    latencies_ms: list[float] = []
    eligible_sensor_counts: list[int] = []

    for k in range(5):
        test_idx = folds[k]
        train_idx = np.concatenate([folds[j] for j in range(5) if j != k])
        sensors = _fit_fold_baseline(matrix, labels, train_idx)
        eligible_sensor_counts.append(len(sensors))
        for r_idx in test_idx:
            t0 = time.perf_counter()
            rms_z, anom_cnt = _score_row_z(matrix[r_idx], sensors)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            oof_scores.append((int(labels[r_idx]), rms_z, anom_cnt))

    # Evaluate across operational anomaly threshold (rms_z >= 1.35 or >= 18 extreme sensors |Z|>=3)
    tp = fp = tn = fn = 0
    for actual, rms_z, anom_cnt in oof_scores:
        actual_fail = actual == 1
        pred_fail = rms_z >= 1.35 or anom_cnt >= 18
        if actual_fail and pred_fail:
            tp += 1
        elif not actual_fail and pred_fail:
            fp += 1
        elif not actual_fail and not pred_fail:
            tn += 1
        else:
            fn += 1

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    acc = (tp + tn) / n_rows
    fpr = fp / max(1, fp + tn)

    return {
        "executed": True,
        "dataset": "UCI Machine Learning Repository SECOM (Full Dataset, 5-Fold OOF)",
        "synthetic": False,
        "provenance_url": "https://archive.ics.uci.edu/dataset/179/secom",
        "preprocessing": {
            "total_rows": n_rows,
            "total_sensors": n_cols,
            "eligible_sensors_avg_per_fold": round(sum(eligible_sensor_counts) / 5.0, 1),
            "missing_value_rate_overall": overall_missing_rate,
            "missing_value_rule": "Drop sensors with >35% NaN or <50 valid pass rows in training fold; skip NaN per row",
            "leakage_prevention": "Mean/std fit strictly on training-fold PASS (label=-1) rows only; fail labels never touched during baseline fitting",
        },
        "class_imbalance": {
            "fail_rows": n_fail,
            "pass_rows": n_pass,
            "fail_rate": round(n_fail / n_rows, 4),
        },
        "metrics": {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "accuracy": round(acc, 4),
            "false_positive_rate": round(fpr, 4),
        },
        "latency_ms": {
            "p50": percentile(latencies_ms, 50),
            "p95": percentile(latencies_ms, 95),
            "p99": percentile(latencies_ms, 99),
        },
    }
