"""Shared metric helpers (accuracy, F1, ROC-AUC, FAR, FRR, EER) and thresholds.

Convention: "positive" = GENUINE (label 1). Score = probability of genuine.
    FAR = forged signatures wrongly accepted as genuine
    FRR = genuine signatures wrongly rejected as forged
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
THRESHOLDS_FILE = MODELS_DIR / "thresholds.json"


def eer_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """Return (threshold, EER) where false accept rate == false reject rate."""
    fpr, tpr, thr = roc_curve(y_true, scores)
    fnr = 1 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    return float(thr[idx]), float((fpr[idx] + fnr[idx]) / 2)


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """ECE: how far the predicted probabilities are from the observed frequencies.

    0 = perfectly honest probabilities ("70% genuine" is right 70% of the time).
    """
    y_true, probs = np.asarray(y_true), np.asarray(probs)
    bins = np.minimum((probs * n_bins).astype(int), n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bins == b
        if m.any():
            ece += m.mean() * abs(y_true[m].mean() - probs[m].mean())
    return float(ece)


def compute_metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> Dict[str, float]:
    """All metrics at a fixed decision threshold (score >= threshold => genuine)."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(scores) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores),
        "far": fp / max(fp + tn, 1),
        "frr": fn / max(fn + tp, 1),
        "eer": eer_threshold(y_true, scores)[1],
        "ece": expected_calibration_error(y_true, scores),
        "threshold": float(threshold),
    }


def save_threshold(name: str, value: float) -> None:
    """Store a decision threshold (chosen on the validation set) in models/thresholds.json."""
    MODELS_DIR.mkdir(exist_ok=True)
    data = load_thresholds()
    data[name] = value
    THRESHOLDS_FILE.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_thresholds() -> Dict[str, float]:
    """Read saved thresholds ({} if none yet)."""
    if THRESHOLDS_FILE.exists():
        return json.loads(THRESHOLDS_FILE.read_text())
    return {}
