"""Combined model: the average of the calibrated SVM and Siamese-CNN probabilities.

The two models look at signatures differently (hand-made HOG features vs.
learned features) and make different mistakes, so their average is more
reliable than either one alone. Its decision threshold is chosen on the
validation writers, like the others.

This runs automatically at the end of `python -m src.baseline` and
`python -m src.train` once both models exist. By hand:
    python -m src.combined [--data data/raw]
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import joblib
import numpy as np

from src.metrics import compute_metrics, eer_threshold, save_threshold
from src.pairs import get_splits

ROOT = Path(__file__).resolve().parent.parent


def combine(svm_prob, cnn_prob) -> np.ndarray:
    """Average of the two calibrated genuine-probabilities."""
    return (np.asarray(svm_prob) + np.asarray(cnn_prob)) / 2


def fit_combined_threshold(raw_dir: Path) -> Optional[float]:
    """Choose and save the combined model's threshold (validation EER point)."""
    from src.baseline import SVM_PATH, build_matrix  # imported here to avoid a circular import
    from src.model import load_siamese
    from src.train import BEST_PATH, predict_scores

    if not (SVM_PATH.exists() and BEST_PATH.exists()):
        return None
    val = get_splits(raw_dir)["val"]
    y = np.array([p[2] for p in val])
    scores = combine(joblib.load(SVM_PATH).predict_proba(build_matrix(val)[0])[:, 1],
                     predict_scores(load_siamese(BEST_PATH), val))
    thr, _ = eer_threshold(y, scores)
    save_threshold("combined", thr)
    m = compute_metrics(y, scores, thr)
    print(f"Combined model: threshold (val EER) {thr:.3f}, val ROC-AUC {m['roc_auc']:.4f}, val EER {m['eer']:.4f}")
    return thr


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pick the combined model's threshold")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw")
    fit_combined_threshold(parser.parse_args().data)
