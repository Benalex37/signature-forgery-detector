"""Baseline: HOG features -> |feature_a - feature_b| -> RBF SVM.

Run:  python -m src.baseline [--data data/raw]
"""
from __future__ import annotations

import argparse
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

import cv2
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.metrics import MODELS_DIR, compute_metrics, eer_threshold, save_threshold
from src.pairs import Pair, get_splits, load_processed

ROOT = Path(__file__).resolve().parent.parent
SVM_PATH = MODELS_DIR / "svm.joblib"
CELL, BINS = 16, 9  # 16x16-pixel cells, 9 orientation bins -> 1764 features


def hog_features(img: np.ndarray) -> np.ndarray:
    """HOG descriptor of a preprocessed (128x128, float 0-1) image.

    Written out with NumPy (OpenCV 5 dropped HOGDescriptor): gradients ->
    per-cell orientation histograms -> 2x2-cell blocks, L2-normalised.
    """
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=1)
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180  # unsigned orientation 0-180
    b = np.minimum((ang / (180 / BINS)).astype(int), BINS - 1)

    n = img.shape[0] // CELL
    cells = np.zeros((n, n, BINS), np.float32)
    for i in range(n):
        for j in range(n):
            sl = (slice(i * CELL, (i + 1) * CELL), slice(j * CELL, (j + 1) * CELL))
            cells[i, j] = np.bincount(b[sl].ravel(), weights=mag[sl].ravel(), minlength=BINS)

    blocks = []
    for i in range(n - 1):
        for j in range(n - 1):
            v = cells[i : i + 2, j : j + 2].ravel()
            blocks.append(v / np.sqrt((v**2).sum() + 1e-6))
    return np.concatenate(blocks)


@lru_cache(maxsize=None)
def _hog_of_file(path: str) -> np.ndarray:
    return hog_features(load_processed(path))


def pair_features(img_a: np.ndarray, img_b: np.ndarray) -> np.ndarray:
    """Absolute difference of the two HOG vectors (the SVM input)."""
    return np.abs(hog_features(img_a) - hog_features(img_b))


def build_matrix(pairs: List[Pair]) -> Tuple[np.ndarray, np.ndarray]:
    """Turn a list of pairs into (X, y) arrays."""
    X = np.stack([np.abs(_hog_of_file(a) - _hog_of_file(b)) for a, b, _ in pairs])
    y = np.array([label for _, _, label in pairs])
    return X, y


class CalibratedSVM:
    """RBF SVM whose scores are turned into probabilities by Platt scaling.

    The calibration is fitted on VALIDATION writers that the SVM never saw, so
    the probabilities describe how the model behaves on new people.
    """

    def __init__(self, svm, a: float, b: float) -> None:
        self.svm, self.a, self.b = svm, a, b

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        p = 1 / (1 + np.exp(-(self.a * self.svm.decision_function(X) + self.b)))
        return np.stack([1 - p, p], axis=1)  # same layout as scikit-learn


def platt(scores: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    """Fit p = sigmoid(a * score + b)."""
    lr = LogisticRegression(C=1e3).fit(np.asarray(scores).reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def fit_svm(train_pairs: List[Pair], val_pairs: List[Pair], verbose: bool = True) -> Tuple[CalibratedSVM, float]:
    """Train the SVM, pick C by validation ROC-AUC, calibrate, choose the EER threshold."""
    X_tr, y_tr = build_matrix(train_pairs)
    X_va, y_va = build_matrix(val_pairs)
    best = None
    for C in (1, 10, 100):
        svm = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma="scale")).fit(X_tr, y_tr)
        val_scores = svm.decision_function(X_va)
        auc = roc_auc_score(y_va, val_scores)
        if verbose:
            print(f"  C={C:<4} validation ROC-AUC {auc:.4f}")
        if best is None or auc > best[0]:
            best = (auc, svm, val_scores)
    _, svm, val_scores = best
    model = CalibratedSVM(svm, *platt(val_scores, y_va))
    thr, _ = eer_threshold(y_va, model.predict_proba(X_va)[:, 1])
    return model, thr


def train_baseline(raw_dir: Path) -> None:
    """Train on the train writers, tune/calibrate on validation writers, save."""
    splits = get_splits(raw_dir)
    model, thr = fit_svm(splits["train"], splits["val"])
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(model, SVM_PATH)
    save_threshold("svm", thr)

    X_va, y_va = build_matrix(splits["val"])
    print(f"Train pairs: {len(splits['train'])}  Val pairs: {len(y_va)}  SVM threshold (val EER): {thr:.3f}")
    for k, v in compute_metrics(y_va, model.predict_proba(X_va)[:, 1], thr).items():
        print(f"  val {k}: {v:.4f}")

    from src.combined import fit_combined_threshold  # here, to avoid a circular import

    fit_combined_threshold(raw_dir)  # does nothing until the CNN exists too


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the HOG + SVM baseline")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw")
    # Call it through the importable module: the saved file must refer to
    # src.baseline.CalibratedSVM (not __main__.CalibratedSVM) so other scripts can load it.
    from src import baseline

    baseline.train_baseline(parser.parse_args().data)
