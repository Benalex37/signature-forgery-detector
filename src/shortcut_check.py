"""Sanity check: can a model spot forgeries WITHOUT looking at a reference?

A forgery can only really be recognised by comparing it with the genuine
signature. If a classifier that sees ONE image on its own still separates
genuine from forged for new writers, the dataset has a "capture shortcut":
the forgeries were written or scanned differently (pen, scanner, background).
A model could then score well by learning the shortcut instead of the writer.

Two single-image classifiers are trained on the train writers and tested on
the test writers:
  * "raw scan statistics": background and ink brightness of the ORIGINAL scan;
  * "after preprocessing": HOG + ink amount of the binarised 128x128 image
    that the real models see.

Run:  python -m src.shortcut_check [--data data/raw]
Writes results/shortcut_check.md.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.baseline import hog_features
from src.metrics import RESULTS_DIR
from src.pairs import SEED, _images, list_writers, load_processed, split_writers

ROOT = Path(__file__).resolve().parent.parent


def images_of(writers: List[Path]) -> Tuple[List[str], np.ndarray]:
    paths, labels = [], []
    for w in writers:
        for label, kind in ((1, "genuine"), (0, "forged")):
            for p in _images(w / kind):
                paths.append(p)
                labels.append(label)
    return paths, np.array(labels)


def raw_scan_stats(path: str) -> np.ndarray:
    """Brightness statistics of the original scan (no preprocessing)."""
    g = np.asarray(Image.open(path).convert("L"), dtype=np.float32)
    dark = g[g < np.percentile(g, 5)]
    return np.array([np.median(g), np.percentile(g, 95), g.std(), dark.mean()])


def preprocessed_features(path: str) -> np.ndarray:
    """What the real models see: HOG of the binarised image + amount of ink."""
    img = load_processed(path)
    return np.concatenate([hog_features(img), [img.mean(), img[img > 0.3].mean()]])


def run(raw_dir: Path) -> str:
    split = split_writers(list_writers(raw_dir), SEED)
    tr_paths, y_tr = images_of(split["train"] + split["val"])
    te_paths, y_te = images_of(split["test"])
    lines = [f"Single-image genuine-vs-forged classifier, writer-disjoint "
             f"({len(tr_paths)} train images, {len(te_paths)} test images). Chance = 0.50.", "",
             "| Features (one image, no reference) | Test accuracy | Test ROC-AUC |", "|---|---|---|"]
    for name, feat in (("raw scan statistics (background/ink brightness)", raw_scan_stats),
                       ("after our preprocessing (HOG + ink amount)", preprocessed_features)):
        X_tr = np.stack([feat(p) for p in tr_paths])
        X_te = np.stack([feat(p) for p in te_paths])
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(X_tr, y_tr)
        prob = clf.predict_proba(X_te)[:, 1]
        acc, auc = accuracy_score(y_te, prob >= 0.5), roc_auc_score(y_te, prob)
        lines.append(f"| {name} | {acc:.3f} | {auc:.3f} |")
        print(f"{name:55s} accuracy {acc:.3f}  ROC-AUC {auc:.3f}")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check a dataset for genuine/forged capture shortcuts")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw")
    text = run(parser.parse_args().data)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "shortcut_check.md").write_text(text, encoding="utf-8")
