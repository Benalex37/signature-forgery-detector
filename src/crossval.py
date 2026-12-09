"""K-fold cross-validation BY WRITER (more reliable than one small test split).

Every writer is in the test set exactly once, so the result uses all writers
instead of a handful. Both models are retrained from scratch for every fold
(this takes a while: roughly 6-8 minutes per fold on a laptop CPU).

Run:  python -m src.crossval [--data data/raw] [--folds 5] [--epochs 15]
Writes results/crossval_folds.csv and results/crossval_summary.md.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.baseline import build_matrix, fit_svm
from src.combined import combine
from src.metrics import MODELS_DIR, RESULTS_DIR, compute_metrics, eer_threshold
from src.pairs import SEED, kfold_writer_splits, list_writers, make_pairs
from src.train import CNN_SETTINGS, fit_cnn, predict_scores

ROOT = Path(__file__).resolve().parent.parent
PAIRS_PER_CLASS = {"train": 60, "val": 40, "test": 40}
SHOWN = {"accuracy": "Accuracy", "f1": "F1", "roc_auc": "ROC-AUC", "far": "FAR", "frr": "FRR",
         "eer": "EER", "ece": "ECE"}  # metric key -> column title


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--patience", type=int, default=4)
    args = parser.parse_args()

    folds = kfold_writer_splits(list_writers(args.data), args.folds, SEED)
    tmp_model = MODELS_DIR / "crossval_tmp.pt"  # scratch file, the real models are untouched
    rows, start = [], time.time()
    for i, split in enumerate(folds, 1):
        pairs = {name: make_pairs(ws, PAIRS_PER_CLASS[name], SEED) for name, ws in split.items()}
        y = np.array([p[2] for p in pairs["test"]])

        svm, svm_thr = fit_svm(pairs["train"], pairs["val"], verbose=False)
        net, cnn_thr, _ = fit_cnn(split["train"], pairs["val"], tmp_model, args.epochs, args.patience,
                                  verbose=False, **CNN_SETTINGS)
        # the combined model's threshold also comes from this fold's validation writers
        y_val = np.array([p[2] for p in pairs["val"]])
        val_comb = combine(svm.predict_proba(build_matrix(pairs["val"])[0])[:, 1], predict_scores(net, pairs["val"]))
        comb_thr, _ = eer_threshold(y_val, val_comb)

        svm_test = svm.predict_proba(build_matrix(pairs["test"])[0])[:, 1]
        cnn_test = predict_scores(net, pairs["test"])
        scores = {
            "SVM (HOG)": (svm_test, svm_thr),
            "Siamese CNN": (cnn_test, cnn_thr),
            "Combined": (combine(svm_test, cnn_test), comb_thr),
        }
        for name, (s, thr) in scores.items():
            m = compute_metrics(y, s, thr)
            rows.append({"fold": i, "model": name, "test_writers": len(split["test"]), **m})
            print(f"fold {i}/{args.folds} {name:12s} acc {m['accuracy']:.3f} AUC {m['roc_auc']:.3f} "
                  f"EER {m['eer']:.3f} | {(time.time() - start) / 60:.1f} min")
    if tmp_model.exists():
        tmp_model.unlink()

    df = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(exist_ok=True)
    df.to_csv(RESULTS_DIR / "crossval_folds.csv", index=False)
    cols = list(SHOWN)
    mean, std = df.groupby("model")[cols].mean(), df.groupby("model")[cols].std()
    md = [f"{args.folds}-fold cross-validation by writer ({len(list_writers(args.data))} writers, "
          f"each tested once). Mean ± standard deviation over folds.", "",
          "| Model | " + " | ".join(SHOWN.values()) + " |",
          "|" + "---|" * (len(SHOWN) + 1)]
    for name in mean.index:
        md.append(f"| {name} | " + " | ".join(f"{mean.loc[name, c]:.3f} ± {std.loc[name, c]:.3f}" for c in cols) + " |")
    (RESULTS_DIR / "crossval_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
