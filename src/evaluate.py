"""Evaluate the trained models on writers they have never seen.

    python -m src.evaluate
        -> TEST writers of data/raw (the default writer split)
    python -m src.evaluate --data data/bhsig_bengali --all-writers --tag bhsig_bengali
        -> cross-dataset check: ALL writers of a different dataset the models never saw

Thresholds always come from the validation writers of the training data.
Writes results/<tag>_metrics.csv, <tag>_comparison_table.md,
<tag>_confidence_intervals.md, <tag>_borderline.csv, <tag>_multi_reference.csv and three plots:
<tag>_confusion_matrix.png, <tag>_roc_curve.png, <tag>_calibration.png.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib

matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, roc_curve

from src.baseline import SVM_PATH, build_matrix
from src.combined import combine
from src.metrics import RESULTS_DIR, compute_metrics, load_thresholds
from src.model import load_siamese
from src.pairs import SEED, Pair, _images, get_splits, list_writers, make_pairs, split_writers
from src.predict import BORDERLINE_MARGIN
from src.train import BEST_PATH, predict_scores

ROOT = Path(__file__).resolve().parent.parent

# Chart style: validated categorical slots 1-3, marker shape as a second cue,
# text in neutral inks, recessive hairline grid.
COLORS = {"Siamese CNN": "#257de0", "SVM (HOG)": "#f47230", "Combined": "#00b894"}
MARKERS = {"Siamese CNN": "o", "SVM (HOG)": "s", "Combined": "^"}
THRESHOLD_KEYS = {"Siamese CNN": "siamese", "SVM (HOG)": "svm", "Combined": "combined"}
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
METRIC_COLS = ["accuracy", "precision", "recall", "f1", "roc_auc", "far", "frr", "eer", "ece", "threshold"]
METRIC_NAMES = ["Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "FAR", "FRR", "EER", "ECE", "Threshold"]


def load_models():
    """The saved SVM, the saved Siamese CNN and the validation thresholds."""
    return joblib.load(SVM_PATH), load_siamese(BEST_PATH), load_thresholds()


def score_pairs(pairs: List[Pair], svm, net) -> Dict[str, np.ndarray]:
    """Genuine-probability of every pair for each model."""
    cnn = predict_scores(net, pairs)
    svm_p = svm.predict_proba(build_matrix(pairs)[0])[:, 1]
    return {"Siamese CNN": cnn, "SVM (HOG)": svm_p, "Combined": combine(svm_p, cnn)}


def bootstrap_ci(y, scores, writers, thr, n_boot: int = 1000) -> dict:
    """95% confidence intervals by resampling WRITERS (the unit we want to generalise over)."""
    rng = np.random.default_rng(SEED)
    names = np.array(sorted(set(writers)))
    idx_by = {w: np.where(writers == w)[0] for w in names}
    out = {"accuracy": [], "roc_auc": [], "eer": []}
    for _ in range(n_boot):
        idx = np.concatenate([idx_by[w] for w in rng.choice(names, len(names))])
        if len(set(y[idx])) < 2:
            continue
        m = compute_metrics(y[idx], scores[idx], thr)
        for k in out:
            out[k].append(m[k])
    return {k: (np.percentile(v, 2.5), np.percentile(v, 97.5)) for k, v in out.items()}


def borderline_report(y: np.ndarray, scores: Dict[str, np.ndarray], thresholds: Dict[str, float]) -> pd.DataFrame:
    """Share of pairs the app would flag as 'borderline' and how often those verdicts are right."""
    rows = {}
    for name, s in scores.items():
        near = np.abs(s - thresholds[name]) < BORDERLINE_MARGIN
        correct = (s >= thresholds[name]).astype(int) == y
        rows[name] = {
            "share_borderline": near.mean(),
            "accuracy_borderline": correct[near].mean() if near.any() else np.nan,
            "accuracy_other": correct[~near].mean() if (~near).any() else np.nan,
        }
    return pd.DataFrame(rows).T.round(4)


def multi_reference_eval(writers: List[Path], svm, net, thresholds, ks=(1, 3, 5)) -> pd.DataFrame:
    """Score every questioned signature against k genuine references and average.

    Writers with too few genuine signatures to pick max(ks) references (other than
    the questioned one itself) are skipped, so every k uses the same questioned images.
    """
    rng = np.random.default_rng(SEED)
    pairs, labels = [], []  # the references of one questioned image are consecutive in `pairs`
    skipped = 0
    for w in writers:
        genuine, forged = _images(w / "genuine"), _images(w / "forged")
        if len(genuine) < max(ks) + 1:
            skipped += 1
            continue
        for label, pool in ((1, genuine), (0, forged)):
            for q in pool:
                refs = rng.choice([g for g in genuine if g != q], max(ks), replace=False)
                pairs += [(str(r), q, label) for r in refs]
                labels.append(label)
    if skipped:
        print(f"Multi-reference test: skipped {skipped} writer(s) with fewer than {max(ks) + 1} genuine images")
    scores = score_pairs(pairs, svm, net)
    y = np.array(labels)
    rows = {}
    for k in ks:
        for name, key in THRESHOLD_KEYS.items():
            per_q = scores[name].reshape(len(labels), max(ks))[:, :k].mean(axis=1)
            m = compute_metrics(y, per_q, thresholds[key])
            rows[(name, k)] = {c: m[c] for c in ("accuracy", "roc_auc", "far", "frr", "eer")}
    out = pd.DataFrame(rows).T.round(4)
    out.index.names = ["model", "references"]
    return out


# ------------------------------------------------------------------------------ plots
def _style(ax) -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)


def _text_colour(rgba) -> str:
    """White or dark ink, whichever has more contrast on a cell of this colour (WCAG luminance)."""
    lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgba[:3]]
    lum = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    ink_lum = 0.0097  # relative luminance of INK (#191919)
    return "white" if 1.05 / (lum + 0.05) > (lum + 0.05) / (ink_lum + 0.05) else INK


def plot_confusion(y, scores, thresholds, title, path) -> None:
    fig, axes = plt.subplots(1, len(scores), figsize=(4.3 * len(scores), 4))
    for ax, (name, s) in zip(axes, scores.items()):
        cm = confusion_matrix(y, (s >= thresholds[name]).astype(int), labels=[0, 1])
        vmax = cm.sum() / 2  # a perfectly balanced, perfect model fills the diagonal with this
        ax.imshow(cm, cmap=BLUES, vmin=0, vmax=vmax)
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v}", ha="center", va="center", fontsize=13,
                    color=_text_colour(BLUES(min(v / vmax, 1.0))))
        ax.set_xticks([0, 1], ["Forged", "Genuine"])
        ax.set_yticks([0, 1], ["Forged", "Genuine"])
        ax.set_xlabel("Predicted", color=INK_2)
        ax.set_ylabel("Actual", color=INK_2)
        ax.set_title(name, color=INK, fontsize=11)
        ax.tick_params(colors=INK_2, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.suptitle(title, color=INK, fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_roc(y, scores, metrics, title, path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1)
    ax.text(0.62, 0.55, "chance", color=INK_2, fontsize=9, rotation=45)
    for name, s in scores.items():
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, color=COLORS[name], linewidth=2, solid_capstyle="round",
                label=f"{name} (AUC {metrics[name]['roc_auc']:.3f})")
    _style(ax)
    ax.set(xlim=(0, 1), ylim=(0, 1.01))
    ax.set_xlabel("False accept rate (FAR)", color=INK_2)
    ax.set_ylabel("True accept rate (1 - FRR)", color=INK_2)
    ax.set_title(title, color=INK, fontsize=11)
    ax.legend(loc="lower right", frameon=False, labelcolor=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_calibration(y, scores, metrics, title, path, n_bins: int = 10) -> None:
    """Reliability diagram: predicted probability vs how often it was really genuine."""
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], color=AXIS, linewidth=1, label="Perfect calibration")
    for name, s in scores.items():
        bins = np.minimum((s * n_bins).astype(int), n_bins - 1)
        xs, ys = [], []
        for b in range(n_bins):
            m = bins == b
            if m.sum() >= 5:  # skip nearly empty bins
                xs.append(s[m].mean())
                ys.append(y[m].mean())
        ax.plot(xs, ys, color=COLORS[name], linewidth=2, marker=MARKERS[name], markersize=7,
                markeredgecolor="white", markeredgewidth=2,
                label=f"{name} (ECE {metrics[name]['ece']:.3f})")
    _style(ax)
    ax.set(xlim=(0, 1), ylim=(0, 1.01))
    ax.set_xlabel("Predicted probability of genuine", color=INK_2)
    ax.set_ylabel("Observed share genuine", color=INK_2)
    ax.set_title(title, color=INK, fontsize=11)
    ax.legend(loc="upper left", frameon=False, labelcolor=INK, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SVM vs Siamese CNN on unseen writers")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--all-writers", action="store_true", help="use every writer (cross-dataset test)")
    parser.add_argument("--tag", default="cedar_test", help="prefix for the output files")
    args = parser.parse_args()

    if args.all_writers:
        writers = list_writers(args.data)
        test = make_pairs(writers, 40, SEED)
    else:
        writers = split_writers(list_writers(args.data), SEED)["test"]
        test = get_splits(args.data)["test"]
    y = np.array([p[2] for p in test])
    print(f"[{args.tag}] {len(writers)} writers, {len(test)} pairs "
          f"(genuine {int(y.sum())}, forged {int((1 - y).sum())})")

    svm, net, saved = load_models()
    thresholds = {name: saved[key] for name, key in THRESHOLD_KEYS.items()}
    scores = score_pairs(test, svm, net)
    metrics = {name: compute_metrics(y, s, thresholds[name]) for name, s in scores.items()}

    # --- main table ------------------------------------------------------------------
    RESULTS_DIR.mkdir(exist_ok=True)
    table = pd.DataFrame(metrics).T[METRIC_COLS].round(4)
    table.columns = METRIC_NAMES
    table.to_csv(RESULTS_DIR / f"{args.tag}_metrics.csv")
    md = ["| Model | " + " | ".join(METRIC_NAMES) + " |", "|" + "---|" * (len(METRIC_NAMES) + 1)]
    md += [f"| {n} | " + " | ".join(f"{v:.4f}" for v in r) + " |" for n, r in table.iterrows()]
    (RESULTS_DIR / f"{args.tag}_comparison_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))

    # --- 95% confidence intervals (bootstrap over writers) ------------------------------
    w = np.array([Path(p[0]).parent.parent.name for p in test])
    ci_md = ["| Model | Accuracy 95% CI | ROC-AUC 95% CI | EER 95% CI |", "|---|---|---|---|"]
    for name, s in scores.items():
        ci = bootstrap_ci(y, s, w, thresholds[name])
        ci_md.append(f"| {name} | " + " | ".join(f"{ci[k][0]:.3f} - {ci[k][1]:.3f}" for k in ("accuracy", "roc_auc", "eer")) + " |")
    (RESULTS_DIR / f"{args.tag}_confidence_intervals.md").write_text("\n".join(ci_md) + "\n", encoding="utf-8")
    print("\n".join(ci_md))

    # --- how trustworthy are "borderline" verdicts? ---------------------------------------
    border = borderline_report(y, scores, thresholds)
    border.to_csv(RESULTS_DIR / f"{args.tag}_borderline.csv")
    print(f"Borderline = probability within {BORDERLINE_MARGIN} of the threshold:\n{border}")

    # --- several references per questioned signature -------------------------------------
    multi = multi_reference_eval(writers, svm, net, saved)
    multi.to_csv(RESULTS_DIR / f"{args.tag}_multi_reference.csv")
    print(multi)

    # --- plots ----------------------------------------------------------------------------
    nice = args.tag.replace("_", " ")
    plot_confusion(y, scores, thresholds, f"Confusion matrices ({nice})", RESULTS_DIR / f"{args.tag}_confusion_matrix.png")
    plot_roc(y, scores, metrics, f"ROC curve ({nice})", RESULTS_DIR / f"{args.tag}_roc_curve.png")
    plot_calibration(y, scores, metrics, f"Calibration ({nice})", RESULTS_DIR / f"{args.tag}_calibration.png")
    print(f"Saved tables and plots with prefix '{args.tag}_' to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
