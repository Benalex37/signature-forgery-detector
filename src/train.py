"""Train the Siamese CNN.

Run:  python -m src.train [--data data/raw] [--epochs 20] [--patience 5]

Stability tricks (the first version's validation curve was very noisy):
  * NEW random pairs are drawn from the training writers every epoch, so the
    network sees many more different pairs and over-fits less;
  * cosine learning-rate decay;
  * the best epoch is chosen by validation ROC-AUC (not by loss at a fixed 0.5);
  * Platt calibration on the validation set, so probabilities are meaningful.
Saves the best model to models/best.pt.
"""
from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.metrics import MODELS_DIR, RESULTS_DIR, compute_metrics, eer_threshold, save_threshold
from src.model import SiameseNet, load_siamese, save_siamese
from src.pairs import SEED, Pair, get_splits, list_writers, load_processed, make_pairs, split_writers

ROOT = Path(__file__).resolve().parent.parent
BEST_PATH = MODELS_DIR / "best.pt"
TRAIN_PAIRS_PER_CLASS = 30  # per writer, per epoch (fresh sample each epoch)

# Final CNN settings. Chosen by ROC-AUC on the VALIDATION writers (never the test
# writers) after trying stronger augmentation, random-forgery negatives and an
# ImageNet-pretrained ResNet-18 - see the README section "What was tried".
CNN_SETTINGS = dict(encoder="small", pool_size=4, dropout=0.3, strong_aug=False,
                    random_negatives=0.0, weight_decay=5e-4, lr=5e-4)


def set_seed(seed: int = SEED) -> None:
    """Make runs reproducible."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def augment(img: np.ndarray, rng: random.Random, strong: bool = True) -> np.ndarray:
    """Random small rotation, shift and scale around the centre.

    `strong` adds what real signatures vary in: slant (shear), separate
    width/height scaling, and pen thickness (a gamma change of the ink).
    """
    if not strong:
        M = cv2.getRotationMatrix2D((64, 64), rng.uniform(-5, 5), rng.uniform(0.92, 1.08))
        M[:, 2] += (rng.uniform(-6, 6), rng.uniform(-6, 6))
        return cv2.warpAffine(img, M, (128, 128), flags=cv2.INTER_LINEAR, borderValue=0)
    a = np.radians(rng.uniform(-8, 8))
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    shear = np.array([[1, rng.uniform(-0.2, 0.2)], [0, 1]])
    scale = np.diag([rng.uniform(0.85, 1.15), rng.uniform(0.85, 1.15)])
    A = rot @ shear @ scale
    t = np.array([64, 64]) - A @ np.array([64, 64]) + [rng.uniform(-8, 8), rng.uniform(-8, 8)]
    out = cv2.warpAffine(img, np.hstack([A, t[:, None]]).astype(np.float32), (128, 128),
                         flags=cv2.INTER_LINEAR, borderValue=0)
    return np.clip(out, 0, 1) ** rng.uniform(0.7, 1.4)  # thinner / thicker looking strokes


class PairDataset(Dataset):
    """Yields (image_a, image_b, label) tensors for a list of pairs."""

    def __init__(self, pairs: List[Pair], train: bool = False, strong_aug: bool = True) -> None:
        self.pairs, self.train, self.strong_aug = pairs, train, strong_aug
        self.rng = random.Random(SEED)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, i: int):
        pa, pb, label = self.pairs[i]
        a, b = load_processed(pa), load_processed(pb)
        if self.train:  # augment each image independently
            a, b = augment(a, self.rng, self.strong_aug), augment(b, self.rng, self.strong_aug)
        to_t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float().unsqueeze(0)
        return to_t(a), to_t(b), torch.tensor(float(label))


def training_pairs(writers: List[Path], per_class: int, seed: int, random_negatives: float) -> List[Pair]:
    """Balanced pairs; a share of the forged negatives is replaced by "random forgeries"
    (a genuine signature of ANOTHER writer), which teaches what makes writers differ."""
    pairs = make_pairs(writers, per_class, seed)
    if random_negatives <= 0:
        return pairs
    rng = random.Random(seed)
    genuine = {w.name: sorted(str(p) for p in (w / "genuine").iterdir()) for w in writers}
    out = []
    for a, b, label in pairs:
        if label == 0 and rng.random() < random_negatives:
            other = rng.choice([w for w in genuine if w != Path(a).parent.parent.name])
            b = rng.choice(genuine[other])
        out.append((a, b, label))
    return out


def run_epoch(model, loader, loss_fn, optimizer=None) -> Tuple[float, float, float]:
    """One pass over `loader`; trains if an optimizer is given. Returns (loss, acc, auc)."""
    training = optimizer is not None
    model.train(training)
    total_loss, n = 0.0, 0
    all_logits, all_y = [], []
    with torch.set_grad_enabled(training):
        for a, b, y in loader:
            logits = model(a, b)
            loss = loss_fn(logits, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(y)
            n += len(y)
            all_logits.append(logits.detach())
            all_y.append(y)
    logits, y = torch.cat(all_logits).numpy(), torch.cat(all_y).numpy()
    return total_loss / n, float(((logits > 0) == y).mean()), float(roc_auc_score(y, logits))


@torch.no_grad()
def predict_scores(model: SiameseNet, pairs: List[Pair]) -> np.ndarray:
    """Calibrated genuine-probability for every pair (no augmentation)."""
    model.eval()
    loader = DataLoader(PairDataset(pairs), batch_size=128)
    return np.concatenate([model.predict_proba(a, b).numpy() for a, b, _ in loader])


@torch.no_grad()
def fit_calibration(model: SiameseNet, val_pairs: List[Pair]) -> None:
    """Platt scaling: fit p = sigmoid(a*logit + b) on validation pairs."""
    model.eval()
    logits, ys = [], []
    for a, b, y in DataLoader(PairDataset(val_pairs), batch_size=128):
        logits.append(model(a, b))
        ys.append(y)
    x, y = torch.cat(logits).numpy()[:, None], torch.cat(ys).numpy()
    lr = LogisticRegression(C=1e3).fit(x, y)
    model.calib.copy_(torch.tensor([float(lr.coef_[0, 0]), float(lr.intercept_[0])]))


def fit_cnn(
    train_writers: List[Path],
    val_pairs: List[Pair],
    save_path: Path,
    epochs: int = 20,
    patience: int = 5,
    batch_size: int = 64,
    lr: float = 5e-4,
    verbose: bool = True,
    strong_aug: bool = True,
    dropout: float = 0.3,
    random_negatives: float = 0.0,
    weight_decay: float = 5e-4,
    encoder: str = "small",
    pool_size: int = 8,
) -> Tuple[SiameseNet, float, list]:
    """Train a Siamese CNN; returns (calibrated best model, val-EER threshold, history)."""
    set_seed()
    val_loader = DataLoader(PairDataset(val_pairs), batch_size=128)
    model = SiameseNet(dropout=dropout, encoder=encoder, pool_size=pool_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    loss_fn = nn.BCEWithLogitsLoss()  # sigmoid + binary cross-entropy

    best_auc, bad_epochs, history = -1.0, 0, []
    save_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    for epoch in range(1, epochs + 1):
        # Fresh pairs every epoch (different seed each time).
        pairs = training_pairs(train_writers, TRAIN_PAIRS_PER_CLASS, SEED + epoch, random_negatives)
        train_loader = DataLoader(PairDataset(pairs, train=True, strong_aug=strong_aug),
                                  batch_size=batch_size, shuffle=True)
        tr_loss, tr_acc, _ = run_epoch(model, train_loader, loss_fn, optimizer)
        va_loss, va_acc, va_auc = run_epoch(model, val_loader, loss_fn)
        scheduler.step()
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc,
                            val_loss=va_loss, val_acc=va_acc, val_auc=va_auc))
        if verbose:
            print(f"epoch {epoch:02d}  train loss {tr_loss:.4f} acc {tr_acc:.3f} | "
                  f"val loss {va_loss:.4f} acc {va_acc:.3f} auc {va_auc:.4f} | {time.time() - start:.0f}s")
        if va_auc > best_auc:  # new best -> save
            best_auc, bad_epochs = va_auc, 0
            save_siamese(model, save_path, epoch=epoch, val_auc=va_auc)
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                if verbose:
                    print(f"Early stopping (no val AUC improvement for {patience} epochs).")
                break

    # Reload best weights, calibrate on validation, pick the EER threshold.
    model = load_siamese(save_path)
    fit_calibration(model, val_pairs)
    save_siamese(model, save_path, val_auc=best_auc)
    y_val = np.array([p[2] for p in val_pairs])
    thr, _ = eer_threshold(y_val, predict_scores(model, val_pairs))
    return model, thr, history


def train(raw_dir: Path, epochs: int = 20, patience: int = 5) -> None:
    """Train on the default writer split and save models/best.pt + the threshold."""
    train_writers = split_writers(list_writers(raw_dir), SEED)["train"]
    val_pairs = get_splits(raw_dir)["val"]
    start = time.time()
    model, thr, history = fit_cnn(train_writers, val_pairs, BEST_PATH, epochs, patience, **CNN_SETTINGS)
    save_threshold("siamese", thr)

    y_val = np.array([p[2] for p in val_pairs])
    val_scores = predict_scores(model, val_pairs)
    print(f"Done in {(time.time() - start) / 60:.1f} min. Calibration a,b = {[round(v, 3) for v in model.calib.tolist()]}; "
          f"Siamese threshold (val EER): {thr:.3f}")
    print({k: round(float(v), 4) for k, v in compute_metrics(y_val, val_scores, thr).items()})
    RESULTS_DIR.mkdir(exist_ok=True)
    pd.DataFrame(history).to_csv(RESULTS_DIR / "training_history.csv", index=False)

    from src.combined import fit_combined_threshold  # here, to avoid a circular import

    fit_combined_threshold(raw_dir)  # needs the SVM baseline (python -m src.baseline)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Siamese CNN")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    train(args.data, args.epochs, args.patience)
