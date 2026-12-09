"""Build balanced image pairs and split them BY WRITER.

Label 1 = both signatures are genuine and from the same writer (positive pair).
Label 0 = one genuine reference + one forgery of that writer (negative pair).
"""
from __future__ import annotations

import itertools
import random
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from src.preprocess import preprocess

SEED = 42
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

Pair = Tuple[str, str, int]  # (path_a, path_b, label)


def list_writers(raw_dir: Path) -> List[Path]:
    """Return writer folders that contain both `genuine` and `forged` sub-folders."""
    raw_dir = Path(raw_dir)
    return sorted(
        p for p in raw_dir.iterdir() if (p / "genuine").is_dir() and (p / "forged").is_dir()
    )


def _images(folder: Path) -> List[str]:
    return sorted(str(p) for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTS)


def split_writers(
    writers: List[Path], seed: int = SEED, val_frac: float = 0.15, test_frac: float = 0.15
) -> Dict[str, List[Path]]:
    """Shuffle writers and cut them into train / val / test (no overlap)."""
    shuffled = list(writers)
    random.Random(seed).shuffle(shuffled)
    n = len(shuffled)
    n_test = max(1, round(n * test_frac))
    n_val = max(1, round(n * val_frac))
    return {
        "test": shuffled[:n_test],
        "val": shuffled[n_test : n_test + n_val],
        "train": shuffled[n_test + n_val :],
    }


def kfold_writer_splits(writers: List[Path], k: int = 5, seed: int = SEED, val_frac: float = 0.15) -> List[Dict[str, List[Path]]]:
    """K-fold cross-validation BY WRITER: every writer is in the test set exactly once.

    For each fold the remaining writers are split into validation and training.
    """
    shuffled = list(writers)
    random.Random(seed).shuffle(shuffled)
    folds = [shuffled[i::k] for i in range(k)]
    n_val = max(1, round(len(writers) * val_frac))
    splits = []
    for i in range(k):
        rest = [w for j, f in enumerate(folds) if j != i for w in f]
        splits.append({"test": folds[i], "val": rest[:n_val], "train": rest[n_val:]})
    return splits


def make_pairs(writer_dirs: List[Path], pairs_per_class: int, seed: int = SEED) -> List[Pair]:
    """Create `pairs_per_class` positive and as many negative pairs per writer.

    Classes are balanced per writer, so the whole set is balanced too.
    """
    rng = random.Random(seed)
    pairs: List[Pair] = []
    for wdir in writer_dirs:
        genuine, forged = _images(wdir / "genuine"), _images(wdir / "forged")
        # All unordered genuine-genuine combos / all genuine-forged combos.
        positives = list(itertools.combinations(genuine, 2))
        negatives = list(itertools.product(genuine, forged))
        k = min(pairs_per_class, len(positives), len(negatives))
        pairs += [(a, b, 1) for a, b in rng.sample(positives, k)]
        pairs += [(a, b, 0) for a, b in rng.sample(negatives, k)]
    rng.shuffle(pairs)
    return pairs


def get_splits(
    raw_dir: Path, pairs_per_class: Dict[str, int] | None = None, seed: int = SEED
) -> Dict[str, List[Pair]]:
    """Return {'train': [...], 'val': [...], 'test': [...]} lists of pairs."""
    counts = {"train": 60, "val": 40, "test": 40}
    counts.update(pairs_per_class or {})
    writer_split = split_writers(list_writers(raw_dir), seed)
    return {name: make_pairs(ws, counts[name], seed) for name, ws in writer_split.items()}


def writers_of(pairs: List[Pair]) -> set:
    """Set of writer folder names appearing in a list of pairs."""
    return {Path(a).parent.parent.name for a, _, _ in pairs}


@lru_cache(maxsize=None)
def load_processed(path: str) -> np.ndarray:
    """Preprocess an image file once and cache it (128x128 float32)."""
    return preprocess(path)
