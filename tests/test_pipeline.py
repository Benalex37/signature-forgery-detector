"""Tests: preprocessing output, writer-level split (no leakage), model shape."""
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from src.model import SiameseNet
from src.pairs import get_splits, make_pairs, writers_of
from src.preprocess import IMG_SIZE, ImageError, preprocess, preprocess_steps


def _fake_signature(w: int = 300, h: int = 120) -> np.ndarray:
    """Dark squiggle on white paper, deliberately not square."""
    img = np.full((h, w), 255, np.uint8)
    pts = np.array([[20, 60], [90, 20], [150, 100], [220, 30], [280, 70]], np.int32)
    cv2.polylines(img, [pts], False, 0, 3)
    return img


def test_preprocess_shape_and_range():
    out = preprocess(_fake_signature())
    assert out.shape == (IMG_SIZE, IMG_SIZE)
    assert out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0
    assert out.max() == 1.0  # ink is present (white on black)
    assert out[0, 0] == 0.0  # background is black


def test_preprocess_steps_keys():
    steps = preprocess_steps(_fake_signature())
    assert list(steps) == [
        "original", "gray", "normalized", "blurred", "threshold", "inverted", "cleaned", "cropped", "resized"
    ]


def test_blank_image_rejected():
    with pytest.raises(ImageError):
        preprocess(np.full((100, 100), 255, np.uint8))


def test_non_image_bytes_rejected():
    with pytest.raises(ImageError):
        preprocess(b"this is not an image")


def _make_dataset(root: Path, n_writers: int = 10, n_imgs: int = 6) -> Path:
    """Create empty placeholder files; pair creation only needs the paths."""
    for w in range(n_writers):
        for kind in ("genuine", "forged"):
            d = root / f"{w:03d}" / kind
            d.mkdir(parents=True)
            for i in range(n_imgs):
                (d / f"{i}.png").touch()
    return root


def test_no_writer_leakage_between_splits(tmp_path):
    splits = get_splits(_make_dataset(tmp_path))
    w = {name: writers_of(pairs) for name, pairs in splits.items()}
    assert all(len(v) > 0 for v in w.values())
    assert not (w["train"] & w["val"])
    assert not (w["train"] & w["test"])
    assert not (w["val"] & w["test"])


def test_crossval_folds_test_each_writer_once_without_leakage(tmp_path):
    from src.pairs import kfold_writer_splits, list_writers

    writers = list_writers(_make_dataset(tmp_path, n_writers=12))
    folds = kfold_writer_splits(writers, k=4)
    tested = [w for f in folds for w in f["test"]]
    assert sorted(tested) == sorted(writers)  # every writer tested exactly once
    for f in folds:
        assert not (set(f["train"]) & set(f["val"])) and not (set(f["train"]) & set(f["test"]))
        assert not (set(f["val"]) & set(f["test"]))
        assert len(f["train"]) + len(f["val"]) + len(f["test"]) == len(writers)


def test_pairs_are_balanced_and_same_writer(tmp_path):
    root = _make_dataset(tmp_path)
    pairs = make_pairs(sorted(root.iterdir()), pairs_per_class=5)
    labels = [p[2] for p in pairs]
    assert sum(labels) == len(labels) - sum(labels)  # equal positives / negatives
    for a, b, _ in pairs:
        assert Path(a).parent.parent == Path(b).parent.parent  # same writer


def test_model_forward_shape():
    model = SiameseNet().eval()
    a = torch.rand(4, 1, IMG_SIZE, IMG_SIZE)
    b = torch.rand(4, 1, IMG_SIZE, IMG_SIZE)
    assert model(a, b).shape == (4,)
    assert model.encoder(a).shape == (4, 128)
    probs = model.predict_proba(a, b)
    assert ((probs >= 0) & (probs <= 1)).all()


@pytest.mark.parametrize("pool_size", [8, 4])
def test_save_and_load_roundtrip(tmp_path, pool_size):
    from src.model import load_siamese, save_siamese

    model = SiameseNet(pool_size=pool_size).eval()
    save_siamese(model, tmp_path / "m.pt")
    loaded = load_siamese(tmp_path / "m.pt")
    a, b = torch.rand(2, 1, IMG_SIZE, IMG_SIZE), torch.rand(2, 1, IMG_SIZE, IMG_SIZE)
    assert loaded.config == model.config
    assert torch.allclose(loaded(a, b), model(a, b))


def test_calibration_default_is_identity():
    model = SiameseNet().eval()
    a = torch.rand(2, 1, IMG_SIZE, IMG_SIZE)
    b = torch.rand(2, 1, IMG_SIZE, IMG_SIZE)
    assert torch.allclose(model.predict_proba(a, b), torch.sigmoid(model(a, b)))


def test_borderline_flags_only_scores_near_the_threshold():
    from src.predict import BORDERLINE_MARGIN, is_borderline, label_for

    thr = 0.45
    assert is_borderline(thr + BORDERLINE_MARGIN / 2, thr) and is_borderline(thr - BORDERLINE_MARGIN / 2, thr)
    assert not is_borderline(0.95, thr) and not is_borderline(0.05, thr)
    assert label_for(thr, thr) == "GENUINE" and label_for(thr - 0.01, thr) == "FORGED"


def test_multi_reference_prediction():
    """Needs trained models + demo data; skipped if they are missing."""
    from src.predict import models_available, predict

    demo = Path(__file__).resolve().parent.parent / "data" / "demo"
    if not models_available() or not (demo / "demo_A_reference.png").exists():
        pytest.skip("models or demo data not available")
    refs = [str(demo / "demo_A_reference.png"), str(demo / "demo_A_genuine.png")]
    res = predict(refs, str(demo / "demo_A_forged.png"))
    assert res.n_references == 2 and 0.0 <= res.probability <= 1.0
    # explanation material for the app
    assert len(res.cues) == 5 and res.overlay.shape == res.heatmap.shape == (384, 384, 3)
    assert set(res.probabilities) == {"Combined", "Siamese CNN", "SVM baseline"}
    assert res.label in res.explanation_for(res.model, res.threshold)
