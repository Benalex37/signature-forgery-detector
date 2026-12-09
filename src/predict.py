"""Inference: compare one or more genuine references with a questioned signature.

    from src.predict import predict
    result = predict("reference.png", "questioned.png")       # or a list of references
    result.label, result.probability, result.explanation      # main verdict (Combined model)
    result.probabilities, result.thresholds                   # every model's view
    result.cues, result.overlay, result.heatmap               # explanation material for the UI
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Dict, List, Union

import cv2
import joblib
import numpy as np
import torch

from src.baseline import SVM_PATH, pair_features
from src.combined import combine
from src.metrics import load_thresholds
from src.model import SiameseNet, load_siamese
from src.preprocess import IMG_SIZE, ImageSource, preprocess_steps
from src.train import BEST_PATH

MODELS = ("Combined", "Siamese CNN", "SVM baseline")  # display names; the first gives the main verdict
THRESHOLD_KEYS = {"Combined": "combined", "Siamese CNN": "siamese", "SVM baseline": "svm"}
# A probability this close to the threshold is reported as "borderline" (uncertain).
# On held-out writers such cases are right much less often (see results/*_borderline.csv).
BORDERLINE_MARGIN = 0.10

# Colours (validated palette): reference = blue, questioned = orange, overlap = dark ink.
BLUE, ORANGE, RED, INK = (37, 125, 224), (244, 114, 48), (236, 70, 71), (25, 25, 25)
NEUTRAL = (170, 170, 170)  # grey midpoint of the difference map ("no effect")

# name, unit, decimals shown, how to compare ("rel" = relative %, "abs" = absolute), flag above this difference
CUES = [
    ("Width / height ratio", "", 2, "rel", 0.15),
    ("Ink density", "%", 1, "rel", 0.25),
    ("Stroke thickness (% of height)", "%", 2, "rel", 0.25),
    ("Slant (degrees, + leans right)", "°", 1, "abs", 8.0),
    ("Separate pen strokes", "", 1, "abs", 2.0),
]


# ------------------------------------------------------------------ measurements
def slant_degrees(binary: np.ndarray) -> float:
    """Average lean of the near-vertical strokes: + leans right, - leans left."""
    img = binary.astype(np.float32)
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    theta = np.arctan2(gy, gx)  # edge direction; a stroke runs at a right angle to it
    weight = np.hypot(gx, gy) * (np.abs(np.cos(theta)) > np.cos(np.radians(45)))  # near-vertical strokes
    if weight.sum() == 0:
        return 0.0
    # Angles of lines are "axial" (0 and 180 degrees are the same), so average the doubled angle.
    mean_angle = np.angle(np.sum(weight * np.exp(2j * theta))) / 2
    return float(np.degrees(mean_angle))


def signature_cues(steps: Dict[str, np.ndarray]) -> List[float]:
    """Simple, human-readable measurements of one preprocessed signature (see CUES)."""
    ink = steps["cropped"]  # white ink on black, cropped to the signature
    h, w = ink.shape
    area = float(np.count_nonzero(ink))
    contours, _ = cv2.findContours(ink, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    perimeter = sum(cv2.arcLength(c, True) for c in contours)
    thickness = 2 * area / max(perimeter, 1.0)  # a long thin stroke: area ~ length x thickness
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    pieces = int(np.sum(stats[1:, cv2.CC_STAT_AREA] >= 0.005 * area))
    return [w / h, 100 * area / ink.size, 100 * thickness / h, slant_degrees(ink), float(pieces)]


def compare_cues(refs: List[List[float]], questioned: List[float]) -> List[dict]:
    """Table rows: reference value (mean of references) vs questioned value."""
    ref_mean = np.mean(refs, axis=0)
    rows = []
    for (name, unit, decimals, mode, limit), r, q in zip(CUES, ref_mean, questioned):
        diff = abs(q - r) / max(abs(r), 1e-6) if mode == "rel" else abs(q - r)
        shown = f"{diff:.0%}" if mode == "rel" else _fmt(diff, unit, decimals)
        rows.append({"Measurement": name, "Reference": _fmt(r, unit, decimals),
                     "Questioned": _fmt(q, unit, decimals), "Difference": shown, "Notable": bool(diff > limit)})
    return rows


def _fmt(value: float, unit: str, decimals: int) -> str:
    """Format a measurement; whole numbers (e.g. a count of strokes) are shown without decimals."""
    if float(value).is_integer():
        return f"{value:.0f}{unit}"
    return f"{value:.{decimals}f}{unit}"


# --------------------------------------------------------------- visual explanations
def overlay_image(ref: np.ndarray, questioned: np.ndarray, scale: int = 3) -> np.ndarray:
    """RGB picture: reference ink in blue, questioned ink in orange, overlap dark."""
    a, b = ref[..., None], questioned[..., None]  # 0-1 ink strength
    rgb = (255 * (1 - a) * (1 - b) + np.array(BLUE) * a * (1 - b)
           + np.array(ORANGE) * b * (1 - a) + np.array(INK) * a * b)
    rgb = rgb.astype(np.uint8)
    return cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)


@torch.no_grad()
def difference_map(net: SiameseNet, refs: List[np.ndarray], questioned: np.ndarray,
                   patch: int = 16, stride: int = 8) -> np.ndarray:
    """Occlusion test: hide each patch of the questioned signature, re-score.

    Value > 0: hiding the patch makes the signature look MORE genuine, so the
    patch is unlike the reference(s). Value < 0: the patch matches them.
    """
    t = lambda x: torch.from_numpy(np.ascontiguousarray(x)).float()[None, None]
    q = t(questioned)
    spots = [(y, x) for y in range(0, IMG_SIZE - patch + 1, stride) for x in range(0, IMG_SIZE - patch + 1, stride)]
    hidden = q.repeat(len(spots), 1, 1, 1)
    for k, (y, x) in enumerate(spots):
        hidden[k, 0, y : y + patch, x : x + patch] = 0
    heat, count = np.zeros((IMG_SIZE, IMG_SIZE)), np.zeros((IMG_SIZE, IMG_SIZE))
    for ref in refs:
        r = t(ref)
        base = float(net.predict_proba(r, q)[0])
        change = net.predict_proba(r.repeat(len(spots), 1, 1, 1), hidden).numpy() - base
        for k, (y, x) in enumerate(spots):
            heat[y : y + patch, x : x + patch] += change[k]
            count[y : y + patch, x : x + patch] += 1
    return heat / np.maximum(count, 1)


def heatmap_image(questioned: np.ndarray, heat: np.ndarray, scale: int = 3) -> np.ndarray:
    """Colour the questioned ink: red = unlike the reference, blue = like it, grey = no effect."""
    strength = np.clip(heat / max(np.abs(heat).max(), 0.02), -1, 1)[..., None]
    toward = np.where(strength > 0, np.array(RED), np.array(BLUE))
    colour = np.array(NEUTRAL) + (toward - np.array(NEUTRAL)) * np.abs(strength)
    ink = cv2.dilate(questioned, np.ones((2, 2), np.uint8))[..., None]
    rgb = (255 * (1 - ink) + colour * ink).astype(np.uint8)
    return cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)


# ------------------------------------------------------------------------- result
@dataclass
class Prediction:
    """Result of comparing signatures."""

    probabilities: Dict[str, float]  # genuine-probability per model (see MODELS)
    thresholds: Dict[str, float]     # validation-EER threshold per model
    model: str                       # the model behind `label` / `probability`
    n_references: int
    cues: List[dict] = field(repr=False)
    overlay: np.ndarray = field(repr=False)
    heatmap: np.ndarray = field(repr=False)
    steps_reference: "OrderedDict[str, np.ndarray]" = field(repr=False)
    steps_questioned: "OrderedDict[str, np.ndarray]" = field(repr=False)

    @property
    def probability(self) -> float:
        return self.probabilities[self.model]

    @property
    def threshold(self) -> float:
        return self.thresholds[self.model]

    @property
    def label(self) -> str:
        return label_for(self.probability, self.threshold)

    @property
    def confidence(self) -> float:
        """Confidence in the predicted label (0.5-1.0 scale around the model output)."""
        return self.probability if self.label == "GENUINE" else 1 - self.probability

    def labels(self) -> Dict[str, str]:
        """Every model's verdict at its own validation threshold."""
        return {m: label_for(self.probabilities[m], self.thresholds[m]) for m in MODELS}

    @property
    def explanation(self) -> str:
        return self.explanation_for(self.model, self.threshold)

    def explanation_for(self, model: str, threshold: float) -> str:
        """Plain-English summary for a chosen model and threshold (the app has a slider)."""
        prob = self.probabilities[model]
        label = label_for(prob, threshold)
        refs = "the reference" if self.n_references == 1 else f"the {self.n_references} references"
        others = [f"{m} {self.probabilities[m]:.0%} ({v})" for m, v in self.labels().items() if m != model]
        n_agree = sum(v == label for m, v in self.labels().items() if m != model)
        text = (f"The {model} model rates the questioned signature {prob:.0%} likely genuine compared "
                f"with {refs} (decision threshold {threshold:.0%}), so it is judged {label}. "
                f"Other models: {', '.join(others)} - {n_agree} of {len(others)} agree.")
        if is_borderline(prob, threshold):
            text += (" This is close to the threshold, so a small change would flip the verdict: treat it "
                     "as uncertain and add more genuine references or use a clearer image.")
        notable = [f"{r['Measurement'].split(' (')[0].lower()} ({r['Reference']} vs {r['Questioned']})"
                   for r in self.cues if r["Notable"]]
        if notable:
            text += " Largest measured differences: " + "; ".join(notable) + "."
        else:
            text += " Proportions, ink density, stroke thickness, slant and number of strokes are close to the reference."
        return text


def models_available() -> bool:
    """True when both trained models exist on disk."""
    return BEST_PATH.exists() and SVM_PATH.exists() and set(THRESHOLD_KEYS.values()) <= load_thresholds().keys()


@lru_cache(maxsize=1)
def _load_models():
    return load_siamese(BEST_PATH), joblib.load(SVM_PATH), load_thresholds()


def label_for(probability: float, threshold: float) -> str:
    """Apply a threshold to a genuine-probability."""
    return "GENUINE" if probability >= threshold else "FORGED"


def is_borderline(probability: float, threshold: float, margin: float = BORDERLINE_MARGIN) -> bool:
    """True when the probability is so close to the threshold that the verdict is a near coin-flip."""
    return abs(probability - threshold) < margin


def predict(
    reference: Union[ImageSource, List[ImageSource]],
    questioned: ImageSource,
    model: str = "Combined",
) -> Prediction:
    """Compare a questioned signature with one OR SEVERAL genuine references.

    With several references the genuine-probabilities are averaged, which is
    more reliable than a single reference. `model` picks which model gives the
    main verdict (see MODELS). Raises `ImageError` (a ValueError) for
    unreadable or blank images, FileNotFoundError if models are missing.
    """
    if not models_available():
        raise FileNotFoundError("Models not found. Train them first (see README).")
    net, svm, thresholds = _load_models()
    refs = reference if isinstance(reference, (list, tuple)) else [reference]
    steps_refs = [preprocess_steps(r) for r in refs]
    steps_q = preprocess_steps(questioned)
    ref_imgs, q_img = [s["resized"] for s in steps_refs], steps_q["resized"]

    t = lambda x: torch.from_numpy(x).float()[None, None]
    cnn_prob = float(np.mean([float(net.predict_proba(t(r), t(q_img))[0]) for r in ref_imgs]))
    svm_prob = float(np.mean([svm.predict_proba(pair_features(r, q_img)[None])[0, 1] for r in ref_imgs]))

    return Prediction(
        probabilities={"Combined": float(combine(svm_prob, cnn_prob)), "Siamese CNN": cnn_prob,
                       "SVM baseline": svm_prob},
        thresholds={m: float(thresholds[k]) for m, k in THRESHOLD_KEYS.items()},
        model=model,
        n_references=len(refs),
        cues=compare_cues([signature_cues(s) for s in steps_refs], signature_cues(steps_q)),
        overlay=overlay_image(ref_imgs[0], q_img),
        heatmap=heatmap_image(q_img, difference_map(net, ref_imgs, q_img)),
        steps_reference=steps_refs[0],
        steps_questioned=steps_q,
    )
