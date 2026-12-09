"""Preprocessing must survive typical problems of real photos and scans."""
import io

import cv2
import numpy as np
import pytest
from PIL import Image

from src.preprocess import ImageError, preprocess, preprocess_steps, remove_lines


def _signature(w: int = 500, h: int = 220) -> np.ndarray:
    """A curvy dark-ink 'signature' on white paper (no straight lines)."""
    img = np.full((h, w), 255, np.uint8)
    t = np.linspace(0, 1, 400)
    x = (40 + t * (w - 120)).astype(int)
    y = (h / 2 + 50 * np.sin(t * 19) * np.cos(t * 3)).astype(int)
    cv2.polylines(img, [np.stack([x, y], 1).astype(np.int32)], False, 30, 3, cv2.LINE_AA)
    cv2.ellipse(img, (w - 70, h // 2), (25, 40), 20, 0, 300, 30, 3, cv2.LINE_AA)
    return img


def _png(img: np.ndarray) -> bytes:
    return cv2.imencode(".png", img)[1].tobytes()


def _match(a: np.ndarray, b: np.ndarray) -> float:
    """F1 overlap of the ink of two model inputs, allowing 1-pixel shifts."""
    a, b = a > 0.3, b > 0.3
    k = np.ones((3, 3), np.uint8)
    da, db = cv2.dilate(a.astype(np.uint8), k) > 0, cv2.dilate(b.astype(np.uint8), k) > 0
    p, r = (b & da).sum() / b.sum(), (a & db).sum() / a.sum()
    return 2 * p * r / (p + r)


def shadow(g):
    h, w = g.shape
    yy, xx = np.mgrid[0:h, 0:w]
    return _png(np.clip(g * (0.35 + 0.65 * (xx / w * 0.6 + yy / h * 0.4)), 0, 255).astype(np.uint8))


def ruled(g, tilt_deg=0.0):
    out, (h, w) = g.copy(), g.shape
    for y in range(15, h + 60, 40):
        cv2.line(out, (0, y), (w, y + int(w * np.tan(np.radians(tilt_deg)))), 150, 2)
    return _png(out)


def specks(g):
    out = g.copy()
    out[np.random.default_rng(0).random(g.shape) < 0.003] = 40
    return _png(out)


def exif_rotated(g):
    buf, exif = io.BytesIO(), Image.Exif()
    exif[0x0112] = 6  # "rotate 90 degrees clockwise to display" (typical phone photo)
    Image.fromarray(np.rot90(g, 1).copy()).save(buf, "JPEG", quality=95, exif=exif)
    return buf.getvalue()


def transparent_png(g):
    rgba = np.zeros((*g.shape, 4), np.uint8)
    rgba[..., 3] = 255 - g  # ink opaque, paper fully transparent
    buf = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(buf, "PNG")
    return buf.getvalue()


DEGRADATIONS = {
    "shadow": shadow,
    "ruled_lines": ruled,
    "tilted_ruled_lines": lambda g: ruled(g, 2.0),
    "specks": specks,
    "jpeg_low_quality": lambda g: cv2.imencode(".jpg", g, [cv2.IMWRITE_JPEG_QUALITY, 20])[1].tobytes(),
    "white_ink_on_black": lambda g: _png(255 - g),
    "huge_photo": lambda g: _png(cv2.resize(g, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)),
    "exif_rotated_phone_photo": exif_rotated,
    "transparent_png": transparent_png,
}


@pytest.mark.parametrize("name", list(DEGRADATIONS))
def test_degraded_image_matches_clean(name):
    g = _signature()
    assert _match(preprocess(_png(g)), preprocess(DEGRADATIONS[name](g))) > 0.85


def test_handwritten_underline_is_kept():
    """A long underline that does not run edge to edge is part of the signature."""
    g = _signature()
    cv2.line(g, (60, 190), (420, 186), 30, 3)  # straight, long, but not touching the edges
    steps = preprocess_steps(_png(g))
    assert np.count_nonzero(steps["cleaned"]) / np.count_nonzero(steps["inverted"]) > 0.97


def test_edge_to_edge_lines_are_removed():
    img = np.zeros((300, 500), np.uint8)
    cv2.line(img, (0, 100), (499, 117), 255, 2)  # ~2 degree tilted ruled line
    cv2.line(img, (2, 0), (2, 299), 255, 2)      # scanner border
    assert np.count_nonzero(remove_lines(img)) < 0.02 * np.count_nonzero(img)


def test_blank_paper_texture_rejected():
    rng = np.random.default_rng(1)
    paper = cv2.GaussianBlur(np.clip(rng.normal(235, 6, (300, 500)), 0, 255).astype(np.uint8), (3, 3), 0)
    with pytest.raises(ImageError):
        preprocess(_png(paper))
