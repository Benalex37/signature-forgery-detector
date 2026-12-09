"""Image preprocessing with OpenCV.

Main pipeline:
    grayscale -> Gaussian blur -> Otsu threshold -> invert (ink white on black)
    -> crop to the signature -> resize keeping aspect ratio + pad to 128x128 -> [0, 1]

Extra steps that make it work on real photos (phone pictures, forms):
    * on load, the EXIF rotation tag is applied and huge images are shrunk;
    * light-ink-on-dark pictures are flipped to dark ink on light paper;
    * background normalisation removes shadows and uneven lighting before Otsu;
    * clean-up removes printed straight lines (ruled paper, form boxes) and specks;
    * the crop ignores the outermost 0.2% of ink, so one stray dot cannot stretch it.
"""
from __future__ import annotations

import io
from collections import OrderedDict
from pathlib import Path
from typing import Union

import cv2
import numpy as np
from PIL import Image, ImageOps

IMG_SIZE = 128            # final side length of the square model input
MAX_SIDE = 1600           # larger images are shrunk first (speed; phone photos are huge)
MIN_INK_FRACTION = 0.001  # less ink than this -> "blank"
MAX_INK_FRACTION = 0.5    # more "ink" than this -> not a signature on light paper
MIN_CONTRAST = 25         # grey-level gap between ink and paper; below -> "blank"
SPECK_FRACTION = 0.00004  # ink blobs smaller than this share of the image are noise

ImageSource = Union[str, Path, bytes, np.ndarray]


class ImageError(ValueError):
    """Raised for files that are not images or that contain no signature."""


# --------------------------------------------------------------------------- loading
def _decode(data: bytes) -> np.ndarray:
    """Decode image bytes with Pillow (handles EXIF rotation, alpha, TIFF, 16-bit)."""
    try:
        pil = Image.open(io.BytesIO(data))
        pil.draft(None, (MAX_SIDE, MAX_SIDE))  # JPEG only: decode at reduced size (fast)
        pil = ImageOps.exif_transpose(pil)      # phone photos store rotation in EXIF
        if pil.mode.startswith("I"):            # 16/32-bit greyscale -> 8-bit
            arr = np.asarray(pil, dtype=np.float32)
            arr = (arr / max(float(arr.max()), 1.0) * 255).astype(np.uint8)
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        has_alpha = pil.mode in ("RGBA", "LA") or (pil.mode == "P" and "transparency" in pil.info)
        arr = np.asarray(pil.convert("RGBA" if has_alpha else "RGB"))
    except Exception as exc:  # any decoding problem means "not a usable image"
        raise ImageError("This file is not a readable image (try PNG or JPG).") from exc
    if has_alpha:  # transparent background -> white paper
        alpha = arr[:, :, 3:4].astype(np.float32) / 255.0
        arr = (arr[:, :, :3] * alpha + 255.0 * (1 - alpha)).astype(np.uint8)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def load_image(source: ImageSource) -> np.ndarray:
    """Load an image from a path, raw bytes or array as a BGR uint8 array.

    Raises ImageError if the data cannot be decoded as an image.
    """
    if isinstance(source, np.ndarray):
        img = np.clip(source, 0, 255).astype(np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:  # BGRA -> composite on white
            alpha = img[:, :, 3:4].astype(np.float32) / 255.0
            img = (img[:, :, :3] * alpha + 255.0 * (1 - alpha)).astype(np.uint8)
    else:
        if isinstance(source, (str, Path)):
            try:
                source = Path(source).read_bytes()
            except OSError as exc:
                raise ImageError(f"Could not read file: {source}") from exc
        img = _decode(bytes(source))

    h, w = img.shape[:2]
    if max(h, w) > MAX_SIDE:  # shrink huge images (keeps aspect ratio)
        s = MAX_SIDE / max(h, w)
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return img


# ---------------------------------------------------------------- helper operations
def normalize_background(gray: np.ndarray) -> np.ndarray:
    """Divide by the estimated paper brightness, so shadows/uneven light disappear.

    A large max-filter (dilation) "paints over" the thin dark strokes and leaves
    the paper brightness; dividing by it makes the paper evenly white (255).
    """
    k = max(15, min(gray.shape) // 8) | 1  # odd kernel, much wider than a pen stroke
    background = cv2.dilate(gray, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    background = cv2.blur(background, (k, k))
    return cv2.divide(gray, background, scale=255)


def _line_tilt(binary: np.ndarray, horizontal: bool) -> float | None:
    """Tilt (degrees, at most 10) of long straight lines, found with a Hough transform.

    Returns None when there are no long straight lines (the usual case).
    """
    length = binary.shape[1] if horizontal else binary.shape[0]
    segs = cv2.HoughLinesP(binary, 1, np.pi / 360, threshold=max(20, length // 4),
                           minLineLength=max(20, length // 3), maxLineGap=4)
    if segs is None:
        return None
    x1, y1, x2, y2 = np.asarray(segs).reshape(-1, 4).T.astype(float)
    angle = np.degrees(np.arctan2(y2 - y1, x2 - x1))  # image coordinates (y points down)
    tilt = (angle + 90) % 180 - 90 if horizontal else angle % 180 - 90
    tilt = tilt[np.abs(tilt) <= 10]
    return float(np.median(tilt)) if tilt.size else None


def _straight_pieces(binary: np.ndarray, tilt: float, horizontal: bool, min_len: int) -> list:
    """Find pieces that are straight for >= `min_len` pixels along the lines' direction.

    The image is rotated so the lines become exactly horizontal/vertical, a
    morphological "opening" with a long thin kernel keeps only straight runs,
    and the result is rotated back. Returns a list of
    (mask, touched_edges, thickness) with touched_edges = (left, top, right, bottom).
    """
    h, w = binary.shape
    pad = int(0.18 * max(h, w)) + 2  # room so a rotation of up to 10 degrees cuts nothing off
    big = cv2.copyMakeBorder(binary, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
    M = cv2.getRotationMatrix2D((big.shape[1] / 2, big.shape[0] / 2), tilt, 1.0)
    rotated = cv2.warpAffine(big, M, big.shape[::-1], flags=cv2.INTER_NEAREST)
    kernel = (min_len, 1) if horizontal else (1, min_len)
    straight = cv2.morphologyEx(rotated, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kernel))
    straight = cv2.warpAffine(straight, cv2.invertAffineTransform(M), big.shape[::-1], flags=cv2.INTER_NEAREST)
    straight = straight[pad : pad + h, pad : pad + w]

    margin = 2 + int(0.02 * max(h, w))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(straight, connectivity=8)
    pieces = []
    for i in range(1, n):
        x, y, bw, bh, area = (int(v) for v in stats[i])
        edges = (x <= margin, y <= margin, x + bw >= w - margin, y + bh >= h - margin)
        pieces.append((labels == i, edges, area / max(bw, bh)))
    return pieces


def remove_lines(binary: np.ndarray) -> np.ndarray:
    """Remove ruled-paper lines, form lines and scanner borders (also when slightly tilted).

    * A straight line running from one side of the image to the OPPOSITE side
      (left-right or top-bottom) is printed, not handwritten -> removed.
    * If there are at least two such parallel lines (ruled paper), short pieces
      of the same kind cut off at the image corners are removed as well.
    A handwritten underline does not run edge to edge, so it is kept.
    """
    h, w = binary.shape
    lines = np.zeros_like(binary)
    for horizontal in (True, False):
        tilt = _line_tilt(binary, horizontal)
        if tilt is None:
            continue
        size = w if horizontal else h
        full = [
            (mask, thick)
            for mask, (left, top, right, bottom), thick in _straight_pieces(binary, tilt, horizontal, max(25, size // 3))
            if (left and right if horizontal else top and bottom)
        ]
        for mask, _ in full:
            lines[mask] = 255
        if len(full) >= 2:  # clearly ruled paper: also remove the cut-off corner pieces
            max_thick = max(thick for _, thick in full) + 1
            for mask, edges, thick in _straight_pieces(binary, tilt, horizontal, max(15, size // 12)):
                if sum(edges) >= 2 and thick <= max_thick:
                    lines[mask] = 255
    return cv2.bitwise_and(binary, cv2.bitwise_not(cv2.dilate(lines, np.ones((5, 5), np.uint8))))


def remove_specks(binary: np.ndarray) -> np.ndarray:
    """Drop tiny isolated blobs (dust, paper grain, JPEG noise)."""
    _, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= max(4, int(SPECK_FRACTION * binary.size))
    keep[0] = False  # label 0 is the background
    return np.where(keep[labels], 255, 0).astype(np.uint8)


def crop_to_ink(binary: np.ndarray, trim: float = 0.2) -> np.ndarray:
    """Crop to the ink, ignoring the outermost `trim` percent of ink pixels on each side."""
    ys, xs = np.nonzero(binary)
    y0, y1 = np.percentile(ys, [trim, 100 - trim]).astype(int)
    x0, x1 = np.percentile(xs, [trim, 100 - trim]).astype(int)
    return binary[y0 : y1 + 1, x0 : x1 + 1]


def resize_and_pad(img: np.ndarray, size: int = IMG_SIZE) -> np.ndarray:
    """Resize so the longer side equals `size` (aspect kept), then centre-pad."""
    h, w = img.shape[:2]
    scale = size / max(h, w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size), dtype=resized.dtype)  # black background
    top, left = (size - new_h) // 2, (size - new_w) // 2
    canvas[top : top + new_h, left : left + new_w] = resized
    return canvas


# ------------------------------------------------------------------------ pipeline
def preprocess_steps(source: ImageSource) -> "OrderedDict[str, np.ndarray]":
    """Run the pipeline and return every intermediate step (for the UI).

    Keys (in order): original (RGB), gray, normalized, blurred, threshold,
    inverted, cleaned, cropped, resized. `resized` is the model input: float32,
    128x128, values in [0, 1]; all others are uint8 images.
    """
    original = load_image(source)
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    if gray.std() < 2:  # a flat image has nothing to threshold
        raise ImageError("No signature found - the image looks blank.")
    if np.median(gray) < 128:  # light ink on a dark background -> flip
        gray = cv2.bitwise_not(gray)

    normalized = normalize_background(gray)
    blurred = cv2.GaussianBlur(normalized, (5, 5), 0)
    # Otsu picks the threshold automatically: dark ink -> 0, paper -> 255.
    _, threshold = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inverted = cv2.bitwise_not(threshold)  # ink is now white on black

    ink = inverted > 0
    if ink.all() or not ink.any() or blurred[~ink].mean() - blurred[ink].mean() < MIN_CONTRAST:
        raise ImageError("No signature found - the image looks blank.")

    cleaned = remove_specks(remove_lines(inverted))
    ink_fraction = np.count_nonzero(cleaned) / cleaned.size
    if ink_fraction < MIN_INK_FRACTION:
        raise ImageError("No signature found - the image looks blank.")
    if ink_fraction > MAX_INK_FRACTION:
        raise ImageError("This does not look like a signature on light paper.")

    cropped = crop_to_ink(cleaned)
    resized = resize_and_pad(cropped).astype(np.float32) / 255.0

    return OrderedDict(
        original=cv2.cvtColor(original, cv2.COLOR_BGR2RGB),
        gray=gray,
        normalized=normalized,
        blurred=blurred,
        threshold=threshold,
        inverted=inverted,
        cleaned=cleaned,
        cropped=cropped,
        resized=resized,
    )


def preprocess(source: ImageSource) -> np.ndarray:
    """Return the model-ready image: float32, shape (128, 128), values in [0, 1]."""
    return preprocess_steps(source)["resized"]
