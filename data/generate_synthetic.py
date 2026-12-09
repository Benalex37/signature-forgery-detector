"""Generate a SYNTHETIC signature dataset (for experiments; the real data is CEDAR).

For each fake "writer" we invent a personal signature *template* (a few pen
strokes made of smooth curves). Then we draw:

* genuine signatures  - the template with small natural variation
                        (size, slant, stroke width, wobble, point jitter);
* forgeries           - an imitation of the same shape with visible mistakes
                        in proportion, rhythm (spacing) and strokes
                        (shaky tremor, uniform pen pressure, wrong thickness).

Output layout (same as the real datasets)::

    data/synthetic/<writer_id>/genuine/*.png
    data/synthetic/<writer_id>/forged/*.png

Train/evaluate on it with e.g.  python -m src.train --data data/synthetic

Usage::

    python data/generate_synthetic.py            # 100 writers x (20 + 20)
    python data/generate_synthetic.py --writers 10 --per-class 10

IMPORTANT: this data is artificial. Results on it are for demonstration only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

CANVAS_W, CANVAS_H = 400, 200  # size of each generated image (pixels)
Stroke = np.ndarray  # (N, 2) array of (x, y) points in the unit square


def catmull_rom(points: np.ndarray, samples_per_segment: int = 12) -> np.ndarray:
    """Turn a few control points into a smooth curve (Catmull-Rom spline)."""
    padded = np.vstack([points[0], points, points[-1]])
    t = np.linspace(0, 1, samples_per_segment, endpoint=False)[:, None]
    pieces = []
    for i in range(1, len(padded) - 2):
        p0, p1, p2, p3 = padded[i - 1], padded[i], padded[i + 1], padded[i + 2]
        pieces.append(
            0.5
            * (
                2 * p1
                + (-p0 + p2) * t
                + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t**2
                + (-p0 + 3 * p1 - 3 * p2 + p3) * t**3
            )
        )
    pieces.append(points[-1][None])
    return np.vstack(pieces)


def make_template(rng: np.random.Generator) -> dict:
    """Invent one writer's personal signature: strokes + usual pen width."""
    # Main stroke: left-to-right zig-zag, like the letters of a name.
    n = int(rng.integers(12, 18))
    xs = np.sort(rng.uniform(0.04, 0.96, n))
    xs += rng.normal(0, 0.02, n)
    ys = 0.5 + np.where(np.arange(n) % 2 == 0, -1, 1) * rng.uniform(0.08, 0.42, n)
    main = np.stack([xs, ys], axis=1)

    # Underline flourish.
    ux = np.sort(rng.uniform(0.05, 0.95, 4))
    uy = 0.88 + rng.normal(0, 0.04, 4)
    underline = np.stack([ux, uy], axis=1)

    # A short "cross" stroke (like crossing a t) at a writer-specific place.
    cx = rng.uniform(0.25, 0.75)
    cy = rng.uniform(0.1, 0.3)
    cross = np.array([[cx - 0.08, cy], [cx, cy + rng.normal(0, 0.02)], [cx + 0.09, cy - 0.02]])

    # "var" = how consistent this writer is: some people vary a lot between signatures.
    return {"strokes": [main, underline, cross], "pen": float(rng.uniform(2.0, 3.6)),
            "var": float(rng.uniform(0.7, 1.7))}


def render(template: dict, rng: np.random.Generator, forged: bool) -> np.ndarray:
    """Draw one signature image (uint8 grayscale, dark ink on light paper)."""
    strokes = [s.copy() for s in template["strokes"]]

    var = template["var"]  # this writer's natural inconsistency
    # Forger skill: e=1 is a sloppy forgery, e near 0 is a skilled one that is
    # almost as close to the template as a genuine signature.
    e = rng.uniform(0.2, 1.0) if forged else 0.0

    # --- point jitter: forgers copy the outline less precisely -------------
    sigma = 0.010 * var + 0.020 * e
    strokes = [s + rng.normal(0, sigma, s.shape) for s in strokes]

    if forged:
        # Rhythm error: letters are spaced unevenly along the x axis.
        amp, freq, phase = rng.uniform(0.03, 0.07) * e, rng.uniform(2, 5), rng.uniform(0, 6.28)
        for s in strokes:
            s[:, 0] += amp * np.sin(freq * s[:, 0] * np.pi + phase)
        # Proportion error: one part of the name is too tall / too short.
        centre, factor = rng.uniform(0.2, 0.8), rng.choice([rng.uniform(0.6, 0.8), rng.uniform(1.25, 1.5)])
        factor = 1 + (factor - 1) * e
        for s in strokes:
            near = np.abs(s[:, 0] - centre) < 0.2
            s[near, 1] = 0.5 + (s[near, 1] - 0.5) * factor

    # --- global variation (size, slant, position) ---------------------------
    scale = rng.uniform(0.82, 1.05)
    aspect = rng.uniform(0.92, 1.08) * (1 + (rng.uniform(0.85, 1.18) - 1) * e)
    slant = rng.normal(0, 0.06 * var) + rng.normal(0, 0.12 * e)  # shear
    margin_x, margin_y = 25, 20
    w = (CANVAS_W - 2 * margin_x) * scale * aspect
    h = (CANVAS_H - 2 * margin_y) * scale
    off_x = (CANVAS_W - w) / 2 + rng.normal(0, 8)
    off_y = (CANVAS_H - h) / 2 + rng.normal(0, 5)

    img = np.full((CANVAS_H, CANVAS_W), 255, np.uint8)
    pen = template["pen"]
    pen *= 1 + rng.uniform(-0.3, 0.4) * e if forged else rng.uniform(0.9, 1.1)
    ink = int(rng.integers(15, 70))

    for s in strokes:
        curve = catmull_rom(np.clip(s, -0.2, 1.2))
        x = off_x + curve[:, 0] * w + slant * (0.5 - curve[:, 1]) * h
        y = off_y + curve[:, 1] * h
        n = len(x)

        # Wobble: small smooth sideways displacement of the pen path.
        t = np.arange(n)
        wob_amp = 0.8 + 1.0 * e
        wobble = wob_amp * np.sin(2 * np.pi * t / rng.uniform(25, 60) + rng.uniform(0, 6.28))
        if forged:  # nervous tremor: extra high-frequency shake
            wobble += rng.normal(0, 0.9 * e, n)
        y = y + wobble

        # Stroke width: genuine pen pressure varies smoothly; a forger draws
        # slowly with an almost constant (but wrong) width.
        if forged:  # careful (skilled) forgers also vary the pressure a bit
            width = pen * (1 + 0.25 * (1 - e) * np.sin(2 * np.pi * t / n * rng.uniform(1, 3)))
        else:
            width = pen * (1 + 0.25 * np.sin(2 * np.pi * t / n * rng.uniform(1, 3) + rng.uniform(0, 6.28)))
        for i in range(n - 1):
            p1 = (int(round(x[i])), int(round(y[i])))
            p2 = (int(round(x[i + 1])), int(round(y[i + 1])))
            cv2.line(img, p1, p2, ink, max(1, int(round(width[i]))), cv2.LINE_AA)

    # Paper texture: a little blur + noise, like a scanned page.
    img = cv2.GaussianBlur(img, (0, 0), 0.6)
    noise = rng.normal(0, 3, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def write_writer(folder: Path, template: dict, rng: np.random.Generator, per_class: int) -> None:
    """Write `per_class` genuine and `per_class` forged images for one writer."""
    for kind, forged in (("genuine", False), ("forged", True)):
        out = folder / kind
        out.mkdir(parents=True, exist_ok=True)
        for k in range(per_class):
            cv2.imwrite(str(out / f"{kind}_{k:02d}.png"), render(template, rng, forged))


def write_demo(demo_dir: Path, seed: int) -> None:
    """Write 6 demo images from 2 extra writers that are NOT in the dataset."""
    demo_dir.mkdir(parents=True, exist_ok=True)
    for tag, wid in (("A", 900), ("B", 901)):
        rng = np.random.default_rng(seed + wid)
        template = make_template(rng)
        cv2.imwrite(str(demo_dir / f"demo_{tag}_reference.png"), render(template, rng, False))
        cv2.imwrite(str(demo_dir / f"demo_{tag}_genuine.png"), render(template, rng, False))
        cv2.imwrite(str(demo_dir / f"demo_{tag}_forged.png"), render(template, rng, True))


def main() -> None:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=here / "synthetic")
    parser.add_argument("--demo-out", type=Path, default=here / "demo_synthetic")
    parser.add_argument("--writers", type=int, default=100)
    parser.add_argument("--per-class", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    for wid in range(1, args.writers + 1):
        rng = np.random.default_rng(args.seed + wid)  # one reproducible stream per writer
        template = make_template(rng)
        write_writer(args.out / f"{wid:03d}", template, rng, args.per_class)
    write_demo(args.demo_out, args.seed)
    print(f"Wrote {args.writers} writers x {2 * args.per_class} images to {args.out}")
    print(f"Wrote 6 demo images to {args.demo_out}")


if __name__ == "__main__":
    main()
