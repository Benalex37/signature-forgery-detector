"""Download REAL signature datasets and convert them to the project's layout.

    python data/prepare_real_data.py cedar           # CEDAR -> data/raw/  (+ 6 demo images in data/demo/)
    python data/prepare_real_data.py bhsig-bengali   # BHSig260-Bengali (partial) -> data/bhsig_bengali/

Output layout:  <out>/<writer_id>/genuine/*.png  and  <out>/<writer_id>/forged/*.png

Where the files come from
-------------------------
The official CEDAR page (cedar.buffalo.edu) serves an expired TLS certificate,
so by default both archives are fetched from a public Hugging Face re-upload
(SignatureDetectionGroups/signature-verification-data). That is a third-party
copy, so:
  * the SHA-256 checksum is pinned: the download must be byte-identical to the
    archive that was inspected when this script was written;
  * file names are checked against the official CEDAR release
    (full_org/original_<writer>_<n>.png, full_forg/forgeries_<writer>_<n>.png,
    55 writers x 24 genuine + 24 forged = 2640 images).
If you have the official archive, extract it and pass --folder path/to/signatures.

Both datasets are free for research use. Please cite them:
  CEDAR:  M. K. Kalera, S. Srihari, A. Xu, "Offline signature verification and
          identification using distance statistics", IJPRAI 18(7), 2004.
  BHSig260: S. Pal, A. Alaei, U. Pal, M. Blumenstein, "Performance of an off-line
          signature verification method based on texture features on a large
          Indic-script signature dataset", DAS 2016.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import re
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Callable, Dict, Iterator, Tuple

from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MIRROR = "https://huggingface.co/datasets/SignatureDetectionGroups/signature-verification-data/resolve/main/"

DATASETS: Dict[str, dict] = {
    "cedar": {
        "file": "cedardataset.zip",
        "sha256": "fb8e5c65bc9ba3a173d80a595d5903764f313b59cdd0ca2076d17831318d4dcf",
        # e.g. signatures/full_org/original_12_3.png  -> writer 12, genuine, #3
        "pattern": re.compile(r"(?:^|/)full_(org|forg)/(?:original|forgeries)_(\d+)_(\d+)\.png$", re.I),
        "genuine_tag": "org",
        "out": HERE / "raw",
    },
    "bhsig-bengali": {
        "file": "BHSig260-Bengali.zip",
        "sha256": "511c5a093933b74130a5b9bdffaca32f53f8d5e5214d6ff435e12ea7fa258c9f",
        # e.g. .../12/B-S-12-G-03.tif  -> writer 12, genuine, #3   (F = forged)
        "pattern": re.compile(r"(?:^|/)B-S-(?:\d+)-(G|F)-(\d+)\.tif$", re.I),
        "genuine_tag": "g",
        "out": HERE / "bhsig_bengali",
    },
}

Entry = Tuple[str, Callable[[], bytes]]  # (path inside archive, function returning the bytes)


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, sha256: str) -> Path:
    """Download `url` to `dest` (skipped if already there) and verify its checksum."""
    if dest.exists() and sha256_of(dest) == sha256:
        print(f"Using existing {dest.name} (checksum OK)")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    print(f"Downloading {url}")
    with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
        total, done, shown = int(r.headers.get("Content-Length", 0)), 0, -1
        while chunk := r.read(1 << 20):
            f.write(chunk)
            done += len(chunk)
            if total and (pct := done * 10 // total) != shown:
                shown = pct
                print(f"  {done / 1e6:6.1f} / {total / 1e6:.1f} MB")
    if sha256_of(part) != sha256:
        part.unlink()
        sys.exit("Checksum mismatch: the downloaded file is not the expected archive. Nothing was written.")
    part.replace(dest)
    return dest


def zip_entries(path: Path) -> Iterator[Entry]:
    zf = zipfile.ZipFile(path)
    for name in zf.namelist():
        yield name, (lambda n=name: zf.read(n))


def folder_entries(folder: Path) -> Iterator[Entry]:
    for p in sorted(folder.rglob("*")):
        if p.is_file():
            yield p.relative_to(folder).as_posix(), p.read_bytes


def writer_of(name: str, dataset: str) -> int:
    """Writer number from an archive path (CEDAR: in the file name; BHSig: the folder)."""
    if dataset == "cedar":
        return int(re.search(r"_(\d+)_\d+\.png$", name).group(1))
    return int(re.search(r"B-S-(\d+)-", name, re.I).group(1))


def convert(entries: Iterator[Entry], dataset: str, out: Path) -> Dict[int, Dict[str, int]]:
    """Copy matching images into out/<writer>/<genuine|forged>/ as PNG. Returns counts."""
    spec = DATASETS[dataset]
    counts: Dict[int, Dict[str, int]] = {}
    for name, read in entries:
        m = spec["pattern"].search(name)
        if not m:
            continue  # Readme.txt, Thumbs.db, ... are skipped
        tag, idx = m.group(1).lower(), int(m.group(m.lastindex))
        kind = "genuine" if tag == spec["genuine_tag"] else "forged"
        writer = writer_of(name, dataset)
        try:  # decode to be sure it is a real image (the archive is untrusted data)
            img = Image.open(io.BytesIO(read()))
            img.load()
        except Exception as exc:  # noqa: BLE001 - report and skip any broken file
            print(f"  skipped unreadable file {name}: {exc}")
            continue
        target = out / f"{writer:03d}" / kind / f"{kind}_{idx:02d}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        img.convert("L").save(target)
        counts.setdefault(writer, {"genuine": 0, "forged": 0})[kind] += 1
    return counts


def write_demo(out: Path, demo_dir: Path) -> None:
    """6 demo images from 2 TEST-split writers (never seen during training)."""
    sys.path.insert(0, str(ROOT))
    from src.pairs import SEED, list_writers, split_writers

    demo_dir.mkdir(parents=True, exist_ok=True)
    test_writers = split_writers(list_writers(out), SEED)["test"][:2]
    for tag, w in zip("AB", test_writers):
        shutil.copy(w / "genuine" / "genuine_01.png", demo_dir / f"demo_{tag}_reference.png")
        shutil.copy(w / "genuine" / "genuine_02.png", demo_dir / f"demo_{tag}_genuine.png")
        shutil.copy(w / "forged" / "forged_01.png", demo_dir / f"demo_{tag}_forged.png")
    print(f"Wrote 6 demo images (writers {[w.name for w in test_writers]}) to {demo_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", choices=sorted(DATASETS))
    parser.add_argument("--zip", type=Path, help="use this local archive instead of downloading")
    parser.add_argument("--folder", type=Path, help="use an already-extracted folder instead")
    parser.add_argument("--out", type=Path, help="output folder (default depends on dataset)")
    args = parser.parse_args()
    spec = DATASETS[args.dataset]
    out = args.out or spec["out"]

    # Refuse to mix datasets: the output must be empty or hold only writer folders.
    if out.exists() and any(not p.name.isdigit() for p in out.iterdir()):
        sys.exit(f"{out} contains other files/folders. Move them away first so datasets do not get mixed.")

    if args.folder:
        entries = folder_entries(args.folder)
    else:
        archive = args.zip or download(MIRROR + spec["file"], HERE / "downloads" / spec["file"], spec["sha256"])
        entries = zip_entries(archive)

    counts = convert(entries, args.dataset, out)
    n_gen = sum(c["genuine"] for c in counts.values())
    n_forg = sum(c["forged"] for c in counts.values())
    print(f"{args.dataset}: {len(counts)} writers, {n_gen} genuine + {n_forg} forged images -> {out}")
    if args.dataset == "cedar":
        if (len(counts), n_gen, n_forg) != (55, 1320, 1320):
            print("WARNING: expected 55 writers x 24 + 24 images (official CEDAR). Check the source.")
        write_demo(out, HERE / "demo")


if __name__ == "__main__":
    main()
