"""Data loading for Berber-MNIST style datasets (one sub-folder per class).

The same glyph normalisation is mirrored in web/app.js so that what a person
draws in the browser looks like what the models saw in training.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split

SIZE = 28
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".gif", ".tif", ".tiff")


def normalise_glyph(arr: np.ndarray, size: int = SIZE, margin: float = 0.15) -> np.ndarray | None:
    """Grey array in [0,1] -> ink=1/background=0, cropped to the ink, padded square, resized.

    Returns None for near-blank images (same std > 0.05 rule as the original thesis code).
    """
    arr = arr.astype(np.float32)
    # Polarity: background is whatever dominates the border.
    border = np.concatenate([arr[0], arr[-1], arr[:, 0], arr[:, -1]])
    if border.mean() > 0.5:
        arr = 1.0 - arr
    if arr.std() <= 0.05:
        return None
    mask = arr > 0.2
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    crop = arr[ys.min(): ys.max() + 1, xs.min(): xs.max() + 1]
    h, w = crop.shape
    side = int(max(h, w) * (1 + 2 * margin)) + 1
    canvas = np.zeros((side, side), np.float32)
    y0, x0 = (side - h) // 2, (side - w) // 2
    canvas[y0: y0 + h, x0: x0 + w] = crop
    img = Image.fromarray((canvas * 255).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    return np.asarray(img, np.float32) / 255.0


@dataclass
class Dataset:
    X: np.ndarray          # (N, 1, 28, 28) float32
    y: np.ndarray          # (N,) int64
    classes: list[str]     # class folder names, index = label
    skipped: int
    duplicates: int = 0


def load_folder(root: str) -> Dataset:
    classes = sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    if not classes:
        raise SystemExit(f"No class sub-folders found in {root}")
    X, y, skipped = [], [], 0
    for idx, cls in enumerate(classes):
        folder = os.path.join(root, cls)
        for fn in sorted(os.listdir(folder)):
            if not fn.lower().endswith(IMG_EXT):
                continue
            try:
                with Image.open(os.path.join(folder, fn)) as im:
                    arr = np.asarray(im.convert("L"), np.float32) / 255.0
            except Exception:
                skipped += 1
                continue
            g = normalise_glyph(arr)
            if g is None:
                skipped += 1
                continue
            X.append(g[None])
            y.append(idx)
    return Dataset(np.stack(X), np.asarray(y, np.int64), classes, skipped)


# Class order of the Berber-MNIST CSVs, from the dataset's own csv2png.ipynb.
TIFINAGH_CLASSES = ["ⴰ", "ⴱ", "ⵛ", "ⴷ", "ⴹ", "ⵄ", "ⴼ", "ⴳ", "ⵖ", "ⴳⵯ", "ⵀ", "ⵃ", "ⵊ", "ⴽ", "ⴽⵯ", "ⵍ", "ⵎ", "ⵏ",
                    "ⵇ", "ⵔ", "ⵕ", "ⵙ", "ⵚ", "ⵜ", "ⵟ", "ⵡ", "ⵅ", "ⵢ", "ⵣ", "ⵥ", "ⴻ", "ⵉ", "ⵓ"]
LATIN_CLASSES = ["A", "Ԑ", "B", "C", "Č", "D", "Ḍ", "E", "F", "G", "Ǧ", "H", "Ḥ", "I", "J", "K", "L", "M", "N", "Q",
                 "Γ", "R", "Ṛ", "S", "Ṣ", "T", "Ṭ", "TT", "U", "W", "X", "Y", "Z", "Ẓ"]


def load_csv(path: str, classes: list[str]) -> Dataset:
    """Berber-MNIST CSV: one row per image, label first, then 784 pixel values (0-255)."""
    raw = np.loadtxt(path, delimiter=",", dtype=np.int32)
    # Drop exact duplicate images so the same picture can't land in both train and test.
    _, keep = np.unique(raw[:, 1:], axis=0, return_index=True)
    dupes = len(raw) - len(keep)
    raw = raw[np.sort(keep)]
    labels, pix = raw[:, 0], raw[:, 1:].reshape(-1, 28, 28).astype(np.float32) / 255.0
    used = sorted(set(labels.tolist()))
    remap = {old: new for new, old in enumerate(used)}
    X, y, skipped = [], [], 0
    for lab, img in zip(labels, pix):
        g = normalise_glyph(img)
        if g is None:
            skipped += 1
            continue
        X.append(g[None])
        y.append(remap[int(lab)])
    return Dataset(np.stack(X), np.asarray(y, np.int64), [classes[i] for i in used], skipped, dupes)


def split(ds: Dataset, val: float = 0.15, test: float = 0.15, seed: int = 0):
    """Stratified train/val/test split. The split seed stays fixed across training seeds,
    so every model and every run is scored on the same held-out test set."""
    idx = np.arange(len(ds.y))
    tr, te = train_test_split(idx, test_size=test, stratify=ds.y, random_state=seed)
    tr, va = train_test_split(tr, test_size=val / (1 - test), stratify=ds.y[tr], random_state=seed)
    return tr, va, te


def load_glyph_map(path: str | None) -> dict[str, str]:
    """Optional class-folder-name -> Tifinagh character mapping (labels.json)."""
    if path and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}
