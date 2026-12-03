"""Export a few held-out test images per class for the page's "try a sample" buttons.

Uses the same loading, de-duplication and split as train.py, so the samples were never seen in training.

    python scripts/export_samples.py --csv path/to/Tifinagh-version.csv --script tifinagh
"""
import argparse
import base64
import io
import json
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from asekkil.data import LATIN_CLASSES, TIFINAGH_CLASSES, load_csv, load_folder, split  # noqa: E402


def png_ink(arr):
    """28x28 ink=1 array -> PNG with black ink on white (what the drawing pad uses)."""
    im = Image.fromarray((255 - arr * 255).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def export(ds, te, script, out, per_class=3, seed=0):
    rng = np.random.default_rng(seed)
    samples = []
    for c, glyph in enumerate(ds.classes):
        ids = np.where(ds.y[te] == c)[0]
        pick = rng.choice(ids, min(per_class, len(ids)), replace=False)
        samples.append({"class": c, "glyph": glyph, "images": [png_ink(ds.X[te[k], 0]) for k in pick]})
    os.makedirs(os.path.join(out, "data"), exist_ok=True)
    path = os.path.join(out, "data", f"samples_{script}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv")
    ap.add_argument("--data")
    ap.add_argument("--script", default="tifinagh")
    ap.add_argument("--out", default="web")
    a = ap.parse_args()
    ds = load_csv(a.csv, LATIN_CLASSES if a.script == "latin" else TIFINAGH_CLASSES) if a.csv else load_folder(a.data)
    _, _, te = split(ds)
    export(ds, te, a.script, a.out)


if __name__ == "__main__":
    main()
