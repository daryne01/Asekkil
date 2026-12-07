"""Independent checks that the published models read correctly.

1. Re-scores every exported ONNX model on the held-out test set and compares with results_<script>.json.
2. Builds the browser self-test reference: each sample image is pushed through the same steps the page uses
   (drawn onto a 280x280 white canvas with a 34px margin, then normalised), and every model's top guess is saved.
   Compare these with the page's answers when changing the browser code (see docs/selftest_<script>.json).
3. Writes a contact sheet (label glyph next to real samples) so a Tifinagh reader can confirm the class order by eye.

    python scripts/verify.py --csv path/to/Tifinagh-version.csv --script tifinagh
"""
import argparse
import base64
import io
import json
import os
import sys

import numpy as np
import onnxruntime as ort
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from asekkil.data import LATIN_CLASSES, TIFINAGH_CLASSES, load_csv, normalise_glyph, split  # noqa: E402


def scores(sess, X):
    out = sess.run(None, {"x": X.astype(np.float32)})[0]
    return out


def png(arr):
    buf = io.BytesIO()
    Image.fromarray((255 - arr * 255).astype(np.uint8)).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def page_pipeline(png_data_url):
    """What the page does with a sample: 28px image -> 212px into a 280px white canvas -> normalise."""
    raw = base64.b64decode(png_data_url.split(",", 1)[1])
    im = Image.open(io.BytesIO(raw)).convert("L").resize((212, 212), Image.BILINEAR)
    canvas = Image.new("L", (280, 280), 255)
    canvas.paste(im, (34, 34))
    return normalise_glyph(np.asarray(canvas, np.float32) / 255.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--script", default="tifinagh")
    ap.add_argument("--web", default="web")
    a = ap.parse_args()
    classes = LATIN_CLASSES if a.script == "latin" else TIFINAGH_CLASSES
    R = json.load(open(os.path.join(a.web, "data", f"results_{a.script}.json"), encoding="utf-8"))
    S = json.load(open(os.path.join(a.web, "data", f"samples_{a.script}.json"), encoding="utf-8"))

    ds = load_csv(a.csv, classes)
    _, _, te = split(ds)
    Xte, yte = ds.X[te], ds.y[te]
    print(f"1. Re-scoring exported models on {len(te)} held-out test images")
    ok_all = True
    sessions = {}
    for m in R["models"]:
        if "onnx" not in m:
            continue
        sess = ort.InferenceSession(os.path.join(a.web, m["onnx"]), providers=["CPUExecutionProvider"])
        sessions[m["key"]] = sess
        right = int((np.concatenate([scores(sess, Xte[i:i + 256]).argmax(1) for i in range(0, len(Xte), 256)]) == yte).sum())
        acc = right / len(yte)
        best_seed = max(r["test_acc"] for r in m["runs"] if "test_acc" in r)
        same = round(best_seed * len(yte)) == right  # same number of correct test images
        ok_all &= same
        print(f"   {m['name']:16} exported model {acc:.4%}  | best training run {best_seed:.4%}  {'MATCH' if same else 'DIFFERENT'}"
              f"  | reported mean {m['acc_mean']:.2%} over {len(m['runs'])} seeds")

    print(f"2. Browser self-test reference on {sum(len(s['images']) for s in S)} held-out samples")
    ref = []
    for s in S:
        for k, url in enumerate(s["images"]):
            x = page_pipeline(url)[None, None]
            ref.append({"class": s["class"], "image": k,
                        "expected": {key: int(scores(sess, x).argmax(1)[0]) for key, sess in sessions.items()}})
    for key in sessions:
        right = sum(r["expected"][key] == r["class"] for r in ref)
        print(f"   {key:14} {right}/{len(ref)} correct through the page's pipeline")
    os.makedirs("docs", exist_ok=True)
    with open(os.path.join("docs", f"selftest_{a.script}.json"), "w", encoding="utf-8") as f:
        json.dump(ref, f)

    print("3. Contact sheet for checking the class order by eye")
    rng = np.random.default_rng(0)
    rows = []
    for c, glyph in enumerate(ds.classes):
        ids = rng.choice(np.where(ds.y == c)[0], 8, replace=False)
        imgs = "".join(f'<img src="{png(ds.X[k, 0])}" alt="">' for k in ids)
        rows.append(f'<tr><td class="g">{glyph}</td><td>{c}</td><td>{imgs}</td></tr>')
    html = ("<!DOCTYPE html><meta charset='utf-8'><title>Class order check</title>"
            "<style>body{font:15px system-ui;margin:24px}td{padding:4px 10px;border-bottom:1px solid #ddd}"
            ".g{font:36px 'Noto Sans Tifinagh','Ebrima',sans-serif}img{width:44px;height:44px;margin-right:4px;image-rendering:pixelated}</style>"
            "<h1>Does every row show the letter on its left?</h1>"
            "<p>Label order comes from the dataset's csv2png.ipynb. Samples are random training images. "
            "If any row's handwriting is a different letter from its label, the page shows that letter wrongly.</p>"
            "<table>" + "".join(rows) + "</table>")
    out = os.path.join("docs", f"class_check_{a.script}.html")
    os.makedirs("docs", exist_ok=True)
    open(out, "w", encoding="utf-8").write(html)
    print("   wrote", out)
    print("ALL EXPORTED MODELS MATCH" if ok_all else "SOME MODELS DIFFER - investigate")


if __name__ == "__main__":
    main()
