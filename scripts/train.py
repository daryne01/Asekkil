"""Train every architecture over several seeds on one fixed held-out test set,
export the best run of each to ONNX for the browser, and write web/data/results.json.

Usage (from the repo root):
    python scripts/train.py --data path/to/imgT --script tifinagh --seeds 5 --epochs 15
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from asekkil.data import LATIN_CLASSES, TIFINAGH_CLASSES, load_csv, load_folder, load_glyph_map, split  # noqa: E402
from asekkil.models import REGISTRY, margin_loss  # noqa: E402

torch.set_num_threads(max(1, os.cpu_count() or 1))


def augment(x: torch.Tensor) -> torch.Tensor:
    """Small random affine, same ranges as the thesis (rotation 10 deg, shift/shear/zoom 0.1).
    Rotation stays small on purpose: some Tifinagh letters differ only by orientation."""
    b = x.shape[0]
    ang = (torch.rand(b) * 2 - 1) * math.radians(10)
    sc = 1 + (torch.rand(b) * 2 - 1) * 0.1
    sh = (torch.rand(b) * 2 - 1) * 0.1
    tx, ty = [(torch.rand(b) * 2 - 1) * 0.2 for _ in range(2)]  # 0.1 of width in [-1,1] coords
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin + sh, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")


def evaluate(model, X, y, bs=128):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            preds.append(model(X[i:i + bs]).argmax(1))
    p = torch.cat(preds)
    return (p == y).float().mean().item(), p.numpy()


def train_one(key, n_classes, Xtr, ytr, Xva, yva, epochs, seed, bs=64):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = REGISTRY[key][1](n_classes)
    if key == "capsnet":
        bs = 128  # routing is the bottleneck; bigger batches are much faster per epoch on CPU
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    is_caps = key == "capsnet"
    best, best_state, t0 = -1.0, None, time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr))
        for i in range(0, len(Xtr), bs):
            idx = perm[i:i + bs]
            xb, yb = augment(Xtr[idx]), ytr[idx]
            out = model(xb)
            loss = margin_loss(out, yb) if is_caps else F.cross_entropy(out, yb)
            if not torch.isfinite(loss):
                raise RuntimeError(f"{key} seed {seed}: non-finite loss at epoch {ep}")
            opt.zero_grad()
            loss.backward()
            opt.step()
        acc, _ = evaluate(model, Xva, yva)
        if acc > best:
            best, best_state = acc, {k: v.clone() for k, v in model.state_dict().items()}
        print(f"  {key} seed {seed} epoch {ep + 1}/{epochs}  val {acc:.4f}", flush=True)
    model.load_state_dict(best_state)
    return model, time.time() - t0, best


def export_onnx(model, path):
    model.eval()
    torch.onnx.export(model, torch.zeros(1, 1, 28, 28), path, input_names=["x"], output_names=["scores"],
                      dynamic_axes={"x": {0: "b"}, "scores": {0: "b"}}, opset_version=17, dynamo=False)


def cpu_latency_ms(path, runs=200):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    x = np.random.rand(1, 1, 28, 28).astype(np.float32)
    for _ in range(20):
        sess.run(None, {"x": x})
    t = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {"x": x})
    return (time.perf_counter() - t) / runs * 1000


def png_b64(arr):
    im = Image.fromarray((255 - arr * 255).astype(np.uint8))  # dark ink on light paper for display
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="folder with one sub-folder per class")
    ap.add_argument("--csv", help="Berber-MNIST CSV file (label, 784 pixels)")
    ap.add_argument("--override", default="", help="per-model seeds/epochs, e.g. 'capsnet:3:8'")
    ap.add_argument("--script", default="tifinagh", help="name used for output files, e.g. tifinagh / latin")
    ap.add_argument("--label", default=None, help="tab label on the page, e.g. 'Tifinagh'")
    ap.add_argument("--labels", default=None, help="optional JSON: class folder name -> display character")
    ap.add_argument("--models", default=",".join(REGISTRY), help="comma-separated subset")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--out", default="web")
    args = ap.parse_args()

    if args.csv:
        ds = load_csv(args.csv, LATIN_CLASSES if args.script == "latin" else TIFINAGH_CLASSES)
    elif args.data:
        ds = load_folder(args.data)
    else:
        raise SystemExit("give --data or --csv")
    over = {o.split(":")[0]: (int(o.split(":")[1]), int(o.split(":")[2])) for o in args.override.split(",") if o}
    glyphs = load_glyph_map(args.labels)
    tr, va, te = split(ds)
    T = lambda a: torch.from_numpy(a)
    Xtr, ytr, Xva, yva, Xte, yte = T(ds.X[tr]), T(ds.y[tr]), T(ds.X[va]), T(ds.y[va]), T(ds.X[te]), T(ds.y[te])
    n = len(ds.classes)
    print(f"{len(ds.y)} images, {n} classes, {ds.skipped} skipped, {ds.duplicates} duplicates removed | train {len(tr)} val {len(va)} test {len(te)}")

    model_dir = os.path.join(args.out, "models", args.script)
    os.makedirs(model_dir, exist_ok=True)
    results = {"script": args.script, "n_images": int(len(ds.y)), "n_skipped": ds.skipped, "n_duplicates": ds.duplicates,
               "split": {"train": len(tr), "val": len(va), "test": len(te)}, "seeds": args.seeds,
               "epochs": args.epochs,
               "classes": [{"id": c, "glyph": glyphs.get(c, c)} for c in ds.classes], "models": [],
               "lookalikes": []}

    prev_path = os.path.join(args.out, "data", f"results_{args.script}.json")
    keys = args.models.split(",")
    if os.path.exists(prev_path):  # keep earlier results for models not retrained in this run
        prev = json.load(open(prev_path, encoding="utf-8"))
        if prev.get("split") == results["split"]:
            results["models"] = [m for m in prev["models"] if m["key"] not in keys]

    for key in keys:
        name = REGISTRY[key][0]
        runs, best = [], None
        n_seeds, n_epochs = over.get(key, (args.seeds, args.epochs))
        for s in range(n_seeds):
            try:
                model, secs, _ = train_one(key, n, Xtr, ytr, Xva, yva, n_epochs, seed=s)
            except RuntimeError as e:
                print("  FAILED:", e)
                runs.append({"seed": s, "failed": str(e)})
                continue
            acc, preds = evaluate(model, Xte, yte)
            runs.append({"seed": s, "test_acc": acc, "train_seconds": secs})
            if best is None or acc > best[0]:
                best = (acc, model, preds)
        ok = [r for r in runs if "test_acc" in r]
        entry = {"key": key, "name": name, "runs": runs, "seeds": n_seeds, "epochs": n_epochs}
        if ok:
            accs = np.array([r["test_acc"] for r in ok])
            onnx_path = os.path.join(model_dir, f"{key}.onnx")
            export_onnx(best[1], onnx_path)
            cm = np.zeros((n, n), int)
            for t, p in zip(ds.y[te], best[2]):
                cm[t, p] += 1
            entry.update({
                "acc_mean": float(accs.mean()), "acc_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
                "params": int(sum(p.numel() for p in best[1].parameters())),
                "onnx_kb": round(os.path.getsize(onnx_path) / 1024, 1),
                "cpu_ms": round(cpu_latency_ms(onnx_path), 3),
                "train_seconds_mean": float(np.mean([r["train_seconds"] for r in ok])),
                "onnx": f"models/{args.script}/{key}.onnx",
                "confusion": cm.tolist(),
            })
        results["models"].append(entry)
        order = list(REGISTRY)
        results["models"].sort(key=lambda m: order.index(m["key"]))
        print(f"{name}: {entry.get('acc_mean', 'failed')}", flush=True)
        save(results, args)  # partial results survive an interruption

    # Look-alike pairs: most confused class pairs, pooled over all working models.
    pooled = sum(np.array(m["confusion"]) for m in results["models"] if "confusion" in m)
    pairs = []
    if not isinstance(pooled, int):
        sym = pooled + pooled.T
        np.fill_diagonal(sym, 0)
        for i, j in zip(*np.triu_indices(n, 1)):
            if sym[i, j] > 0:
                pairs.append((int(sym[i, j]), int(i), int(j)))
        pairs.sort(reverse=True)
    rng = np.random.default_rng(0)
    looks = []
    def ex(c):
        ids = np.where(ds.y[te] == c)[0]
        return [png_b64(ds.X[te[k], 0]) for k in rng.choice(ids, min(3, len(ids)), replace=False)]

    for cnt, i, j in pairs[:8]:
        looks.append({"a": i, "b": j, "errors": cnt, "examples_a": ex(i), "examples_b": ex(j)})
    results["lookalikes"] = looks

    save(results, args)
    from export_samples import export
    export(ds, te, args.script, args.out)


def save(results, args):
    os.makedirs(os.path.join(args.out, "data"), exist_ok=True)
    with open(os.path.join(args.out, "data", f"results_{args.script}.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False)
    print("wrote", os.path.join(args.out, "data", f"results_{args.script}.json"))

    # Register the script for the page's tabs.
    idx_path = os.path.join(args.out, "data", "scripts.json")
    scripts = json.load(open(idx_path, encoding="utf-8")) if os.path.exists(idx_path) else []
    if not any(s["id"] == args.script for s in scripts):
        scripts.append({"id": args.script, "label": args.label or args.script.capitalize()})
    with open(idx_path, "w", encoding="utf-8") as f:
        json.dump(scripts, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
