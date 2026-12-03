"""Generate a small synthetic glyph dataset for smoke-testing the pipeline.
NOT real handwriting - never report results from it."""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

out = sys.argv[1] if len(sys.argv) > 1 else "fake_data"
n_classes, per_class = int(os.environ.get("FAKE_CLASSES", 33)), int(os.environ.get("FAKE_PER", 60))
rng = np.random.default_rng(0)
for c in range(n_classes):
    shape = np.random.default_rng(c).random((4, 2)) * 40 + 12  # fixed stroke skeleton per class
    os.makedirs(os.path.join(out, f"class_{c:02d}"), exist_ok=True)
    for k in range(per_class):
        im = Image.new("L", (64, 64), 255)
        d = ImageDraw.Draw(im)
        pts = [tuple(p + rng.normal(0, 2.5, 2)) for p in shape]
        d.line(pts, fill=0, width=int(rng.integers(3, 6)))
        im.save(os.path.join(out, f"class_{c:02d}", f"{k}.png"))
print("wrote", out)
