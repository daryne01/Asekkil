# Asekkil — how small can a Tifinagh reader get?

*Working name: "asekkil" means "letter" in Tamazight.*

An interactive, in-browser study of handwritten Amazigh character recognition. It follows on from my
MSc Data Science dissertation at UWE Bristol (**Enhancing Handwritten Character Recognition for Berber
Scripts Using Deep Learning Techniques**). The original thesis code stays unchanged at
**[daryne01/OCR-using-Deep-Learning](https://github.com/daryne01/OCR-using-Deep-Learning)**.

The question: **how much accuracy do you give up as the model gets smaller and faster, and which letters fail first?**

![Demo: a letter carved on the stone, then held-out samples of the most-confused pairs](docs/demo.gif)

## Quick start (Windows CMD)

```bat
git clone https://github.com/daryne01/Asekkil.git
cd Asekkil\web
python -m http.server 8000
```

Open http://localhost:8000. The trained Tifinagh models are already in `web/models`, so nothing needs installing to try the page.
On macOS/Linux, use the same commands with `/` instead of `\`.

## How to use the page

1. **Write on the stone.** Draw one Tifinagh letter on the slab with a mouse, finger or pen.
   The five readers (MLP, LeNet-5, VGG-like CNN, small ResNet, Capsule Network) each give their best guess, how sure they are,
   and their next two guesses, live in your browser.
2. **Pick a letter from the frieze.** Each tile loads real handwriting from the held-out test set. Tiles with a red dot are
   the letters the readers confuse most. For samples, each reader shows ✓ right or ✗ wrong.
3. **See what a reader costs.** Hover the chart (or open **Table view**) for accuracy, size and speed per model.
4. **See what fools them.** The look-alike pairs show the most common errors, with real examples of both letters.

## Live page

Once GitHub Pages is switched on, the page is at **https://daryne01.github.io/Asekkil/**.
One-time setup: repo **Settings → Pages → Build and deployment → Source: GitHub Actions**.
After that, every push that changes `web/` redeploys it automatically (`.github/workflows/pages.yml`).

## What's in the page

1. **The stone.** Strokes are rendered as engraved grooves; the models read a clean 28×28 copy (shown beside the slab).
2. **Five readers.** Every model runs in the browser through ONNX Runtime Web, with no server.
3. **What a reader costs.** Test accuracy (mean ± SD over seeds) against parameter count, with size and CPU time per letter.
4. **The letters that fool every reader.** The most-confused pairs, with real test examples, and why they are hard.

## Results: Tifinagh (Berber-MNIST)

25,654 images (86 exact duplicates removed), 33 classes, stratified 70/15/15 split.
All models are scored on the same held-out test set of 3,849 images.

| Model | Test accuracy (mean ± SD) | Seeds × epochs | Parameters | ONNX size | CPU per character |
|---|---|---|---|---|---|
| MLP | 93.72% ± 0.43 | 5 × 15 | 110,881 | 434 KB | 0.009 ms |
| LeNet-5 | 97.42% ± 0.31 | 5 × 15 | 63,661 | 251 KB | 0.05 ms |
| VGG-like CNN | 98.59% ± 0.18 | 5 × 15 | 876,545 | 3.3 MB | 0.60 ms |
| ResNet (small) | 98.62% ± 0.17 | 5 × 15 | 482,145 | 1.8 MB | 0.41 ms |
| Capsule Network | 97.90% ± 0.05 | 3 × 8 | 3,101,952 | 11.8 MB | 3.3 ms |

CPU time is single-thread ONNX Runtime on the training machine. The Capsule Network had a shorter
training budget than the others, so its row is not a like-for-like comparison.

Most confused pairs (test errors pooled over all models): ⵣ/ⵥ (82), ⴰ/ⵔ (37), ⴻ/ⵓ (21), ⴹ/ⵟ (17).
In standard Tifinagh, ⴰ and ⵔ differ mainly by size, which an isolated-character classifier
cannot see once each image is scaled to fill the frame.

**Data notes**
- Class order comes from the dataset's own `csv2png.ipynb`.
- In the Latin version, the letters with diacritics (Č, Ḍ, Ṣ, Ṭ, Ẓ…) are the same base handwriting
  as C, D, S, T, Z with a mark added. A random split therefore puts near-copies in both training and
  test, and any Latin results need a grouped split. Latin training is not done yet.

## How the results are verified

| Check | How | Result (Tifinagh) |
|---|---|---|
| Exported models = trained models | `scripts/verify.py` re-scores every ONNX file on the 3,849 test images and compares with the training log | All 5 identical |
| Browser = Python | The page's **Check the readers** button runs 99 held-out samples through the browser and compares with a Python reference (`web/data/selftest_tifinagh.json`) | 99 / 99 for all 5 models |
| Labels are the right letters | `docs/class_check_tifinagh.html`: each label next to 8 real samples, for a Tifinagh reader to confirm | All 33 rows match |

```bash
python scripts/verify.py --csv "path/to/Tifinagh-version.csv" --script tifinagh
```

The page reports the **mean** over training seeds. The page itself runs the **best** seed of each model,
so its per-model accuracy on the test set is slightly higher (e.g. VGG-like 98.86% vs 98.59% mean).

## What changed from the thesis code

| | Thesis notebooks | This repo |
|---|---|---|
| Framework | TensorFlow/Keras | PyTorch, exported to ONNX for the browser |
| Evaluation | single run, 80/20 split, test set also used for validation | 70/15/15 stratified split, **fixed held-out test set**, several seeds, best-validation checkpoint |
| Preprocessing | resize to 28×28 | crop to ink, pad square, resize to 28×28 (mirrored exactly in the browser) |
| Capsule Network | failed to train (~3%, i.e. chance level for 33 classes) | re-implemented with dynamic routing and margin loss |
| "ViT" model | was EfficientNetB0, not a Vision Transformer | not included yet |
| End-to-end OCR | stock Tesseract | roadmap: segmentation + these models |

## Retrain the models

```bash
pip install -r requirements.txt

# Train every model over 5 seeds straight from the Berber-MNIST CSV (as used for the results above)
python scripts/train.py --csv "path/to/Tifinagh-version.csv" --script tifinagh --label Tifinagh --seeds 5 --epochs 15 --models mlp,lenet5,vgg_small,resnet_small
python scripts/train.py --csv "path/to/Tifinagh-version.csv" --script tifinagh --label Tifinagh --models capsnet --seeds 3 --epochs 8

# Or from a folder of class sub-folders
python scripts/train.py --data "path/to/imgT" --script tifinagh --label Tifinagh

# Held-out samples for the "Try a sample" buttons (train.py also writes these)
python scripts/export_samples.py --csv "path/to/Tifinagh-version.csv" --script tifinagh
```

With `--data`, an optional `--labels` JSON maps each class folder name to the character shown on the page.

`scripts/make_fake_data.py` generates a synthetic dataset **for pipeline testing only**. Never report numbers from it.

## Layout

```
src/asekkil/data.py     loading, quality filter, glyph normalisation, stratified split
src/asekkil/models.py   MLP, LeNet-5, VGG-like CNN, small ResNet, CapsNet
scripts/train.py        multi-seed training, ONNX export, metrics -> web/data/results_<script>.json
scripts/export_samples.py  held-out test samples -> web/data/samples_<script>.json
scripts/verify.py       re-score exported models, browser reference, class-order sheet
docs/demo.gif           the recording at the top of this README
web/                    static page (index.html, app.js, style.css) + exported models
ROADMAP.md              what comes next
```

## Data

Trained on Berber-MNIST (Amazigh Language and Culture Research Centre, Bejaia, Algeria; derived from EMNIST).
The dataset is not included here. Its licence is not stated in the copy used, so check before redistributing
images or trained weights.
