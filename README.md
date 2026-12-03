# Asekkil — how small can a Tifinagh reader get?

*Working name: "asekkil" means "letter" in Tamazight.*

An interactive, in-browser study of handwritten Amazigh character recognition. It follows on from my
MSc Data Science dissertation at UWE Bristol (**Enhancing Handwritten Character Recognition for Berber
Scripts Using Deep Learning Techniques**). The original thesis code stays unchanged at
**[daryne01/OCR-using-Deep-Learning](https://github.com/daryne01/OCR-using-Deep-Learning)**.

The question: **how much accuracy do you give up as the model gets smaller and faster, and which letters fail first?**

## What's in the page

1. **Write a letter.** Draw a Tifinagh (or Latin Amazigh) character and watch five networks predict it live.
   All models run in the browser through ONNX Runtime Web, with no server.
2. **Accuracy against size.** Test accuracy (mean ± SD over several seeds) plotted against parameter
   count, with model size and CPU latency per character.
3. **Look-alike letters.** The class pairs the models confuse most, with real test examples.

## What changed from the thesis code

| | Thesis notebooks | This repo |
|---|---|---|
| Framework | TensorFlow/Keras | PyTorch, exported to ONNX for the browser |
| Evaluation | single run, 80/20 split, test set also used for validation | 70/15/15 stratified split, **fixed held-out test set**, several seeds, best-validation checkpoint |
| Preprocessing | resize to 28×28 | crop to ink, pad square, resize to 28×28 (mirrored exactly in the browser) |
| Capsule Network | failed to train (~3%, i.e. chance level for 33 classes) | re-implemented with dynamic routing and margin loss |
| "ViT" model | was EfficientNetB0, not a Vision Transformer | not included yet |
| End-to-end OCR | stock Tesseract | roadmap: segmentation + these models |

## Run it

```bash
pip install -r requirements.txt

# Train every model over 5 seeds and write the web assets
python scripts/train.py --data "path/to/MNIST-BERBER/Tifinagh-version/imgT" --script tifinagh --label Tifinagh --labels labels_tifinagh.json --seeds 5 --epochs 15
python scripts/train.py --data "path/to/MNIST-BERBER/Latin-version/imgL" --script latin --label "Latin Amazigh" --seeds 5 --epochs 15

# View the page locally
cd web && python -m http.server 8000
# open http://localhost:8000
```

`labels_tifinagh.json` (optional) maps each class folder name to the character shown on the page,
for example `{"ya": "ⴰ"}`. Without it, the page shows folder names.

`scripts/make_fake_data.py` generates a synthetic dataset **for pipeline testing only**. Never report numbers from it.

## Layout

```
src/asekkil/data.py     loading, quality filter, glyph normalisation, stratified split
src/asekkil/models.py   MLP, LeNet-5, VGG-like CNN, small ResNet, CapsNet
scripts/train.py        multi-seed training, ONNX export, metrics -> web/data/results_<script>.json
web/                    static page (index.html, app.js, style.css) + exported models
ROADMAP.md              what comes next
```

## Data

Trained on Berber-MNIST. Check the dataset's licence before redistributing images or trained weights.
