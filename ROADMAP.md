# Roadmap

## Phase 1: Interactive study (in progress)
- [x] Multi-seed training pipeline with a fixed held-out test set
- [x] ONNX export, all models running in the browser
- [x] Draw pad, accuracy-against-size chart, look-alike letters
- [ ] Train on real Berber-MNIST (Tifinagh + Latin Amazigh)
- [ ] Class-folder → Tifinagh character mapping (`labels_tifinagh.json`)
- [ ] Saliency view: what each model looks at for a confused pair
- [ ] Short written commentary between sections (the "paper" part)
- [ ] Publish: GitHub Pages or Hugging Face Space; models on the Hugging Face Hub

## Phase 2: Handwriting learning game
Trace or write a letter and the model scores it. Aimed at learners, including diaspora children.
Reuses the same in-browser models and preprocessing.
- [ ] Game design (levels, feedback, letter order)
- [ ] Prototype

## Open ideas (not scheduled)
- Full-word OCR: segment a photographed word into letters and recognise each with these models (replaces the Tesseract step from the thesis)
- Camera mode for signs and printed text (needs new training data)
- Opt-in handwriting donation to grow an open dataset (needs consent flow and licence)
- Reusable template: lightweight OCR for other low-resource scripts
- Revisit EfficientNetB0 and add a real Vision Transformer for comparison
