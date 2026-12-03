/* Asekkil explorer: live in-browser recognition + results. No server, no tracking. */
"use strict";

const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
ort.env.wasm.wasmPaths = window.ORT_WASM_PATH || "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.numThreads = 1; // tiny models; avoids needing cross-origin isolation

let R = null;        // results for the current script
let sessions = [];   // [{model, session}]
let busy = false, pending = false;
let truth = null;    // class index when a sample is shown, else null
let samples = [];

/* ---------- drawing pad ---------- */
const pad = $("pad"), ctx = pad.getContext("2d", { willReadFrequently: true });
function resetPad() { ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, pad.width, pad.height); }
resetPad();
ctx.lineCap = ctx.lineJoin = "round"; ctx.lineWidth = 16; ctx.strokeStyle = "#000";
let drawing = false;
const pos = (e) => { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) * pad.width / r.width, (e.clientY - r.top) * pad.height / r.height]; };
pad.addEventListener("pointerdown", (e) => { if (truth != null) { resetPad(); setTruth(null); } drawing = true; pad.setPointerCapture(e.pointerId); const [x, y] = pos(e); ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + .1, y); ctx.stroke(); schedule(); });
pad.addEventListener("pointermove", (e) => { if (!drawing) return; const [x, y] = pos(e); ctx.lineTo(x, y); ctx.stroke(); schedule(); });
["pointerup", "pointercancel", "pointerleave"].forEach((t) => pad.addEventListener(t, () => { drawing = false; }));
$("clear").addEventListener("click", () => { setTruth(null); resetPad(); $("seen").getContext("2d").clearRect(0, 0, 56, 56); renderPreds(null); });

/* Mirror of asekkil.data.normalise_glyph: ink=1, crop to ink, pad square (15% margin), resize to 28x28. */
function toInput() {
  const { data, width: W, height: H } = ctx.getImageData(0, 0, pad.width, pad.height);
  const ink = new Float32Array(W * H);
  let x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (let i = 0; i < W * H; i++) {
    const v = 1 - data[i * 4] / 255; ink[i] = v;
    if (v > 0.2) { const x = i % W, y = (i / W) | 0; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  }
  if (x1 < 0) return null;
  const w = x1 - x0 + 1, h = y1 - y0 + 1, side = Math.floor(Math.max(w, h) * 1.3) + 1;
  const sq = document.createElement("canvas"); sq.width = sq.height = side;
  const sc = sq.getContext("2d"); sc.fillStyle = "#000"; sc.fillRect(0, 0, side, side);
  const crop = sc.createImageData(w, h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = Math.round(ink[(y + y0) * W + x + x0] * 255), o = (y * w + x) * 4;
    crop.data[o] = crop.data[o + 1] = crop.data[o + 2] = v; crop.data[o + 3] = 255;
  }
  sc.putImageData(crop, ((side - w) / 2) | 0, ((side - h) / 2) | 0);
  const small = document.createElement("canvas"); small.width = small.height = 28;
  const s2 = small.getContext("2d", { willReadFrequently: true }); s2.imageSmoothingEnabled = true; s2.imageSmoothingQuality = "high";
  s2.drawImage(sq, 0, 0, 28, 28);
  const px = s2.getImageData(0, 0, 28, 28).data, x = new Float32Array(784);
  for (let i = 0; i < 784; i++) x[i] = px[i * 4] / 255;
  const seen = $("seen").getContext("2d"); seen.imageSmoothingEnabled = false; seen.drawImage(small, 0, 0, 56, 56);
  return x;
}

function schedule() { if (busy) { pending = true; return; } requestAnimationFrame(predict); }
async function predict() {
  const x = toInput(); if (!x || !sessions.length) return;
  busy = true;
  const t = new ort.Tensor("float32", x, [1, 1, 28, 28]), out = [];
  for (const { model, session } of sessions) {
    const t0 = performance.now();
    const s = Array.from((await session.run({ x: t })).scores.data);
    out.push({ model, probs: model.key === "capsnet" ? normalise(s) : softmax(s), ms: performance.now() - t0 });
  }
  renderPreds(out);
  busy = false; if (pending) { pending = false; schedule(); }
}
const softmax = (a) => { const m = Math.max(...a), e = a.map((v) => Math.exp(v - m)), s = e.reduce((p, c) => p + c, 0); return e.map((v) => v / s); };
const normalise = (a) => { const s = a.reduce((p, c) => p + c, 0) || 1; return a.map((v) => v / s); };

function renderPreds(out) {
  const box = $("preds"); box.replaceChildren();
  const models = R.models.filter((m) => m.onnx);
  for (const m of models) {
    const r = out && out.find((o) => o.model.key === m.key);
    const card = el("div", "pred"), h = el("h3", null, m.name);
    const meta = el("span", null, r ? `${r.ms.toFixed(1)} ms` : `${fmtSize(m.onnx_kb)}`);
    if (r && truth != null) {
      const right = r.probs.indexOf(Math.max(...r.probs)) === truth;
      const mark = el("span", right ? "ok" : "no", right ? " ✓" : " ✗"); mark.setAttribute("aria-label", right ? "correct" : "wrong");
      meta.append(mark);
    }
    h.append(meta);
    card.append(h);
    const top = r ? r.probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 3) : [[0, null], [0, null], [0, null]];
    for (const [p, i] of top) {
      const row = el("div", "bar-row");
      row.append(el("span", "g", i == null ? "·" : R.classes[i].glyph));
      const tr = el("div", "track"), f = el("div", "fill"); f.style.width = `${(p * 100).toFixed(1)}%`; tr.append(f);
      row.append(tr, el("span", "v", i == null ? "" : `${(p * 100).toFixed(0)}%`));
      card.append(row);
    }
    box.append(card);
  }
}
function setTruth(c) {
  truth = c; const t = $("truth"); t.replaceChildren();
  if (c != null) t.append(document.createTextNode("Sample of "), el("b", null, R.classes[c].glyph), document.createTextNode(" — real handwriting, never seen in training"));
}

/* Draw a held-out sample onto the pad with a left-to-right wipe, predicting as it appears. */
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
function showSample(c) {
  const set = samples.find((s) => s.class === c); if (!set) return;
  const img = new Image();
  img.onload = () => {
    resetPad(); setTruth(null);
    const m = 30, size = pad.width - 2 * m, t0 = performance.now(), dur = reduceMotion ? 0 : 650;
    ctx.imageSmoothingEnabled = true;
    const step = (now) => {
      const p = dur ? Math.min(1, (now - t0) / dur) : 1;
      resetPad();
      ctx.drawImage(img, 0, 0, 28 * p, 28, m, m, size * p, size);
      if (p >= 1) setTruth(c);  // judge right/wrong only once the whole letter is on the pad
      schedule();
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };
  img.src = set.images[Math.floor(Math.random() * set.images.length)];
}

function renderSamples() {
  const box = $("samples"), pairs = $("pairChips"), all = $("allChips");
  pairs.replaceChildren(); all.replaceChildren();
  if (!samples.length) { box.hidden = true; return; }
  const chip = (c) => { const b = el("button", "chip", R.classes[c].glyph); b.type = "button";
    b.setAttribute("aria-label", `Show a handwritten sample of ${R.classes[c].glyph}`); b.addEventListener("click", () => showSample(c)); return b; };
  for (const p of R.lookalikes.slice(0, 4)) { const g = el("span", "pairgroup"); g.append(chip(p.a), chip(p.b)); pairs.append(g); }
  R.classes.forEach((_, c) => all.append(chip(c)));
  box.hidden = false;
}

const fmtSize = (kb) => (kb >= 1024 ? `${(kb / 1024).toFixed(1)} MB` : `${Math.round(kb)} KB`);
const pct = (v) => `${(v * 100).toFixed(1)}%`;

/* ---------- accuracy vs size chart (single series, direct-labelled, log x) ---------- */
function renderChart() {
  const ms = R.models.filter((m) => m.acc_mean != null), svg = $("chart");
  svg.replaceChildren();
  const W = svg.clientWidth || 800, H = 340, m = { l: 56, r: 110, t: 16, b: 44 };
  svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const NS = "http://www.w3.org/2000/svg", mk = (t, a, txt) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; return e; };
  const xs = ms.map((d) => Math.log10(d.params)), lo = Math.floor(Math.min(...xs)), hi = Math.ceil(Math.max(...xs));
  const lowest = Math.min(...ms.map((d) => d.acc_mean - d.acc_std));
  const step = [0.01, 0.02, 0.05, 0.1, 0.2].find((s) => (1 - lowest) / s <= 6) || 0.25;
  const ymin = Math.max(0, Math.floor((lowest - step / 2) / step) * step), ymax = 1;
  const X = (p) => m.l + (Math.log10(p) - lo) / (hi - lo || 1) * (W - m.l - m.r);
  const Y = (a) => H - m.b - (a - ymin) / (ymax - ymin) * (H - m.t - m.b);
  const g = mk("g", { class: "grid" }), ax = mk("g", { class: "axis" });
  for (let a = ymin; a <= ymax + 1e-9; a += step) {
    g.append(mk("line", { x1: m.l, x2: W - m.r, y1: Y(a), y2: Y(a) }));
    ax.append(mk("text", { x: m.l - 8, y: Y(a) + 4, "text-anchor": "end" }, `${Math.round(a * 100)}%`));
  }
  for (let e = lo; e <= hi; e++) ax.append(mk("text", { x: X(10 ** e), y: H - m.b + 18, "text-anchor": "middle" }, e >= 6 ? `${10 ** (e - 6)}M` : `${10 ** (e - 3)}k`));
  ax.append(mk("text", { x: (m.l + W - m.r) / 2, y: H - 6, "text-anchor": "middle" }, "Parameters (log scale)"));
  svg.append(g, ax);
  const tip = $("tip"), labelY = new Map();
  [...ms].sort((a, b) => Y(a.acc_mean) - Y(b.acc_mean)).forEach((d, i, arr) => {
    let y = Y(d.acc_mean) + 4;
    const prev = i && arr[i - 1];
    if (prev && Math.abs(X(prev.params) - X(d.params)) < 120 && y - labelY.get(prev) < 15) y = labelY.get(prev) + 15;
    labelY.set(d, y);
  });
  for (const d of ms) {
    const cx = X(d.params), cy = Y(d.acc_mean);
    if (d.acc_std > 0) svg.append(mk("line", { class: "err", x1: cx, x2: cx, y1: Y(Math.min(1, d.acc_mean + d.acc_std)), y2: Y(d.acc_mean - d.acc_std) }));
    const hit = mk("circle", { class: "hit", cx, cy, r: 16, tabindex: 0 });
    const show = () => {
      tip.replaceChildren(el("strong", null, pct(d.acc_mean)), el("span", "s", ` ± ${pct(d.acc_std)}`), el("br"),
        el("span", null, d.name), el("br"),
        el("span", "s", `${d.params.toLocaleString()} params · ${fmtSize(d.onnx_kb)} · ${d.cpu_ms} ms/char CPU`));
      tip.hidden = false; tip.style.left = `${Math.min(cx + 14, W - 230)}px`; tip.style.top = `${cy - 10}px`;
    };
    hit.addEventListener("pointerenter", show); hit.addEventListener("focus", show);
    ["pointerleave", "blur"].forEach((t) => hit.addEventListener(t, () => { tip.hidden = true; }));
    svg.append(hit, mk("circle", { class: "dot", cx, cy, r: 6 }), mk("text", { class: "lbl", y: labelY.get(d), ...(ms.some((o) => o !== d && X(o.params) > cx && X(o.params) - cx < 110) ? { x: cx - 12, "text-anchor": "end" } : { x: cx + 12 }) }, d.name));
  }
  const failed = R.models.filter((d) => d.acc_mean == null).map((d) => d.name);
  $("costNote").textContent = `Mean test accuracy across training seeds (bars: ±1 standard deviation), all scored on the same held-out test set of ${R.split.test.toLocaleString()} images. Seeds and epochs per model are in the table.` + (failed.length ? ` Did not train: ${failed.join(", ")}.` : "");
  const t = $("table"); t.replaceChildren();
  const hr = el("tr"); ["Model", "Test accuracy", "± SD", "Seeds × epochs", "Parameters", "Size", "CPU ms/char", "Train s/run"].forEach((h) => hr.append(el("th", null, h))); t.append(hr);
  for (const d of R.models) {
    const tr = el("tr"), ok = d.acc_mean != null;
    [d.name, ok ? pct(d.acc_mean) : "failed", ok ? pct(d.acc_std) : "", `${d.seeds ?? R.seeds} × ${d.epochs ?? R.epochs}`, ok ? d.params.toLocaleString() : "", ok ? fmtSize(d.onnx_kb) : "", ok ? d.cpu_ms : "", ok ? d.train_seconds_mean.toFixed(0) : ""].forEach((v) => tr.append(el("td", null, v)));
    t.append(tr);
  }
}

function renderPairs() {
  const box = $("pairs"); box.replaceChildren();
  if (!R.lookalikes.length) { box.append(el("p", "note", "No confusions on the test set.")); return; }
  for (const p of R.lookalikes) {
    const card = el("div", "pair"), head = el("div", "head");
    head.append(el("b", null, R.classes[p.a].glyph), document.createTextNode("↔"), el("b", null, R.classes[p.b].glyph), el("span", null, `${p.errors} errors`));
    card.append(head);
    for (const ex of [p.examples_a, p.examples_b]) {
      const row = el("div", "row");
      ex.forEach((src) => { const im = el("img"); im.src = src; im.alt = ""; row.append(im); });
      card.append(row);
    }
    box.append(card);
  }
}

/* ---------- loading ---------- */
// Models ship as .onnx, or as base64 inside .json for hosts that don't serve .onnx files.
async function modelBytes(path) {
  const res = await fetch(path);
  if (!path.endsWith(".json")) return new Uint8Array(await res.arrayBuffer());
  const bin = atob((await res.json()).onnx_base64), out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
async function load(script) {
  document.querySelectorAll("#scriptTabs button").forEach((b) => b.setAttribute("aria-pressed", b.dataset.s === script));
  R = await (await fetch(`data/results_${script}.json`)).json();
  sessions = [];
  try { samples = await (await fetch(`data/samples_${script}.json`)).json(); } catch { samples = []; }
  setTruth(null); renderChart(); renderPairs(); renderPreds(null); renderSamples();
  $("method").textContent = `${R.n_images.toLocaleString()} images (${R.n_duplicates ?? 0} exact duplicates and ${R.n_skipped} near-blank images removed); stratified split ${R.split.train}/${R.split.val}/${R.split.test} train/validation/test; best-validation checkpoint per run. Class order from the dataset's csv2png notebook.`;
  for (const m of R.models.filter((d) => d.onnx)) {
    sessions.push({ model: m, session: await ort.InferenceSession.create(await modelBytes(m.onnx), { executionProviders: ["wasm"] }) });
  }
  schedule();
}

(async () => {
  const scripts = await (await fetch("data/scripts.json")).json();
  const tabs = $("scriptTabs");
  for (const s of scripts) {
    const b = el("button", null, s.label); b.type = "button"; b.dataset.s = s.id;
    b.addEventListener("click", () => load(s.id)); tabs.append(b);
  }
  if (scripts.length < 2) tabs.hidden = true;
  const want = new URLSearchParams(location.search).get("script");
  await load(scripts.some((s) => s.id === want) ? want : scripts[0].id);
})().catch((e) => { $("preds").replaceChildren(el("p", "note", `Could not load: ${e.message}`)); });
