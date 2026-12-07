/* Asekkil: five readers of Tifinagh, running in the browser. No server, no tracking. */
"use strict";
{
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
ort.env.wasm.wasmPaths = window.ORT_WASM_PATH || "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
ort.env.wasm.numThreads = 1; // tiny models; avoids needing cross-origin isolation

let R = null, sessions = [], samples = [], truth = null, busy = false, pending = false;
const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
const pct = (v) => `${(v * 100).toFixed(1)}%`;
const fmtSize = (kb) => (kb >= 1024 ? `${(kb / 1024).toFixed(1)} MB` : `${Math.round(kb)} KB`);
const fmtParams = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(1)}M` : `${Math.round(n / 1e3)}k`);

/* ---------- the stone ----------
   ink: hidden 280x280 canvas, black strokes on white. This is what the models read.
   slab: visible 560x560 canvas, a stone texture with the ink rendered as an engraved groove. */
const ink = document.createElement("canvas"); ink.width = ink.height = 280;
const ictx = ink.getContext("2d", { willReadFrequently: true });
const slab = $("slab"), sctx = slab.getContext("2d");
const mask = document.createElement("canvas"); mask.width = mask.height = 280;
const mctx = mask.getContext("2d", { willReadFrequently: true });
let texture = null;

// Resolve a theme colour (they use light-dark(), so read it back through a probe element).
const probe = document.createElement("span"); probe.style.display = "none"; document.body.append(probe);
const cssVar = (n) => { probe.style.color = `var(${n})`; return getComputedStyle(probe).color; };
function hexRGB(c) { const m = c.match(/[\d.]+/g); return m && m.length >= 3 ? m.slice(0, 3).map(Number) : [40, 34, 30]; }

function makeTexture() {
  const t = document.createElement("canvas"); t.width = t.height = 560;
  const c = t.getContext("2d"), [r, g, b] = hexRGB(cssVar("--stone")), [r2, g2, b2] = hexRGB(cssVar("--stone-2"));
  c.fillStyle = `rgb(${r},${g},${b})`; c.fillRect(0, 0, 560, 560);
  let seed = 7; const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  for (let i = 0; i < 34; i++) { // weathering: lighter and darker patches
    const x = rnd() * 560, y = rnd() * 560, rad = 50 + rnd() * 170, gr = c.createRadialGradient(x, y, 0, x, y, rad);
    const dark = rnd() < 0.35, col = dark ? "0,0,0" : `${r2},${g2},${b2}`, a = dark ? 0.08 + rnd() * 0.12 : 0.35 + rnd() * 0.45;
    gr.addColorStop(0, `rgba(${col},${a})`); gr.addColorStop(1, `rgba(${col},0)`);
    c.fillStyle = gr; c.fillRect(0, 0, 560, 560);
  }
  c.lineCap = "round"; // a few hairline fractures
  for (let i = 0; i < 5; i++) {
    let x = rnd() * 560, y = rnd() * 560; c.beginPath(); c.moveTo(x, y);
    for (let k = 0; k < 9; k++) { x += (rnd() - 0.5) * 70; y += (rnd() - 0.3) * 50; c.lineTo(x, y); }
    c.strokeStyle = "rgba(0,0,0,0.22)"; c.lineWidth = 1.2; c.stroke();
  }
  const img = c.getImageData(0, 0, 560, 560), d = img.data;
  for (let i = 0; i < d.length; i += 4) { // grain plus occasional pale mineral flecks
    const n = (rnd() - 0.5) * 30 + (rnd() < 0.004 ? 55 : 0); d[i] += n; d[i + 1] += n; d[i + 2] += n;
  }
  c.putImageData(img, 0, 0);
  return t;
}

function tinted(color, alpha) { // ink as an alpha mask in one colour
  const src = ictx.getImageData(0, 0, 280, 280).data, out = mctx.createImageData(280, 280), [r, g, b] = hexRGB(color);
  for (let i = 0; i < src.length; i += 4) { out.data[i] = r; out.data[i + 1] = g; out.data[i + 2] = b; out.data[i + 3] = Math.min(255, (255 - src[i]) * 1.9) * alpha; } // lift faint sample strokes
  mctx.putImageData(out, 0, 0); return mask;
}
function renderSlab() {
  if (!texture) texture = makeTexture();
  sctx.drawImage(texture, 0, 0);
  sctx.imageSmoothingEnabled = true;
  sctx.drawImage(tinted(cssVar("--lip"), 0.9), 3, 3, 560, 560);     // lit lower edge of the cut
  sctx.drawImage(tinted(cssVar("--groove"), 0.85), 0, 0, 560, 560); // the groove itself
}
function wipe() { ictx.fillStyle = "#fff"; ictx.fillRect(0, 0, 280, 280); renderSlab(); }
const retheme = () => { texture = null; renderSlab(); renderChart(); };
matchMedia("(prefers-color-scheme: dark)").addEventListener("change", retheme);
new MutationObserver(retheme).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });

ictx.lineCap = ictx.lineJoin = "round"; ictx.lineWidth = 16; ictx.strokeStyle = "#000";
let drawing = false;
const pos = (e) => { const r = slab.getBoundingClientRect(); return [(e.clientX - r.left) * 280 / r.width, (e.clientY - r.top) * 280 / r.height]; };
slab.addEventListener("pointerdown", (e) => {
  if (truth != null) { wipe(); setTruth(null); }
  drawing = true; slab.setPointerCapture(e.pointerId); $("hint").style.opacity = 0;
  const [x, y] = pos(e); ictx.beginPath(); ictx.moveTo(x, y); ictx.lineTo(x + .1, y); ictx.stroke(); renderSlab(); schedule();
});
slab.addEventListener("pointermove", (e) => { if (!drawing) return; const [x, y] = pos(e); ictx.lineTo(x, y); ictx.stroke(); renderSlab(); schedule(); });
["pointerup", "pointercancel"].forEach((t) => slab.addEventListener(t, () => { drawing = false; }));
$("clear").addEventListener("click", () => { wipe(); setTruth(null); $("seen").getContext("2d").clearRect(0, 0, 56, 56); $("hint").style.opacity = 1; renderReaders(null); });

/* Mirror of asekkil.data.normalise_glyph: ink=1, crop to ink, pad square (15% margin), resize to 28x28. */
function toInput() {
  const { data } = ictx.getImageData(0, 0, 280, 280), W = 280, inkv = new Float32Array(W * W);
  let x0 = W, y0 = W, x1 = -1, y1 = -1;
  for (let i = 0; i < W * W; i++) {
    const v = 1 - data[i * 4] / 255; inkv[i] = v;
    if (v > 0.2) { const x = i % W, y = (i / W) | 0; if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
  }
  if (x1 < 0) return null;
  const w = x1 - x0 + 1, h = y1 - y0 + 1, side = Math.floor(Math.max(w, h) * 1.3) + 1;
  const sq = document.createElement("canvas"); sq.width = sq.height = side;
  const sc = sq.getContext("2d"); sc.fillStyle = "#000"; sc.fillRect(0, 0, side, side);
  const crop = sc.createImageData(w, h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const v = Math.round(inkv[(y + y0) * W + x + x0] * 255), o = (y * w + x) * 4;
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
    const t0 = performance.now(), s = Array.from((await session.run({ x: t })).scores.data);
    out.push({ model, probs: model.key === "capsnet" ? normalise(s) : softmax(s), ms: performance.now() - t0 });
  }
  renderReaders(out);
  busy = false; if (pending) { pending = false; schedule(); }
}
const softmax = (a) => { const m = Math.max(...a), e = a.map((v) => Math.exp(v - m)), s = e.reduce((p, c) => p + c, 0); return e.map((v) => v / s); };
const normalise = (a) => { const s = a.reduce((p, c) => p + c, 0) || 1; return a.map((v) => v / s); };

/* ---------- the five readers ---------- */
function renderReaders(out) {
  const list = $("readers"); list.replaceChildren();
  const models = R.models.filter((m) => m.onnx);
  for (const m of models) {
    const r = out && out.find((o) => o.model.key === m.key);
    const top = r ? r.probs.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 3) : null;
    const li = el("li", "reader"), big = el("div", "big", top ? R.classes[top[0][1]].glyph : "·"), body = el("div");
    const name = el("div", "name", m.name), meta = el("span", "meta", r ? `${r.ms.toFixed(1)} ms` : `${fmtSize(m.onnx_kb)} · ${pct(m.acc_mean)}`);
    if (r && truth != null) {
      const right = top[0][1] === truth, mk = el("span", right ? "ok" : "no", right ? "  ✓ right" : "  ✗ wrong");
      meta.append(mk);
    }
    name.append(meta);
    const meter = el("div", "meter"), fill = el("i"); fill.style.width = top ? `${(top[0][0] * 100).toFixed(1)}%` : "0%"; meter.append(fill);
    const alts = el("div", "alts");
    if (top) { alts.append(document.createTextNode(`${(top[0][0] * 100).toFixed(0)}% sure · next:`)); top.slice(1).forEach(([p, i]) => { alts.append(el("b", null, R.classes[i].glyph), document.createTextNode(` ${(p * 100).toFixed(0)}% `)); }); }
    else alts.textContent = "Waiting for a letter";
    body.append(name, meter, alts); li.append(big, body); list.append(li);
  }
  renderVerdict(out);
}
function renderVerdict(out) {
  const v = $("verdict"); v.replaceChildren();
  if (!out) { v.textContent = `${R.models.filter((m) => m.onnx).length} readers are waiting.`; return; }
  const votes = new Map();
  for (const o of out) { const i = o.probs.indexOf(Math.max(...o.probs)); votes.set(i, (votes.get(i) || 0) + 1); }
  const [best, n] = [...votes.entries()].sort((a, b) => b[1] - a[1])[0];
  const g = el("span", "g", R.classes[best].glyph);
  if (n === out.length) v.append(document.createTextNode("All readers agree: "), g);
  else v.append(document.createTextNode(`${n} of ${out.length} readers say `), g, document.createTextNode(votes.size > 1 ? `. The rest disagree.` : ""));
  if (truth != null) v.append(document.createTextNode(best === truth ? " Correct." : " The sample was "), ...(best === truth ? [] : [el("span", "g", R.classes[truth].glyph)]));
}

function setTruth(c) {
  truth = c; const t = $("truth"); t.replaceChildren();
  document.querySelectorAll("#frieze button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.c === c)));
  if (c != null) t.append(document.createTextNode("Handwritten "), el("b", null, R.classes[c].glyph), document.createTextNode(" from the test set. The readers never saw it in training."));
}

/* Carve a held-out sample into the stone, left to right, reading as it appears. */
function showSample(c) {
  const set = samples.find((s) => s.class === c); if (!set) return;
  const img = new Image();
  img.onload = () => {
    setTruth(null); $("hint").style.opacity = 0;
    const m = 34, size = 280 - 2 * m, t0 = performance.now(), dur = reduceMotion ? 0 : 700;
    const step = (now) => {
      const p = dur ? Math.min(1, (now - t0) / dur) : 1;
      ictx.fillStyle = "#fff"; ictx.fillRect(0, 0, 280, 280); ictx.imageSmoothingEnabled = true;
      ictx.drawImage(img, 0, 0, 28 * p, 28, m, m, size * p, size);
      renderSlab();
      if (p >= 1) setTruth(c);
      schedule();
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  };
  img.src = set.images[Math.floor(Math.random() * set.images.length)];
}

function renderFrieze() {
  const box = $("frieze"); box.replaceChildren();
  const hot = new Set(R.lookalikes.slice(0, 4).flatMap((p) => [p.a, p.b]));
  R.classes.forEach((cl, c) => {
    const b = el("button", hot.has(c) ? "hot" : null, cl.glyph); b.type = "button"; b.dataset.c = c;
    b.setAttribute("aria-label", `Load a handwritten ${cl.glyph}${hot.has(c) ? ", often confused" : ""}`); b.setAttribute("aria-pressed", "false");
    b.disabled = !samples.length; b.addEventListener("click", () => { showSample(c); $("stage").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" }); });
    box.append(b);
  });
}

/* ---------- what a reader costs: accuracy vs parameters (log x), one series, labels on the marks ---------- */
const chartSvg = $("chart");
function renderChart() {
  if (!R) return;
  const ms = R.models.filter((d) => d.acc_mean != null), svg = chartSvg, W = svg.clientWidth, H = svg.clientHeight;
  if (!W) return;
  const narrow = W < 520, m = { l: 52, r: narrow ? 16 : 130, t: 24, b: 46 }, NS = "http://www.w3.org/2000/svg";
  const mk = (t, a, txt) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); if (txt != null) e.textContent = txt; return e; };
  svg.replaceChildren(); svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
  const lo = Math.floor(Math.min(...ms.map((d) => Math.log10(d.params)))), hi = Math.ceil(Math.max(...ms.map((d) => Math.log10(d.params))));
  const lowest = Math.min(...ms.map((d) => d.acc_mean - d.acc_std));
  const step = [0.01, 0.02, 0.05, 0.1].find((s) => (1 - lowest) / s <= 6) || 0.2;
  const ymin = Math.floor((lowest - step / 2) / step) * step;
  const X = (p) => m.l + (Math.log10(p) - lo) / (hi - lo || 1) * (W - m.l - m.r), Y = (a) => H - m.b - (a - ymin) / (1 - ymin) * (H - m.t - m.b);
  for (let a = ymin; a <= 1 + 1e-9; a += step) {
    svg.append(mk("line", { class: "gl", x1: m.l, x2: W - m.r, y1: Y(a), y2: Y(a) }), mk("text", { class: "ax", x: m.l - 8, y: Y(a) + 4, "text-anchor": "end" }, `${Math.round(a * 100)}%`));
  }
  for (let e = lo; e <= hi; e++) svg.append(mk("text", { class: "ax", x: X(10 ** e), y: H - m.b + 20, "text-anchor": "middle" }, fmtParams(10 ** e)));
  svg.append(mk("text", { class: "ax", x: (m.l + W - m.r) / 2, y: H - 10, "text-anchor": "middle" }, "Parameters (log scale)"));
  const labelY = new Map();
  [...ms].sort((a, b) => Y(a.acc_mean) - Y(b.acc_mean)).forEach((d, i, arr) => {
    let y = Y(d.acc_mean) + 4; const prev = arr[i - 1];
    if (prev && Math.abs(X(prev.params) - X(d.params)) < 140 && y - labelY.get(prev) < 16) y = labelY.get(prev) + 16;
    labelY.set(d, y);
  });
  const tip = $("tip");
  for (const d of ms) {
    const cx = X(d.params), cy = Y(d.acc_mean);
    if (d.acc_std > 0) svg.append(mk("line", { class: "err", x1: cx, x2: cx, y1: Y(Math.min(1, d.acc_mean + d.acc_std)), y2: Y(d.acc_mean - d.acc_std) }));
    const hit = mk("circle", { class: "hit", cx, cy, r: 18, tabindex: 0, "aria-label": `${d.name}: ${pct(d.acc_mean)}` });
    const show = () => {
      tip.replaceChildren(el("strong", null, pct(d.acc_mean)), el("span", "s", ` ± ${pct(d.acc_std)}`), el("br"), el("span", null, d.name), el("br"),
        el("span", "s", `${d.params.toLocaleString()} parameters · ${fmtSize(d.onnx_kb)} · ${d.cpu_ms} ms per letter`));
      tip.hidden = false; tip.style.left = `${Math.max(8, Math.min(cx + 16, W - 250))}px`; tip.style.top = `${Math.max(8, cy - 70)}px`;
    };
    hit.addEventListener("pointerenter", show); hit.addEventListener("focus", show);
    ["pointerleave", "blur"].forEach((t) => hit.addEventListener(t, () => { tip.hidden = true; }));
    svg.append(hit, mk("circle", { class: "dot", cx, cy, r: 7 }));
    if (!narrow) {
      const left = ms.some((o) => o !== d && X(o.params) > cx && X(o.params) - cx < 120);
      svg.append(mk("text", { class: "lbl", y: labelY.get(d), ...(left ? { x: cx - 14, "text-anchor": "end" } : { x: cx + 14 }) }, d.name));
    }
  }
}
new ResizeObserver(renderChart).observe(chartSvg);

function renderCostText() {
  const ms = R.models.filter((d) => d.acc_mean != null), best = [...ms].sort((a, b) => b.acc_mean - a.acc_mean)[0];
  const small = [...ms].sort((a, b) => a.params - b.params).find((d) => best.acc_mean - d.acc_mean < 0.02);
  $("costLede").textContent = small && small !== best
    ? `${small.name} gets ${pct(small.acc_mean)} with ${fmtParams(small.params)} parameters, ${(best.params / small.params).toFixed(0)}× fewer than ${best.name} (${pct(best.acc_mean)}). Mean over training seeds, on the same ${R.split.test.toLocaleString()} held-out test images. Hover a point for size and speed.`
    : `Mean test accuracy over training seeds, on the same ${R.split.test.toLocaleString()} held-out test images.`;
  const t = $("table"); t.replaceChildren();
  const hr = el("tr"); ["Model", "Test accuracy", "± SD", "Seeds × epochs", "Parameters", "Size", "CPU ms/letter"].forEach((h) => hr.append(el("th", null, h))); t.append(hr);
  for (const d of R.models) {
    const tr = el("tr"), ok = d.acc_mean != null;
    [d.name, ok ? pct(d.acc_mean) : "failed", ok ? pct(d.acc_std) : "", `${d.seeds ?? R.seeds} × ${d.epochs ?? R.epochs}`, ok ? d.params.toLocaleString() : "", ok ? fmtSize(d.onnx_kb) : "", ok ? d.cpu_ms : ""].forEach((v) => tr.append(el("td", null, String(v))));
    t.append(tr);
  }
}

function renderPairs() {
  const box = $("pairs"); box.replaceChildren();
  for (const p of R.lookalikes.slice(0, 6)) {
    const card = el("div", "pair"), head = el("div", "head");
    head.append(el("span", null, R.classes[p.a].glyph), el("span", "vs", "vs"), el("span", null, R.classes[p.b].glyph), el("span", "n", `${p.errors} errors`));
    card.append(head);
    [[p.a, p.examples_a], [p.b, p.examples_b]].forEach(([c, ex]) => {
      const row = el("div", "row"); row.append(el("span", null, R.classes[c].glyph));
      ex.forEach((src) => { const im = el("img"); im.src = src; im.alt = `handwritten ${R.classes[c].glyph}`; row.append(im); });
      card.append(row);
    });
    box.append(card);
  }
}

/* ---------- self-test: every held-out sample through the page's own drawing path ---------- */
function loadImage(src) { return new Promise((ok, no) => { const im = new Image(); im.onload = () => ok(im); im.onerror = no; im.src = src; }); }
async function selfTest() {
  const btn = $("selftest"), note = $("checkNote"), table = $("checkTable");
  let ref = [];
  try { ref = await (await fetch(`data/selftest_${R.script}.json`)).json(); } catch { /* reference optional */ }
  btn.disabled = true; setTruth(null);
  const models = sessions.map((s) => s.model), tally = models.map(() => ({ right: 0, agree: 0 }));
  let n = 0, total = samples.reduce((a, s) => a + s.images.length, 0);
  for (const s of samples) {
    for (let k = 0; k < s.images.length; k++) {
      const img = await loadImage(s.images[k]);
      ictx.fillStyle = "#fff"; ictx.fillRect(0, 0, 280, 280); ictx.imageSmoothingEnabled = true;
      ictx.drawImage(img, 34, 34, 212, 212);
      const x = toInput(), t = new ort.Tensor("float32", x, [1, 1, 28, 28]);
      const r = ref.find((e) => e.class === s.class && e.image === k);
      for (let j = 0; j < sessions.length; j++) {
        const sc = Array.from((await sessions[j].session.run({ x: t })).scores.data), top = sc.indexOf(Math.max(...sc));
        if (top === s.class) tally[j].right++;
        if (r && r.expected[models[j].key] === top) tally[j].agree++;
      }
      n++; if (n % 9 === 0) { btn.textContent = `Checking… ${n} / ${total}`; await new Promise(requestAnimationFrame); }
    }
  }
  renderSlab();
  table.replaceChildren();
  const hr = el("tr"); ["Model", "Right here", "Matches Python", "Test-set accuracy"].forEach((h) => hr.append(el("th", null, h))); table.append(hr);
  models.forEach((m, j) => {
    const tr = el("tr");
    [m.name, `${tally[j].right} / ${total}`, ref.length ? `${tally[j].agree} / ${total}` : "no reference", pct(m.acc_mean)].forEach((v) => tr.append(el("td", null, v)));
    table.append(tr);
  });
  table.hidden = false; btn.disabled = false; btn.textContent = "Run again";
  note.textContent = `${total} samples is a small set, so "Right here" can sit a few points either side of the test-set accuracy (${R.split.test.toLocaleString()} images). "Matches Python" should be at or near ${total} / ${total}; small gaps come from the browser and Python resizing images slightly differently.`;
}
$("selftest").addEventListener("click", () => { if (sessions.length && samples.length) selfTest(); });

/* ---------- loading ---------- */
async function modelBytes(path) { // .onnx, or base64 inside .json for hosts that don't serve .onnx
  const res = await fetch(path);
  if (!path.endsWith(".json")) return new Uint8Array(await res.arrayBuffer());
  const bin = atob((await res.json()).onnx_base64), outb = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) outb[i] = bin.charCodeAt(i);
  return outb;
}
async function load(script) {
  document.querySelectorAll("#scriptTabs button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.s === script)));
  R = await (await fetch(`data/results_${script}.json`)).json();
  try { samples = await (await fetch(`data/samples_${script}.json`)).json(); } catch { samples = []; }
  sessions = []; wipe(); setTruth(null);
  renderReaders(null); renderFrieze(); renderCostText(); renderChart(); renderPairs();
  $("method").textContent = `Method: ${R.n_images.toLocaleString()} images after removing ${R.n_duplicates ?? 0} exact duplicates and ${R.n_skipped} near-blank images; stratified ${R.split.train.toLocaleString()} / ${R.split.val.toLocaleString()} / ${R.split.test.toLocaleString()} train / validation / test split; each model trained over several random seeds and scored on the same test set.`;
  $("verdict").textContent = "Waking the readers…";
  for (const m of R.models.filter((d) => d.onnx)) sessions.push({ model: m, session: await ort.InferenceSession.create(await modelBytes(m.onnx), { executionProviders: ["wasm"] }) });
  renderVerdict(null);
}

(async () => {
  const scripts = await (await fetch("data/scripts.json")).json(), tabs = $("scriptTabs");
  for (const s of scripts) { const b = el("button", null, s.label); b.type = "button"; b.dataset.s = s.id; b.addEventListener("click", () => load(s.id)); tabs.append(b); }
  tabs.hidden = scripts.length < 2;
  const want = new URLSearchParams(location.search).get("script");
  await load(scripts.some((s) => s.id === want) ? want : scripts[0].id);
})().catch((e) => { $("verdict").textContent = `Could not load the readers: ${e.message}`; });
}
