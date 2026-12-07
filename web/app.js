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
const retheme = () => { texture = null; renderSlab(); };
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
  truth = c;
  document.querySelectorAll("#frieze button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.c === c)));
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
  R.classes.forEach((cl, c) => {
    const b = el("button", null, cl.glyph); b.type = "button"; b.dataset.c = c;
    b.setAttribute("aria-label", `Load a handwritten ${cl.glyph}`); b.setAttribute("aria-pressed", "false");
    b.disabled = !samples.length; b.addEventListener("click", () => { showSample(c); $("stage").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth", block: "start" }); });
    box.append(b);
  });
}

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
  renderReaders(null); renderFrieze();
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
