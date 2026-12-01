"use strict";
const $ = (id) => document.getElementById(id);
const SCORE_RANGE = 0.05; // gauge spans -0.05 .. +0.05
const LABELS = { elliptical: "Elliptical", spiral: "Spiral", spiral_barred: "Barred spiral" };
const pretty = (c) => LABELS[c] || c;
let selectedFile = null, lastLens = null, info = null;

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text; // textContent only: never inject server strings as HTML
  return n;
}
function bar(label, value, { cls = "", fmt = (v) => (v * 100).toFixed(1) + "%", max = 1 } = {}) {
  const row = el("div", "bar " + cls);
  const track = el("div", "track"), fill = el("div", "fill");
  fill.style.width = Math.max(0, Math.min(100, (value / max) * 100)) + "%";
  track.append(fill);
  row.append(el("span", "", label), track, el("span", "v", fmt(value)));
  return row;
}

async function api(path, opts) {
  const r = await fetch(path, opts);
  const body = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(body.detail || `Request failed (${r.status})`);
  return body;
}

function setFile(file, previewUrl) {
  selectedFile = file;
  const p = $("preview");
  p.src = previewUrl || URL.createObjectURL(file);
  p.hidden = false;
  $("run").disabled = false;
  $("status").textContent = `${file.name} ready.`;
}

function initSamples(kinds) {
  const box = $("samples");
  kinds.forEach((kind, i) => {
    const b = el("button");
    b.type = "button";
    const img = new Image();
    img.alt = kind + " demo galaxy";
    img.src = `/api/sample/${kind}?seed=${7 + i}&size=160`;
    b.append(img, el("div", "", kind.replace("_", " ")));
    b.addEventListener("click", async () => {
      document.querySelectorAll(".samples button").forEach((x) => x.classList.remove("sel"));
      b.classList.add("sel");
      const blob = await (await fetch(`/api/sample/${kind}?seed=${7 + i}&size=256`)).blob();
      setFile(new File([blob], `${kind}.png`, { type: "image/png" }), URL.createObjectURL(blob));
    });
    box.append(b);
  });
}

function renderMorphology(m, err) {
  const verdict = $("morph-verdict"), bars = $("morph-bars"), e = $("morph-err");
  bars.replaceChildren(); e.hidden = !err; e.textContent = err || "";
  verdict.textContent = "";
  if (!m) return;
  verdict.textContent = `${pretty(m.label)} · ${(m.confidence * 100).toFixed(0)}%`;
  Object.entries(m.probabilities).sort((a, b) => b[1] - a[1]).forEach(([c, p]) => bars.append(bar(pretty(c), p)));
}

function renderLensVerdict() {
  if (!lastLens) return;
  const thr = parseFloat($("thr").value);
  $("thr-out").textContent = thr.toFixed(4);
  const pos = (v) => ((Math.max(-SCORE_RANGE, Math.min(SCORE_RANGE, v)) + SCORE_RANGE) / (2 * SCORE_RANGE)) * 100;
  $("gauge-fill").style.left = pos(lastLens.score) + "%";
  $("gauge-thr").style.left = pos(thr) + "%";
  const cand = lastLens.score >= thr;
  const v = $("lens-verdict");
  v.textContent = `${cand ? "Lens candidate — flag for human review" : "Not flagged"} (score ${lastLens.score.toFixed(4)})`;
  v.style.color = cand ? "var(--good)" : "var(--muted)";
}

function renderLens(l, err) {
  const panel = $("lens-panel"), e = $("lens-err");
  e.hidden = !err; e.textContent = err || "";
  panel.hidden = !l;
  lastLens = l;
  if (!l) return;
  renderLensVerdict();
  const box = $("prompt-bars");
  box.replaceChildren();
  l.prompts.forEach((p) => {
    const row = bar(p.text, p.similarity, { cls: "promptbar " + (p.group === "lens" ? "" : "nonlens"), fmt: (v) => v.toFixed(3), max: 0.4 });
    box.append(row);
  });
}

async function analyze() {
  if (!selectedFile) return;
  $("run").disabled = true;
  $("status").textContent = "Analyzing… (the first lens request may download CLIP and take a minute)";
  const fd = new FormData();
  fd.append("file", selectedFile);
  try {
    const res = await api("/api/analyze", { method: "POST", body: fd });
    $("empty").hidden = true; $("out").hidden = false;
    renderMorphology(res.morphology, res.errors && res.errors.morphology);
    renderLens(res.lens, res.errors && res.errors.lens);
    $("notes").textContent = `${res.notes.cnn} ${res.notes.clip}`;
    $("status").textContent = "Done.";
  } catch (err) {
    $("status").textContent = err.message;
  } finally {
    $("run").disabled = false;
  }
}

function drawCurve(history) {
  const c = $("curve"); if (!c || !history.length) return;
  const dpr = window.devicePixelRatio || 1, w = c.clientWidth, h = c.clientHeight;
  c.width = w * dpr; c.height = h * dpr;
  const g = c.getContext("2d"); g.scale(dpr, dpr);
  const pad = 28, xs = (i) => pad + (i / Math.max(history.length - 1, 1)) * (w - 2 * pad);
  const all = history.flatMap((r) => [r.train_loss, r.val_loss]), lo = Math.min(...all), hi = Math.max(...all);
  const ys = (v) => h - pad - ((v - lo) / Math.max(hi - lo, 1e-9)) * (h - 2 * pad);
  const css = getComputedStyle(document.documentElement);
  [["train_loss", css.getPropertyValue("--accent")], ["val_loss", css.getPropertyValue("--accent2")]].forEach(([k, col]) => {
    g.beginPath(); g.strokeStyle = col.trim(); g.lineWidth = 2;
    history.forEach((r, i) => (i ? g.lineTo(xs(i), ys(r[k])) : g.moveTo(xs(i), ys(r[k]))));
    g.stroke();
  });
  g.fillStyle = css.getPropertyValue("--muted").trim(); g.font = "11px system-ui";
  g.fillText("train", pad, 14); g.fillText("val", pad + 40, 14); g.fillText("epoch →", w - 60, h - 8);
}

function renderCard(i) {
  const body = $("card-body"); body.className = ""; body.replaceChildren();
  const card = i.cnn.card || {};
  if (!i.cnn.loaded) { body.append(el("div", "warnbox", "CNN weights are not installed. Run `python -m galaxyscope.train`.")); return; }
  if (/synthetic/i.test(card.trained_on || "")) {
    body.append(el("div", "warnbox", "These weights were trained on procedurally generated demo galaxies, not real survey data. Retrain on your Galaxy Zoo 2 ImageFolder for real results: python -m galaxyscope.train --data-dir galaxy_data"));
  }
  const kv = el("div", "kv");
  [["Test accuracy", card.test_accuracy != null ? (card.test_accuracy * 100).toFixed(1) + "%" : "–"],
   ["Majority baseline", card.majority_baseline != null ? (card.majority_baseline * 100).toFixed(1) + "%" : "–"],
   ["Training images", card.n_train ?? "–"],
   ["Lens model", i.clip.mode === "off" ? "disabled" : i.clip.loaded ? "loaded" : "loads on first use"]]
    .forEach(([k, v]) => { const d = el("div"); d.append(el("b", "", String(v)), el("span", "muted small", k)); kv.append(d); });
  body.append(kv, el("p", "muted small", "Trained on: " + (card.trained_on || "unknown")));
  if (card.confusion_matrix) {
    const t = el("table", "cm"), head = el("tr");
    head.append(el("th", "", "true ↓ / pred →"));
    card.classes.forEach((c) => head.append(el("th", "", pretty(c))));
    t.append(head);
    card.confusion_matrix.forEach((row, r) => {
      const tr = el("tr"); tr.append(el("th", "", pretty(card.classes[r])));
      row.forEach((v) => tr.append(el("td", "", String(v))));
      t.append(tr);
    });
    body.append(t);
  }
  if (card.history && card.history.length) {
    body.append(el("h3", "", "Training curve"));
    const cv = el("canvas"); cv.id = "curve"; body.append(cv);
    requestAnimationFrame(() => drawCurve(card.history));
  }
}

async function init() {
  const drop = $("drop"), input = $("file");
  drop.addEventListener("click", () => input.click());
  drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); input.click(); } });
  input.addEventListener("change", () => input.files[0] && setFile(input.files[0]));
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && setFile(e.dataTransfer.files[0]));
  $("run").addEventListener("click", analyze);
  $("thr").addEventListener("input", renderLensVerdict);
  try {
    info = await api("/api/info");
    $("thr").value = info.clip.threshold; $("thr-out").textContent = Number(info.clip.threshold).toFixed(4);
    initSamples(info.sample_kinds);
    renderCard(info);
  } catch (err) {
    $("card-body").textContent = "Could not reach the API: " + err.message;
  }
}
init();
window.addEventListener("resize", () => info && info.cnn.card && info.cnn.card.history && drawCurve(info.cnn.card.history));
