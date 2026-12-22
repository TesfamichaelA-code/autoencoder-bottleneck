// Latent explorer: wires the frozen d = 2 decoder (decoder.js) to the page. All numbers come from data.js.
(() => {
  const D = window.AE_DATA;
  const $ = (id) => document.getElementById(id);
  const fmt = (v, n = 2) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(n);
  const reduceMotion = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const byId = new Map(D.test.map((t) => [t.id, t]));

  // Plane bounds: the test codes' range plus a 10% margin on each side.
  const span = (k) => {
    const v = D.test.map((t) => t.z[k]);
    const lo = Math.min(...v), hi = Math.max(...v), m = (hi - lo) * 0.1;
    return [lo - m, hi + m];
  };
  const B = [span(0), span(1)];
  const state = { z: [0, 0], selected: null };

  // ---- drawing helpers: fixed grayscale, 0 = black, 1 = white ----
  function paint(canvas, pixels, scale = 1) {
    const ctx = canvas.getContext("2d");
    const img = ctx.createImageData(8, 8);
    pixels.forEach((p, i) => {
      const g = Math.round(Math.min(1, Math.max(0, p / scale)) * 255);
      img.data.set([g, g, g, 255], i * 4);
    });
    ctx.putImageData(img, 0, 0);
  }

  // ---- the pad (SVG) ----
  const pad = $("pad"), NS = "http://www.w3.org/2000/svg", S = 1000;
  pad.setAttribute("viewBox", `0 0 ${S} ${S}`);
  const toPad = (z) => [((z[0] - B[0][0]) / (B[0][1] - B[0][0])) * S, (1 - (z[1] - B[1][0]) / (B[1][1] - B[1][0])) * S];
  const fromPad = (x, y) => [B[0][0] + (x / S) * (B[0][1] - B[0][0]), B[1][0] + (1 - y / S) * (B[1][1] - B[1][0])];
  const el = (name, attrs, parent = pad) => {
    const e = document.createElementNS(NS, name);
    Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v));
    parent.appendChild(e);
    return e;
  };
  // grid lines at whole-number codes
  for (let k = 0; k < 2; k++) {
    for (let v = Math.ceil(B[k][0]); v <= B[k][1]; v++) {
      const p = toPad(k === 0 ? [v, B[1][0]] : [B[0][0], v]);
      const strong = v === 0;
      if (k === 0) el("line", { x1: p[0], y1: 0, x2: p[0], y2: S, stroke: strong ? "#9a9a96" : "#ececea", "stroke-width": strong ? 2 : 1.5 });
      else el("line", { x1: 0, y1: p[1], x2: S, y2: p[1], stroke: strong ? "#9a9a96" : "#ececea", "stroke-width": strong ? 2 : 1.5 });
      if (v % 2 === 0) {
        el("text", k === 0 ? { x: p[0] + 6, y: S - 12 } : { x: 10, y: p[1] - 8 }, pad).textContent = fmt(v, 0);
      }
    }
  }
  pad.querySelectorAll("text").forEach((t) => { t.setAttribute("font-family", "Fragment Mono, monospace"); t.setAttribute("font-size", "34"); t.setAttribute("fill", "#5e5e5a"); });
  // test-digit crosses
  const crosses = el("g", { stroke: "#0d0d0d", "stroke-opacity": 0.55, "stroke-width": 3 });
  D.test.forEach((t) => {
    const [x, y] = toPad(t.z);
    const g = el("g", { "data-id": t.id, cursor: "pointer" }, crosses);
    el("path", { d: `M${x - 7} ${y - 7}L${x + 7} ${y + 7}M${x + 7} ${y - 7}L${x - 7} ${y + 7}` }, g);
    el("circle", { cx: x, cy: y, r: 14, fill: "transparent", stroke: "none" }, g); // bigger hit target than the mark
    el("title", {}, g).textContent = `Test ID ${t.id}`;
  });
  const ring = el("circle", { r: 20, fill: "none", stroke: "#086c65", "stroke-width": 4, opacity: 0 });
  const stem = el("line", { stroke: "#086c65", "stroke-width": 2, "stroke-dasharray": "6 6" });
  const handle = el("circle", { r: 15, fill: "#086c65", stroke: "#fafaf8", "stroke-width": 5 });

  // ---- sliders ----
  const sliders = [$("z1"), $("z2")];
  sliders.forEach((s, k) => {
    s.min = B[k][0].toFixed(2); s.max = B[k][1].toFixed(2);
    s.addEventListener("input", () => { const z = [...state.z]; z[k] = +s.value; setZ(z, null); });
  });

  // ---- render one state ----
  function render() {
    const out = decode(D.decoder, state.z);
    paint($("glyph"), out);
    const [x, y] = toPad(state.z);
    handle.setAttribute("cx", x); handle.setAttribute("cy", y);
    $("z1-read").textContent = $("z1-out").textContent = fmt(state.z[0]);
    $("z2-read").textContent = $("z2-out").textContent = fmt(state.z[1]);
    $("peak-read").textContent = Math.max(...out).toFixed(2);
    $("glyph").setAttribute("aria-label", `Decoded digit for z = (${fmt(state.z[0])}, ${fmt(state.z[1])})`);
    sliders.forEach((s, k) => {
      s.value = state.z[k];
      s.style.setProperty("--fill", `${((state.z[k] - B[k][0]) / (B[k][1] - B[k][0])) * 100}%`);
    });
    const t = state.selected && byId.get(state.selected);
    ring.setAttribute("opacity", t ? 1 : 0);
    stem.setAttribute("opacity", t ? 1 : 0);
    if (t) {
      const [sx, sy] = toPad(t.z);
      ring.setAttribute("cx", sx); ring.setAttribute("cy", sy);
      stem.setAttribute("x1", sx); stem.setAttribute("y1", sy); stem.setAttribute("x2", x); stem.setAttribute("y2", y);
    }
    renderCompare(t, out);
    document.querySelectorAll("#presets button").forEach((b) => b.setAttribute("aria-pressed", String(+b.dataset.id === state.selected)));
  }

  function renderCompare(t, out) {
    const stats = $("stats");
    if (!t) {
      paint($("orig"), new Array(64).fill(0));
      paint($("recon"), out);
      stats.innerHTML = '<span class="hint">A free point has no original. Click a cross or a test ID to compare.</span>';
      return;
    }
    paint($("orig"), t.pixels, 16);
    paint($("recon"), decode(D.decoder, t.z));
    const m = t.mse;
    stats.innerHTML = `<b>Test ID ${t.id}</b><br>per-image MSE<br>d = 2 &nbsp;${m["2"].toFixed(3)}<br>d = 8 &nbsp;${m["8"].toFixed(3)}<br>d = 16 ${m["16"].toFixed(3)}`;
  }

  // ---- moving the point ----
  let raf = null;
  function setZ(z, selected, animate = false) {
    cancelAnimationFrame(raf);
    const clamp = (v, k) => Math.min(B[k][1], Math.max(B[k][0], v));
    const target = [clamp(z[0], 0), clamp(z[1], 1)];
    state.selected = selected;
    if (!animate || reduceMotion) { state.z = target; render(); return; }
    // the one authored motion: glide through latent space so the digit morphs on the way
    const from = [...state.z], t0 = performance.now(), dur = 650;
    const step = (now) => {
      const p = Math.min(1, (now - t0) / dur), e = 1 - Math.pow(2, -10 * p);
      state.z = [from[0] + (target[0] - from[0]) * e, from[1] + (target[1] - from[1]) * e];
      render();
      if (p < 1) raf = requestAnimationFrame(step); else { state.z = target; render(); }
    };
    raf = requestAnimationFrame(step);
  }

  const padPoint = (ev) => {
    const r = pad.getBoundingClientRect();
    return fromPad(((ev.clientX - r.left) / r.width) * S, ((ev.clientY - r.top) / r.height) * S);
  };
  let dragging = false;
  pad.addEventListener("pointerdown", (ev) => {
    const hit = ev.target.closest("g[data-id]");
    if (hit) { const t = byId.get(+hit.dataset.id); setZ(t.z, t.id, true); return; }
    dragging = true; pad.setPointerCapture(ev.pointerId); setZ(padPoint(ev), null);
  });
  pad.addEventListener("pointermove", (ev) => { if (dragging) setZ(padPoint(ev), null); });
  pad.addEventListener("pointerup", () => { dragging = false; });
  pad.addEventListener("keydown", (ev) => {
    const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[ev.key];
    if (!d) return;
    ev.preventDefault();
    const stepSize = ev.shiftKey ? 0.5 : 0.1;
    setZ([state.z[0] + d[0] * stepSize, state.z[1] + d[1] * stepSize], null);
  });

  // ---- presets: the report's four test IDs ----
  const R = D.results;
  const presetIds = [...R.smallestIds.map((id) => [id, "smallest ID"]), ...R.worstD2Ids.map((id, n) => [id, `d=2 worst ${n + 1}`])];
  presetIds.forEach(([id, note]) => {
    const b = document.createElement("button");
    b.type = "button"; b.dataset.id = id; b.setAttribute("aria-pressed", "false");
    b.innerHTML = `ID ${id}<small>${note}</small>`;
    b.addEventListener("click", () => setZ(byId.get(id).z, id, true));
    $("presets").appendChild(b);
  });

  // ---- the lattice: 12 x 12 decodes across the plane ----
  const N = 12, lattice = $("lattice"), cell = 8, gap = 1;
  lattice.width = lattice.height = N * (cell + gap) - gap;
  const lctx = lattice.getContext("2d");
  lctx.fillStyle = "#3a3a38"; lctx.fillRect(0, 0, lattice.width, lattice.height);
  const latticeZ = (i, j) => [B[0][0] + ((i + 0.5) / N) * (B[0][1] - B[0][0]), B[1][1] - ((j + 0.5) / N) * (B[1][1] - B[1][0])];
  for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
    const out = decode(D.decoder, latticeZ(i, j));
    const img = lctx.createImageData(8, 8);
    out.forEach((p, k) => { const g = Math.round(p * 255); img.data.set([g, g, g, 255], k * 4); });
    lctx.putImageData(img, i * (cell + gap), j * (cell + gap));
  }
  lattice.addEventListener("click", (ev) => {
    const r = lattice.getBoundingClientRect();
    const i = Math.min(N - 1, Math.floor(((ev.clientX - r.left) / r.width) * N));
    const j = Math.min(N - 1, Math.floor(((ev.clientY - r.top) / r.height) * N));
    setZ(latticeZ(i, j), null, true);
    $("title").scrollIntoView({ behavior: reduceMotion ? "auto" : "smooth" });
  });

  // ---- results table and findings, computed from data.js ----
  const dims = ["2", "8", "16"];
  const ae = (d) => R.ae[d].test_mse, pca = (d) => R.pca[d].test_mse;
  $("n-test").textContent = R.nTest;
  $("epochs").textContent = R.epochs;
  $("seed").textContent = R.seed;
  const allLast = dims.every((d) => R.ae[d].best_epoch === R.epochs);
  $("lim-converged").innerHTML = allLast
    ? `<b>Not converged.</b> Every model picked its last epoch (${R.epochs}), so these results hold for this ${R.epochs}-epoch budget only.`
    : `<b>Checkpoints.</b> Selected epochs: ${dims.map((d) => `d = ${d}: ${R.ae[d].best_epoch}`).join(", ")}.`;
  const tbody = $("results-table").querySelector("tbody");
  dims.forEach((d) => {
    const tr = document.createElement("tr");
    const aeBest = ae(d) <= pca(d);
    tr.innerHTML = `<td>${d} numbers</td><td class="${aeBest ? "best" : ""}">${ae(d).toFixed(4)}</td>` +
      `<td class="${aeBest ? "" : "best"}">${pca(d).toFixed(4)}</td>` +
      `<td>${R.ae[d].params.toLocaleString("en")} / ${R.pca[d].params.toLocaleString("en")}</td>`;
    tbody.appendChild(tr);
  });
  const ref = document.createElement("tr");
  ref.className = "ref";
  ref.innerHTML = `<td>Reference: always draw the average training digit</td><td>${R.meanImageTestMse.toFixed(4)}</td><td></td><td>0</td>`;
  tbody.appendChild(ref);
  const pcaWins = dims.filter((d) => pca(d) < ae(d));
  const pct = (a, b) => `${b < a ? "−" : "+"}${Math.abs((100 * (b - a)) / a).toFixed(1)}%`;
  $("findings").innerHTML =
    `<p><b>2 → 8 numbers helps a lot</b>Test error changes by ${pct(ae("2"), ae("8"))}. Four times the code keeps strokes, contrast and overall shape that 2 numbers blur away.</p>` +
    `<p><b>8 → 16 does not help here</b>Test error changes by ${pct(ae("8"), ae("16"))}, even with ${(R.ae["16"].params - R.ae["8"].params).toLocaleString("en")} more parameters. With one seed and unconverged training, that is a finding about this run, not a law.</p>` +
    `<p><b>PCA keeps improving</b>The best linear method goes from ${pca("8").toFixed(4)} to ${pca("16").toFixed(4)} and ${pcaWins.length === dims.length ? `beats the ${R.epochs}-epoch autoencoder at every code size tested (${dims.join(", ")})` : `beats the ${R.epochs}-epoch autoencoder at ${pcaWins.join(" and ")}`}${pcaWins.includes(dims[0]) && (ae(dims[0]) - pca(dims[0])) / ae(dims[0]) < 0.05 ? `, only narrowly at ${dims[0]}` : ""}. The data rewards a bigger code; this training budget did not reach it.</p>`;

  // ---- footer: provenance and a live check of the JS decoder against PyTorch ----
  $("sha").textContent = `ae_d2.pt sha256 ${D.checkpointSha256.slice(0, 12)}…`;
  const err = maxProbeError(D);
  $("check").innerHTML = err < 1e-5
    ? `<span class="ok">matches PyTorch to within ${err.toExponential(1)}</span>`
    : `<span class="err">differs from PyTorch by ${err.toExponential(1)}</span>`;

  // open on the test digit the d = 2 model reconstructs best, so the first view is a legible digit
  const best = D.test.reduce((a, t) => (t.mse["2"] < a.mse["2"] ? t : a));
  setZ(best.z, best.id);
})();
