/* TaraNet in the browser.
 *
 * Runs the exported ONNX model with ONNX Runtime Web (WebAssembly) and applies
 * the same post-processing as taranet.calibration.Calibrator.predict
 * (calib.js): temperature-scaled softmax, aggregation to the six classes, an
 * open-set score (z-scored energy + prototype distance) and the accept /
 * review / reject policy. Nothing leaves the page.
 */
(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);
  const DISPLAY = { plastic: "Plastic", paper: "Paper", glass: "Glass", metal: "Metal", organic: "Organic", other: "Other" };
  const state = { session: null, cal: null, card: null, busy: false, inputName: "image" };

  // ------------------------------------------------------------------ loading
  function setStatus(text, frac, cls) {
    $("statusText").textContent = text;
    if (frac !== undefined) $("statusBar").style.width = `${Math.round(Math.min(1, frac) * 100)}%`;
    $("status").className = `status ${cls || ""}`;
  }

  async function fetchWithProgress(url, onProgress) {
    const res = await fetch(url);
    if (!res.ok) throw new Error(`could not download ${url} (HTTP ${res.status})`);
    const total = Number(res.headers.get("content-length")) || 0;
    if (!res.body || !total) {
      const buf = await res.arrayBuffer();
      onProgress(1);
      return buf;
    }
    const reader = res.body.getReader();
    const chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.length;
      onProgress(got / total);
    }
    const out = new Uint8Array(got);
    let off = 0;
    for (const c of chunks) { out.set(c, off); off += c.length; }
    return out.buffer;
  }

  async function init() {
    try {
      const [cal, card] = await Promise.all([
        fetch("model/calibration.json").then((r) => r.json()),
        fetch("model/model_card.json").then((r) => r.json()).catch(() => ({})),
      ]);
      state.cal = cal;
      state.card = card;
      renderThresholds();
      renderMetrics();
      loadExamples();

      const isolated = self.crossOriginIsolated === true;
      ort.env.wasm.wasmPaths = new URL("ort/", location.href).href;
      ort.env.wasm.numThreads = isolated ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 1)) : 1;
      const sizeMb = card.web_model && card.web_model.size_mb_web;
      const label = sizeMb ? `${sizeMb.toFixed(0)} MB` : "the model";
      const buf = await fetchWithProgress("model/model.onnx", (f) =>
        setStatus(`Downloading ${label} (first visit only)... ${Math.round(Math.min(1, f) * 100)}%`, f * 0.9));
      setStatus("Starting the model...", 0.95);
      state.session = await ort.InferenceSession.create(buf, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
      state.inputName = state.session.inputNames[0];
      // Warm-up run so the first real image is fast.
      const s = cal.img_size;
      await state.session.run({ [state.inputName]: new ort.Tensor("float32", new Float32Array(3 * s * s), [1, 3, s, s]) });
      setStatus("Model ready. Choose a photo or an example.", 1, "ready");
      $("runtimeNote").textContent =
        `Runtime: ONNX Runtime Web (WebAssembly, ${ort.env.wasm.numThreads} thread${ort.env.wasm.numThreads > 1 ? "s" : ""}). ` +
        `Input ${s}x${s}. Temperature ${cal.temperature.toFixed(3)}.`;
      document.querySelectorAll(".ex").forEach((b) => (b.disabled = false));
    } catch (err) {
      console.error(err);
      setStatus(`Could not start the model: ${err.message || err}. Try reloading the page or a different browser.`, 0, "error");
    }
  }

  // ------------------------------------------------------------ preprocessing
  // Same as torchvision Resize(short side = S) + CenterCrop(S): take the
  // central square and scale it to S x S, halving step by step so that large
  // photos are averaged instead of aliased.
  function toTensor(img) {
    const S = state.cal.img_size;
    const w = img.naturalWidth || img.width;
    const h = img.naturalHeight || img.height;
    const side = Math.min(w, h);
    let src = img, sx = (w - side) / 2, sy = (h - side) / 2, cur = side;
    while (cur / 2 >= S) {
      const next = Math.round(cur / 2);
      const c = document.createElement("canvas");
      c.width = c.height = next;
      const cx = c.getContext("2d");
      cx.imageSmoothingEnabled = true;
      cx.imageSmoothingQuality = "high";
      cx.drawImage(src, sx, sy, cur, cur, 0, 0, next, next);
      src = c; sx = 0; sy = 0; cur = next;
    }
    const canvas = document.createElement("canvas");
    canvas.width = canvas.height = S;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(src, sx, sy, cur, cur, 0, 0, S, S);
    const px = ctx.getImageData(0, 0, S, S).data;
    const { mean, std } = state.cal;
    const n = S * S;
    const data = new Float32Array(3 * n);
    for (let i = 0; i < n; i++) {
      data[i] = (px[4 * i] / 255 - mean[0]) / std[0];
      data[n + i] = (px[4 * i + 1] / 255 - mean[1]) / std[1];
      data[2 * n + i] = (px[4 * i + 2] / 255 - mean[2]) / std[2];
    }
    return new ort.Tensor("float32", data, [1, 3, S, S]);
  }

  // ------------------------------------------------------------------ predict
  async function classify(img) {
    if (!state.session || state.busy) return;
    state.busy = true;
    try {
      const t0 = performance.now();
      const input = toTensor(img);
      const out = await state.session.run({ [state.inputName]: input });
      const r = TaraNetCalib.postprocess(state.cal, out.logits.data, out.features.data);
      r.gate = out.gate ? out.gate.data[0] : null;
      r.ms = performance.now() - t0;
      render(r);
    } catch (err) {
      console.error(err);
      setStatus(`Something went wrong while classifying: ${err.message || err}`, 0, "error");
    } finally {
      state.busy = false;
    }
  }

  const pct = (v, d = 1) => `${(100 * v).toFixed(d)}%`;
  const name = (c) => DISPLAY[c] || c;

  function render(r) {
    const cal = state.cal;
    const cls = name(cal.classes[r.pred]);
    $("result").hidden = false;
    $("decision").className = `decision ${r.decision}`;
    $("decisionLabel").textContent = r.decision;
    $("decisionClass").textContent = r.decision === "reject" && r.isUnknown ? "not a known waste type" : `${cls}, ${pct(r.conf)}`;

    let reason;
    if (r.decision === "accept") {
      reason = `Confident and familiar. Sort automatically into the ${cls.toLowerCase()} stream.`;
    } else if (r.decision === "review") {
      reason = `Most likely ${cls.toLowerCase()}, but ${pct(r.conf)} confidence is below the ${pct(cal.tau_accept)} needed to sort without a person. Send to review.`;
    } else if (r.isUnknown) {
      reason = `This looks unlike everything the model was trained to sort (its best guess would be ${cls.toLowerCase()}). Keep it out of automatic sorting.`;
    } else {
      reason = `Confidence ${pct(r.conf)} is at or below ${pct(cal.tau_reject)}, where the model is wrong more often than right. Reject.`;
    }
    $("reason").textContent = reason;

    const order = cal.classes.map((c, i) => [c, r.probs[i], i]).sort((a, b) => b[1] - a[1]);
    $("probs").innerHTML = order.map(([c, p, i]) =>
      `<div class="prob${i === r.pred ? " top" : ""}"><span>${name(c)}</span>` +
      `<div class="track"><div class="fill" style="width:${(100 * p).toFixed(1)}%"></div></div>` +
      `<span class="val">${pct(p)}</span></div>`).join("");

    // Map score to the meter: threshold sits at 60% of the width.
    const thr = cal.unknown_threshold;
    const lo = Math.min(-3, thr - 4), hi = thr + (thr - lo) * (40 / 60);
    const pos = (v) => Math.max(0, Math.min(100, (100 * (v - lo)) / (hi - lo)));
    $("meterMark").style.left = `${pos(thr)}%`;
    $("meterFill").style.left = `${pos(r.score)}%`;
    $("meterText").textContent = r.isUnknown
      ? `Open-set score ${r.score.toFixed(2)} is above the threshold ${thr.toFixed(2)} (dashed line): flagged as unfamiliar.`
      : `Open-set score ${r.score.toFixed(2)} is below the threshold ${thr.toFixed(2)} (dashed line): looks like known waste.`;

    $("factConf").textContent = pct(r.conf);
    $("factGate").textContent = r.gate === null ? "n/a" : `${r.gate.toFixed(2)} texture / ${(1 - r.gate).toFixed(2)} shape`;
    $("factTime").textContent = `${Math.round(r.ms)} ms`;
  }

  // ------------------------------------------------------------------- inputs
  function showAndClassify(src, revoke) {
    const img = $("preview");
    img.onload = () => {
      $("dropHint").hidden = true;
      img.hidden = false;
      classify(img);
      if (revoke) URL.revokeObjectURL(src);
    };
    img.onerror = () => setStatus("That file could not be read as an image.", 0, "error");
    img.src = src;
  }

  function handleFile(file) {
    if (!file || !file.type.startsWith("image/")) return;
    showAndClassify(URL.createObjectURL(file), true);
  }

  function wireInputs() {
    const drop = $("drop"), file = $("file");
    drop.addEventListener("click", () => file.click());
    drop.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); } });
    file.addEventListener("change", () => { handleFile(file.files[0]); file.value = ""; });
    ["dragenter", "dragover"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.add("over"); }));
    ["dragleave", "drop"].forEach((t) => drop.addEventListener(t, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
    drop.addEventListener("drop", (e) => handleFile(e.dataTransfer.files[0]));
    window.addEventListener("paste", (e) => {
      const item = [...(e.clipboardData || {}).items || []].find((i) => i.type.startsWith("image/"));
      if (item) handleFile(item.getAsFile());
    });
  }

  function exampleCaption(file) {
    const stem = file.replace(/\.[^.]+$/, "");
    const parts = stem.split("_");
    if (parts[0] === "unknown") {
      const fam = parts[1] === "e" ? "e-waste" : parts[1] || "other";
      return { text: `Not a sortable class: ${fam}`, unknown: true };
    }
    return { text: name(parts[0]), unknown: false };
  }

  async function loadExamples() {
    let files = [];
    try { files = await fetch("examples/index.json").then((r) => r.json()); } catch (_) { /* no examples */ }
    $("examples").innerHTML = files.map((f) => {
      const cap = exampleCaption(f);
      return `<button class="ex" data-src="examples/${f}" disabled><img src="examples/${f}" alt="${cap.text}" loading="lazy">` +
        `<span class="${cap.unknown ? "unk" : ""}">${cap.text}</span></button>`;
    }).join("");
    document.querySelectorAll(".ex").forEach((b) => {
      b.disabled = !state.session;
      b.addEventListener("click", () => showAndClassify(b.dataset.src, false));
    });
  }

  // ------------------------------------------------------------ model card UI
  function renderThresholds() {
    const c = state.cal;
    $("thrAccept").textContent = `On this page: confidence at least ${pct(c.tau_accept)} and not flagged unfamiliar.`;
    $("thrReview").textContent = `On this page: confidence between ${pct(c.tau_reject)} and ${pct(c.tau_accept)}.`;
    $("thrReject").textContent = `On this page: open-set score above ${c.unknown_threshold.toFixed(2)}, or confidence at most ${pct(c.tau_reject)}.`;
  }

  function renderMetrics() {
    const card = state.card || {};
    const w = card.web_model || {};
    const f = (v) => (typeof v === "number" ? pct(v) : "not measured");
    const ext = card.external || {};
    const extVals = Object.values(ext).filter((v) => typeof v === "number");
    const extMean = extVals.length ? extVals.reduce((a, b) => a + b, 0) / extVals.length : null;
    const pi = card.policy_internal || {}, pu = card.policy_unknown || {};
    const wpi = w.web_policy_internal || {}, wpu = w.web_policy_unknown_sample || {};
    const fs = (v, sub) => (typeof v === "number" ? `${pct(v)}<span class="sub">${sub}</span>` : "not measured");
    const rows = [
      ["Accuracy, internal test set", f(card.internal_accuracy), f(w.web_internal_accuracy)],
      ["Macro-F1, internal test set", f(card.internal_macro_f1), f(w.web_internal_macro_f1)],
      ["Accuracy, external datasets (not trained on)", extMean === null ? "not measured" : `${pct(extMean)}<span class="sub">${Object.entries(ext).map(([k, v]) => `${k.replace(/_/g, " ")} ${pct(v)}`).join(", ")}</span>`, fs(w.web_external_accuracy_sample, "pooled random sample")],
      ["Accuracy under image degradations (mean)", f(card.robustness_mean_accuracy), "not measured"],
      ["Unfamiliar-item detection, AUROC", f(card.open_set_auroc), fs(w.web_open_set_auroc_sample, "other mix of known images, not comparable")],
      ["Unfamiliar items rejected", f(card.unknown_rejection_rate), fs(w.web_unknown_rejection_sample, "random sample")],
      ["Unfamiliar items wrongly auto-accepted", f(pu.accept_rate), fs(wpu.accept_rate, "random sample")],
      ["Known items auto-accepted (internal test)", f(pi.accept_rate), f(wpi.accept_rate)],
      ["Accuracy of auto-accepted items", f(pi.accepted_accuracy), "not measured"],
      ["Calibration error (ECE), before / after", typeof card.ece_before === "number" ? `${pct(card.ece_before, 2)} / ${pct(card.ece_after, 2)}` : "not measured", "re-fitted"],
      ["Download size", "", w.size_mb_web ? `${w.size_mb_web.toFixed(1)} MB` : ""],
    ];
    document.querySelector("#metrics tbody").innerHTML =
      rows.map((r) => `<tr><td>${r[0]}</td><td>${r[1]}</td><td>${r[2]}</td></tr>`).join("");
    const dc = card.data_counts;
    const bits = [];
    if (dc) bits.push(`Images: ${dc.train || 0} train, ${dc.val || 0} validation, ${dc.test || 0} test, ${(dc.external || 0)} external, ${(dc.unknown_test || 0) + (dc.external_unknown || 0)} unfamiliar-item test images.`);
    if (w.web_internal_accuracy !== undefined) bits.push("Browser column: the whole internal test set, and random samples of the external and unfamiliar-item images.");
    if (card.run) bits.push(`Run: ${card.run}.`);
    $("dataNote").textContent = bits.join(" ");
  }

  wireInputs();
  init();
})();
