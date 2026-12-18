/* Post-processing for the in-browser model: a line-by-line port of
 * taranet.calibration.Calibrator.predict (Python). Kept in its own file so
 * tests/test_web_export.py can run it with Node and compare against Python.
 */
(function (root) {
  "use strict";

  function postprocess(cal, logits, feats) {
    const T = cal.temperature;
    const z = Array.from(logits, (v) => v / T);
    const m = Math.max(...z);
    const ex = z.map((v) => Math.exp(v - m));
    const sum = ex.reduce((a, b) => a + b, 0);
    const p = ex.map((v) => v / sum);
    const C = cal.matrix[0].length;
    const probs = new Array(C).fill(0);
    for (let i = 0; i < p.length; i++) for (let c = 0; c < C; c++) probs[c] += p[i] * cal.matrix[i][c];

    // Open-set evidence: energy (from raw logits) and distance to the nearest class prototype.
    const energy = -T * (m + Math.log(sum));
    let norm = 0;
    for (const v of feats) norm += v * v;
    norm = Math.sqrt(norm) + 1e-12;
    let bestCos = -Infinity;
    for (const proto of cal.prototypes) {
      let pn = 0, dot = 0;
      for (let k = 0; k < proto.length; k++) { pn += proto[k] * proto[k]; dot += (feats[k] / norm) * proto[k]; }
      if (pn > 0) bestCos = Math.max(bestCos, dot);
    }
    const conf = Math.max(...probs);
    const raw = { msp: 1 - conf, energy, proto: 1 - bestCos };
    let score = 0;
    for (const [name, w] of Object.entries(cal.weights)) {
      const st = cal.stats[name];
      score += w * (raw[name] - st.mean) / (st.std + 1e-12);
    }
    const pred = probs.indexOf(conf);
    const isUnknown = score > cal.unknown_threshold;
    const lowConf = conf <= cal.tau_reject;
    const decision = isUnknown || lowConf ? "reject" : conf >= cal.tau_accept ? "accept" : "review";
    return { probs, pred, conf, score, isUnknown, lowConf, decision };
  }

  const api = { postprocess };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.TaraNetCalib = api;
})(typeof self !== "undefined" ? self : this);
