"""End-to-end check of the in-browser demo in headless Chrome.

    pip install playwright && playwright install chromium   # once
    python deploy/push_static_space.py --space-id x/y --dry-run --build-dir build/space
    python deploy/check_web.py build/space

Serves the built Space folder locally (optionally with the cross-origin
isolation headers the Space sets), opens it, waits for the model, classifies
every example image and compares the page's probabilities with ONNX Runtime
in Python on the same pixels. Exits non-zero if anything is off. Pass
--url to check a deployed Space instead of a local folder.
"""

from __future__ import annotations

import argparse
import functools
import http.server
import json
import sys
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


class Handler(http.server.SimpleHTTPRequestHandler):
    isolate = True

    def end_headers(self):
        if self.isolate:
            self.send_header("Cross-Origin-Opener-Policy", "same-origin")
            self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, *args):
        pass


def python_reference(folder: Path, page_pixels: dict) -> dict:
    """Run the same ONNX model + calibration in Python on the exact pixels the page used."""
    import onnxruntime as ort
    from taranet.calibration import Calibrator, DECISIONS
    cal_d = json.loads((folder / "model" / "calibration.json").read_text())
    cal = Calibrator.from_dict(cal_d)
    sess = ort.InferenceSession(str(folder / "model" / "model.onnx"), providers=["CPUExecutionProvider"])
    out = {}
    mean, std = np.array(cal_d["mean"], np.float32), np.array(cal_d["std"], np.float32)
    s = cal_d["img_size"]
    for name, rgba in page_pixels.items():
        px = np.array(rgba, dtype=np.float32).reshape(s, s, 4)[..., :3] / 255.0
        x = ((px - mean) / std).transpose(2, 0, 1)[None].astype(np.float32)
        lo, fe, _ = sess.run(None, {"image": x})
        p = cal.predict(lo, fe)
        out[name] = {"probs": p["probs"][0].tolist(), "decision": DECISIONS[int(p["decision"][0])]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", help="Built Space folder")
    ap.add_argument("--url", default=None, help="Check this deployed URL instead of serving a folder")
    ap.add_argument("--no-isolation", action="store_true", help="Serve without COOP/COEP (single-threaded path)")
    ap.add_argument("--chrome", default=None, help="Path to a Chrome/Chromium binary")
    ap.add_argument("--screenshot", default=None)
    args = ap.parse_args()
    from playwright.sync_api import sync_playwright

    server = None
    url = args.url
    if not url:
        folder = Path(args.folder)
        Handler.isolate = not args.no_isolation
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Handler, directory=str(folder)))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}/index.html"

    failures = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=args.chrome) if args.chrome else p.chromium.launch()
        context = browser.new_context(viewport={"width": 1280, "height": 900})
        page = context.new_page()
        model_gets = []
        page.on("request", lambda r: model_gets.append(r.method) if r.url.endswith("model.onnx") else None)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url)
        page.wait_for_function("document.getElementById('status').classList.contains('ready') || "
                               "document.getElementById('status').classList.contains('error')", timeout=180000)
        status = page.inner_text("#statusText")
        print("status:", status)
        print("runtime:", page.inner_text("#runtimeNote"))
        print("crossOriginIsolated:", page.evaluate("self.crossOriginIsolated"))
        if "ready" not in page.get_attribute("#status", "class"):
            print(f"FAILED: model did not start: {status}")
            sys.exit(1)
        # Capture the exact model input the page builds, to compare with Python.
        page.evaluate("""() => {
            window.__px = {};
            const orig = CanvasRenderingContext2D.prototype.getImageData;
            CanvasRenderingContext2D.prototype.getImageData = function (...a) {
                const d = orig.apply(this, a);
                window.__last = Array.from(d.data);
                return d;
            };
        }""")
        results, pixels = {}, {}
        buttons = page.query_selector_all(".ex")
        for b in buttons:
            name = b.get_attribute("data-src").split("/")[-1]
            b.click()
            page.wait_for_function("document.getElementById('result').hidden === false")
            page.wait_for_timeout(400)
            probs = page.eval_on_selector_all(".prob", "els => els.map(e => [e.children[0].textContent, e.children[2].textContent])")
            results[name] = {"decision": page.inner_text("#decisionLabel").strip().lower(),
                             "class": page.inner_text("#decisionClass"),
                             "time": page.inner_text("#factTime"), "probs": probs}
            pixels[name] = page.evaluate("window.__last")
            print(f"{name:45s} {results[name]['decision']:7s} {results[name]['class']:28s} {results[name]['time']}")
        # ---- "what the model looked at" (occlusion) on the last classified example
        page.click("#explainBtn")
        page.wait_for_function("document.getElementById('explainOut').hidden === false", timeout=180000)
        red = page.evaluate("""() => {
            const c = document.getElementById('heat'), d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data;
            let n = 0; for (let i = 0; i < d.length; i += 4) if (d[i] > 150 && d[i + 1] < 120 && d[i + 2] < 120) n++;
            return [n, d.length / 4];
        }""")
        print(f"explain: {page.inner_text('#explainNote')[:110]}...  red pixels {red[0]}/{red[1]}")
        if red[0] == 0:
            failures.append("the explanation heat map has no marked region")
        if args.screenshot:
            page.screenshot(path=args.screenshot, full_page=True)
        if errors:
            failures.append(f"page errors: {errors}")

        # ---- repeat visit in the same browser profile must come from Cache Storage, not the network
        if True:
            second = context.new_page()
            gets2 = []
            second.on("request", lambda r: gets2.append(r.method) if r.url.endswith("model.onnx") else None)
            second.goto(url)
            second.wait_for_function("document.getElementById('status').classList.contains('ready') || "
                                     "document.getElementById('status').classList.contains('error')", timeout=180000)
            note = second.inner_text("#statusText")
            print("second visit:", note, "| model.onnx requests:", gets2)
            if "GET" in gets2:
                failures.append("second visit downloaded model.onnx again instead of using the stored copy")
            if "ready" not in second.get_attribute("#status", "class"):
                failures.append("model did not start from the stored copy")
            second.close()
        browser.close()
    if server:
        server.shutdown()

    if args.folder and pixels:
        ref = python_reference(Path(args.folder), pixels)
        cal = json.loads((Path(args.folder) / "model" / "calibration.json").read_text())
        names = {c: c.capitalize() for c in cal["classes"]}
        for name, r in results.items():
            page_probs = {k: float(v.rstrip("%")) / 100 for k, v in r["probs"]}
            ref_probs = {names[c]: ref[name]["probs"][i] for i, c in enumerate(cal["classes"])}
            diff = max(abs(page_probs[k] - ref_probs[k]) for k in ref_probs)
            same = r["decision"] == ref[name]["decision"]
            print(f"  parity {name:45s} max |p_page - p_python| = {diff:.4f}  decision match: {same}")
            if diff > 0.002 or not same:  # page rounds to 0.1%
                failures.append(f"{name}: page and Python disagree (diff {diff:.4f}, {r['decision']} vs {ref[name]['decision']})")
    if not results:
        failures.append("no examples were classified")
    if failures:
        print("FAILED:\n  " + "\n  ".join(failures))
        sys.exit(1)
    print(f"OK: {len(results)} examples classified in the browser")


if __name__ == "__main__":
    main()
