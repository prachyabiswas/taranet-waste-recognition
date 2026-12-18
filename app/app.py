"""TaraNet web app: upload a waste photo, get ACCEPT / REVIEW / REJECT.

Run locally:   python app/app.py            (after scripts/export_artifacts.py)
Hugging Face:  deployed by deploy/push_to_hf_space.py
API:           POST /predict, see docs/HANDOVER.md
"""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

import gradio as gr  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # in the Hugging Face Space the `taranet` package sits next to app.py

from taranet.inference import TaraNetPredictor  # noqa: E402

ARTIFACTS = Path(os.environ.get("TARANET_ARTIFACTS", HERE / "artifacts"))
EXAMPLES = sorted((HERE / "examples").glob("*.jpg"))
REPO_URL = "https://github.com/prachyabiswas/taranet-waste-recognition"

predictor = TaraNetPredictor.from_dir(ARTIFACTS)

STYLE = {
    "accept": ("#1e7d32", "ACCEPT", "Confident, known material: sort automatically."),
    "review": ("#a15c00", "REVIEW", "Plausible but not certain: send to a human."),
    "reject": ("#b3261e", "REJECT", "Unknown item or unreliable prediction: do not sort automatically."),
}


def decision_card(r: dict) -> str:
    colour, title, subtitle = STYLE[r["decision"]]
    label = "outside the known classes" if r["is_unknown"] else r["label"]
    plain = ""
    if r["is_unknown"]:
        plain = (f"<p style='margin:8px 0 0;font-size:13px;color:#444'>A plain classifier would have answered "
                 f"<b>{html.escape(r['label'])}</b> with {r['confidence']:.0%} confidence.</p>")
    conf = "" if r["is_unknown"] else (
        f"<span style='color:#555;font-size:15px'>(calibrated confidence {r['confidence']:.0%})</span>")
    reliance = ""
    if "material_reliance" in r:
        reliance = (f"<p style='margin:6px 0 0;font-size:12px;color:#666'>Fusion gate: {r['material_reliance']:.0%} "
                    "material evidence / " f"{1 - r['material_reliance']:.0%} shape evidence.</p>")
    return f"""
<div style="border:2px solid {colour};border-radius:10px;padding:14px 16px;font-family:system-ui,sans-serif">
  <div style="display:flex;align-items:center;gap:12px">
    <span style="background:{colour};color:white;font-weight:700;padding:6px 14px;border-radius:6px;
                 letter-spacing:1px">{title}</span>
    <span style="font-size:15px;color:#222">{subtitle}</span>
  </div>
  <p style="margin:12px 0 0;font-size:20px;color:#111">Prediction: <b>{html.escape(label)}</b>
     {conf}</p>
  <p style="margin:8px 0 0;font-size:14px;color:#333">{html.escape(r['reason'])}</p>
  {plain}{reliance}
</div>"""


def classify(image, show_cam: bool):
    if image is None:
        return "<p style='color:#666'>Upload a photo of a waste item, or pick an example.</p>", None, [], None
    r = predictor.predict(image, with_cam=bool(show_cam))
    gallery = []
    captions = {"semantic": "Semantic branch (shape / context)", "material": "Material branch (surface / texture)"}
    for name, img in r.get("cams", {}).items():
        gallery.append((img, captions.get(name, name)))
    details = {k: v for k, v in r.items() if k != "cams"}
    return decision_card(r), r["probabilities"], gallery, details


def api_predict(image) -> dict:
    """JSON-only endpoint for programmatic use (see docs/HANDOVER.md)."""
    if image is None:
        return {"error": "no image"}
    r = predictor.predict(image, with_cam=False)
    r.pop("cams", None)
    return r


def pct(x) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def model_card_md() -> str:
    m = predictor.meta
    t = predictor.cal
    lines = ["**How a decision is made**", "",
             "1. Two branches look at the image: a deep *semantic* branch (shape, context) and a shallow "
             "*material* branch (texture, gloss, edges). Cross-attention fuses them.",
             f"2. Probabilities are calibrated with temperature scaling (T = {t.temperature:.2f}), so 90% "
             "confidence means about 90% correct on validation data.",
             "3. An open-set score (energy of the logits + distance to the nearest class prototype) flags items "
             f"that look like none of the known classes. Threshold {t.unknown_threshold:.2f}: 95% of known "
             "validation waste stays below it.",
             f"4. **ACCEPT** if confidence >= {t.tau_accept:.0%} (chosen so accepted validation images had "
             f"<= {t.target_risk:.0%} errors). **REJECT** if flagged unknown or confidence <= {t.tau_reject:.0%}. "
             "Otherwise **REVIEW**.", ""]
    if m:
        lines += ["**Held-out test results of this model**", "",
                  "| Metric | Value |", "|---|---|",
                  f"| Accuracy, internal test | {pct(m.get('internal_accuracy'))} |",
                  f"| Macro-F1, internal test | {pct(m.get('internal_macro_f1'))} |"]
        for ds, acc in (m.get("external") or {}).items():
            lines.append(f"| Accuracy, external {ds} (never trained on) | {pct(acc)} |")
        lines += [f"| Mean accuracy under 9 image degradations | {pct(m.get('robustness_mean_accuracy'))} |",
                  f"| Open-set AUROC (known vs unknown waste) | {pct(m.get('open_set_auroc'))} |",
                  f"| Calibration error (ECE) before / after | {pct(m.get('ece_before'))} / {pct(m.get('ece_after'))} |"]
        pu = m.get("policy_unknown") or {}
        if pu:
            lines.append(f"| Unknown items automatically accepted | {pct(pu.get('accept_rate'))} |")
    lines += ["", f"Code, data pipeline and full evaluation: [{REPO_URL}]({REPO_URL})"]
    return "\n".join(lines)


with gr.Blocks(title="TaraNet: trustworthy waste recognition") as demo:
    gr.Markdown(
        "# TaraNet: trustworthy waste recognition\n"
        "Classifies a waste item as **plastic, paper, glass, metal, organic** or **other**, and decides whether "
        "the prediction is safe to act on automatically. Items that match none of these classes (batteries, "
        "electronics, textiles, shoes) are flagged instead of being forced into a wrong bin.")
    with gr.Row():
        with gr.Column(scale=1):
            image_in = gr.Image(type="pil", label="Waste photo", sources=["upload", "webcam", "clipboard"], height=320)
            show_cam = gr.Checkbox(value=True, label="Show where each branch looked (Grad-CAM)")
            run_btn = gr.Button("Classify", variant="primary")
            if EXAMPLES:
                gr.Examples(examples=[[str(p)] for p in EXAMPLES], inputs=[image_in], label="Examples")
        with gr.Column(scale=1):
            decision_out = gr.HTML()
            probs_out = gr.Label(label="Calibrated probabilities (known classes)", num_top_classes=6)
            cam_out = gr.Gallery(label="Grad-CAM", columns=2, height=240)
            with gr.Accordion("Raw output (JSON)", open=False):
                json_out = gr.JSON()
    with gr.Accordion("How it works and how well it works", open=False):
        gr.Markdown(model_card_md())
    gr.Markdown(f"Built by Prachya Biswas. Source: [{REPO_URL}]({REPO_URL})")

    outputs = [decision_out, probs_out, cam_out, json_out]
    run_btn.click(classify, [image_in, show_cam], outputs, api_name="classify")
    image_in.change(classify, [image_in, show_cam], outputs, api_name=False)
    api_json = gr.JSON(visible=False)
    gr.Button(visible=False).click(api_predict, [image_in], [api_json], api_name="predict")


if __name__ == "__main__":
    demo.launch(server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
                server_port=int(os.environ.get("PORT", os.environ.get("GRADIO_SERVER_PORT", 7860))))
