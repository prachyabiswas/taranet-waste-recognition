# Deployment

There are two ways to serve TaraNet. Both use the same trained weights and the same calibration logic.

| | In-browser demo (`web/`) | Python app (`app/app.py`) |
|---|---|---|
| Where the model runs | the visitor's browser (WebAssembly) | your server or a Space |
| Hosting cost | free (static Hugging Face Space, or any static host) | a CPU server; on Hugging Face a Gradio Space on free CPU requires PRO |
| Model | int8 ONNX, about 49 MB, thresholds re-fitted for it | fp16 PyTorch |
| Output | decision card, probabilities, open-set score | the same plus Grad-CAM heat-maps, and a JSON API |
| Photos leave the device? | no | yes, to your server |

## 1. In-browser demo (static Hugging Face Space)

Hugging Face Spaces that run Gradio or Docker on free CPU now need a PRO subscription; static Spaces are free.
The demo therefore ships the model to the browser:

```bash
pip install -e ".[web]"
# 1. Export: ONNX graph, int8 weights for MatMul/Gemm, re-calibration on the int8 model's own outputs,
#    and measurement on test / external / unknown images.
python deploy/export_onnx.py --artifacts app/artifacts --data-dir work/data --examples app/examples --out web/model
# 2. Build and upload the Space (onnxruntime-web comes from npm at a pinned version, sha512-checked).
export HF_TOKEN=hf_...              # write token, huggingface.co/settings/tokens
python deploy/push_static_space.py --space-id <hf-username>/TaraNet
```

`push_static_space.py --dry-run --build-dir build/space` builds the folder without uploading. To check it before
publishing:

```bash
pip install playwright && playwright install chromium
python deploy/check_web.py build/space
```

`check_web.py` serves the folder, opens it in headless Chrome, classifies every example and compares the page's
probabilities and decisions with ONNX Runtime in Python on the same pixels. `tests/test_web_export.py` checks the
export against PyTorch and runs `web/calib.js` in Node against `Calibrator.predict` on 400 random cases.

Why the thresholds are re-fitted: quantisation shifts the logits slightly, so the temperature, prototypes and the
accept / reject / unknown thresholds fitted for the float model would no longer be the validated operating point.
`export_onnx.py` fits them again on the validation split using the int8 model's outputs and stores its own
measured accuracy and open-set numbers in `web/model/model_card.json`, which the page displays next to the float
model's.

Files:

```
web/index.html, style.css     the page
web/calib.js                  port of Calibrator.predict (softmax/T, class aggregation, open-set score, policy)
web/app.js                    loading, preprocessing (resize short side + centre crop, ImageNet normalisation), UI
web/model/                    model.onnx, calibration.json, model_card.json   (generated)
web/examples/                 demo images                                     (generated)
web/ort/                      onnxruntime-web runtime                         (added by push_static_space.py)
```

The Space sets cross-origin isolation headers, so browsers that support it run the model on several threads. The
first visit downloads the model once; later visits use the browser cache.

## 2. Python app with Grad-CAM and a JSON API

`app/app.py` is a Gradio interface with two endpoints:

* `/classify`: decision card, calibrated probabilities, Grad-CAM for both branches, raw JSON
* `/predict`: JSON only (for programs; see `HANDOVER.md`)

It needs the files written by `scripts/export_artifacts.py`:

```
app/artifacts/model.pt          weights (fp16) + architecture + label space
app/artifacts/calibration.json  temperature, prototypes, unknown / accept / reject thresholds
app/artifacts/model_card.json   test metrics shown in the app
app/examples/*.jpg              demo images chosen by the exported model itself
```

```bash
python scripts/export_artifacts.py --run-dir runs/taranet --data-dir work/data
python app/app.py                   # http://localhost:7860
```

### Docker (any server or cloud)

```bash
docker build -f deploy/Dockerfile -t taranet-app .
docker run -p 7860:7860 taranet-app
```

Runs as a non-root user, CPU-only PyTorch, health check on `/`. Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `PORT` | 7860 | listening port |
| `GRADIO_SERVER_NAME` | 0.0.0.0 | bind address |
| `TARANET_ARTIFACTS` | `./artifacts` | folder with `model.pt` and `calibration.json` |

### Hugging Face Gradio Space (PRO, or paid hardware)

```bash
python deploy/push_to_hf_space.py --space-id <hf-username>/TaraNet-app
```

The script assembles a self-contained Space (app, the `taranet` package without the training pipeline, artifacts,
examples, CPU-only requirements, Space card) and uploads it. `--dry-run` builds it locally without uploading.

## Inference cost

ConvNeXt-Tiny + ResNet-18 stages 1-2 + one cross-attention block: about 5 GFLOPs per 224 x 224 image. A single
prediction runs comfortably on a CPU; Grad-CAM adds one backward pass. The same `TaraNetPredictor` class can be
used in a batch job or behind any other web framework, and the ONNX file runs in ONNX Runtime on servers, phones
and browsers.
