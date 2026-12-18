# Deployment

The app (`app/app.py`) is a Gradio interface with two endpoints:

* `/classify`: decision card, calibrated probabilities, Grad-CAM for both branches, raw JSON (used by the web page)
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

## Hugging Face Spaces (free, public URL)

```bash
export HF_TOKEN=hf_...              # write token, huggingface.co/settings/tokens
python deploy/push_to_hf_space.py --space-id <hf-username>/TaraNet
```

The script assembles a self-contained Space (app, the `taranet` package without the training pipeline, artifacts,
examples, CPU-only requirements, Space card) and uploads it. The Kaggle notebook runs this automatically when the
`HF_TOKEN` secret is set. Free CPU Spaces sleep after a period without visitors and wake up on the next request
(the first request then takes longer).

`--dry-run` builds the Space folder locally without uploading, to inspect it or to run it with `python app.py`.

## Docker (any server or cloud)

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

## Inference cost

ConvNeXt-Tiny + ResNet-18 stages 1-2 + one cross-attention block: about 5 GFLOPs per 224 x 224 image. A single
prediction runs on a CPU; Grad-CAM adds one backward pass. The same `TaraNetPredictor` class can be used in a batch
job or behind any other web framework.
