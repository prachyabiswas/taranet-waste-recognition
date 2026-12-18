# Handover: operating TaraNet

For the team that runs the model, integrates it, or retrains it.

## 1. Calling the model

There are three ways in, depending on where the decision is needed.

Over HTTP, from the Python app (`app/app.py`, run with Docker on your server; see `DEPLOY.md`):

```python
from gradio_client import Client, handle_file

client = Client("http://your-server:7860")
r = client.predict(handle_file("item.jpg"), api_name="/predict")
```

The public demo at huggingface.co/spaces/prachya1/TaraNet is a static page that runs the model in the visitor's
browser, so it has no HTTP API. To embed the same thing in another web or mobile app, take `web/model/model.onnx`,
`web/model/calibration.json` and `web/calib.js` (the decision logic) and run the model with ONNX Runtime.

Inside your own Python service, without HTTP:

```python
from PIL import Image
from taranet.inference import TaraNetPredictor

predictor = TaraNetPredictor.from_dir("app/artifacts")          # load once
r = predictor.predict(Image.open("item.jpg"))                     # ~CPU-friendly
```

Response:

```json
{
  "decision": "review",                    // accept | review | reject
  "label": "glass",                        // most likely known class
  "confidence": 0.81,                      // calibrated probability of that class
  "probabilities": {"plastic": 0.12, "paper": 0.01, "glass": 0.81, "metal": 0.04, "organic": 0.01, "other": 0.01},
  "is_unknown": false,                     // true -> outside the taxonomy
  "open_set_score": 0.37,                  // higher = less like any known class
  "reason": "Confidence 81% is below the accept threshold 93%. A person should confirm this one.",
  "thresholds": {"accept": 0.93, "reject": 0.41, "unknown": 1.69, "temperature": 1.42},
  "material_reliance": 0.58                // share of material-branch evidence in the fused feature
}
```

(Values above are illustrative.) Act on `decision`; log the whole response.

## 2. What the thresholds mean and how to change them

All thresholds are fitted on the validation split of known classes (`scripts/calibrate.py`) and stored in
`calibration.json`:

| Threshold | Default rule | Change it with |
|---|---|---|
| unknown | 95% of known validation waste stays below it | `--set calibration.tpr_target=0.97` (fewer false rejects, more unknowns slip through) |
| accept | loosest confidence at which validation error of accepted items is <= 2% | `--set calibration.target_risk=0.01` (stricter: fewer automatic decisions, fewer errors) |
| reject | below it the model is more often wrong than right | derived automatically |

```bash
python scripts/calibrate.py --run-dir runs/taranet --data-dir work/data --set calibration.target_risk=0.01
python scripts/evaluate.py  --run-dir runs/taranet --data-dir work/data   # check the new operating point
python scripts/export_artifacts.py --run-dir runs/taranet --data-dir work/data
```

No retraining is needed to move thresholds. Check the new accept / review / reject rates in `results.md` before
deploying: a stricter accept threshold sends more items to the review queue.

## 3. Adapting to a new site (new camera, new lighting, new waste mix)

Calibration is only valid for data that looks like the validation data. At a new site:

1. Collect a few hundred images from the site, label them (the REVIEW queue is a natural source).
2. Add them as a dataset in the data config with `role: train` (they then also enter validation and test).
3. Re-run `prepare_data.py`, then `run_experiments.py --only taranet --force`, then export.

If retraining is not possible right away, re-fitting only the calibration on labelled site images already restores
honest confidence: put them in the validation split and run `calibrate.py`.

## 4. Adding a class or a dataset

* New dataset: add it under `datasets:` in the data config, run `scripts/inspect_labels.py`, add overrides for
  unmapped labels, then prepare and train.
* New known class (for example "e-waste" as a sorted stream): add it to `KNOWN_CLASSES` in `data/taxonomy.py`, map
  its labels there instead of to `unknown`, retrain. Remove the family from `UNKNOWN_FAMILIES`.

## 5. What to monitor in production

| Signal | Why |
|---|---|
| Share of REVIEW and REJECT per day | a jump means the input changed (new camera, dirty lens, new waste stream) |
| Share flagged unknown | rising values point to a new kind of item worth adding to the taxonomy |
| Accuracy of ACCEPT decisions, from spot checks | should stay near 1 - target_risk; if not, re-calibrate |
| Reviewer corrections | the best data for the next retraining round |

## 6. Known failure modes

* Several items in one photo: the model classifies the image as a whole. Crop items first (a detector, or the
  sorting line's own segmentation).
* Composite packaging (Tetra Pak, blister packs) is ambiguous by nature; expect REVIEW.
* Images far from the training distribution in style (drawings, screenshots) are usually flagged unknown, which is
  the intended behaviour.
