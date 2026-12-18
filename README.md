# TaraNet: Taxonomy-Aware Robust Adaptive Recognition Network

**Waste classification that knows when it does not know.**

[![CI](https://github.com/prachyabiswas/taranet-waste-recognition/actions/workflows/ci.yml/badge.svg)](https://github.com/prachyabiswas/taranet-waste-recognition/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

TaraNet classifies a photo of a waste item as **plastic, paper, glass, metal, organic** or **other**, and then
decides whether that answer is safe to act on:

| Decision | When | What a sorting line does |
|---|---|---|
| **ACCEPT** | known material, calibrated confidence above a validated threshold | sort automatically |
| **REVIEW** | plausible but uncertain | send to a person |
| **REJECT** | looks like none of the known classes (battery, electronics, textile, shoes), or the model is more likely wrong than right | do not sort automatically, inspect |

It is trained on three public datasets, tested on two more that it never sees during training, and shipped two
ways: a **[live demo that runs the model in your browser](https://huggingface.co/spaces/prachya1/TaraNet)**, and a
Python app with Grad-CAM and a JSON API for servers.

![The live demo: an accepted metal item (left) and a rejected pair of boots (right)](docs/img/demo.png)

*Two screenshots of the [live demo](https://huggingface.co/spaces/prachya1/TaraNet), using its built-in example photos
(from the public datasets listed under [Data and weights license](#data-and-weights-license)). They show the two
outcomes, not typical accuracy: footwear is one of the families the model saw as outliers in training, and on the
fully held-out textile family only about half of the items are rejected (see [`docs/RESULTS.md`](docs/RESULTS.md)).
Run times in the screenshot were measured on a busy laptop.*

> **Status.** Trained and evaluated on real data (37,595 images, 2 x T4 GPU on Kaggle), deployed as a free
> in-browser demo. Every number below comes from that run ([`docs/RESULTS.md`](docs/RESULTS.md)); the pipeline
> also runs end to end in CI on every commit, on mock data with the real datasets' folder layouts.

---

## 1. The problem

A classifier at a material recovery facility or in a smart bin will meet objects it was never trained on. A
standard CNN has no way to say "I don't know": it puts a lithium battery into "metal" or "other" with high
confidence, and the battery goes into the compactor. Published waste classifiers mostly report closed-set
accuracy on a single dataset. The research proposal behind this project names four gaps:

| # | Gap | TaraNet's answer | Code |
|---|---|---|---|
| 1 | Every dataset uses different class names; models do not transfer between datasets | Unified taxonomy mapping and domain-adversarial training (GRL); evaluation on two unseen datasets | [`data/taxonomy.py`](src/taranet/data/taxonomy.py), [`models/heads.py`](src/taranet/models/heads.py) |
| 2 | Plastic and glass bottles share a shape; dirt, blur and darkness break models | A separate shallow **material** branch (texture, gloss, edges), cross-attention fusion, paired clean / degraded training with a feature-consistency loss | [`models/branches.py`](src/taranet/models/branches.py), [`models/fusion.py`](src/taranet/models/fusion.py), [`data/degradations.py`](src/taranet/data/degradations.py) |
| 3 | Closed-set models force unknown items into known bins | Open-set score (logit energy + distance to class prototypes), outlier exposure on reserved out-of-taxonomy images | [`calibration.py`](src/taranet/calibration.py), [`losses.py`](src/taranet/losses.py) |
| 4 | Confidence scores are not probabilities | Temperature scaling, then a validated ACCEPT / REVIEW / REJECT policy | [`calibration.py`](src/taranet/calibration.py) |

## 2. Architecture

```mermaid
flowchart LR
    X[Waste photo] --> S[Semantic branch<br/>ConvNeXt-Tiny, stride 32<br/>shape and context]
    X --> M[Material branch<br/>ResNet-18 stages 1-2 + oriented Gabor bank<br/>stride 16, texture and surface]
    S --> CA[Bidirectional cross-attention<br/>+ learned per-channel gate]
    M --> CA
    CA --> F[F_fused]
    F --> C[Cosine classifier<br/>6 known classes]
    C --> T[Temperature scaling]
    F --> O[Open-set score<br/>energy + prototype distance]
    T --> D{ACCEPT / REVIEW / REJECT}
    O --> D
    F -. training only .-> G[GRL + dataset classifier]
    F -. training only .-> K[Consistency with the degraded view]
```

* **Semantic branch** (Step 6): a deep pretrained backbone sees the whole object.
* **Material branch** (Step 6): only the early, high-resolution stages of a CNN (where filters respond to texture,
  not object identity), plus a fixed bank of quadrature Gabor filters at 0/45/90/135 degrees.
* **Cross-attention fusion** (Step 7): semantic tokens query material tokens and the reverse; a learned gate decides,
  per image and per channel, how much to trust each. The gate is reported per class, so the fusion can be inspected.
* **Training** (Steps 4, 5, 8, 11): every image is seen clean and degraded (blur, motion blur, noise, low light,
  over-exposure, occlusion, dirt, deformation, JPEG). Loss = cross-entropy on both views + cosine consistency of
  their fused features + domain-adversarial loss through a gradient reversal layer + an outlier-exposure loss on
  reserved out-of-taxonomy images.
* **After training** (Steps 10, 12, 13): temperature, class prototypes, the unknown threshold and the accept /
  reject thresholds are all fitted on the validation split of *known* classes only. No unknown image is used to tune
  anything.

Step-by-step mapping of the proposal to the code: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

## 3. Data

| Dataset | Role | Notes |
|---|---|---|
| [Waste Segregation Image Dataset](https://www.kaggle.com/datasets/aashidutt3/waste-segregation-image-dataset) | training source | folder labels mapped to the taxonomy |
| [TrashNet](https://www.kaggle.com/datasets/feyzazkefe/trashnet) | training source | 6 classes, white background |
| [TACO](https://www.kaggle.com/datasets/kneroma/tacotrashdataset) | training source | a *detection* dataset: every annotated object is cropped with context; crops of one photo always share a split |
| [RealWaste](https://www.kaggle.com/datasets/joebeachcapital/realwaste) | external validation only | never used for training, tuning or calibration |
| [Garbage Classification](https://www.kaggle.com/datasets/mostafaabla/garbage-classification) | external validation only | never used for training, tuning or calibration |

**Unified taxonomy.** About 90 raw labels across the five datasets ("Corrugated carton", "brown-glass", "Food Organics", ...) map to six
classes, keeping the original label as a fine-grained sub-category. Batteries, e-waste, textiles and footwear are
*out of taxonomy*: they are never a training class and form the open-set test. Run
`scripts/inspect_labels.py` to see the mapping of every label in your download.

**Leakage control** ([`pipeline/prepare.py`](src/taranet/pipeline/prepare.py)). Public waste datasets re-upload each
other's images. Every image is verified and compared with every other one (exact MD5 + all-pairs 32x32 thumbnail
correlation). Near-duplicates always land in the same split, an external-validation image that duplicates a
training image is removed, and duplicates with conflicting labels are dropped. The data report lists every removed
image and the reason. Split: 70 / 10 / 20, group-aware, stratified by dataset and class.

**Open-set protocol.** Out-of-taxonomy images found in the training sources (TACO batteries and shoes, e-waste)
are used for outlier exposure. The **textile** family is held out completely, so the open-set test includes a
family the model has never seen in any form, and results are reported per family.

## 4. Results

Held-out test data, same training recipe and evaluation for every model. ConvNeXt-Tiny is TaraNet's own semantic
backbone alone, so the gap between the two is what the rest of the architecture adds. Full tables, per-family
open-set results and the policy's operating point: [`docs/RESULTS.md`](docs/RESULTS.md).

| Model | Internal acc. | Macro-F1 | External acc. (2 unseen datasets) | Acc. under 9 degradations (drop) | Open-set AUROC | ECE after calibration |
|---|---|---|---|---|---|---|
| **TaraNet** | **96.59** | **92.19** | **64.76** | **95.50 (1.08)** | 83.24 | **0.55** |
| ConvNeXt-Tiny | 96.02 | 90.71 | 64.34 | 93.57 (2.45) | **95.58** | 0.92 |
| ResNet50 | 93.35 | 83.21 | 59.73 | 85.94 (7.41) | 90.50 | 0.59 |
| EfficientNet-B0 | 93.81 | 85.94 | 54.98 | 81.10 (12.71) | 81.55 | 0.70 |

What this shows, good and bad:

* **Robustness is the clearest win.** Under blur, noise, low light, dirt, occlusion and five other degradations,
  TaraNet loses 1.08 points; its own backbone loses 2.45, ResNet50 7.41, EfficientNet-B0 12.71.
* **Accuracy and calibration are best**, and the deployed policy accepts 92.94% of test items automatically with
  97.98% of those correct.
* **Transfer to new datasets is a tie** with its backbone (64.76 vs 64.34): the extra components do not yet buy
  domain generalisation.
* **Open-set detection is worse, and the cause is still open.** TaraNet beats the baseline on the unknown families it
  saw as outliers in training (e-waste AUROC 98.68 vs 88.44), but on textile, the family held out to test true
  novelty, it falls to 77.63 vs 97.03, and textile is most of the unknown test set. A run without outlier exposure
  (one run, `docs/RESULTS.md`) raises textile only to 83.15 AUROC while it lowers the three seen families, so the 171
  outlier images are not the main cause. The open-set score or the fused features are the next suspects.

## 5. Use it

### Run the whole pipeline locally on mock data (CPU, about a minute)

```bash
pip install -e ".[app,dev]"
pytest -q          # unit tests + end-to-end test on mock data
make smoke         # mock data -> prepare -> TaraNet + a baseline -> results tables
```

### Train on the real data (Kaggle, free GPU)

Open [`notebooks/kaggle_train_and_deploy.ipynb`](notebooks/kaggle_train_and_deploy.ipynb) on Kaggle, attach the
five datasets, turn on GPU and Internet, and Run All. It locates the datasets, checks the label mapping,
prepares the data, trains and evaluates TaraNet and the baselines, writes the results tables, and deploys the app.
Details: [`docs/REPRODUCE.md`](docs/REPRODUCE.md).

### Deploy

* **In the browser, free** (static Hugging Face Space): `python deploy/export_onnx.py ...` exports an int8 ONNX
  model (49 MB, down from 133 MB), re-fits the thresholds for it and measures it; `python deploy/push_static_space.py
  --space-id prachya1/TaraNet` publishes the page. Photos never leave the visitor's device.
* **On a server, with Grad-CAM and a JSON API**: `docker build -f deploy/Dockerfile -t taranet-app . && docker run
  -p 7860:7860 taranet-app`

See [`docs/DEPLOY.md`](docs/DEPLOY.md).

### Call the API (server deployment)

```python
from gradio_client import Client, handle_file

client = Client("http://your-server:7860")
result = client.predict(handle_file("item.jpg"), api_name="/predict")
print(result["decision"], result["label"], result["confidence"], result["reason"])
```

Response fields, thresholds, retraining and monitoring: [`docs/HANDOVER.md`](docs/HANDOVER.md).

## 6. Repository layout

```
configs/              taranet.yaml (model + training), baseline.yaml, smoke.yaml, data_*.yaml
src/taranet/
  data/               taxonomy, dataset discovery, TACO cropping, de-duplication, splits, degradations, datasets
  models/             semantic / material branches, cross-attention fusion, GRL, cosine classifier, baselines
  losses.py           consistency, outlier exposure, GRL schedule
  calibration.py      temperature scaling, open-set score, accept / review / reject policy
  metrics.py          accuracy, macro-F1, ECE, Brier, AUROC, FPR@95, risk-coverage, AURC
  inference.py        single-image predictor with Grad-CAM (used by the app)
  pipeline/           prepare, inspect_labels, train, calibrate, evaluate, experiments, aggregate, export
scripts/              command-line entry points for every pipeline step
app/app.py            Gradio web app + JSON API (server deployment)
web/                  in-browser demo: page, decision logic (calib.js), ONNX Runtime Web
deploy/               ONNX export, static and Gradio Space publishing, browser check, Dockerfile
notebooks/            Kaggle notebook: real data -> results -> deployed app
tests/                unit tests and an end-to-end test on mock data (run in CI)
docs/                 architecture mapping, reproduction, deployment, handover, results
```

## 7. Design decisions

* **Thresholds are fitted on known validation data only.** The unknown threshold keeps 95% of known validation
  waste; the ACCEPT threshold is the loosest one whose validation error is at most 2%. Unknown test images are never
  used to choose them, so open-set numbers are not tuned on the test.
* **Leakage is removed before anything is trained.** The mock data deliberately contains copies of training
  images inside an external dataset; the end-to-end test asserts that all of them are removed.
* **Stop-gradient on the clean view in the consistency loss.** Degraded features move toward clean ones, not the
  reverse, so the clean representation does not lose detail to accommodate bad images.
* **Cosine classifier.** Normalised features give a clean angular space, which the prototype part of the open-set
  score relies on.
* **One unknown family held out of outlier exposure.** Without it, the open-set test would only measure families the
  model was shown as outliers.
* **Fair baselines.** Same data, sampler, schedule, calibration and evaluation; the only difference is the model.

## 8. Limitations

* **Unfamiliar item types that were never shown as outliers can be accepted.** In the real-data run, 30.77% of
  unknown test items would have been sorted automatically, mostly textiles (see Results).
* **Confidence is not calibrated for new photo conditions.** ECE on the two external datasets is 24.59 after
  temperature scaling, against 0.55 on the internal test set. Re-fitting the calibration on a few hundred labelled
  images from a new site is the fix (see the handover guide).
* Results depend on the label quality of public datasets; the taxonomy mapping of the Waste Segregation dataset
  must be checked with `scripts/inspect_labels.py` on the actual download.
* The model classifies one item per image. Mixed piles need a detector in front (TACO's boxes are a starting point).
* Two of the proposal's twelve baselines (FMSDTD + CNN + SVM, ResSeMo) are published systems without public code;
  they are not reimplemented here, and the results tables only contain models that were actually run.

## 9. Author

**Prachya Biswas**, Computer Science, BRAC University, Dhaka.
Research Secretary, ML & AI Research Lab, Bangladesh.
[GitHub](https://github.com/prachyabiswas) ·
[LinkedIn](https://www.linkedin.com/in/prachya-biswas-06715932a) ·
[Portfolio](https://prachyabiswas.com)

Related work:

* **[Vangari AI](https://github.com/prachyabiswas/vangari-ai)** (IDSOL 2026, team project): smart-bin waste
  classification and waste marketplace; I worked on the data-science side. TaraNet starts from what a closed-set
  3-class bin classifier cannot do: refuse unknown items, report honest confidence, and work on someone else's data.
* **[AstraFlame](https://github.com/prachyabiswas/NASA-Space-Apps-2026)**, NASA Space Apps Challenge 2026,
  Global Nominee. As Data Science Lead I built the data pipeline and ML model on NASA microgravity combustion
  datasets behind a [deployed dashboard](https://nasa-space-apps-2026-five.vercel.app/) that ranks spacecraft
  fire risk.
* **[MediSense BD](https://github.com/prachyabiswas/medisense-bd)**: data scientist on a national health and
  epidemic forecasting platform; implemented the TRACE forecasting model.
* **[NullCal-gLM](https://github.com/prachyabiswas/imlo-2026)** (International Machine Learning Olympiad 2026, with
  co-authors from BUET): a training-free calibration fix for shortcut behaviour in genomic language models. The
  same concern, confidence that can be trusted, drives TaraNet's calibration and selective prediction.
* ML workshops at CUET and the University of Chittagong for the ML & AI Research Lab with the IEEE student branches.

## 10. References

Waste-classification work compared in the proposal:

1. Al-Shamasneh, A. R., Alkahtani, H. K., Alramouni, S., & Jalab, H. A. (2026). A hybrid deep learning framework with fractional multi-scale directional texture features for automated waste classification. *Scientific Reports*. https://doi.org/10.1038/s41598-026-71746-1
2. Liu, T., Li, B., & Wang, Z. (2026). ResSeMo: Deep convolutional neural network integration for high-accuracy waste classification and efficient processing. *Scientific Reports*. https://doi.org/10.1038/s41598-026-45814-5
3. Nguyen, N.-B.-Q., Do, T.-M., Phan, C.-T., & Phan, T.-T.-H. (2026). Towards accurate and efficient waste image classification: A hybrid deep learning and machine learning approach. *Ain Shams Engineering Journal, 17*, 104062. https://doi.org/10.1016/j.asej.2026.104062
4. Verber, D., Grneva, T., & Dugonik, J. (2026). Image-based waste classification using a hybrid deep learning architecture with transfer learning and edge AI deployment. *Mathematics, 14*(7), 1176. https://doi.org/10.3390/math14071176

Methods used:

* Ganin & Lempitsky (2015). Unsupervised domain adaptation by backpropagation. ICML. (gradient reversal)
* Guo, Pleiss, Sun & Weinberger (2017). On calibration of modern neural networks. ICML. (temperature scaling)
* Geifman & El-Yaniv (2017). Selective classification for deep neural networks. NeurIPS. (risk-coverage)
* Hendrycks, Mazeika & Dietterich (2019). Deep anomaly detection with outlier exposure. ICLR.
* Hendrycks & Dietterich (2019). Benchmarking neural network robustness to common corruptions and perturbations. ICLR.
* Liu, Wang, Owens & Li (2020). Energy-based out-of-distribution detection. NeurIPS.
* Selvaraju et al. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. ICCV.

Datasets: TrashNet (Yang & Thung, 2016), TACO (Proença & Simões, 2020), RealWaste (Single, Iranmanesh & Raad, 2023),
and the Kaggle uploads linked above. Each dataset keeps its own license; this repository contains none of their images.

## License

The code is MIT. See [LICENSE](LICENSE).

### Data and weights license

The trained weights, and the demo that serves them, are a separate matter from the code. They were fitted on images
from public datasets that each keep their own licence, as shown on their Kaggle pages when this was built:

| Source | Licence label shown there |
|---|---|
| Waste Segregation Image Dataset (aashidutt3) | CC BY-NC-SA 4.0 (non-commercial, share-alike) |
| TrashNet (feyzazkefe) | Unknown |
| TACO (kneroma) | Other (specified in description); the images are hosted on Flickr |
| RealWaste (joebeachcapital) | CC BY 4.0 |
| Garbage Classification (mostafaabla) | Open Database (database), (c) original authors (contents) |

Because one source is non-commercial, treat the weights, the Hub model repo and the demo as **non-commercial research
material** until the licensing is clarified. This is a cautious reading and not legal advice. The split manifest, with no
images, is in `scripts/make_dataset_card.py`'s output; the datasets themselves are not redistributed here.
