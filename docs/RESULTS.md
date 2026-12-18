# Results

First full real-data run: Kaggle notebook
[`taranet-train-evaluate-and-deploy`](https://www.kaggle.com/code/prachyabiswas/taranet-train-evaluate-and-deploy),
version 1 (December 2026), 2 x T4 GPU, 2 h 23 min end to end. The tables below are copied from the `RESULTS.md`
that `scripts/aggregate_results.py` wrote in that run; nothing is estimated or typed in from elsewhere. Numbers
are percentages unless stated.

Every model was trained on the same data with the same sampler, schedule, early stopping, calibration and
evaluation. The ConvNeXt-Tiny baseline is TaraNet's own semantic backbone used alone, so TaraNet vs ConvNeXt-Tiny
isolates what the rest of the architecture adds. Baselines were trained without degradation augmentation and
without outlier exposure (`configs/baseline.yaml`).

## Data

| | Images |
|---|---|
| Collected from the five datasets (TACO as object crops: 3,876) | 41,658 |
| Kept after cleaning and de-duplication (exact and near duplicates, leakage into external sets) | 37,595 |
| Training / validation | 13,642 / 1,949 |
| Outlier-exposure images (battery, e-waste, footwear found in training sources) | 171 |
| Held-out unknown family (textile), never used in training in any form | 5,670 |

Training sources: TrashNet, TACO, Waste Segregation. External validation only: RealWaste, Garbage Classification.
Full breakdown in the run's `data_report.md`.

## 1. Main comparison

| Model | Internal acc. | Internal macro-F1 | Garbage Classification acc. | RealWaste acc. | External mean |
|---|---|---|---|---|---|
| **TaraNet** | **96.59** | **92.19** | **60.44** | 69.08 | **64.76** |
| ConvNeXt-Tiny | 96.02 | 90.71 | 58.81 | **69.87** | 64.34 |
| ResNet50 | 93.35 | 83.21 | 56.27 | 63.19 | 59.73 |
| EfficientNet-B0 | 93.81 | 85.94 | 51.46 | 58.50 | 54.98 |

TaraNet per class (internal F1): plastic 91.23, paper 88.34, glass 93.39, metal 92.76, organic 99.82, other 87.59.
Internal accuracy by source: TACO 83.91 (cluttered real scenes), TrashNet 95.65, Waste Segregation 99.57.
External macro-F1: Garbage Classification 55.35, RealWaste 62.01.

## 2. Robustness (nine degradations, severity 3)

| Model | Mean accuracy under degradation | Mean drop vs clean |
|---|---|---|
| **TaraNet** | **95.50** | **1.08** |
| ConvNeXt-Tiny | 93.57 | 2.45 |
| ResNet50 | 85.94 | 7.41 |
| EfficientNet-B0 | 81.10 | 12.71 |

## 3. Open set (items outside the six classes)

| Model | AUROC, softmax score | AUROC, TaraNet score | Unknown items rejected | Unknown items auto-accepted |
|---|---|---|---|---|
| TaraNet | 83.72 | 83.24 | 65.55 | 30.77 |
| **ConvNeXt-Tiny** | 93.24 | **95.58** | **96.09** | **3.89** |
| ResNet50 | 86.58 | 90.50 | 83.44 | 6.80 |
| EfficientNet-B0 | 74.58 | 81.55 | 73.01 | 8.67 |

Per unknown family, AUROC / rejected:

| Family | Seen during training as outliers? | TaraNet | ConvNeXt-Tiny |
|---|---|---|---|
| battery | yes (TaraNet only) | **90.43** / 79.58 | 86.52 / **83.17** |
| e-waste | yes (TaraNet only) | **98.68** / **97.14** | 88.44 / 85.71 |
| footwear | yes (TaraNet only) | 95.33 / 92.16 | **96.00** / **98.13** |
| textile | no (held out, n = 5,670) | 77.63 / 53.54 | **97.03** / **97.65** |

## 4. Calibration

| Model | ECE before temperature scaling | ECE after | Temperature |
|---|---|---|---|
| **TaraNet** | 2.65 | **0.55** | 1.558 |
| ConvNeXt-Tiny | 3.20 | 0.92 | 2.572 |
| ResNet50 | 1.21 | 0.59 | |
| EfficientNet-B0 | 3.58 | 0.70 | |

Internal test set. On the external datasets TaraNet's ECE falls from 30.29 to 24.59: temperature fitted on internal
validation data does not transfer to new photo conditions (see Limitations in the README).

## 5. Selective prediction

Risk = error rate among the items the model keeps; lower is better.

| Model | AURC | Risk at 100% coverage | 90% | 80% | 70% | 60% |
|---|---|---|---|---|---|---|
| TaraNet | 0.0048 | **3.41** | 1.54 | 0.77 | 0.29 | 0.13 |
| **ConvNeXt-Tiny** | **0.0042** | 3.98 | **1.20** | 0.58 | 0.40 | 0.21 |
| ResNet50 | 0.0061 | 6.65 | 2.42 | 0.74 | 0.07 | **0.00** |
| EfficientNet-B0 | 0.0058 | 6.19 | 2.45 | **0.55** | 0.07 | 0.04 |

TaraNet's deployed policy (accept if confidence >= 0.893 and not flagged unknown; reject if flagged unknown or
confidence <= 0.696): on the internal test set 92.94% of items are accepted, 2.26% go to review and 4.80% are
rejected, and accepted items are 97.98% correct. On the external datasets 69.76% are accepted.

The learned fusion gate gives the texture (material) branch a mean weight of 0.28 for metal up to 0.50 for
"other" (plastic 0.43, paper 0.39, glass 0.37, organic 0.44): the model leans on shape for metal and on texture
more for heterogeneous items.

## In-browser model (int8)

The public demo runs an int8-quantised ONNX version of TaraNet in the browser. `deploy/export_onnx.py` re-fitted
its temperature, prototypes and thresholds on its own validation outputs, then measured it.

| | Float model (PyTorch) | int8 model (browser) |
|---|---|---|
| Internal test accuracy (all 3,895 images) | 96.59 | 96.56 |
| Internal test macro-F1 | 92.19 | 92.19 |
| Known items auto-accepted (internal test) | 92.94 | 92.53 |
| Unknown items rejected | 65.55 (all 8,663) | 66.55 (random 2,000) |
| Unknown items auto-accepted | 30.77 (all 8,663) | 28.80 (random 2,000) |
| Accept / reject thresholds | 0.893 / 0.696 | 0.897 / 0.765 |
| Model file | 132.6 MB (fp32 ONNX) | 49.4 MB |

Quantisation costs 0.03 points of accuracy and leaves the decision rates within about one point.

## What the run shows

* **Closed set, robustness and calibration: TaraNet is best.** Highest internal accuracy and macro-F1, by far the
  smallest drop under degradations (1.08 points vs 2.45 for its own backbone), lowest calibrated ECE.
* **Cross-dataset generalisation: a tie with its own backbone.** External mean 64.76 vs 64.34; better on Garbage
  Classification, slightly worse on RealWaste. The extra machinery does not yet buy domain transfer.
* **Open set: TaraNet is worse, and the per-family table says why.** On the three families it saw as outliers it
  matches or beats the baseline (e-waste 98.68 vs 88.44 AUROC). On textile, the family held out to test true
  novelty, it drops to 77.63 while the baseline, trained with no outliers at all, reaches 97.03. Because textile is
  by far the largest unknown set, it dominates the pooled numbers. The first guess was that outlier exposure with
  only 171 images teaches the model to push away those specific families and pull other unfamiliar inputs toward
  the known classes. The no-outlier-exposure run below tested that guess; it explains only a small part of the gap.
* **Selective prediction: comparable.** TaraNet has the lowest risk at full coverage; ConvNeXt-Tiny has a slightly
  lower AURC.

## Ablation: TaraNet without outlier exposure

`ablation_no_unknown_simulation` (`train.use_oe=false loss.w_oe=0.0`), same data, same splits, same epochs (15), one
run on a Kaggle T4 x2. Everything below is read from that run's `results.md`. It is a single run with no repeats, so
differences of a point or two are within what a different seed could change.

| | TaraNet (with outlier exposure) | TaraNet without outlier exposure |
|---|---|---|
| Unknown items rejected (deployed policy) | 65.55 | 66.11 (policy table: 66.17) |
| Unknown items auto-accepted | 30.77 | 33.61 |
| AUROC, TaraNet score (pooled unknown) | 83.24 | 81.04 |
| battery, AUROC / rejected (shown as outliers in training only in the first column) | 90.43 / 79.58 | 79.91 / 71.75 |
| e-waste | 98.68 / 97.14 | 90.87 / 90.00 |
| footwear | 95.33 / 92.16 | 75.17 / 51.21 |
| textile (never seen), n = 5,670 | 77.63 / 53.54 | 83.15 / 70.07 |
| Internal accuracy | 96.59 | 95.79 |

What it shows:

* Outlier exposure does what it was meant to for the families it sees: battery, e-waste and footwear all detect
  clearly better with it (footwear by about 20 AUROC points).
* Removing it does **not** fix the weak spot. Textile improves from 77.63 to 83.15 AUROC and from 53.54 to 70.07
  rejected, but ConvNeXt-Tiny with no outlier training reaches 97.03 / 97.65. Pooled unknown rejection is unchanged
  (about 66%).
* So the 171 outlier images are not the main reason TaraNet misses textile. The remaining suspects are the open-set
  score itself (energy plus prototype distance, fitted on TaraNet's fused features) and the fusion architecture. Note
  that the ConvNeXt-Tiny baseline scores 95.58 AUROC with the same TaraNet score, so the score works on a plain
  backbone and the difference lies in the features TaraNet learns. Further outlier images were not added: this result
  does not support that as the next step, and every extra source would also need its own licence check.

## Not yet run

The remaining ablation models (one component removed at a time, other than outlier exposure) were not trained
because of the Kaggle GPU time budget. They are defined in `src/taranet/pipeline/experiments.py` and run with
`python scripts/run_experiments.py --suite ablations --data-dir work/data --runs-dir runs`.
