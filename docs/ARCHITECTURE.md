# From proposal to code

Every step of the TaraNet proposal, where it is implemented, and what was decided while implementing it.

## Phase I: data preparation

| Step | Proposal | Implementation |
|---|---|---|
| 1 | Multi-dataset collection, unified dataset | `taranet/pipeline/prepare.py::collect`; folder datasets via `data/sources.py`, TACO via `data/taco.py` |
| 2 | Preprocessing: corrupted files, duplicates, RGB, resize, normalise, leakage-safe split | `data/dedup.py` (verification, MD5, all-pairs thumbnail matching), `data/splits.py` (group-aware split), `data/dataset.py` (RGB, resize, ImageNet normalisation) |
| 3 | Unified taxonomy mapping with fine sub-categories | `data/taxonomy.py`: explicit tables per dataset, generic table, keyword rules, config overrides; `scripts/inspect_labels.py` |
| 4 | Dataset-aware domain adaptation | `models/heads.py::DomainHead` behind `GradientReversal`; domain = source dataset; lambda ramp in `losses.py::dann_lambda` |
| 5 | Realistic degradation augmentation | `data/degradations.py`: Gaussian blur, motion blur, Gaussian noise, low illumination, over-exposure, partial occlusion, dirt contamination, deformation (perspective + elastic), JPEG; 1-2 random ops at random severity per training image |

Decisions:

* **TACO is a detection dataset.** Each annotated object is cropped with 15% context, boxes under 40 px are skipped,
  EXIF orientation is handled like the TACO reference loader, and all crops from one photo share a split group.
* **Duplicate detection uses thumbnails, not perceptual hashes.** dHash was tried first; on product photos with flat
  white backgrounds (TrashNet) most hash bits come from background noise and resized copies were missed. All-pairs
  correlation of z-normalised 32x32 thumbnails (plus a brightness check) is exact and takes seconds as a chunked
  matrix product.
* **Split ratio.** The proposal text says "70-10-15", its Table 4.1 uses 70/10/20; 70/10/20 is used.

## Phase II: model

| Step | Proposal | Implementation |
|---|---|---|
| 6 | Dual feature extraction from paired clean / degraded images | `models/branches.py::SemanticBranch` (ConvNeXt-Tiny, last stage, stride 32) and `MaterialBranch` (ResNet-18 stages at stride 4 and 8 + `DirectionalTextureStem`, fused to stride 16). Clean and degraded views go through the network as one batch (`engine.py::train_one_epoch`) |
| 7 | Adaptive material-semantic cross-attention + GRL domain branch | `models/fusion.py::AdaptiveCrossAttentionFusion`: bidirectional multi-head cross-attention with 2D sine-cosine positions, mean pooling, per-channel sigmoid gate `F = g*m + (1-g)*s` initialised at g = 0.5 |
| 8 | Robust feature learning: consistency of fused features | `losses.py::consistency_loss`: `1 - cos(F_clean, F_degraded)` with stop-gradient on the clean view; plus cross-entropy on the degraded view |
| 9 | Known waste classification | `models/heads.py::CosineClassifier` (learned scale, capped at 64) |
| 10 | Open-set recognition | `calibration.py::Calibrator`: energy score + distance to class prototypes, each z-scored on validation data, averaged; threshold = 95th percentile of known validation scores |
| 11 | Unknown waste simulation (training only) | out-of-taxonomy images from the training sources become an outlier-exposure stream (`usage == "oe"`); `losses.py::outlier_exposure_loss`; families listed in `open_set.oe_exclude_families` (default: textile) are kept entirely for testing |
| 12 | Temperature scaling | `calibration.py::fit_temperature`: LBFGS on log T, NLL on known validation images; T clipped to [0.2, 10] to survive degenerate validation sets |
| 13 | Selective prediction | `calibration.py`: ACCEPT if confidence >= tau_accept (loosest threshold with validation error <= `target_risk`); REJECT if flagged unknown or confidence <= tau_reject (below it the model is more often wrong than right); REVIEW otherwise |

Sizes at 224 x 224 with the default config (dim 384): semantic branch 28.1 M parameters (49 tokens), material
branch 2.2 M (196 tokens), fusion 2.8 M, total 33.2 M.

## Phase III: evaluation

| Step | Proposal | Implementation (`pipeline/evaluate.py`) |
|---|---|---|
| 14 | External validation on RealWaste and Garbage Classification | accuracy, macro-F1 and confusion matrix per external dataset; these datasets are never used for training, early stopping, calibration or thresholds |
| 15 | Robustness under degradation | every degradation at severity 3 on the internal test set, fixed per-image seed |
| 16 | Open-set evaluation | known = internal test + external known images; unknown = out-of-taxonomy images from all datasets; AUROC and FPR@95 for softmax, energy, prototype and combined scores; rejection rate per family, flagged "seen as outlier in training" or "novel" |
| 17 | Confidence and selective prediction | ECE, Brier, NLL before and after T; reliability diagrams; risk-coverage, AURC, risk at 100/90/80/70/60% coverage; accept / review / reject rates on internal, external and unknown images |

## Baselines and ablations (`pipeline/experiments.py`)

Baselines are single timm backbones with a linear head, trained with the same data, sampler, schedule,
calibration and evaluation. Ablations switch off one component each:

| Ablation | Switch |
|---|---|
| without taxonomy mapping | `label_space=raw`: train on dataset-specific labels, sum their probabilities into the six classes for scoring |
| without domain adaptation | `model.use_grl=false` |
| without degradation augmentation | `train.use_degradation_aug=false` (removes the consistency loss too) |
| without consistency loss | `loss.w_cons=0` |
| without material branch / without semantic branch | `model.use_material=false` / `model.use_semantic=false` |
| concatenation instead of cross-attention | `model.fusion=concat` |
| without the directional filter bank | `model.use_texture_stem=false` |
| without unknown simulation | `train.use_oe=false` |

"Without temperature scaling" needs no extra run: every evaluation reports calibration before and after T.
