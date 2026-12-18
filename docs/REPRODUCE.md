# Reproducing the results

## On Kaggle (recommended: free GPU, datasets attach without downloading)

1. Import `notebooks/kaggle_train_and_deploy.ipynb` into Kaggle (Create -> New Notebook -> File -> Import Notebook).
2. Settings: Accelerator **GPU T4 x1** (or P100), Internet **On**.
3. Add Input -> Datasets:
   `aashidutt3/waste-segregation-image-dataset`, `feyzazkefe/trashnet`, `kneroma/tacotrashdataset`,
   `joebeachcapital/realwaste`, `mostafaabla/garbage-classification`.
4. Optional, for deployment: Add-ons -> Secrets -> `HF_TOKEN` (Hugging Face write token).
5. Run All.

The notebook stops early, with an explanation, if a dataset is missing or a label cannot be mapped. Fix a label by
adding it to `taxonomy_overrides` in `configs/data_kaggle_resolved.yaml` and re-running from that cell.

Outputs (Output panel): `results/RESULTS.md`, every run's `results.md` and `plots/`, the data report, and
`taranet_results.zip` with all of it plus the exported app artifacts.

Kaggle sessions stop after 12 hours. `run_experiments.py` skips experiments that already have a `results.json`,
so re-running after a stop only does the missing work (keep `/kaggle/working` by saving a version, or rerun).

## Anywhere else

```bash
pip install -e ".[app,dev]"
# 1. download the five datasets, then point configs/data_kaggle.yaml at them
#    (or let scripts/locate_kaggle_inputs.py --input-root <folder> find them)
python scripts/inspect_labels.py --config configs/data_kaggle.yaml
python scripts/prepare_data.py   --config configs/data_kaggle.yaml --out work/data --workers 8
# 2. TaraNet and the three core baselines
python scripts/run_experiments.py --suite core --data-dir work/data --runs-dir runs
# 3. ablations, all at the same shorter schedule as their TaraNet reference
python scripts/run_experiments.py --only taranet ablation_no_taxonomy ablation_no_domain_adaptation \
    ablation_no_degradation_aug ablation_no_consistency ablation_no_material_branch ablation_no_semantic_branch \
    ablation_concat_fusion ablation_no_texture_stem ablation_no_unknown_simulation \
    --set train.epochs=8 --data-dir work/data --runs-dir runs_ablation
# 4. tables and figures
python scripts/aggregate_results.py --runs-dir runs --out docs/RESULTS.md
python scripts/aggregate_results.py --runs-dir runs_ablation --out docs/ABLATIONS.md
```

Single steps, for debugging:

```bash
python scripts/train.py     --config configs/taranet.yaml --data-dir work/data --run-dir runs/taranet
python scripts/calibrate.py --run-dir runs/taranet --data-dir work/data
python scripts/evaluate.py  --run-dir runs/taranet --data-dir work/data
```

Any config value can be overridden: `--set train.batch_size=16 --set model.dim=256`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Could not create pretrained backbone` | Internet is off (Kaggle setting), or the machine cannot reach the Hugging Face Hub |
| `Unmapped labels found` | add them to `taxonomy_overrides`; `scripts/inspect_labels.py` shows each label and its mapping |
| CUDA out of memory | `--set train.batch_size=16` (also halves the outlier batch with `--set train.oe_batch_size=8`) |
| Data loading is the bottleneck | keep `cache_short_side: 288` in the data config (resized copies are written once) |
| A baseline crashes | the runner logs it and continues; re-run that one with `--only <name>` |

## Determinism

Seeds are fixed (`seed: 42`), splits are deterministic given the data, and robustness degradations use a fixed seed
per image. GPU kernels and data-loader worker scheduling still introduce small run-to-run differences.
