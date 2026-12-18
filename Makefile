# Local shortcuts. On Kaggle use notebooks/kaggle_train_and_deploy.ipynb instead.
DATA ?= work/data
RUNS ?= runs
CFG ?= configs/data_kaggle_resolved.yaml

.PHONY: install test mock smoke prepare core ablations results export app

install:
	pip install -e ".[app,dev]"

test:
	pytest -q

mock:
	python scripts/make_mock_datasets.py --out mock_data

# Whole pipeline on mock data in ~1 minute on a laptop CPU (checks the plumbing, not accuracy).
smoke: mock
	python scripts/prepare_data.py --config configs/data_mock.yaml --out work/mock_prepared --workers 2
	python scripts/run_experiments.py --only taranet baseline_resnet50 --config configs/taranet.yaml \
		--config configs/smoke.yaml --set model.backbone=resnet18 --data-dir work/mock_prepared --runs-dir work/mock_runs
	python scripts/aggregate_results.py --runs-dir work/mock_runs --out work/mock_results/RESULTS.md

prepare:
	python scripts/inspect_labels.py --config $(CFG)
	python scripts/prepare_data.py --config $(CFG) --out $(DATA) --workers 4

core:
	python scripts/run_experiments.py --suite core --data-dir $(DATA) --runs-dir $(RUNS)

ablations:
	python scripts/run_experiments.py --only taranet $$(python -c "from taranet.pipeline.experiments import SUITES; print(' '.join(SUITES['ablations']))") \
		--set train.epochs=8 --data-dir $(DATA) --runs-dir $(RUNS)_ablation

results:
	python scripts/aggregate_results.py --runs-dir $(RUNS) --out docs/RESULTS.md

export:
	python scripts/export_artifacts.py --run-dir $(RUNS)/taranet --data-dir $(DATA)

app:
	python app/app.py
