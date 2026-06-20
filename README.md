# Fraud Detection Training Pipeline

A fraud-detection model training pipeline for xFusionCorp Industries' ML platform. The pipeline validates input data, tunes two model families with Optuna, selects the best candidate against a release threshold, registers it in the MLflow Model Registry under a release-lane alias, and produces a consolidated training report — all behind a single `make` command.

## Overview

```
data/train.csv
      │
      ▼
validate_data.py  ──▶ reports/validation_status.json
      │
      ▼
   tune.py         ──▶ MLflow experiment "fraud-detection-tuning"
      │                (10 Optuna trials, RandomForest + GradientBoosting)
      ▼
select_model.py    ──▶ reports/selection.json
      │
      ▼
  register.py      ──▶ MLflow Model Registry: "fraud-detector"
      │                (alias: staging)
      ▼
   report.py        ──▶ reports/training_report.json
```

## Requirements

- Python 3
- MLflow tracking server running locally on port `5000`
- Python packages: `mlflow`, `optuna`, `scikit-learn`, `pandas`

Start the tracking server (if not already running):

```bash
mlflow server --host 0.0.0.0 --port 5000
```

## Project Structure

```
fraud-detection/
├── Makefile
├── data/
│   └── train.csv              # 200-row synthetic binary-classification dataset
├── src/
│   ├── validate_data.py       # Stage 1 — schema + null-check gate
│   ├── tune.py                 # Stage 2 — Optuna hyperparameter search
│   ├── select_model.py         # Stage 3 — winning-run selection
│   ├── register.py             # Stage 4 — Model Registry registration
│   └── report.py               # Stage 5 — training report aggregation
└── reports/                    # generated at runtime
    ├── validation_status.json
    ├── selection.json
    └── training_report.json
```

## Usage

Run the full pipeline end-to-end:

```bash
make train-pipeline
```

This runs all five stages in order:

1. `validate_data.py` — checks `data/train.csv` schema and nulls, writes `reports/validation_status.json`
2. `tune.py` — runs 10 Optuna trials across `RandomForest` and `GradientBoosting`, logging each as an MLflow run (`model_type`, `n_estimators`, `max_depth`, `f1_score`, fitted model artifact) to the `fraud-detection-tuning` experiment
3. `select_model.py` — picks the best run by `metrics.f1_score`, checks it against the release threshold, writes `reports/selection.json`
4. `register.py` — registers the selected run's model as `fraud-detector` in the MLflow Model Registry and assigns the `staging` alias
5. `report.py` — aggregates every upstream artifact into `reports/training_report.json`

Clean generated artifacts:

```bash
make clean
```

This removes the `models/` and `reports/` directories.

## Outputs

| File | Produced by | Contents |
|---|---|---|
| `reports/validation_status.json` | `validate_data.py` | dataset status, row/column check |
| `reports/selection.json` | `select_model.py` | winning `run_id`, `model_type`, `f1_score` |
| `reports/training_report.json` | `report.py` | `best_model`, `best_params`, `metrics`, `total_trials`, `validation_status` |

MLflow artifacts:

- **Experiment**: `fraud-detection-tuning` — at least 5 trial runs, each with `metrics.f1_score`
- **Registered model**: `fraud-detector` — at least one version, carrying the `staging` alias

## Verifying a run

```bash
cat reports/training_report.json
cat reports/selection.json
```

Open the MLflow UI (`http://localhost:5000`) to inspect:

- **Experiments → fraud-detection-tuning** — confirm trial runs and `f1_score` metrics
- **Models → fraud-detector** — confirm the registered version carries the `staging` alias

## Release threshold

The select stage enforces a minimum `f1_score` of `0.4` before a candidate can be promoted. Runs below this threshold cause `select_model.py` to exit non-zero and halt the pipeline.

## Notes

- Model artifacts are saved via scikit-learn's pickle/cloudpickle format through MLflow; only load registry models from trusted sources.
- Re-running `make train-pipeline` adds a new set of trial runs to the same experiment and registers a new model version on each registration call.
