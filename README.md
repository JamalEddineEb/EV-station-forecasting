# EV Plug Occupancy Forecaster

Forecasts how many charging plugs are occupied at the Caltech and
JPL garages (ACN-Data) over the next 4 hours, every 15 minutes, with an 80% interval. The input is the last 7 days
(672 steps) of occupancy plus the calendar of the 16 target steps.

This README maps every milestone report to the code that produced its numbers and figures. The reports are in
`milestones/`.

**Start with `overview.ipynb`.** It shows the headline tables and figures of every milestone, read from the files
saved in `outputs/` (it recomputes nothing and runs in a few seconds), and names the notebook or script behind each
one.

## Setup

The Milestone 2 and 3 results were produced with Python 3.8.20, PyTorch 1.12.1 and scikit-learn 1.3.2. Any recent
Python 3.8 to 3.11 environment with these packages works:

```bash
python -m pip install "numpy>=1.20,<2" "pandas>=1.5,<2" matplotlib holidays \
  jupyterlab ipykernel torch scikit-learn threadpoolctl joblib psutil
```

Run every command and notebook **from the repository root**; all paths are relative to it. The raw data
(`acn_dataset/`, one JSON file per site and month, CC BY 4.0) is included, and every intermediate result is saved in
`outputs/`, so each step can be checked on its own without re-running the previous ones.

## Repository layout

```
overview.ipynb                       headline results of every milestone, read from outputs/
data_audit.ipynb                 M1  cleaning, occupancy target, features, windows, split
src/models/                      M2  DLinear, GRU (train_neural.py), Ridge (train_ridge.py), profiling helpers
src/model_selection/             M2  baselines (persistence, seasonal naive), Split-CQR calibration, model comparison
src/benchmark_models.py          M2  training / inference benchmark of all models
dlinear_stresstest.ipynb         M3  stress tests (Sections 1.5-1.8)
src/train_robust.py, src/benchmark_robustness.py, src/generate_diagnostics.py,
src/reliability.py, src/adversarial.py
                                 M3  robustness and reliability benchmark (Section 2)
monitoring_data_quality.ipynb,
monitoring_model_quality.ipynb   M3  monitoring (Section 3)
src/simulate_data_drift.py       M3  Time-of-Use drift and retraining (Section 4)
continual_learning_hitl.ipynb   M4  continual learning + human in the loop
docs/ROBUSTNESS.md               M3  detailed write-up of the robustness methods
archive/                             work not used by the submitted reports (see archive/README.md)
```

## Milestone 1: problem and data

| Report | Code | Output |
|---|---|---|
| Sessions per site and year (Table 2), missingness, duplicates, outliers, duration histogram (Fig. 1), correlations (Fig. 2) | `data_audit.ipynb`, sections 1-6 | `outputs/tables/` (`sessions_per_site_year.csv`, `missingness.csv`, `summary_stats.csv`) |
| Occupancy target, calendar features, sliding windows, zero-period filter, 70/15/15 split (Section 3) | `data_audit.ipynb`, sections 7-11 | `outputs/caltech_occupancy_data.npz`, `outputs/jpl_occupancy_data.npz` |

Open `data_audit.ipynb` and run all cells. The two `.npz` files hold `{train,val,test}_X_hist` (N × 672),
`{train,val,test}_X_cal` (N × 16 × 5), `{train,val,test}_y` (N × 16), the forecast origins and the timestamps. Every
later step reads them.

## Milestone 2: model selection

| Part | Code |
|---|---|
| DLinear and GRU (pinball loss on the 10/50/90% quantiles, per-window scaling by last-day mean + 0.5) | `src/models/train_neural.py` |
| Ridge regression on the 672 steps + 16 × 5 calendar values | `src/models/train_ridge.py` |
| Persistence and seasonal-naive baselines | `src/model_selection/baselines.py` |
| Split-CQR calibration of the 80% interval, per lead time | `src/model_selection/conformal.py` |
| Horizon-by-horizon comparison of saved forecasts | `src/model_selection/compare_models.py` |
| Accuracy, training cost, latency, memory, INT8 (the M2 numbers: DLinear MAE 0.921 Caltech / 1.806 JPL) | `src/benchmark_models.py` |

```bash
# train once and save checkpoints + forecasts (writes outputs/dlinear.pt, gru.pt, ridge.joblib, *_predictions.npz)
python src/models/train_neural.py --data outputs/caltech_occupancy_data.npz
python src/models/train_ridge.py  --data outputs/caltech_occupancy_data.npz
python -m src.model_selection.compare_models --data outputs/caltech_occupancy_data.npz

# benchmark (trains every model in its own subprocess, then measures it)
python src/benchmark_models.py --data outputs/caltech_occupancy_data.npz --outdir outputs/benchmark_caltech
python src/benchmark_models.py --data outputs/jpl_occupancy_data.npz     --outdir outputs/benchmark_jpl
```

The benchmark writes `benchmark_results.json`, `benchmark_report.md` (saved in the repository as
`benchmark_report_{site}.md`), `ridge.joblib` and the test forecasts of every model in `forecasts/`. Latency and memory
depend on the machine (the saved run used one CPU thread and an A100 for training).

## Milestone 3: failures, robustness, monitoring and adaptation

| Report section | Code | Model used | Output |
|---|---|---|---|
| 1.5-1.8 Stress tests (Table 1, Fig. 1) | `dlinear_stresstest.ipynb` | `outputs/dlinear.pt` | `outputs/stress_test/` |
| 2 Robustness benchmark (Table 2, Table 3) | `src/benchmark_robustness.py` | `outputs/dlinear_{site}.pt`, `outputs/dlinear_{site}_robust.pt`, `outputs/benchmark_{site}/ridge.joblib` | `outputs/tables/benchmark_*_{site}.csv`, `failure_cases_extracted_{site}.csv` |
| 2.4 Diagnostics (Figs. 2-7) | `src/generate_diagnostics.py` | same as above | `outputs/figures/{caltech,jpl}/`, copied to `outputs/figures/*_{site}.png` |
| 3 Data-quality monitoring (Tables 4, 6, 7, Fig. 8) | `monitoring_data_quality.ipynb` | – | `outputs/monitoring/` |
| 3 Model-quality monitoring (Table 8, Fig. 9) | `monitoring_model_quality.ipynb` | benchmark forecasts `outputs/benchmark_{site}/forecasts/` | `outputs/monitoring/` |
| 4.3 Time-of-Use drift and retraining (Table 9, Figs. 10-12) | `src/simulate_data_drift.py` | `outputs/dlinear_{site}.pt` + Ridge, combined by a learned stacking meta-learner | `outputs/tables/data_drift_*.csv`, `outputs/figures/data_drift_*.png` |

```bash
# stress tests: run dlinear_stresstest.ipynb (uses outputs/dlinear.pt from train_neural.py above)

# robustness benchmark
python src/train_robust.py --site all              # jitter-augmented DLinear (sigma = 0.03) -> outputs/dlinear_{site}_robust.pt
python src/benchmark_robustness.py --site all      # Table 2 / Table 3
python src/generate_diagnostics.py --site all      # Figures 2-7

# monitoring: run monitoring_data_quality.ipynb, then monitoring_model_quality.ipynb (needs the M2 benchmark forecasts)

# drift and adaptation
python src/simulate_data_drift.py --site all       # Table 9, Figures 10-12
```

`src/evaluate_adversarial.py` and `src/evaluate_reliability.py` are standalone versions of the attack and
reliability experiments (supporting work, not the source of the report tables).

## Milestone 4: continual learning and human in the loop

| Report | Code | Output |
|---|---|---|
| Sections 1.4 and 2.4 (Tables 5-13 and 16, Fig. 1): 127-day JPL replay, 7 policies × 3 seeds, ablations, operator effort, backward transfer. Figs. 2 and 3 of the report plot the numbers of Tables 7 and 8. | `continual_learning_hitl.ipynb` | `outputs/continual/` (`summary_jpl.csv`, `daily_jpl.csv`, `events_jpl.csv`, `effort_jpl.csv`, `mae_per_day_jpl.png`) |

The M4 report calls this notebook `continual_learning_hitl2.ipynb`; it was renamed to
`continual_learning_hitl.ipynb` after submission (same content).

The notebook trains every challenger itself with the Milestone 2 code (`DLinear`, `fit` from
`src/models/train_neural.py`) and runs the 21 policy × seed runs in parallel with joblib. Section 8 is the long step;
everything after it reads the saved CSV files, so the results can be inspected without re-running the simulation.

## Which DLinear is which

The reports compare models inside each experiment, and different experiments were run with different, separately
trained DLinear checkpoints. Their Caltech test MAEs therefore differ slightly:

| Used in | Checkpoint | Caltech MAE | How it was made |
|---|---|---|---|
| M2 benchmark, M3 model-quality monitoring | trained inside `benchmark_models.py` (forecasts saved in `outputs/benchmark_{site}/forecasts/`) | 0.921 | `src/benchmark_models.py` (lr 1e-3) |
| M3 stress tests | `outputs/dlinear.pt` | 0.890 | `src/models/train_neural.py` (lr 1e-4) |
| M3 robustness benchmark, M3 drift experiment | `outputs/dlinear_caltech.pt`, `outputs/dlinear_jpl.pt` | 0.904 | saved DLinear state dicts trained with the Milestone 2 training code (`fit` in `train_neural.py`) |
| M3 drift experiment, "stacking" rows | DLinear above + Ridge, learned stacking meta-learner | 0.927 | `src/simulate_data_drift.py` |
| M3 robustness benchmark, "stacking ensemble" rows | DLinear above + Ridge, 50/50 average | 0.900 | `src/benchmark_robustness.py` |
| M4 | retrained every time inside the replay | – | `continual_learning_hitl.ipynb` |

## Reproducibility notes

* Training is seeded (seed 42, or seeds 0-2 in M4), but GPU and CPU runs and different library versions do not give
  bit-identical weights. For example, retraining `outputs/dlinear.pt` on a CPU gives a clean stress-test MAE of 0.891
  instead of the reported 0.890, and every row of M3 Table 1 stays within 0.005.
* The random-noise and PGD attacks use a random start. The scripts are now seeded, but the M3 tables came from an
  unseeded run, so those rows can differ from the report by about ±0.03 MAE. The clean, abstention and sanitizer rows
  are deterministic and match exactly.
* Latency, throughput and memory figures depend on the hardware they were measured on.
