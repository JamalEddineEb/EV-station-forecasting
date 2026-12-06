# EV Station Occupancy Forecasting

`data_audit.ipynb` cleans Caltech and JPL charging-session data, creates occupancy plots and features, and prepares training, validation, and test datasets.

## One notebook per milestone

Each milestone has a notebook that answers the handout questions in order and contains the project code for that
milestone (copied unchanged from the working notebooks listed below, with their saved outputs). Run them from the
repository root, in order.

| Notebook | Milestone | Code from |
|---|---|---|
| `milestone_1_data_selection.ipynb` | 1 · Problem, data selection, data audit, feature engineering | `data_audit.ipynb` |
| `milestone_2_model_selection.ipynb` | 2 · Model selection, training, efficiency, deployment design | `final_demo.ipynb` (model parts) + saved results of `src/models/`, `src/benchmark_models.py` |
| `milestone_3_robustness_monitoring.ipynb` | 3 · Failures, stress tests, robustness/adversarial, monitoring, adaptation | `dlinear_stresstest.ipynb`, `final_demo.ipynb` (robustness), `monitoring_data_quality.ipynb`, `monitoring_model_quality.ipynb` + saved results of the `src/` robustness and drift scripts |
| `milestone_4_continual_learning_hitl.ipynb` | 4 · Continual learning, human in the loop, active learning, full-system summary | `continual_learning_hitl2.ipynb`, `hitl_active_learning.ipynb` |

## Dependencies

Use Python 3.11. Install the required packages:

```bash
python -m pip install \
  "numpy>=1.20,<2" "pandas>=1.5,<2" matplotlib holidays \
  jupyterlab ipykernel torch scikit-learn threadpoolctl joblib psutil
```

## How to run

1. Download or clone this repository and open a terminal in its root folder.
2. Start JupyterLab:

   ```bash
   python -m jupyterlab
   ```

3. Open `data_audit.ipynb` and select the Python environment with the dependencies installed.
4. Choose **Restart Kernel and Run All Cells** to prepare the occupancy datasets.

The notebook runs from the raw JSON files included in `acn_dataset/` and uses relative paths. Output folders are created automatically.

## Train and compare models

Run the commands below from the repository root after preparing the datasets:

```bash
python src/train_neural.py --data outputs/caltech_occupancy_data.npz
python src/train_ridge.py --data outputs/caltech_occupancy_data.npz
python src/compare_results.py --data outputs/caltech_occupancy_data.npz
```

The neural training command trains both DLinear and GRU. Model code lives in `src/models/`, while baselines and evaluation live in `src/model_selection/`. The comparison step writes persistence and seasonal-naive validation/test forecasts to `outputs/persistence_predictions.npz` and `outputs/seasonal_naive_predictions.npz`, alongside the comparison CSV and intervals for trained models. All prediction archives use the same keys: `val_pred`, `test_pred`, `y_val`, and `y_test`.

## Benchmark training and inference

Use the following command to train DLinear, GRU, and Ridge on the prepared Caltech dataset and generate a hardware-specific report:

```bash
python -m src.benchmark_models --data outputs/caltech_occupancy_data.npz
```

The report and JSON measurements are written to `outputs/benchmark/`. The script measures total fit time, epoch time, peak PyTorch GPU memory, process RSS, parameter count, checkpoint size, estimated forward-pass FLOPs, single-sample latency, batched latency/throughput, test-set accuracy, and CPU dynamic-INT8 quantization impact. It measures the available GPU and CPU inference paths, if CUDA is available. ONNX, distillation, and energy results are identified as not measured unless explicitly implemented. Run the command in the intended Python environment and on the target device; hardware contention and software versions affect results.

## Monitoring: data quality

`monitoring_data_quality.ipynb` checks whether the data feeding the forecaster is still healthy. It replays each site's test period week by week (schema, missing data, invalid values, new chargers, drift vs training and vs the last 4 weeks), then repeats the Caltech replay with seven injected problems to show each check catches its problem. Run it after `data_audit.ipynb`; everything is in the notebook and results go to `outputs/monitoring/`.

`monitoring_model_quality.ipynb` checks whether the forecasts are still good. It replays the saved DLinear test forecasts day by day against the Milestone 2 SLOs (rolling 7-day MAE vs seasonal naive, 80% interval coverage, latency and freshness on a mock service log), applies the response policy (page, recalibrate, roll back) and shows a broken release being rolled back automatically. Run it after the benchmark.
## Safety, Robustness, and Reliability Benchmark (Milestone 3)

Comprehensive quantitative robustness benchmarking, defensive telemetry sanitization, adversarial threat modeling (FGSM, PGD-7, Random Noise), conformal calibration (Split-CQR), selective forecasting abstention, and multi-model stacking across both Caltech ($C_{\max}=54$) and JPL ($C_{\max}=56$) charging hubs.

For detailed architecture, mathematical formulations, and failure mode analysis, see [docs/ROBUSTNESS.md](docs/ROBUSTNESS.md).

### Quick start commands:

1. **Train robust models** with time-series jittering augmentation:
   ```bash
   python src/train_robust.py --site all
   ```

2. **Run comprehensive quantitative robustness benchmark**:
   ```bash
   python src/benchmark_robustness.py --site all
   ```
   Exports primary task metrics, inference latency, hardware throughput, memory footprints, and failure case extraction to `outputs/tables/`.

3. **Generate visual diagnostic figures**:
   ```bash
   python src/generate_diagnostics.py --site all
   ```
   Generates robustness curves, confidence histograms, calibration diagrams, and unified cross-hub failure case trajectories in `outputs/figures/`.

4. **Run standalone adversarial and reliability evaluations**:
   ```bash
   python src/evaluate_adversarial.py --site all
   python src/evaluate_reliability.py --site all
   ```

## Saved outputs

- `outputs/figures/`: Diagnostic plots, including `robustness_curves.png`, `confidence_histograms.png`, `calibration_diagrams.png`, and `failure_cases.png`.
- `outputs/tables/`: Quantitative benchmark tables (`benchmark_task_metrics_*.csv`, `benchmark_latency_*.csv`, `benchmark_model_sizes_*.csv`, `failure_cases_extracted_*.csv`).
- `outputs/caltech_occupancy_data.npz` and `outputs/jpl_occupancy_data.npz`: Training, validation, and test datasets.
- `outputs/*_predictions.npz`: Trained-model and baseline validation/test forecasts.
- `outputs/model_comparison.csv`: Horizon-by-horizon model metrics.
- `outputs/benchmark/benchmark_report.md` and `benchmark_results.json`: Hardware-specific performance results.

Saved outputs are included in the repository, for example [the occupancy plot](outputs/figures/occupancy_profiles.png) and [failure case trajectories](outputs/figures/failure_cases.png).
