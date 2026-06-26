# LGE-D Forecasting

Code, benchmark definitions, result tables, and figures for **LGE-D: a conservative zero-training diagnostic gatekeeper for time-series forecasting**.

This repository accompanies the manuscript:

**When Is Model Complexity Necessary? A Conservative Zero-Training Diagnostic Gatekeeper for Time-Series Forecasting**

Author: Alireza Hakimi

## What is included

- `src/`: implementation of LGE, LGS, baselines, evaluation, statistical tests, and plotting.
- `run_eswa_final.py`: main reproduction script.
- `results/`: final CSV/XLSX outputs used in the manuscript.
- `figures/`: figures used in the manuscript and supplementary material.
- `data/custom_csv/`: template for optional user-provided real time series.
- `manuscript/`: final expanded-methods manuscript files.
- `supplementary/`: supplementary materials.
- `docs/`: submission and reproducibility notes.

## Installation

Python 3.10+ is recommended.

```bash
pip install -r requirements.txt
```

## Quick test

```bash
python run_eswa_final.py --mode quick
```

On Windows, you may also run:

```bash
run_quick_test.bat
```

## Full reproduction run

The full run used for the final manuscript is computationally heavier:

```bash
python run_eswa_final.py --mode full --repeats 5 --train_sizes 3 5 10 20 50 100 --horizons 1 2 3 5 10
```

On Windows:

```bash
run_full_eswa.bat
```

A faster version without machine-learning baselines:

```bash
python run_eswa_final.py --mode full --repeats 5 --train_sizes 3 5 10 20 50 100 --horizons 1 2 3 5 10 --skip_ml
```

## Final manuscript outputs already included

The final validation outputs are already included in `results/`, including:

- `ESWA_Final_Tables.xlsx`
- `metrics_all.csv`
- `submission_numbers_summary.txt`
- `group_summary.csv`
- `real_dataset_summary.csv`
- `diagnostic_correlation.csv`
- `lgs_threshold_sensitivity.csv`
- `multilead_stress_summary.csv`
- `pairwise_lge_tests_all.csv`
- `pairwise_lge_tests_geometric.csv`
- `friedman_tests.csv`
- `ablation_local_methods.csv`
- `run_manifest.json`

## Custom datasets

Place CSV files in:

```text
data/custom_csv/
```

Each CSV should contain a `value` column, or at least one numeric column. Then run:

```bash
python run_eswa_final.py --mode full --include_custom_csv
```

## Reproducibility note

The final full run generated 31,850 result rows across 76 datasets, 14 models, six cold-start sizes, and five forecast horizons. Runtime depends on hardware and selected baselines.

## Citation

If you use this code or benchmark package, please cite the archived release DOI after the GitHub repository has been connected to Zenodo.

## License

Code is released under the MIT License. Public datasets retain their original licenses and provenance. Generated benchmark definitions and derived result tables are provided for reproducibility.
