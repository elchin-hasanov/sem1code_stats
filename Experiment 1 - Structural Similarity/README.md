# Experiment 1 — Structural similarity

Does a familiar pattern make a time series easier to forecast? We used PatchTST to compare training on similar examples with random selection and random ordering. We ranked both [entire series](analysis.ipynb) and [96-month windows](window_level/window_analysis.ipynb) in FRED-MD.

## Main findings

The table counts strategies with lower test RMSE than their matched random control, averaged over five seeds.

| Forecast target | Entire series | Windows |
| --- | ---: | ---: |
| CPI inflation | 0/12 | 9/12 |
| Change in unemployment | 6/12 | 4/12 |
| Change in federal funds rate | 3/12 | 4/12 |

For inflation, selecting windows closest in shape to the target reduced RMSE by 3.0% versus random selection. The 95% block bootstrap interval spans a 1.8% increase to a 7.1% reduction. This was the best observed test result among several strategies. Shape distance to inflation had little association with baseline forecasting difficulty on validation data (Spearman correlation 0.01).

![Matched comparisons by target](window_level/results/comparison.png)

See the [comparison table](window_level/results/comparison.csv), [uncertainty estimates](window_level/results/uncertainty.csv) and [window experiment instructions](window_level/README.md). Both notebooks include saved outputs. The CSV files include per-seed forecasts and learning histories. Training regenerates the model checkpoints locally.

## Setup

We used Python 3.12 and CPU PyTorch. From this experiment directory, run `python -m pip install -r requirements.txt` in a virtual environment. To rerun training or the full-series notebook, place the August 2026 [FRED-MD](https://www.stlouisfed.org/research/economists/mccracken/fred-databases) vintage beside run.py as `2026-rev-08-MD.csv`. The raw data are excluded from Git. The original file has 811 monthly observations, 126 indicators and SHA-256 `412b5451f32321b597c86b95603f5815ae0bd6e44eb7388e4c415156434ac0a4`.

## Design

The input is the single revised FRED-MD file 2026-rev-08-MD.csv beside run.py. January 1959 through December 2005 supplies all distances and training windows. January 2006 through December 2015 supplies checkpoint validation and the separate difficulty assessment. January 2016 through July 2026 is held out. Each one-month forecast receives 96 past observations including available observations from earlier test months. Model parameters stay fixed during testing. Revised history can differ from real-time data.

CPI inflation is 100 times the monthly natural log change in CPIAUCSL. UNRATE and FEDFUNDS are monthly changes in percentage points. For comparable training tasks, codes 4, 5 and 6 use log growth times 100, codes 2 and 7 use first differences and code 1 uses levels. This deliberately modifies some FRED recommendations. Only complete 97-month training windows are used. ACOGNO has 70 such windows, below the 120 minimum. Each target is excluded from its own 124-source pool. Closely related components remain eligible. Missing October 2025 CPI and unemployment prevent scoring October and November changes. Later input gaps are filled sequentially using the previous 12 changes. CPI and unemployment have 125 test observations each, Fed funds has 127.

## Distance and difficulty

Shape uses twice one minus Pearson correlation on overlapping modeled values. Percentage distance uses the mean squared difference between raw percentage changes, skipping denominators below 1% of the series median absolute training value with a small positive floor. Near-zero spreads still dominate some distances. Pairs require 120 overlapping observations. Within distances average over other sources, excluding self and target. Target distances use the training segment of the target. Lower distances rank first. CSV matrices keep all 126 columns before eligibility filtering.

For difficulty, forecast each source using a rolling 12-month mean on validation. Divide mean absolute error by the mean absolute one-month change on training data. Positive Spearman rho means that more distant series tend to be harder by this measure. This measures relative baseline difficulty. Series are dependent, and the scaling denominator can itself reflect persistence.

## Model and controls

The shared univariate PatchTST implementation uses 11 patches of length 16 and stride 8, a 64-dimensional embedding, learned positions, two pre-norm transformer layers with four heads, 128 feed-forward units, dropout 0.1, a flattened linear head and reversible window normalization without affine parameters. AdamW uses 100 source updates at 0.0005 followed by 50 target updates at 0.00025, batch size 32, normalized squared loss and gradient clipping at 1. The target-only control skips pretraining and thus receives fewer total updates. Validation MSE selects among fine-tuning checkpoints every 10 updates. The same five seeds (0–4), initialization and fine-tuning draws apply across methods.

* only uses the target alone. pooled samples all sources uniformly from the start.
* random20 samples a fixed 20-series subset per seed. The _20 methods use the nearest 20 instead.
* random_order, _first and _last expand the available pool every 20 updates through 20%, 40%, 60%, 80% and 100%, rounded up. The first methods admit the most similar series first. Last reverses that ranking. Early series receive more expected exposure. This design mixes order and weighting.
* Each draw samples a series uniformly then a complete window within it. The _20 and cumulative experiments have different controls.
* persistence repeats the last modeled observation. mean12 averages the previous 12. Neither is trained.

RMSE and MAE are in target units. Summary RMSE is the mean of seed-specific RMSEs. sd is the sample standard deviation across seeds. gain_pct averages 100 × (1 − method RMSE / paired control RMSE). Positive favors the method. wins counts strict improvements. Seeds measure optimization and sampling variation on one historical split. Small differences across many comparisons are exploratory.

## Reproduction

From this directory in PowerShell, using the activated virtual environment, run the following commands. They regenerate the corresponding outputs. For a single seed, run run.py with just its integer argument. Seed 0 writes the shared ranking files.

```powershell
$python = "python"
0..4 | ForEach-Object { & $python run.py $_ }
& $python analyze.py
& $python verify.py
& $python notebook.py
```

The verify script rebuilds inputs using only dates earlier than each forecast, checks target exclusions and rankings, and compares every checkpoint with its saved predictions. The notebook reads saved results without retraining.
