# Experiment 3 — Curriculum by Smoothing

This experiment studies whether progressively reducing Gaussian smoothing of intermediate temporal convolutional features improves macroeconomic forecasts on FRED-MD.

## Research setup

The notebook uses the October 2026 FRED-MD vintage and 12 monthly economic indicators to predict year-over-year CPI inflation for the next six months, using 36 historical months. The predefined chronological split ends training in December 2014 and validation in December 2019; subsequent observations are held out for testing.

Five treatments are compared across three random seeds (17, 29, 43):

1. Standard Conv1D without smoothing.
2. Constant Gaussian smoothing with sigma = 1.
3. Curriculum by Smoothing with initial sigma = 1 and decay every five epochs.
4. Constant Gaussian smoothing with sigma = 2.
5. Accelerated Curriculum by Smoothing with initial sigma = 2 and decay every two epochs.

The model uses three residual temporal convolutional blocks. The Gaussian filter performs weighted local averaging independently over each learned feature channel; only the smoothing parameter follows a schedule. The notebook includes persistence and ridge baselines, checkpoint diagnostics, paired comparisons, and optional ablations.

## Running

Install the listed packages using `python -m pip install -r requirements.txt`, open `FRED_MD_Curriculum_by_Smoothing.ipynb` in Jupyter or VS Code, and run cells in order. The notebook also checks for missing packages. It downloads a fixed FRED-MD vintage on first run and writes outputs to `artifacts/cbs_fred_md_2026_10_revised/`.

The training notebook is CPU-configured by default. Run-to-run times depend on hardware.

## Interpretation

The historical FRED-MD snapshot contains revised data, so these retrospective comparisons do not constitute a real-time vintage-aware backtest. Compare all neural models with persistence before interpreting curriculum improvements. The primary model-selection rule uses the lowest validation MSE, and later-stage checkpoints are diagnostic only.

Paper: Sinha, Garg, and Larochelle, *Curriculum by Smoothing* (NeurIPS 2020), https://arxiv.org/abs/2003.01367.
