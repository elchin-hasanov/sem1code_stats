# Window-level FRED-MD experiment

Open window_analysis.ipynb to explore the completed runs. All generated data are under results. The parent dataset-level experiment supplies the model, data preparation and earlier benchmark. Its README documents the transformations, network, seeds and split.

## Design

One source example is 96 consecutive monthly observations and a one-month-ahead label. We rank the input window, excluding the label. Complete examples from the same calendar dates form the comparison group. A target score compares a source with the target over those dates. A peer score averages its distances to other sources, excluding itself and the target. This tests contemporaneous similarity. It does not search for similar patterns at unrelated dates.

Shape distance is twice one minus Pearson correlation of modeled inputs. Percentage distance is the mean squared difference of 95 monthly percentage changes within the original level windows. Denominators below 1% of the training median absolute level are masked with a small positive floor. At least 60 common changes are required. Undefined distances are omitted. Five validation windows lacked the full set of scores. Distances for spreads can still spike near zero. The availability of a complete label determines eligibility, never its magnitude.

Each target has 57,302 source windows from 124 series through December 2005. Selection uses the nearest 9,242 windows, matching the previous 20/124 fraction, or a uniform random subset of equal size. Growing curricula expand from 20% to 100% in 20-point increments every 20 updates, admitting nearest first, nearest last or random. Sampling is uniform with replacement over available windows. Longer series therefore get more weight than in the series experiment. Early windows get more exposure. With 3,200 pretraining draws per fit only a fraction of the pool is seen. The same five fine-tuning seeds and budgets apply across all methods. The target-only baseline skips pretraining.

Validation spans 2006–2015. The 2016–July 2026 test uses rolling historical inputs and fixed fitted parameters. Missing October 2025 observations remove October and November changes for CPI and unemployment. Subsequent contexts fill these gaps sequentially with trailing 12-month averages. These are revised data.

## Reading the outputs

* Target-named CSVs contain training rankings by series and forecast month. The validation files include scaled absolute errors from the trailing 12-month mean. Each series uses its training mean absolute first difference as scale.
* difficulty.csv reports pooled Spearman rho and correlations of ranks computed separately within each series or calendar month. The adjusted correlation removes series and month effects from pooled ranks by repeated demeaning. Quintile columns give average scaled error by ascending distance.
* comparison.csv links new and earlier results. RMSE averages the seed-specific errors. val averages validation RMSE at each seed's best fine-tuning checkpoint. Positive gain_pct means lower error than the indicated control, averaged over paired seeds. wins counts paired improvements. Controls themselves use target-only as reference.
* uncertainty.csv uses 5,000 paired circular 12-observation block resamples of held-out months with seeds fixed. Gaps are compressed. Intervals are descriptive, without multiple-comparison correction. The earlier and later columns split at January 2020.
* Each target and seed folder contains predictions and learning histories. Training generates weights locally. Adjacent windows share 95 inputs. Shared economic shocks and overlapping windows prevent treating examples as independent.

## Reproduce in PowerShell from this directory

The following regenerates outputs using the activated environment described in the parent README and parent scripts.

```powershell
$python = "python"
& $python prepare.py
& $python difficulty.py
0..4 | ForEach-Object { & $python train_windows.py $_ }
& $python analyze_windows.py
& $python uncertainty.py
& $python verify_windows.py
& $python notebook.py
```
