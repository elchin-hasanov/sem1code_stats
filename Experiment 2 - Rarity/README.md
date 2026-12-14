# Rarity Curricula for Monthly Inflation Forecasting

Experiment 02 found that a window's rarity (how far it is from its closest matches in history) tracks forecast difficulty, but mostly because rare windows are volatile ones. This experiment asks the follow-up question. If we actually train in rarity order, does the model forecast better, and does any of that come from rarity itself rather than volatility?

## Setup

- **Data.** FRED-MD, pinned 2026-11 vintage. The loader checks two published values and refuses an altered file.
- **Target.** Annualized monthly CPI inflation, 1 to 3 months ahead.
- **Inputs.** 24 months of 13 price, activity, money and rate series, transformed with FRED-MD's own codes, plus lagged monthly inflation.
- **Splits.** Split by target date, so they line up with the poster. Training targets end in 2005, validation is 2006 to 2015, and the test set is 2016 onward.
- **Model.** A one-layer GRU with a linear head. It's deliberately small, because the comparison is between orderings, not models.

## Difficulty scores (training windows only)

- **Rarity.** This follows the variable-length idea in MAD (Linardi et al., 2020). For lengths of 6, 12 and 24 months, each window's recent inflation path is compared with every non-overlapping training window, and it's scored by the distance to its second-closest match divided by √l. The scores are ranked at each length, and the window keeps its highest rank.
- **Volatility.** The standard deviation of the 24-month inflation window.
- **Rarity beyond volatility.** The rank of rarity, after removing the part that volatility's rank explains. This isolates whatever rarity knows that volatility doesn't.

## Curriculum design

This uses baby steps, not a smooth ramp. Windows are cut into four equal buckets from easiest to hardest, and a new bucket joins the training pool every 6 epochs. All data is in the pool from epoch 19, and training runs for 40 epochs. Every arm takes the same number of updates per epoch, and arms share initial weights within a seed.

Six arms are each run on five seeds (11, 23, 37, 41, 59).

1. Shuffled, no curriculum.
2. Random buckets, which is the pacing control. It uses the same bucket schedule with a random ranking.
3. Rarity, common first.
4. Rarity, rare first.
5. Volatility, calm first.
6. Rarity beyond volatility, common first.

**Checkpoint rule.** The primary result uses the best validation epoch from epoch 19 on, for every arm. A pilot run with unrestricted early stopping picked checkpoints from before curricula had seen their hardest data. That rewards whatever data happens to resemble the validation years, not the curriculum itself. Unrestricted results are still reported as a secondary check.

**Baselines.** The last month repeated, and a direct AR(12) fit by least squares.

**Uncertainty.** Paired differences are taken within each seed. Intervals come from a 12-month block bootstrap over test origins.

## Running

```
python -m pip install -r requirements.txt
python run_experiment.py          # about 2 minutes on a laptop CPU
python run_experiment.py --quick  # one seed, 20 epochs, for debugging
```

Put the FRED-MD monthly `2026-11.csv` at `data/2026-11-MD.csv` first. Outputs are written to `results/`.

## Results (test, 2016 onward)

| Arm | Test RMSE (pp) |
|---|---|
| Rarity, rare first | 3.37 |
| Rarity beyond volatility | 3.40 |
| Random buckets (pacing control) | 3.60 |
| Volatility, calm first | 3.63 |
| Shuffled | 3.69 |
| Rarity, common first | 3.79 |
| Last month repeated | 3.75 |
| **AR(12)** | **2.96** |

1. **Common-to-rare ordering did not help.** It had the highest RMSE of the six arms and lost to every comparison arm on all five seeds. It was clearly worse than training rare first (95% interval of the MSE difference 0.67 to 6.97).
2. **Rarity mostly re-measures volatility.** On training windows the two scores have a rank correlation of 0.87, which matches Experiment 02.
3. **Rarity beyond volatility was the most promising signal.** It beat the pacing control on 4 of 5 seeds, but the interval includes zero, so this is a lead, not a finding.
4. **No neural arm beat AR(12).** Curriculum effects here are differences between models that a simple linear benchmark still beats.

These results come from one retrospective test period with revised data, five seeds and one target. They describe this setup, and they don't establish significance in general.
