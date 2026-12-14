"""Run every curriculum arm for every seed and write results/.

Usage: python run_experiment.py [--quick]
"""
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from rarity_cl.config import Config
from rarity_cl.data import build_dataset
from rarity_cl.scores import all_scores
from rarity_cl.train import train_arm
from rarity_cl.evaluate import rmse, ar_baseline, block_bootstrap_ci

cfg = Config()
if "--quick" in sys.argv:
    cfg = replace(cfg, epochs=20, seeds=(11,))
out = Path(cfg.out_dir); out.mkdir(exist_ok=True)

data = build_dataset(cfg)
for s in ("train", "val", "test"):
    o = data[s]["origin"]
    print(f"{s:5s} {len(o):4d} windows, origins {o.min():%Y-%m} to {o.max():%Y-%m}")

# 1. Difficulty scores on training windows only.
S = all_scores(data["train"]["window"], cfg)
rng0 = np.random.default_rng(0)
mu, sd = data["meta"]["y_mu"], data["meta"]["y_sd"]
y_train = data["train"]["y"] * sd + mu
naive_err = np.abs(y_train - data["train"]["last"][:, None]).mean(1)
years = data["train"]["origin"].year.to_numpy()
diag = pd.DataFrame({
    name: {"Spearman with naive error": spearmanr(v, naive_err)[0],
           "Spearman with volatility": spearmanr(v, S["volatility"])[0],
           "median year, easiest bucket": int(np.median(years[v <= np.quantile(v, .25)])),
           "median year, hardest bucket": int(np.median(years[v >= np.quantile(v, .75)]))}
    for name, v in S.items()}).T
print("\nScore diagnostics (training windows)\n", diag.round(2))
diag.to_csv(out / "score_diagnostics.csv")

# 2. Arms. Each curriculum is a score; None is ordinary shuffling.
ARMS = {
    "Shuffled (no curriculum)": None,
    "Random buckets (pacing control)": "random",
    "Rarity, common first": S["rarity"],
    "Rarity, rare first": -S["rarity"],
    "Volatility, calm first": S["volatility"],
    "Rarity beyond volatility": S["rarity_beyond_volatility"],
}
runs, t0 = {}, time.time()
for seed in cfg.seeds:
    for name, score in ARMS.items():
        sc = np.random.default_rng(seed).permutation(len(y_train)) if isinstance(score, str) else score
        runs[(name, seed)] = train_arm(data, sc, seed, cfg)
    print(f"seed {seed} finished, {time.time() - t0:.0f}s")

# 3. Test evaluation, in percentage points of annualized monthly inflation.
y_test = data["test"]["y"] * sd + mu
unscale = lambda p: p * sd + mu
def seed_avg_sq_err(name, which):
    preds = np.stack([unscale(runs[(name, s)][which]["pred"]) for s in cfg.seeds])
    return ((preds - y_test[None]) ** 2).mean(axis=(0, 2))      # per test origin

naive = np.repeat(data["test"]["last"][:, None], cfg.horizons, 1)
ar = ar_baseline(data["meta"]["inflation"], data, cfg)
rows = []
for name in ARMS:
    per_seed = [rmse(unscale(runs[(name, s)]["primary"]["pred"]), y_test) for s in cfg.seeds]
    rows.append({"arm": name, "test RMSE": np.mean(per_seed), "sd over seeds": np.std(per_seed, ddof=1),
                 "test RMSE, unrestricted checkpoint": np.mean(
                     [rmse(unscale(runs[(name, s)]["unrestricted"]["pred"]), y_test) for s in cfg.seeds]),
                 "selected epochs": [runs[(name, s)]["primary"]["epoch"] for s in cfg.seeds]})
rows += [{"arm": "Last month repeated", "test RMSE": rmse(naive, y_test)},
         {"arm": "AR(12)", "test RMSE": rmse(ar, y_test)}]
results = pd.DataFrame(rows).set_index("arm")
print("\nTest results, 2016 onward\n", results.round(3).to_string())
results.to_csv(out / "test_results.csv")

# 4. Paired contrasts: same seeds, per-origin squared errors averaged over seeds.
def contrast(a, b):
    da, db = seed_avg_sq_err(a, "primary"), seed_avg_sq_err(b, "primary")
    lo, hi = block_bootstrap_ci(da - db)
    wins = sum(rmse(unscale(runs[(a, s)]["primary"]["pred"]), y_test) <
               rmse(unscale(runs[(b, s)]["primary"]["pred"]), y_test) for s in cfg.seeds)
    return {"contrast": f"{a} vs {b}", "MSE difference": (da - db).mean(),
            "95% CI low": lo, "95% CI high": hi, "seeds won": f"{wins}/{len(cfg.seeds)}"}
pairs = [("Rarity, common first", "Random buckets (pacing control)"),
         ("Rarity, common first", "Shuffled (no curriculum)"),
         ("Rarity, common first", "Rarity, rare first"),
         ("Rarity, common first", "Volatility, calm first"),
         ("Rarity beyond volatility", "Random buckets (pacing control)"),
         ("Volatility, calm first", "Random buckets (pacing control)"),
         ("Random buckets (pacing control)", "Shuffled (no curriculum)")]
contrasts = pd.DataFrame([contrast(a, b) for a, b in pairs]).set_index("contrast")
print("\nPaired contrasts (negative favors the first arm)\n", contrasts.round(3).to_string())
contrasts.to_csv(out / "paired_contrasts.csv")

# 5. One figure: validation curves.
fig, ax = plt.subplots(figsize=(9, 4))
for name in ARMS:
    v = np.mean([[h["val_mse"] for h in runs[(name, s)]["history"]] for s in cfg.seeds], axis=0)
    ax.plot(range(1, cfg.epochs + 1), v, label=name)
ax.axvline(cfg.full_data_epoch, color="gray", ls=":", label="all buckets in pool")
ax.set(xlabel="epoch", ylabel="validation MSE (standardized)", title="Mean validation curve over seeds")
ax.legend(fontsize=7); ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(out / "validation_curves.png", dpi=150)

json.dump(asdict(cfg), open(out / "config.json", "w"), indent=2)
print(f"\nDone in {time.time() - t0:.0f}s. Outputs in {out.resolve()}")
