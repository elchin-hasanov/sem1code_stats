import numpy as np


def rmse(pred, actual):
    return float(np.sqrt(np.mean((pred - actual) ** 2)))


def ar_baseline(inflation, data, cfg, p=12):
    """Direct AR(p) by least squares on training targets: one regression per horizon."""
    y = inflation.dropna()
    def design(origins):
        return np.array([np.r_[1.0, y.loc[:o].iloc[-p:].to_numpy()[::-1]] for o in origins])
    A, B = design(data["train"]["origin"]), design(data["test"]["origin"])
    Y = data["train"]["y"] * data["meta"]["y_sd"] + data["meta"]["y_mu"]
    beta = np.linalg.lstsq(A, Y, rcond=None)[0]
    return B @ beta


def block_bootstrap_ci(diff_per_origin, block=12, reps=2000, seed=0):
    """95% interval for the mean of a per-origin series, resampling 12-month blocks."""
    rng, n = np.random.default_rng(seed), len(diff_per_origin)
    stats = []
    for _ in range(reps):
        starts = rng.integers(0, n - block + 1, -(-n // block))
        idx = np.concatenate([np.arange(s, s + block) for s in starts])[:n]
        stats.append(diff_per_origin[idx].mean())
    return np.percentile(stats, [2.5, 97.5])
