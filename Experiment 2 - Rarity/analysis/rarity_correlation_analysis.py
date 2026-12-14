"""Rarity vs. difficulty on FRED-MD CPI inflation. Usage: python rarity_eval.py fredmd.csv [L]"""
import sys, numpy as np, pandas as pd
from scipy.stats import spearmanr

def tcode(x, c):
    lx = np.log(x) if c in (4, 5, 6) else x
    return {1: x, 2: x.diff(), 3: x.diff().diff(), 4: lx, 5: lx.diff(), 6: lx.diff().diff(),
            7: (x / x.shift() - 1).diff()}[c]

def load(path, col="CPIAUCSL"):
    raw = pd.read_csv(path)
    codes = raw.iloc[0]; df = raw.iloc[1:].copy()
    df.index = pd.to_datetime(df.iloc[:, 0]); s = df[col].astype(float)
    return tcode(s, int(codes[col])).dropna()

def znorm(W):
    sd = W.std(1, keepdims=True); return (W - W.mean(1, keepdims=True)) / np.where(sd > 1e-12, sd, 1)

def scores(Q, R, k=5, eps_q=0.1, overlap=None):
    l = Q.shape[1]
    D = np.sqrt(((Q[:, None] - R[None]) ** 2).sum(-1)) / np.sqrt(l)
    if overlap is not None:
        D = np.where(overlap, np.inf, D)   # skip reference windows that share months with the query
    Ds = np.sort(D, 1)
    eps = np.quantile(D[np.isfinite(D)], eps_q)
    cnt = (D <= eps).sum(1)
    return {"1st NN": Ds[:, 0], "2nd NN (MAD)": Ds[:, 1], f"mean {k}-NN": Ds[:, :k].mean(1),
            "freq -ln P": -np.log((cnt + 1) / (R.shape[0] + 1))}

def partial_spearman(x, y, z):
    rx, ry, rz = [pd.Series(v).rank().values for v in (x, y, z)]
    res = lambda a: a - np.polyval(np.polyfit(rz, a, 1), rz)
    return spearmanr(res(rx), res(ry))[0]

def block_boot(x, y, z=None, B=2000, b=12, seed=0):
    """95% moving-block bootstrap CI (blocks of 12 months keep time dependence).
    If z is given, bootstraps the partial correlation controlling for z."""
    rng = np.random.default_rng(seed); n = len(x); out = []
    for _ in range(B):
        st = rng.integers(0, n - b + 1, int(np.ceil(n / b)))
        idx = np.concatenate([np.arange(s, s + b) for s in st])[:n]
        out.append(spearmanr(x[idx], y[idx])[0] if z is None
                   else partial_spearman(x[idx], y[idx], z[idx]))
    return np.percentile(out, [2.5, 97.5])

def main(path, L=12):
    y = load(path)
    v = y.values; t = y.index
    starts = np.arange(len(v) - L)                 # input v[s:s+L], target v[s+L]
    X = np.stack([v[s:s+L] for s in starts]); tgt = v[starts + L]; tdate = t[starts + L]
    tr = tdate < "2006-01-01"; va = (tdate >= "2006-01-01") & (tdate < "2016-01-01")
    # difficulty = scaled abs error of 12-month moving average (same reference as Exp 01)
    ma = np.array([v[max(0, s+L-12):s+L].mean() for s in starts])
    scale = np.mean(np.abs(np.diff(v[:np.searchsorted(t, np.datetime64("2006-01-01"))])))
    err = np.abs(tgt - ma) / scale
    vol = X[va].std(1)
    si, sr = starts[va], starts[tr]
    overlap = np.abs(si[:, None] - sr[None, :]) < L
    rows = []
    for name, Q, R in [("size", X[va], X[tr]), ("shape", znorm(X[va]), znorm(X[tr]))]:
        for sname, sc in scores(Q, R, overlap=overlap).items():
            r = spearmanr(sc, err[va])[0]; lo, hi = block_boot(sc, err[va])
            p = partial_spearman(sc, err[va], vol); plo, phi = block_boot(sc, err[va], vol)
            rows.append((f"{sname} [{name}]", r, lo, hi, p, plo, phi, spearmanr(sc, vol)[0]))
    r = spearmanr(vol, err[va])[0]; lo, hi = block_boot(vol, err[va])
    rows.append(("volatility (reference)", r, lo, hi, np.nan, np.nan, np.nan, 1.0))
    out = pd.DataFrame(rows, columns=["score", "spearman", "ci_lo", "ci_hi",
                                      "partial", "p_lo", "p_hi", "corr_w_vol"])
    print(f"L={L}  train windows={tr.sum()}  validation windows={va.sum()}")
    print(out.round(3).to_string(index=False))
    out.to_csv(f"rarity_results_L{L}.csv", index=False)

if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 12)
