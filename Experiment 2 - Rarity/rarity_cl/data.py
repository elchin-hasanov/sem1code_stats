"""Load a pinned FRED-MD vintage and build leakage-safe forecasting windows."""
import numpy as np
import pandas as pd

# Input panel, transformed with FRED-MD's own stationarity codes.
INPUT_SERIES = {
    "CPIAUCSL": "headline CPI", "CPIULFSL": "CPI less food", "PCEPI": "PCE prices",
    "WPSFD49207": "PPI finished goods", "OILPRICEx": "crude oil price",
    "INDPRO": "industrial production", "PAYEMS": "payrolls", "UNRATE": "unemployment rate",
    "HOUST": "housing starts", "M2SL": "M2 money stock", "FEDFUNDS": "fed funds rate",
    "GS10": "10-year Treasury", "TB3MS": "3-month T-bill",
}


def apply_tcode(x: pd.Series, code: int) -> pd.Series:
    log = np.log(x.where(x > 0)) if code in (4, 5, 6) else x
    return {1: x, 2: x.diff(), 3: x.diff().diff(), 4: log, 5: log.diff(),
            6: log.diff().diff(), 7: (x / x.shift() - 1).diff()}[code]


def load_fredmd(path: str):
    raw = pd.read_csv(path, low_memory=False)
    if not str(raw["sasdate"].iloc[0]).lower().startswith("transform"):
        raise ValueError("Expected the FRED-MD 'Transform:' row first.")
    tcodes = pd.to_numeric(raw.iloc[0].drop("sasdate"), errors="coerce")
    df = raw.iloc[1:].copy()
    df.index = pd.to_datetime(df.pop("sasdate")).dt.to_period("M").dt.to_timestamp()
    df = df.apply(pd.to_numeric, errors="coerce").sort_index()
    # Known published values. An altered copy of FRED-MD fails here.
    if abs(df.loc["1959-01-01", "CPIAUCSL"] - 29.01) > 0.05 or abs(df.loc["2000-01-01", "FEDFUNDS"] - 5.45) > 0.05:
        raise ValueError("CSV fails sanity checks against published FRED-MD values.")
    return df, tcodes


def build_dataset(cfg):
    df, tcodes = load_fredmd(cfg.csv_path)
    # Target: annualized monthly CPI inflation in percent.
    inflation = 1200 * np.log(df["CPIAUCSL"]).diff()
    X = pd.DataFrame({k: apply_tcode(df[k], int(tcodes[k])) for k in INPUT_SERIES})
    X["inflation_monthly"] = inflation
    X = X.iloc[2:]                                   # first two rows lost to differencing
    train_end, val_end = pd.Timestamp(cfg.train_end), pd.Timestamp(cfg.val_end)

    X = X.ffill()                                    # past values only
    mu, sd = X.loc[:train_end].mean(), X.loc[:train_end].std(ddof=0).replace(0, 1)
    Xs = ((X - mu) / sd).fillna(0.0).astype("float32")
    y = inflation.reindex(X.index)
    y_mu, y_sd = float(y.loc[:train_end].mean()), float(y.loc[:train_end].std(ddof=0))

    L, H = cfg.lookback, cfg.horizons
    out = {s: dict(X=[], y=[], origin=[], window=[], last=[]) for s in ("train", "val", "test")}
    for t in range(L - 1, len(X) - H):
        target = y.iloc[t + 1:t + 1 + H]
        hist = y.iloc[t - L + 1:t + 1]
        if target.isna().any() or hist.isna().any():
            continue
        first, last = target.index[0], target.index[-1]
        split = ("train" if last <= train_end else
                 "val" if first > train_end and last <= val_end else
                 "test" if first > val_end else None)
        if split is None:                            # target path straddles a boundary
            continue
        o = out[split]
        o["X"].append(Xs.iloc[t - L + 1:t + 1].to_numpy())
        o["y"].append(((target - y_mu) / y_sd).to_numpy(np.float32))
        o["origin"].append(X.index[t])
        o["window"].append(hist.to_numpy(np.float64))
        o["last"].append(float(hist.iloc[-1]))
    for o in out.values():
        for k in ("X", "y", "window", "last"):
            o[k] = np.asarray(o[k])
        o["origin"] = pd.DatetimeIndex(o["origin"])
    out["meta"] = {"y_mu": y_mu, "y_sd": y_sd, "n_features": Xs.shape[1], "inflation": y}
    return out
