"""Difficulty scores for training windows, computed from training data only."""
import numpy as np
from scipy.stats import rankdata


def mth_neighbor_distance(W: np.ndarray, m: int) -> np.ndarray:
    """Length-normalized distance from each row to its m-th nearest row,
    skipping rows that overlap it in time (|i - j| < window length)."""
    n, length = W.shape
    sq = (W ** 2).sum(1)
    D = np.sqrt(np.maximum(sq[:, None] + sq[None] - 2 * W @ W.T, 0)) / np.sqrt(length)
    i = np.arange(n)
    D[np.abs(i[:, None] - i[None]) < length] = np.inf
    return np.sort(D, axis=1)[:, m - 1]


def multiscale_rarity(windows: np.ndarray, lengths, m: int) -> np.ndarray:
    """MAD-style variable-length rarity. Score the last l months at each length,
    convert each to a 0-1 rank, keep the largest. A window is rare if it is rare
    at any time scale."""
    ranks = [(rankdata(mth_neighbor_distance(windows[:, -l:], m)) - 1) / (len(windows) - 1)
             for l in lengths]
    return np.max(ranks, axis=0)


def volatility(windows: np.ndarray) -> np.ndarray:
    return windows.std(axis=1)


def residualize(score: np.ndarray, control: np.ndarray) -> np.ndarray:
    """Part of the score's rank that the control's rank does not explain."""
    rs, rc = rankdata(score), rankdata(control)
    return rs - np.polyval(np.polyfit(rc, rs, 1), rc)


def all_scores(train_windows: np.ndarray, cfg) -> dict:
    rarity = multiscale_rarity(train_windows, cfg.rarity_lengths, cfg.rarity_m)
    vol = volatility(train_windows)
    return {"rarity": rarity, "volatility": vol, "rarity_beyond_volatility": residualize(rarity, vol)}
