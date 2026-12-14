"""Baby-steps curriculum training with a fixed update budget."""
import random
import numpy as np
import torch
import torch.nn.functional as F

from .model import GRUForecaster


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def make_buckets(score, n_buckets):
    """Split windows into equal-size buckets from easiest to hardest. None means no curriculum."""
    if score is None:
        return None
    order = np.argsort(score, kind="stable")
    return np.array_split(order, n_buckets)


def epoch_pool(buckets, epoch, cfg, n):
    if buckets is None:
        return np.arange(n)
    k = min(len(buckets), epoch // cfg.epochs_per_bucket + 1)
    return np.concatenate(buckets[:k])


def train_arm(data, score, seed, cfg):
    set_seed(seed)
    model = GRUForecaster(data["meta"]["n_features"], cfg.hidden, cfg.horizons, cfg.dropout)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    Xtr, ytr = torch.tensor(data["train"]["X"]), torch.tensor(data["train"]["y"])
    Xva, yva = torch.tensor(data["val"]["X"]), torch.tensor(data["val"]["y"])
    Xte = torch.tensor(data["test"]["X"])
    n, rng = len(Xtr), np.random.default_rng(seed)
    buckets = make_buckets(score, cfg.n_buckets)

    def predict(X):
        model.eval()
        with torch.no_grad():
            return model(X).numpy()

    history, best_any, best_full = [], {"val": np.inf}, {"val": np.inf}
    for epoch in range(cfg.epochs):
        pool = epoch_pool(buckets, epoch, cfg, n)
        # Same number of updates every epoch: small pools are cycled, not shortened.
        idx = np.concatenate([rng.permutation(pool) for _ in range(-(-n // len(pool)))])[:n]
        model.train()
        for b in range(0, n, cfg.batch_size):
            bi = torch.from_numpy(idx[b:b + cfg.batch_size])
            loss = F.mse_loss(model(Xtr[bi]), ytr[bi])
            opt.zero_grad(); loss.backward(); opt.step()
        val = float(((predict(Xva) - yva.numpy()) ** 2).mean())
        history.append({"epoch": epoch + 1, "val_mse": val, "pool_share": len(pool) / n})
        snap = {"val": val, "epoch": epoch + 1, "pred": predict(Xte)}
        if val < best_any["val"]:
            best_any = snap
        if epoch + 1 >= cfg.full_data_epoch and val < best_full["val"]:
            best_full = snap
    return {"primary": best_full, "unrestricted": best_any, "history": history}
