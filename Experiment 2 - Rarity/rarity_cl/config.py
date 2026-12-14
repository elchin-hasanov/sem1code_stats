from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    csv_path: str = "data/2026-11-MD.csv"
    # Splits are set by forecast target dates. Validation and test periods match
    # the poster: 2006-2015 for scoring and selection, 2016 onward for testing.
    train_end: str = "2005-12-01"
    val_end: str = "2015-12-01"
    lookback: int = 24
    horizons: int = 3
    # Rarity: m-th nearest neighbor at several lengths, then the max rank across lengths.
    rarity_lengths: tuple = (6, 12, 24)
    rarity_m: int = 2
    # Baby-steps curriculum: four difficulty buckets, a new one every 6 epochs.
    n_buckets: int = 4
    epochs_per_bucket: int = 6
    epochs: int = 40
    batch_size: int = 32
    hidden: int = 64
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    seeds: tuple = (11, 23, 37, 41, 59)
    out_dir: str = "results"

    @property
    def full_data_epoch(self) -> int:
        """First 1-based epoch on which every bucket is in the training pool."""
        return (self.n_buckets - 1) * self.epochs_per_bucket + 1
