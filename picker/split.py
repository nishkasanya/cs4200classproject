"""Three-way chronological split with label-date purging, and train-only normalization."""
import numpy as np
import pandas as pd
from .features import FEATURES


def split3(f, val_start, test_start):
    val_start, test_start = pd.Timestamp(val_start), pd.Timestamp(test_start)
    if not val_start < test_start:
        raise ValueError('Validation start must be before test start.')
    valid = f.dropna(subset=FEATURES + ['fwd_return'])
    # Embargo/purge: a row belongs to a split only if its whole 20-session label window
    # (date -> label_end) closes before the next boundary.
    train = valid[(valid.date < val_start) & (valid.label_end < val_start)]
    val = valid[(valid.date >= val_start) & (valid.date < test_start) & (valid.label_end < test_start)]
    test = valid[valid.date >= test_start]
    if len(train) < 200 or len(val) < 50 or len(test) < 50:
        raise ValueError(f'Splits too small (train {len(train)}, val {len(val)}, test {len(test)}). Adjust the split dates.')
    return train, val, test


class Normalizer:
    def __init__(self, train):
        self.mean = train[FEATURES].mean()
        self.std = train[FEATURES].std(ddof=0).replace(0, 1.0)

    def transform(self, df):
        return ((df[FEATURES] - self.mean) / self.std).to_numpy(dtype=float)

    def proof(self, train, val, test):
        """Rows: feature mean/std on each split AFTER scaling; train should be exactly 0/1."""
        rows = []
        for name, d in [('train', train), ('val', val), ('test', test)]:
            z = self.transform(d)
            rows.append((name, np.abs(z.mean(axis=0)).max(), z.std(axis=0).mean(), len(d)))
        return rows
