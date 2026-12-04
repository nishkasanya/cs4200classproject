"""Assignment 2 features (past-only) with a continuous forward-return label."""
import numpy as np
import pandas as pd

FEATURES = ['return_5', 'return_20', 'price_ma50', 'ma20_ma50', 'volume_ratio', 'volatility_20']
HORIZON = 20


def build(df):
    parts = []
    for _, g in df.groupby('symbol'):
        g = g.sort_values('date').copy()
        p = g.close.shift(1)
        v = g.volume.shift(1)       # features use only rows strictly before the prediction date
        g['return_5'] = p / p.shift(5) - 1
        g['return_20'] = p / p.shift(20) - 1
        g['price_ma50'] = p / p.rolling(50).mean()
        g['ma20_ma50'] = p.rolling(20).mean() / p.rolling(50).mean()
        g['volume_ratio'] = v / v.rolling(20).mean()
        g['volatility_20'] = p.pct_change(fill_method=None).rolling(20).std()
        g['label_end'] = g.date.shift(-HORIZON)
        fwd = g.close.shift(-HORIZON) / g.close - 1
        g['fwd_return'] = fwd.where(g.label_end.notna())
        g['up'] = (fwd > 0).astype(float).where(g.label_end.notna())   # for the Assignment 2 classifier
        parts.append(g)
    return pd.concat(parts).replace([np.inf, -np.inf], np.nan).sort_values(['date', 'symbol']).reset_index(drop=True)
