"""Test-set comparison: baseline vs Assignment 2 forest vs neural network."""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor


def _per_date(test, score, top_n):
    d = test[['date', 'fwd_return']].copy()
    d['s'] = np.asarray(score)
    sp, top, allm = [], [], []
    for _, g in d.groupby('date'):
        if len(g) < max(3, top_n + 1) or g.s.nunique() < 2:
            continue
        sp.append(spearmanr(g.s, g.fwd_return)[0])
        top.append(g.nlargest(top_n, 's').fwd_return.mean())
        allm.append(g.fwd_return.mean())
    if not sp:
        return np.nan, np.nan, np.nan
    return float(np.nanmean(sp)), float(np.mean(top)), float(np.mean(allm))


def metrics(test, pred, top_n):
    y = test.fwd_return.to_numpy()
    sp, top, allm = _per_date(test, pred, top_n)
    return dict(rmse=float(np.sqrt(np.mean((pred - y) ** 2))), mae=float(np.mean(np.abs(pred - y))),
                direction=float(np.mean((pred > 0) == (y > 0))), spearman=sp, top_n=top, market=allm)


def compare(train, test, xtr, xte, net, trees, depth, top_n):
    """Returns a list of rows (name, metrics dict, trained model). Test data touched only here."""
    ytr, rows = train.fwd_return.to_numpy(), []
    base = np.full(len(test), ytr.mean())
    m = metrics(test, base, top_n); m['spearman'] = np.nan; m['top_n'] = np.nan
    rows.append(('Baseline (train mean)', m, None))
    rfr = RandomForestRegressor(n_estimators=trees, max_depth=depth, random_state=42, n_jobs=-1, max_features='sqrt',
                                min_samples_leaf=5).fit(xtr, ytr)
    rows.append(('Forest (regressor)', metrics(test, rfr.predict(xte), top_n), rfr))
    # The Assignment 2 model itself: a classifier. It has no return estimate, so only the
    # direction and ranking columns apply (ranked by P(up)).
    rfc = RandomForestClassifier(n_estimators=trees, max_depth=depth, random_state=42, n_jobs=-1,
                                 max_features='sqrt').fit(xtr, train.up.astype(int))
    p = rfc.predict_proba(xte)[:, list(rfc.classes_).index(1)] if 1 in rfc.classes_ else np.zeros(len(test))
    sp, top, allm = _per_date(test, p, top_n)
    acc = float(np.mean((p > 0.5) == (test.fwd_return.to_numpy() > 0)))
    rows.append(('Forest (A2 classifier)', dict(rmse=np.nan, mae=np.nan, direction=acc, spearman=sp, top_n=top, market=allm), rfc))
    rows.append(('Neural network', metrics(test, net.predict(xte), top_n), net))
    return rows
