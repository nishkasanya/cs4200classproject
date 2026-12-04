"""End-to-end pipeline. GUI-independent; emits stage results through `emit(stage, payload)`."""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from . import features as F, split as S, nn as N, evaluate as E, llm as L, portfolio as P


@dataclass
class Config:
    val_start: str
    test_start: str
    layers: str = '32,16'
    lr: float = 0.001
    epochs: int = 40
    trees: int = 100
    depth: int = 8
    sent_weight: float = 0.5
    top_n: int = 5
    cash: float = 10000.0
    fee: float = 5.0
    backend: str = 'offline'        # 'local' (Phi-3 on this machine) | 'offline' (keywords + template); the GUI sets it
    news_days: int = 30
    holdings: str = ''
    tolerance: float = 0.0
    shortlist: int = 0              # candidates sent to the LLM; 0 = automatic (2 x picks, at least 8)
    news_grace: int = 4             # headlines published up to N days after the last close still count as current


def validate(c):
    if c.backend not in L.BACKENDS: raise ValueError('Backend must be local or offline.')
    N.parse_layers(c.layers)
    if not 0 < c.lr <= 1: raise ValueError('Learning rate must be in (0, 1].')
    if not 1 <= c.epochs <= 1000: raise ValueError('Epochs must be 1–1000.')
    if not 1 <= c.trees <= 500 or not 1 <= c.depth <= 30: raise ValueError('Use 1–500 trees and depth 1–30.')
    if not 0 <= c.sent_weight <= 10: raise ValueError('Sentiment weight must be 0–10.')
    if c.top_n < 1: raise ValueError('Pick at least 1 stock.')
    if not np.isfinite(c.cash) or c.cash <= 0: raise ValueError('Cash must be positive.')
    if not np.isfinite(c.fee) or c.fee < 0: raise ValueError('Fee must be nonnegative.')
    if not 0 <= c.tolerance <= 100: raise ValueError('Tolerance must be 0–100 %.')
    if round(c.fee, 2) != c.fee or round(c.cash, 2) != c.cash: raise ValueError('Cash and fee: at most 2 decimals.')


def run(prices, news, c, emit=lambda s, p: None, cancel=None):
    validate(c)
    stop = lambda: cancel is not None and cancel.is_set()
    out = {}
    # --- features, labels, split
    f = F.build(prices)
    train, val, test = S.split3(f, c.val_start, c.test_start)
    out['split'] = dict(train=train, val=val, test=test)
    emit('split', out['split'])
    norm = S.Normalizer(train)
    xtr, xva, xte = norm.transform(train), norm.transform(val), norm.transform(test)
    out['norm'] = dict(mean=norm.mean, std=norm.std, proof=norm.proof(train, val, test))
    emit('norm', out['norm'])
    # --- network
    net = N.Net(N.parse_layers(c.layers), c.lr)
    net.fit(xtr, train.fwd_return.to_numpy(), xva, val.fwd_return.to_numpy(), c.epochs,
            on_epoch=lambda e, tl, vl: emit('epoch', (e, tl, vl)), cancel=cancel)
    if stop(): raise InterruptedError('Cancelled')
    out['net'] = net
    emit('trained', dict(best_epoch=net.best_epoch, history=net.history))
    # --- evaluation (test set)
    rows = E.compare(train, test, xtr, xte, net, c.trees, c.depth, min(c.top_n, prices.symbol.nunique() - 1))
    out['compare'] = rows
    emit('compare', rows)
    # --- predictions on the latest date that has valid features
    last = f[f.date == f.date.max()].dropna(subset=F.FEATURES).copy()
    if last.empty:  # newest date may lack features for some stocks; fall back to latest date with any
        d = f.dropna(subset=F.FEATURES).date.max()
        last = f[f.date == d].dropna(subset=F.FEATURES).copy()
    as_of = last.date.max()
    last['pred'] = net.predict(norm.transform(last))
    if len(last) < c.top_n: raise ValueError(f'Only {len(last)} stocks have features on {as_of:%Y-%m-%d}; reduce top picks.')
    # --- sentiment: only the shortlist (best predicted returns) is sent to the language model
    emit('predicted', last[['symbol', 'close', 'pred']].sort_values('pred', ascending=False).reset_index(drop=True))
    k = min(len(last), c.shortlist or max(2 * c.top_n, 8))
    k = max(k, c.top_n)
    cands = list(last.nlargest(k, 'pred').symbol)
    if c.backend == 'local': emit('llm_loading', L.local_model_name())
    backend, note = L.resolve_backend(c.backend)
    if backend == 'local': emit('llm_loaded', L.load_local()[2])
    news_end = as_of + pd.Timedelta(days=c.news_grace)
    out['news_end'] = news_end
    emit('news_end', news_end)
    sent = L.score_all(cands, news, news_end, c.news_days, backend,
                       progress=lambda i, n, sym, res: emit('sent_progress', (i, n, sym, res)), cancel=cancel)
    none = dict(score=np.nan, reason='Outside the candidate shortlist (not scored).', source='not scored', headlines=[])
    last['cand'] = last.symbol.isin(cands)
    last['sent'] = last.symbol.map(lambda s: sent.get(s, none)['score'])
    last['reason'] = last.symbol.map(lambda s: sent.get(s, none)['reason'])
    last['source'] = last.symbol.map(lambda s: sent.get(s, none)['source'])
    last['n_head'] = last.symbol.map(lambda s: len(sent.get(s, none)['headlines']))
    out['as_of'] = as_of
    out['llm_mode'] = backend
    out['llm_note'] = note
    ranked = P.rank(last[['symbol', 'close', 'pred', 'sent', 'reason', 'source', 'n_head', 'cand']], c.sent_weight)
    out['ranked'] = ranked
    emit('ranked', ranked)
    # --- portfolio + plan
    prices_today = {r.symbol: float(r.close) for r in last.itertuples()}
    holdings = P.parse_holdings(c.holdings, prices_today)
    picks = ranked.head(c.top_n)
    emit('planning', None)
    plan = P.plan(picks, prices_today, holdings, c.cash, c.fee, c.tolerance)
    out['plan'] = plan
    emit('plan', dict(plan=plan, as_of=as_of))
    # --- explanation
    fs = P.facts(as_of, c.sent_weight, ranked, plan['goal'], plan, c.fee, c.cash)
    prompt = L.explanation_prompt(P.facts_text(fs))
    emit('explain_start', dict(prompt=prompt, template=L.offline_explanation(fs), backend=backend))
    if stop(): raise InterruptedError('Cancelled')
    emit('explaining', backend)
    text, src, bad = L.explain(prompt, fs, backend)
    out['explain'] = dict(text=text, source=src, prompt=prompt, unsupported=bad)
    emit('explain', out['explain'])
    return out
