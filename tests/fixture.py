"""TEST-ONLY synthetic data generator. Used by unit tests so they run offline and deterministically.
The application itself has no synthetic mode."""
import numpy as np
import pandas as pd

SYMBOLS = ['ALFA', 'BRAV', 'CEDR', 'DELT', 'ECHO', 'FERN', 'GLEN', 'HALO', 'IRIS', 'JUNO', 'KITE', 'LUMA']
_POS = ['{c} beats earnings expectations and raises full-year guidance',
        '{c} announces major new product launch to strong demand',
        '{c} wins large multi-year contract, analysts upgrade the stock',
        '{c} reports record quarterly revenue and expanding margins',
        '{c} approved for expansion into new markets, growth outlook improves']
_NEG = ['{c} misses earnings estimates and cuts guidance',
        '{c} announces product recall amid safety concerns',
        '{c} faces lawsuit and regulatory investigation, analysts downgrade',
        '{c} reports falling sales and shrinking margins',
        '{c} CEO resigns unexpectedly as losses widen']
_NEU = ['{c} to present at industry conference next month',
        '{c} schedules quarterly earnings call',
        '{c} names new regional director',
        '{c} files routine annual report',
        '{c} completes scheduled maintenance at main facility']


def demo(price_path, news_path, signal=0.35):
    """SYNTHETIC data. Prices are a random walk. Headlines are generated AFTER the fact:
    with probability `signal` a headline's tone matches the stock's next-20-session return
    (good news before a rise, bad news before a fall); otherwise the tone is random.
    That deliberate leak exists only so the sentiment stage has something to find in a demo;
    it says nothing about real news."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range('2020-01-01', periods=1250)
    market = rng.normal(.0003, .009, len(dates))
    prices, news = [], []
    for sym in SYMBOLS:
        p = rng.uniform(25, 180) * np.exp(np.cumsum(market + rng.normal(.0001, .012, len(dates))))
        p = np.round(p, 2)
        vol = rng.integers(100000, 3000000, len(dates))
        prices.extend(zip(dates, [sym] * len(dates), p, vol))
        fwd = pd.Series(p).shift(-20) / pd.Series(p) - 1
        for i in range(len(dates)):
            if rng.random() > 0.12:      # roughly one headline per stock per ~8 sessions
                continue
            f = fwd.iloc[i]
            if np.isfinite(f) and rng.random() < signal:
                tone = 'pos' if f > 0 else 'neg'
            else:
                tone = rng.choice(['pos', 'neg', 'neu'], p=[.3, .3, .4])
            pool = {'pos': _POS, 'neg': _NEG, 'neu': _NEU}[tone]
            news.append((dates[i], sym, pool[rng.integers(len(pool))].format(c=sym.title() + ' Corp')))
    pd.DataFrame(prices, columns=['date', 'symbol', 'close', 'volume']).to_csv(price_path, index=False)
    pd.DataFrame(news, columns=['date', 'symbol', 'headline']).to_csv(news_path, index=False)
