"""Real market data via yfinance: daily adjusted closes + volume, and the latest Yahoo Finance headlines.

Honest limits: Yahoo exposes only the most recent ~10-50 headlines per ticker, not years of history.
So news is used for the CURRENT ranking only (that is exactly how the pipeline uses it); it cannot be
back-tested. Prices are split/dividend adjusted; the latest adjusted close equals the real last close."""
import time
from datetime import datetime, timedelta, timezone
import pandas as pd

DEFAULT_TICKERS = ('AAPL MSFT GOOGL AMZN META NVDA TSLA JPM JNJ XOM WMT PG KO PEP DIS NFLX INTC CSCO ORCL ADBE '
                   'V MA HD BAC PFE')


def parse_tickers(text):
    out, seen = [], set()
    for t in text.replace(',', ' ').replace(';', ' ').split():
        t = t.strip().upper()
        if t and t not in seen:
            seen.add(t); out.append(t)
    return out


def parse_news(raw, symbol):
    """Handles both yfinance news layouts:
       old: {'title': ..., 'providerPublishTime': epoch_seconds}
       new: {'content': {'title': ..., 'pubDate': '2025-01-15T14:30:00Z'}}"""
    rows = []
    for item in raw or []:
        try:
            c = item.get('content') if isinstance(item.get('content'), dict) else item
            title = (c.get('title') or '').strip()
            if 'pubDate' in c and c['pubDate']:
                when = pd.Timestamp(c['pubDate'])
            elif c.get('providerPublishTime'):
                when = pd.Timestamp(datetime.fromtimestamp(int(c['providerPublishTime']), tz=timezone.utc))
            elif c.get('displayTime'):
                when = pd.Timestamp(c['displayTime'])
            else:
                continue
            if when.tzinfo is not None:
                when = when.tz_convert('UTC').tz_localize(None)
            if title:
                rows.append((when.normalize(), symbol, title))
        except Exception:
            continue
    return rows


def download(tickers, years, folder, progress=None, cancel=None, pause=0.25):
    """-> (prices_path, news_path, report dict). Raises RuntimeError if nothing usable was downloaded."""
    try:
        import yfinance as yf
    except ImportError:
        raise RuntimeError('Downloading needs yfinance:  pip install yfinance')
    folder.mkdir(parents=True, exist_ok=True)
    start = (datetime.now() - timedelta(days=int(years * 365.25))).strftime('%Y-%m-%d')
    prices, news, ok, failed = [], [], [], []
    for i, sym in enumerate(tickers, 1):
        if cancel is not None and cancel.is_set():
            raise RuntimeError('Download cancelled.')
        if progress:
            progress(i, len(tickers), sym)
        try:
            t = yf.Ticker(sym)
            h = t.history(start=start, auto_adjust=True)
            h = h[['Close', 'Volume']].dropna()
            h = h[h.Close > 0]
            if len(h) < 300:
                raise ValueError(f'only {len(h)} rows')
            idx = h.index.tz_localize(None) if getattr(h.index, 'tz', None) is not None else h.index
            df = pd.DataFrame({'date': pd.DatetimeIndex(idx).normalize(), 'symbol': sym,
                               'close': h.Close.round(2).to_numpy(), 'volume': h.Volume.to_numpy()})
            prices.append(df.drop_duplicates(['date']))
            ok.append(sym)
        except Exception as e:
            failed.append(f'{sym} ({str(e)[:60]})')
            continue
        try:
            raw = t.get_news(count=50) if hasattr(t, 'get_news') else t.news
            news.extend(parse_news(raw, sym))
        except Exception:
            pass          # missing news for a ticker is not fatal
        time.sleep(pause)
    if not prices:
        raise RuntimeError('No price data could be downloaded. Check your internet connection and the ticker symbols.')
    p = pd.concat(prices).sort_values(['date', 'symbol'])
    pp, npth = folder / 'prices.csv', folder / 'news.csv'
    p.to_csv(pp, index=False)
    pd.DataFrame(news, columns=['date', 'symbol', 'headline']).drop_duplicates().to_csv(npth, index=False)
    return pp, npth, dict(ok=ok, failed=failed, rows=len(p), headlines=len(news), last=f'{p.date.max():%Y-%m-%d}')
