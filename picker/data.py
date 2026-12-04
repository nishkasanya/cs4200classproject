"""Price and news loading (strict validation) for real market data."""
import numpy as np
import pandas as pd

PRICE_COLS = {'date', 'symbol', 'close', 'volume'}
NEWS_COLS = {'date', 'symbol', 'headline'}


def load_prices(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    if not PRICE_COLS.issubset(df.columns):
        raise ValueError('Price CSV needs date, symbol, close, volume columns.')
    df = df[sorted(PRICE_COLS)].copy()
    df['date'] = pd.to_datetime(df.date, errors='raise').dt.normalize()
    if df.isna().any().any():
        raise ValueError('Missing values are not allowed in the price file.')
    df['symbol'] = df.symbol.astype(str).str.strip().str.upper()
    for c in ['close', 'volume']:
        df[c] = pd.to_numeric(df[c], errors='raise')
    if not np.isfinite(df[['close', 'volume']]).all().all() or (df.close <= 0).any() or (df.volume < 0).any() or (df.symbol == '').any():
        raise ValueError('Prices must be positive, volumes nonnegative, symbols nonempty.')
    # The Assignment 1 planner works in whole cents, so round once, here.
    # Every later stage (features, allocation, planner, display) sees the same price.
    df['close'] = df.close.round(2)
    if (df.close <= 0).any():
        raise ValueError('A close price rounds to $0.00 and cannot be traded.')
    if df.duplicated(['symbol', 'date']).any():
        raise ValueError('Duplicate symbol/date rows detected.')
    return df.sort_values(['date', 'symbol']).reset_index(drop=True)


def load_news(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip().str.lower()
    if not NEWS_COLS.issubset(df.columns):
        raise ValueError('News CSV needs date, symbol, headline columns.')
    df = df[['date', 'symbol', 'headline']].copy()
    df['date'] = pd.to_datetime(df.date, errors='raise').dt.normalize()
    df['symbol'] = df.symbol.astype(str).str.strip().str.upper()
    df['headline'] = df.headline.astype(str).str.strip()
    df = df[df.headline != ''].drop_duplicates()
    return df.sort_values(['date', 'symbol']).reset_index(drop=True)


def price_info(df):
    per = df.groupby('symbol').size()
    return (f'{df.symbol.nunique()} stocks  •  {len(df):,} rows  •  {df.date.min():%Y-%m-%d} → {df.date.max():%Y-%m-%d}'
            f'  •  no missing values')


def news_info(df):
    if df.empty:
        return '0 headlines (sentiment will report "no recent headlines")'
    per = df.groupby('symbol').size()
    return (f'{len(df):,} headlines  •  {df.symbol.nunique()} stocks  •  {df.date.min():%Y-%m-%d} → {df.date.max():%Y-%m-%d}'
            f'  •  {per.min()}–{per.max()} per stock')
