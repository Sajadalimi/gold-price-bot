"""Serve daily prices from data/tse/*.csv. Usage: `import tse_cache` in any agent."""
import datetime as dt
import os
import re
from pathlib import Path

import jdatetime
import oxtapus as ox
import polars as pl

DIR = Path(__file__).resolve().parent / "data" / "tse"
MAX_AGE_DAYS = int(os.getenv("TSE_MAX_AGE_DAYS", "10"))


def _greg(v):
    if v is None or isinstance(v, dt.date):
        return v
    y, m, d = map(int, re.match(r"(\d{4})\D?(\d\d?)\D?(\d\d?)", str(v)).groups())
    return jdatetime.date(y, m, d).togregorian() if y < 1700 else dt.date(y, m, d)


def _load(symbol, start, end):
    path = DIR / f"{symbol}.csv"
    if not path.exists():
        return None
    df = pl.read_csv(path, try_parse_dates=True, infer_schema_length=None)
    last = df["trading_date"].max()
    if (dt.date.today() - last).days > MAX_AGE_DAYS:
        raise RuntimeError(f"Cached data for {symbol} is stale (last {last}); check the fetch workflow")
    print(f"tse_cache: {symbol} -> {df.height} rows, last {last}")
    if start:
        df = df.filter(pl.col("trading_date") >= _greg(start))
    if end:
        df = df.filter(pl.col("trading_date") <= _greg(end))
    return df


_live = ox.tsetmc.daily_prices


def daily_prices(symbols, start=None, end=None, **kw):
    names = [symbols] if isinstance(symbols, str) else list(symbols)
    frames = [_load(s, start, end) for s in names]
    if all(f is not None for f in frames):
        return pl.concat(frames, how="diagonal_relaxed")
    return _live(symbols, start=start, end=end, **kw)


ox.tsetmc.daily_prices = daily_prices
if hasattr(ox, "daily_prices"):
    ox.daily_prices = daily_prices
