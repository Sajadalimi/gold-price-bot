"""
btc_swing_robust_agent.py  (repo root)

Daily BTC-USD check with the two ported indicators (swing_robust.py):
    data fetch (yfinance) -> Robust + Swing -> chart (PNG) -> Persian Telegram report

Same architecture as gold_swing_robust_agent.py / usd_swing_robust_agent.py.
Note: BTC trades 7 days/week, so yfinance daily bars include weekends —
period_seconds="D1" still works fine for Robust's ratchet rule since bar
spacing is uniform (no gaps to account for).

Env / secrets : BOT_TOKEN, CHAT_ID           (DRY_RUN=1 -> no Telegram, prints text)
Requirements  : numpy pandas requests yfinance matplotlib jdatetime
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swing_robust import robust, swing                                       # noqa: E402
from swing_robust_core import (analyze, make_chart, build_message_fa,        # noqa: E402
                                send_photo, send_text)

SYMBOLS = ("BTC-USD",)
CHART_PATH = "btc_swing_robust.png"
DRY_RUN = os.environ.get("DRY_RUN") == "1"


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def fetch_btc() -> tuple[str, pd.DataFrame]:
    last_err = None
    for sym in SYMBOLS:
        try:
            df = yf.download(sym, period="10y", interval="1d",
                             auto_adjust=True, progress=False)
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
            df.index = pd.to_datetime(df.index).tz_localize(None)
            df = df[~df.index.duplicated(keep="last")].sort_index()
            if len(df) < 300:
                continue
            return sym, df
        except Exception as e:
            last_err = e
    raise RuntimeError(f"No BTC data from {SYMBOLS}: {last_err}")


def closed_bars_only(df: pd.DataFrame) -> pd.DataFrame:
    """Drop today's (still forming) daily bar so every bar is a closed bar."""
    if df.index[-1].date() >= datetime.now(timezone.utc).date():
        df = df.iloc[:-1]
    if (datetime.now(timezone.utc).date() - df.index[-1].date()).days > 5:
        raise RuntimeError(f"Stale data, last bar = {df.index[-1].date()}")
    return df


# ----------------------------------------------------------------------------
def run(df_raw: pd.DataFrame, symbol: str):
    df = closed_bars_only(df_raw)
    rb = robust(df, period_seconds="D1")
    sw = swing(df["close"], last_bar_closed=True)
    info = analyze(df, rb, sw)
    path = make_chart(df, rb, sw, f"BTC-USD ({symbol})", info, CHART_PATH,
                       y_label="Price (USD)", fmt="{:,.0f}", candles=True)
    msg = build_message_fa("بیت‌کوین (BTC/USD)", "دلار", symbol, info)
    return info, path, msg


def main():
    symbol, df_raw = fetch_btc()
    info, path, msg = run(df_raw, symbol)
    if DRY_RUN:
        print(msg)
        print("chart saved:", path)
        return
    token = os.environ["BOT_TOKEN"].strip()
    chat_id = os.environ["CHAT_ID"].strip()
    send_photo(token, chat_id, path, caption="BTC/USD | Robust + Swing")
    send_text(token, chat_id, msg)


if __name__ == "__main__":
    main()
