"""
usoil_swing_robust_agent.py  (repo root)

Daily WTI crude oil (USOIL / CL=F) check with the two ported indicators
(swing_robust.py):
    data fetch (yfinance) -> Robust + Swing -> chart (PNG) -> Persian Telegram report

Same architecture as gold_swing_robust_agent.py / usd_swing_robust_agent.py.
Symbol is WTI crude futures (CL=F). No fallback symbol is used: "USOIL" is
not a standard yfinance ticker, and an ETF like USO tracks futures roll
yield differently from the front-month contract, so mixing it in as a
silent fallback would quietly change what the indicator is measuring.
If CL=F ever fails, the agent errors out rather than substituting it.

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

SYMBOL = "CL=F"        # WTI crude futures (front month, continuous)
CHART_PATH = "usoil_swing_robust.png"
DRY_RUN = os.environ.get("DRY_RUN") == "1"


# ----------------------------------------------------------------------------
# data
# ----------------------------------------------------------------------------
def fetch_usoil() -> pd.DataFrame:
    df = yf.download(SYMBOL, period="10y", interval="1d",
                     auto_adjust=True, progress=False)
    if df is None or df.empty:
        raise RuntimeError(f"No data from {SYMBOL}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if len(df) < 300:
        raise RuntimeError(f"USOIL history too short ({len(df)} rows)")
    return df


def closed_bars_only(df: pd.DataFrame) -> pd.DataFrame:
    """Drop today's (still forming) daily bar so every bar is a closed bar."""
    if df.index[-1].date() >= datetime.now(timezone.utc).date():
        df = df.iloc[:-1]
    if (datetime.now(timezone.utc).date() - df.index[-1].date()).days > 5:
        raise RuntimeError(f"Stale data, last bar = {df.index[-1].date()}")
    return df


# ----------------------------------------------------------------------------
def run(df_raw: pd.DataFrame):
    df = closed_bars_only(df_raw)
    rb = robust(df, period_seconds="D1")
    sw = swing(df["close"], last_bar_closed=True)
    info = analyze(df, rb, sw)
    path = make_chart(df, rb, sw, f"WTI Crude ({SYMBOL})", info, CHART_PATH,
                       y_label="Price (USD/bbl)", fmt="{:,.2f}", candles=True)
    msg = build_message_fa("نفت خام آمریکا (USOIL / WTI)", "دلار", SYMBOL, info)
    return info, path, msg


def main():
    df_raw = fetch_usoil()
    info, path, msg = run(df_raw)
    if DRY_RUN:
        print(msg)
        print("chart saved:", path)
        return
    token = os.environ["BOT_TOKEN"].strip()
    chat_id = os.environ["CHAT_ID"].strip()
    send_photo(token, chat_id, path, caption="USOIL / WTI | Robust + Swing")
    send_text(token, chat_id, msg)


if __name__ == "__main__":
    main()
