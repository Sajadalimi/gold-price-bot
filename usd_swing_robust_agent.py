"""
usd_swing_robust_agent.py  (repo root)

Daily USD/IRR free-market check with Robust + Swing.

Data source: algotik_tse.get_currency("dollar") — TGJU-sourced, confirmed
to work on GitHub Actions (unlike finpy_tse/most algotik_tse TSETMC
functions, which get IP-blocked there). Returns real daily OHLC directly,
so — unlike the 18k-gold agent — no self-built history is needed here.

Env / secrets : BOT_TOKEN, CHAT_ID   (DRY_RUN=1 -> no Telegram, prints text)
Requirements  : numpy pandas requests algotik_tse matplotlib jdatetime
"""
from __future__ import annotations

import os
import sys
from datetime import datetime, timezone

import pandas as pd
import algotik_tse as att

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from swing_robust import robust, swing                                   # noqa: E402
from swing_robust_core import analyze, make_chart, build_message_fa, send_photo, send_text  # noqa: E402

CHART_PATH = "usd_irr_swing_robust.png"
UNIT = "ریال"
DRY_RUN = os.environ.get("DRY_RUN") == "1"


# ----------------------------------------------------------------------------
def fetch_usd() -> pd.DataFrame:
    df = att.get_currency("dollar", date_format="gregorian", progress=False)
    if df is None or df.empty:
        raise RuntimeError("algotik_tse.get_currency('dollar') returned no data")
    df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    df.index = pd.to_datetime(df.index)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if len(df) < 300:
        raise RuntimeError(f"USD/IRR history too short ({len(df)} rows)")
    return df


def closed_bars_only(df: pd.DataFrame) -> pd.DataFrame:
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
    path = make_chart(df, rb, sw, "USD/IRR (Free Market)", info, CHART_PATH,
                       y_label="Price (Rial)", fmt="{:,.0f}", candles=True)
    msg = build_message_fa("دلار آزاد (USD/IRR)", UNIT, "TGJU / algotik_tse", info)
    return info, path, msg


def main():
    df_raw = fetch_usd()
    info, path, msg = run(df_raw)
    if DRY_RUN:
        print(msg)
        print("chart saved:", path)
        return
    token = os.environ["BOT_TOKEN"].strip()
    chat_id = os.environ["CHAT_ID"].strip()
    send_photo(token, chat_id, path, caption="USD/IRR | Robust + Swing")
    send_text(token, chat_id, msg)


if __name__ == "__main__":
    main()
