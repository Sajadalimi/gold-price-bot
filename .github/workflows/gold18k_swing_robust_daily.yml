"""
gold18k_swing_robust_agent.py  (repo root)

Daily 18-karat gold (طلای ۱۸ عیار) check with Robust + Swing.

Data source: algotik_tse.get_tgju_history("gold-18k") — TGJU's confirmed
gold-18k series (algotik_tse >= 1.8.0), returning real historical OHLC
directly. This replaced an earlier Navasan-snapshot + self-built-CSV
approach: Navasan only exposes a live price, not history, so the first
version of this agent had to accumulate its own daily series one point at
a time. get_tgju_history() makes that unnecessary — same shape as
usd_swing_robust_agent.py now.

Env / secrets : BOT_TOKEN, CHAT_ID   (DRY_RUN=1 -> no Telegram, prints text)
Requirements  : numpy pandas requests "algotik_tse>=1.8.0" matplotlib jdatetime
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

CHART_PATH = "gold18k_swing_robust.png"
DRY_RUN = os.environ.get("DRY_RUN") == "1"


# ----------------------------------------------------------------------------
def fetch_gold18k() -> tuple[pd.DataFrame, str]:
    df = att.get_tgju_history("gold-18k", date_format="gregorian", progress=False)
    if df is None or df.empty:
        raise RuntimeError("algotik_tse.get_tgju_history('gold-18k') returned no data")
    unit = df.attrs.get("unit", "Rial")
    df = df.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna()
    df.index = pd.to_datetime(df.index)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if len(df) < 300:
        raise RuntimeError(f"18k gold history too short ({len(df)} rows)")
    return df, unit


def closed_bars_only(df: pd.DataFrame) -> pd.DataFrame:
    if df.index[-1].date() >= datetime.now(timezone.utc).date():
        df = df.iloc[:-1]
    if (datetime.now(timezone.utc).date() - df.index[-1].date()).days > 5:
        raise RuntimeError(f"Stale data, last bar = {df.index[-1].date()}")
    return df


# ----------------------------------------------------------------------------
def run(df_raw: pd.DataFrame, unit: str):
    df = closed_bars_only(df_raw)
    rb = robust(df, period_seconds="D1")
    sw = swing(df["close"], last_bar_closed=True)
    info = analyze(df, rb, sw)
    path = make_chart(df, rb, sw, "18k Gold IRR (TGJU)", info, CHART_PATH,
                       y_label="Price (Rial)", fmt="{:,.0f}", candles=True)
    msg = build_message_fa("طلای ۱۸ عیار", unit, "TGJU / algotik_tse", info)
    return info, path, msg


def main():
    df_raw, unit = fetch_gold18k()
    info, path, msg = run(df_raw, unit)
    if DRY_RUN:
        print(msg)
        print("chart saved:", path)
        return
    token = os.environ["BOT_TOKEN"].strip()
    chat_id = os.environ["CHAT_ID"].strip()
    send_photo(token, chat_id, path, caption="طلای ۱۸ عیار | Robust + Swing")
    send_text(token, chat_id, msg)


if __name__ == "__main__":
    main()
