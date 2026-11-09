#!/usr/bin/env python3
"""
SAINVEST_ | Daily market digest -> Telegram

Assets
  Global (yfinance) : Gold GC=F, Silver SI=F, WTI Oil CL=F
  Iran   (TGJU)     : USD free market (price_dollar_rl), 18k gold gram (geram18)
                      full daily history from api.tgju.org, converted Rial -> Toman.

Track record (same rule for every asset, no parameter tuning)
  Rolling log-price Z-score, 250-day window.
  Enter long when Z <= -1.5, exit when Z >= 0. Long/flat only.
  Signal at close t -> executed at close t+1. No fees, no leverage.

Env: BOT_TOKEN, CHAT_ID   (DRY_RUN=1 prints instead of sending)
"""
import os
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

WIN = 250
ENTRY_Z = -1.5
EXIT_Z = 0.0
TZ = ZoneInfo("Asia/Tehran")

GLOBAL_ASSETS = [
    ("🥇", "طلا (XAUUSD)", "GC=F", "$", 2),
    ("🥈", "نقره (XAGUSD)", "SI=F", "$", 3),
    ("🛢", "نفت WTI", "CL=F", "$", 2),
]
IRR_ASSETS = [
    ("💵", "دلار آزاد", "price_dollar_rl", "تومان", 0),
    ("🪙", "طلا ۱۸ عیار (گرم)", "geram18", "تومان", 0),
]


# ───────────────────────── data ─────────────────────────
def fetch_yf(ticker: str) -> pd.Series:
    import yfinance as yf

    df = yf.download(ticker, start="2012-01-01", auto_adjust=True, progress=False)
    df.columns = df.columns.get_level_values(0)
    s = df["Close"].dropna().astype(float)
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s[~s.index.duplicated(keep="last")]


def tgju_history(slug: str) -> pd.Series:
    """Daily close history from TGJU (Rial -> Toman)."""
    r = requests.get(
        f"https://api.tgju.org/v1/market/indicator/summary-table-data/{slug}",
        headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
        timeout=60,
    )
    r.raise_for_status()
    rows = r.json()["data"]
    out = {}
    for row in rows:
        # row: open, low, high, close, change, change%, gregorian date, jalali date
        greg = next(
            (c for c in row if isinstance(c, str) and re.fullmatch(r"(19|20)\d\d/\d\d/\d\d", c.strip())),
            None,
        )
        if greg is None:
            continue
        close = float(re.sub(r"<[^>]+>|,", "", str(row[3])))
        if close > 0:
            out[pd.Timestamp(greg.strip().replace("/", "-"))] = close / 10
    s = pd.Series(out).sort_index()
    if s.empty:
        raise RuntimeError(f"{slug}: no rows parsed")
    return s


# ───────────────────────── backtest ─────────────────────────
def analyze(close: pd.Series) -> dict | None:
    close = close.dropna()
    if len(close) < WIN + 60:
        return None

    lc = np.log(close)
    z = (lc - lc.rolling(WIN).mean()) / lc.rolling(WIN).std()

    # signal state machine (decided at close t)
    sig, pos = [], 0
    for zi in z.values:
        if not np.isnan(zi):
            if pos == 0 and zi <= ENTRY_Z:
                pos = 1
            elif pos == 1 and zi >= EXIT_Z:
                pos = 0
        sig.append(pos)
    sig = pd.Series(sig, index=close.index)

    # executed one close later -> earns returns from t+2
    held = sig.shift(2).fillna(0)
    equity = (1 + held * close.pct_change().fillna(0)).cumprod()
    mdd = (equity / equity.cummax() - 1).min()

    # closed trades (entry/exit at close following the signal)
    px, sg, trades, entry = close.values, sig.values, [], None
    for i in range(1, len(sg)):
        if i + 1 >= len(sg):
            break
        if sg[i] == 1 and sg[i - 1] == 0:
            entry = px[i + 1]
        elif sg[i] == 0 and sg[i - 1] == 1 and entry is not None:
            trades.append(px[i + 1] / entry - 1)
            entry = None

    first = z.first_valid_index()
    return {
        "price": float(close.iloc[-1]),
        "chg": float(close.iloc[-1] / close.iloc[-2] - 1),
        "z": float(z.iloc[-1]),
        "in_pos": bool(sg[-1] == 1),
        "n": len(trades),
        "win": float(np.mean([t > 0 for t in trades]) * 100) if trades else float("nan"),
        "total": float(equity.iloc[-1] - 1) * 100,
        "mdd": float(mdd) * 100,
        "bh": float(close.iloc[-1] / close.loc[first] - 1) * 100,
        "since": first.year,
    }


# ───────────────────────── message ─────────────────────────
def block(emoji: str, name: str, close: pd.Series, unit: str, dec: int) -> str:
    r = analyze(close)
    if r is None:
        return f"{emoji} <b>{name}</b>\n⚠️ تاریخچه برای محاسبه کافی نیست"
    state = "در موقعیت خرید" if r["in_pos"] else "خارج از بازار"
    win = "—" if np.isnan(r["win"]) else f"{r['win']:.0f}%"
    return (
        f"{emoji} <b>{name}</b>\n"
        f"قیمت: <b>{r['price']:,.{dec}f}</b> {unit} ({r['chg'] * 100:+.2f}%)\n"
        f"Z-Score: {r['z']:+.2f} | {state}\n"
        f"سابقه از {r['since']}: {r['n']} معامله · برد {win} · بازده {r['total']:+.0f}% · "
        f"حداکثر افت {r['mdd']:.0f}% · نگهداری {r['bh']:+.0f}%"
    )


def fail_block(emoji: str, name: str) -> str:
    return f"{emoji} <b>{name}</b>\n⚠️ دریافت داده ناموفق"


def jalali(now: datetime) -> str:
    import jdatetime

    return jdatetime.date.fromgregorian(date=now.date()).strftime("%Y/%m/%d")


def send(text: str) -> None:
    if os.environ.get("DRY_RUN") == "1":
        print(text)
        return
    token = os.environ["BOT_TOKEN"].strip()
    chat = os.environ["CHAT_ID"].strip()
    r = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={
            "chat_id": chat,
            "text": text,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=30,
    )
    r.raise_for_status()


def main() -> None:
    now = datetime.now(TZ)
    blocks = []

    for emoji, name, ticker, unit, dec in GLOBAL_ASSETS:
        try:
            blocks.append(block(emoji, name, fetch_yf(ticker), unit, dec))
        except Exception as e:  # keep the report alive if one source fails
            print(f"[{name}] {e}")
            blocks.append(fail_block(emoji, name))

    for emoji, name, slug, unit, dec in IRR_ASSETS:
        try:
            blocks.append(block(emoji, name, tgju_history(slug), unit, dec))
        except Exception as e:
            print(f"[{name}] {e}")
            blocks.append(fail_block(emoji, name))

    header = f"📊 <b>SAINVEST_ | گزارش روزانه بازار</b>\n🗓 {jalali(now)} · {now:%Y-%m-%d}"
    footer = (
        "<i>قانون سابقه: ورود Z ≤ −1.5 · خروج Z ≥ 0 · پنجره ۲۵۰ روزه · "
        "ورود/خروج کلوز روز بعد · بدون کارمزد و اهرم</i>\n@GoldSAinvest"
    )
    send("\n\n".join([header, *blocks, footer]))


if __name__ == "__main__":
    main()
