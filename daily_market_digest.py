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
import io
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
    ("🥇", "طلا (XAUUSD)", "GC=F", "$", 2, "Gold XAUUSD"),
    ("🥈", "نقره (XAGUSD)", "SI=F", "$", 3, "Silver XAGUSD"),
    ("🛢", "نفت WTI", "CL=F", "$", 2, "WTI Crude Oil"),
]
IRR_ASSETS = [
    ("💵", "دلار آزاد", "price_dollar_rl", "تومان", 0, "USD Free Market (Toman)"),
    ("🪙", "طلا ۱۸ عیار (گرم)", "geram18", "تومان", 0, "Gold 18K per gram (Toman)"),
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
        "_close": close,
        "_z": z,
        "_sig": sig,
        "_mu": lc.rolling(WIN).mean(),
        "_sd": lc.rolling(WIN).std(),
    }



# ───────────────────────── charts ─────────────────────────
def chart_png(label: str, r: dict, days: int = 520) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c, z, sig = r["_close"], r["_z"], r["_sig"]
    mu, sd = r["_mu"], r["_sd"]
    band = lambda k: np.exp(mu + k * sd)
    sl = c.index[-days:]
    bg, ink = "#FAF6EC", "#1F2937"

    fig, (ax, az) = plt.subplots(
        2, 1, figsize=(11, 7.2), dpi=130, sharex=True,
        gridspec_kw={"height_ratios": [3, 1.3], "hspace": 0.06},
    )
    fig.patch.set_facecolor(bg)
    for a in (ax, az):
        a.set_facecolor(bg)
        a.grid(alpha=0.25)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)

    ax.plot(sl, c.loc[sl], color=ink, lw=1.6, label="Close")
    ax.plot(sl, band(0).loc[sl], color="#6B7280", lw=1, ls="--", label=f"{WIN}d mean")
    ax.fill_between(sl, band(ENTRY_Z).loc[sl], band(-ENTRY_Z).loc[sl], color="#D97706", alpha=0.12,
                    label=f"±{abs(ENTRY_Z)}σ band")
    ax.plot(sl, band(ENTRY_Z).loc[sl], color="#16A34A", lw=0.9)
    ax.plot(sl, band(-ENTRY_Z).loc[sl], color="#DC2626", lw=0.9)

    # executed entries/exits (one close after the signal)
    chg = sig.diff().fillna(0)
    idx = list(c.index)
    for i, d in enumerate(idx[:-1]):
        if d in sl and chg.iloc[i] != 0:
            x = idx[i + 1]
            up = chg.iloc[i] > 0
            ax.scatter(x, c.iloc[i + 1], marker="^" if up else "v", s=70,
                       color="#16A34A" if up else "#DC2626", zorder=5)
    ax.set_title(f"{label}   |   Z = {r['z']:+.2f}", color=ink, fontsize=13, loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=9)

    az.plot(sl, z.loc[sl], color="#2563EB", lw=1.3)
    az.axhline(0, color="#6B7280", lw=1, ls="--")
    az.axhline(ENTRY_Z, color="#16A34A", lw=1)
    az.axhline(-ENTRY_Z, color="#DC2626", lw=1)
    az.fill_between(sl, z.loc[sl], ENTRY_Z, where=(z.loc[sl] <= ENTRY_Z), color="#16A34A", alpha=0.25)
    az.set_ylabel("Z-Score", color=ink)
    az.text(0.995, 0.86, "SAINVEST_", transform=az.transAxes, ha="right", color="#9CA3AF", fontsize=10)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


def send_charts(charts: list[tuple[str, bytes]]) -> None:
    if not charts:
        return
    if os.environ.get("DRY_RUN") == "1":
        for i, (label, png) in enumerate(charts):
            open(f"chart_{i}.png", "wb").write(png)
        return
    import json

    token = os.environ["BOT_TOKEN"].strip()
    chat = os.environ["CHAT_ID"].strip()
    base = f"https://api.telegram.org/bot{token}"
    if len(charts) == 1:
        r = requests.post(f"{base}/sendPhoto", data={"chat_id": chat},
                          files={"photo": ("chart.png", charts[0][1])}, timeout=120)
    else:
        media = [{"type": "photo", "media": f"attach://p{i}"} for i in range(len(charts))]
        files = {f"p{i}": (f"p{i}.png", png) for i, (_, png) in enumerate(charts)}
        r = requests.post(f"{base}/sendMediaGroup",
                          data={"chat_id": chat, "media": json.dumps(media)}, files=files, timeout=180)
    r.raise_for_status()


# ───────────────────────── message ─────────────────────────
def block(emoji: str, name: str, close: pd.Series, unit: str, dec: int,
          label: str = "", charts: list | None = None) -> str:
    r = analyze(close)
    if r is not None and charts is not None:
        try:
            charts.append((label, chart_png(label, r)))
        except Exception as e:
            print(f"[chart {label}] {e}")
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
    blocks, charts = [], []

    for emoji, name, ticker, unit, dec, label in GLOBAL_ASSETS:
        try:
            blocks.append(block(emoji, name, fetch_yf(ticker), unit, dec, label, charts))
        except Exception as e:  # keep the report alive if one source fails
            print(f"[{name}] {e}")
            blocks.append(fail_block(emoji, name))

    for emoji, name, slug, unit, dec, label in IRR_ASSETS:
        try:
            blocks.append(block(emoji, name, tgju_history(slug), unit, dec, label, charts))
        except Exception as e:
            print(f"[{name}] {e}")
            blocks.append(fail_block(emoji, name))

    header = f"📊 <b>SAINVEST_ | گزارش روزانه بازار</b>\n🗓 {jalali(now)} · {now:%Y-%m-%d}"
    footer = (
        "<i>قانون سابقه: ورود Z ≤ −1.5 · خروج Z ≥ 0 · پنجره ۲۵۰ روزه · "
        "ورود/خروج کلوز روز بعد · بدون کارمزد و اهرم</i>\n@GoldSAinvest"
    )
    send("\n\n".join([header, *blocks, footer]))
    try:
        send_charts(charts)
    except Exception as e:
        print(f"[charts] {e}")


if __name__ == "__main__":
    main()
