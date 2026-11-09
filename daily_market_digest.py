#!/usr/bin/env python3
"""
SAINVEST_ | Daily market charts -> Telegram

Assets
  Global (yfinance) : Gold GC=F, Silver SI=F, WTI Oil CL=F
  Iran   (TGJU)     : USD free market (price_dollar_rl), 18k gold gram (geram18)  [Rial -> Toman]

Indicator: Python port of "AHANIFX | Trade Assistant v2" (Pine v6), same-timeframe case
(Zone timeframe = chart timeframe = Daily), default settings.
Ported : pivot supply/demand zones (full lifecycle), fair value gaps, linear regression,
         Moving Average 1 (EMA 20) and Moving Average 2 (EMA 50).
Visible by default in the original: pivot zones + both MAs (FVG and LR are off by default).
Not ported: liquidity boxes, dashboards/tables, alerts.

Only fully closed daily candles are used (today's candle is dropped), like barstate.isconfirmed.

Env: BOT_TOKEN, CHAT_ID   (DRY_RUN=1 saves PNGs and prints the text instead of sending)
"""
import io
import json
import os
import re
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

TZ = ZoneInfo("Asia/Tehran")

# ───────────── indicator inputs (defaults of the Pine script) ─────────────
SHOW_PIVOTS = True
SHOW_FVG = False
SHOW_LR = False
SHOW_MA1 = True
SHOW_MA2 = True
LEFT_BARS = 5
RIGHT_BARS = 5
SHOW_HIGH = True            # supply zones
SHOW_LOW = True             # demand zones
ZONE_RANGE = "Wicks"        # "Wicks" | "Body"
EVENT_RANGE = "Wicks"       # touch / break price range
AFTER_BREAK = "Shorten near pivot"   # | "Stop at break candle"
SHORT_BARS = 5
KEEP_COUNT = 150            # maximum stored zones
GAP_LIMIT = 60              # maximum stored gaps
SHOW_MID = True
SHOW_PRICE = True
TRANSPARENCY = 82
MA1 = ("EMA", 20)
MA2 = ("EMA", 50)
LR_LEN = 100
LR_SMOOTH = ("None", 5)

# TradingView palette
C_ORANGE, C_AQUA, C_FUCHSIA, C_GRAY = "#FF9800", "#00BCD4", "#E040FB", "#787B86"
C_TEAL, C_MAROON, C_BLUE, C_RED, C_LIME = "#089981", "#880E4F", "#2962FF", "#F23645", "#00E676"

PLOT_BARS = 260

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
def _drop_open_candle(df: pd.DataFrame) -> pd.DataFrame:
    today = pd.Timestamp(datetime.now(TZ).date())
    return df[df.index < today]


def fetch_yf(ticker: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(ticker, start="2012-01-01", auto_adjust=True, progress=False)
    df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close"]].dropna().astype(float)
    df.columns = ["o", "h", "l", "c"]
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df[~df.index.duplicated(keep="last")].sort_index()
    return _drop_open_candle(df)


def tgju_history(slug: str) -> pd.DataFrame:
    """Daily OHLC history from TGJU (Rial -> Toman)."""
    r = requests.get(
        f"https://api.tgju.org/v1/market/indicator/summary-table-data/{slug}",
        headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"},
        timeout=60,
    )
    r.raise_for_status()
    num = lambda x: float(re.sub(r"<[^>]+>|,", "", str(x)))
    out = {}
    for row in r.json()["data"]:
        # row: open, low, high, close, change, change%, gregorian date, jalali date
        greg = next(
            (c for c in row if isinstance(c, str) and re.fullmatch(r"(19|20)\d\d/\d\d/\d\d", c.strip())),
            None,
        )
        if greg is None:
            continue
        o, a, b, c = (num(row[i]) for i in range(4))
        if c <= 0:
            continue
        vals = [o, a, b, c]
        out[pd.Timestamp(greg.strip().replace("/", "-"))] = (
            o / 10, max(vals) / 10, min(vals) / 10, c / 10
        )
    df = pd.DataFrame.from_dict(out, orient="index", columns=["o", "h", "l", "c"]).sort_index()
    if df.empty:
        raise RuntimeError(f"{slug}: no rows parsed")
    return _drop_open_candle(df)


# ───────────────────────── indicator port ─────────────────────────
class Zone:
    __slots__ = ("top", "bottom", "supply", "active", "armed", "touched", "origin", "short_end", "right", "price")

    def __init__(self, top, bottom, supply, origin, price):
        self.top, self.bottom, self.supply = top, bottom, supply
        self.active, self.armed, self.touched = True, False, False
        self.origin, self.short_end, self.right, self.price = origin, None, None, price


class Gap:
    __slots__ = ("top", "bottom", "bear", "active", "touched", "origin", "short_end", "right")

    def __init__(self, top, bottom, bear, origin):
        self.top, self.bottom, self.bear = top, bottom, bear
        self.active, self.touched, self.origin = True, False, origin
        self.short_end, self.right = None, None


def pivots(h: np.ndarray, l: np.ndarray):
    """ta.pivothigh/ta.pivotlow(left, right): value reported on the confirmation bar."""
    n = len(h)
    ph, pl = np.full(n, np.nan), np.full(n, np.nan)
    for i in range(LEFT_BARS + RIGHT_BARS, n):
        k = i - RIGHT_BARS
        if h[k] > h[k - LEFT_BARS:k].max() and h[k] >= h[k + 1:i + 1].max():
            ph[i] = h[k]
        if l[k] < l[k - LEFT_BARS:k].min() and l[k] <= l[k + 1:i + 1].min():
            pl[i] = l[k]
    return ph, pl


def run_indicator(df: pd.DataFrame):
    o, h, l, c = (df[k].values for k in ("o", "h", "l", "c"))
    n = len(df)
    ph, pl = pivots(h, l)
    zones: list[Zone] = []
    gaps: list[Gap] = []

    def rng(j):
        return (h[j], l[j]) if EVENT_RANGE == "Wicks" else (max(o[j], c[j]), min(o[j], c[j]))

    def finish_of(obj, edge):
        if AFTER_BREAK == "Shorten near pivot" and obj.short_end is not None:
            return obj.short_end
        return edge

    def source_update(z: Zone, j: int, replay: bool):
        if not z.active:
            return
        if j - z.origin == SHORT_BARS:
            z.short_end = j
        if replay:
            hi, lo = rng(j)
            broken = hi > z.top if z.supply else lo < z.bottom
            if not z.touched and hi >= z.bottom and lo <= z.top and (z.armed or broken):
                z.touched = True
            if broken:
                z.active = False
                z.right = finish_of(z, j + 1)
            elif (hi < z.bottom if z.supply else lo > z.top):
                z.armed = True

    def add_zone(supply: bool, price: float, i: int):
        p = i - RIGHT_BARS
        top = max(o[p], c[p]) if ZONE_RANGE == "Body" else h[p]
        bottom = min(o[p], c[p]) if ZONE_RANGE == "Body" else l[p]
        if top > bottom:
            if len(zones) >= KEEP_COUNT:
                zones.pop(0)
            z = Zone(top, bottom, supply, p, price)
            for j in range(p + 1, i + 1):
                source_update(z, j, True)
            zones.append(z)

    for i in range(n):
        # fair value gaps (confirmed after the third candle)
        if SHOW_FVG:
            for g in gaps:
                if g.active and i - g.origin == SHORT_BARS:
                    g.short_end = i
            if i >= 2:
                if l[i] > h[i - 2]:
                    if len(gaps) >= GAP_LIMIT:
                        gaps.pop(0)
                    gaps.append(Gap(l[i], h[i - 2], False, i))
                elif h[i] < l[i - 2]:
                    if len(gaps) >= GAP_LIMIT:
                        gaps.pop(0)
                    gaps.append(Gap(l[i - 2], h[i], True, i))

        for z in zones:
            source_update(z, i, False)

        if i >= RIGHT_BARS:
            if SHOW_PIVOTS and SHOW_HIGH and not np.isnan(ph[i]):
                add_zone(True, ph[i], i)
            if SHOW_PIVOTS and SHOW_LOW and not np.isnan(pl[i]):
                add_zone(False, pl[i], i)

        # chart-timeframe events on this closed candle
        hi, lo = rng(i)
        edge = i + 1
        if SHOW_FVG:
            for g in gaps:
                if g.origin != i and g.active:
                    if not g.touched and hi >= g.bottom and lo <= g.top:
                        g.touched = True
                    if (hi > g.top) if g.bear else (lo < g.bottom):
                        g.active = False
                        g.right = finish_of(g, edge)

        for z in zones:
            if z.active and z.origin + RIGHT_BARS != i:
                crosses = hi > z.top if z.supply else lo < z.bottom
                overlap = hi >= z.bottom and lo <= z.top
                if crosses:
                    if overlap and not z.touched:
                        z.touched = True
                    z.active = False
                    z.right = finish_of(z, edge)
                elif not z.touched:
                    if overlap and z.armed:
                        z.touched = True
                    elif (hi < z.bottom) if z.supply else (lo > z.top):
                        z.armed = True
    return zones, gaps


def ma(series: pd.Series, kind: str, length: int) -> pd.Series:
    if kind == "EMA":
        return series.ewm(span=length, adjust=False).mean()
    return series.rolling(length).mean()


def linreg(series: pd.Series, length: int) -> pd.Series:
    y = series.values
    x = np.arange(length)
    xm = x.mean()
    ssx = ((x - xm) ** 2).sum()
    out = np.full(len(y), np.nan)
    for i in range(length - 1, len(y)):
        w = y[i - length + 1:i + 1]
        ym = w.mean()
        slope = ((x - xm) * (w - ym)).sum() / ssx
        out[i] = ym + slope * (length - 1 - xm)
    r = pd.Series(out, index=series.index)
    kind, ln = LR_SMOOTH
    if kind == "EMA":
        r = r.ewm(span=ln, adjust=False).mean()
    elif kind == "SMA":
        r = r.rolling(ln).mean()
    return r


# ───────────────────────── chart ─────────────────────────
def chart_png(label: str, df: pd.DataFrame, dec: int) -> bytes:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    zones, gaps = run_indicator(df)
    n = len(df)
    start = max(0, n - PLOT_BARS)
    xmax = n - 1 + 10
    alpha = 1 - TRANSPARENCY / 100
    o, h, l, c = (df[k].values for k in ("o", "h", "l", "c"))
    bg, ink = "#FAF6EC", "#1F2937"

    fig, ax = plt.subplots(figsize=(11, 6.8), dpi=130)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    ax.grid(alpha=0.25)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    lo_y, hi_y = l[start:].min(), h[start:].max()
    pad = (hi_y - lo_y) * 0.04
    ylim = (lo_y - pad, hi_y + pad)

    # pivot zones
    for z in zones:
        right = xmax if z.active else z.right
        if right < start:
            continue
        fill = C_AQUA if z.touched else (C_ORANGE if z.active else C_GRAY)
        edge = C_AQUA if (z.touched and z.active) else (C_ORANGE if z.active else C_GRAY)
        ax.add_patch(Rectangle((z.origin, z.bottom), right - z.origin, z.top - z.bottom,
                               facecolor=fill, alpha=alpha, edgecolor="none", zorder=1))
        ax.add_patch(Rectangle((z.origin, z.bottom), right - z.origin, z.top - z.bottom,
                               facecolor="none", edgecolor=edge, lw=0.9,
                               ls="-" if z.active else ":", zorder=2))
        if SHOW_MID:
            m = (z.top + z.bottom) / 2
            ax.plot([z.origin, right], [m, m], color=C_FUCHSIA if z.active else C_GRAY,
                    lw=0.9, ls="--", zorder=2)
        if SHOW_PRICE and z.origin >= start and ylim[0] <= z.price <= ylim[1]:
            ax.annotate(f"{z.price:,.{dec}f}", (z.origin, z.price), fontsize=6.5, color="black",
                        ha="center", va="bottom" if z.supply else "top",
                        xytext=(0, 4 if z.supply else -4), textcoords="offset points",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#CBD5E1", lw=0.5), zorder=6)

    # fair value gaps
    for g in gaps:
        right = xmax if g.active else g.right
        if right < start:
            continue
        col = C_AQUA if g.touched else (C_MAROON if g.bear else C_TEAL)
        ax.add_patch(Rectangle((g.origin, g.bottom), right - g.origin, g.top - g.bottom,
                               facecolor=col, alpha=alpha, edgecolor=col if g.active else C_GRAY,
                               lw=0.8, ls="-" if g.active else ":", zorder=1))

    # candles
    x = np.arange(start, n)
    up = c[start:] >= o[start:]
    cols = np.where(up, C_TEAL, C_RED)
    ax.vlines(x, l[start:], h[start:], colors=cols, lw=0.9, zorder=3)
    ax.bar(x, np.abs(c[start:] - o[start:]), bottom=np.minimum(o[start:], c[start:]),
           width=0.62, color=cols, zorder=3)

    # moving averages / regression
    if SHOW_MA1:
        ax.plot(x, ma(df["c"], *MA1).values[start:], color=C_BLUE, lw=1.6, zorder=4,
                label=f"{MA1[0]} {MA1[1]}")
    if SHOW_MA2:
        ax.plot(x, ma(df["c"], *MA2).values[start:], color=C_RED, lw=1.6, zorder=4,
                label=f"{MA2[0]} {MA2[1]}")
    if SHOW_LR:
        lr = linreg(df["c"], LR_LEN).values
        for i in range(max(start, 1), n):
            if not np.isnan(lr[i]) and not np.isnan(lr[i - 1]):
                ax.plot([i - 1, i], [lr[i - 1], lr[i]], lw=1.8, zorder=4,
                        color=C_LIME if lr[i] >= lr[i - 1] else C_RED)

    ax.set_xlim(start - 1, xmax)
    ax.set_ylim(*ylim)
    idx = [int(t) for t in np.linspace(start, n - 1, 7)]
    ax.set_xticks(idx)
    ax.set_xticklabels([df.index[t].strftime("%Y-%m-%d") for t in idx], fontsize=8)
    ax.yaxis.tick_right()
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title(f"{label}  |  1D  |  last closed {df.index[-1]:%Y-%m-%d}", color=ink,
                 fontsize=12.5, loc="left", fontweight="bold")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    ax.text(0.995, 0.02, "SAINVEST_", transform=ax.transAxes, ha="right", color="#9CA3AF", fontsize=10)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


# ───────────────────────── telegram ─────────────────────────
def jalali(now: datetime) -> str:
    import jdatetime

    return jdatetime.date.fromgregorian(date=now.date()).strftime("%Y/%m/%d")


def send_text(text: str) -> None:
    if os.environ.get("DRY_RUN") == "1":
        print(text)
        return
    token = os.environ["BOT_TOKEN"].strip()
    chat = os.environ["CHAT_ID"].strip()
    r = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat, "text": text, "parse_mode": "HTML", "disable_web_page_preview": True},
        timeout=30,
    )
    r.raise_for_status()


def send_charts(charts: list[tuple[str, bytes]]) -> None:
    if not charts:
        return
    if os.environ.get("DRY_RUN") == "1":
        for i, (_, png) in enumerate(charts):
            open(f"chart_{i}.png", "wb").write(png)
        return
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


def line(emoji: str, name: str, df: pd.DataFrame, unit: str, dec: int) -> str:
    last, prev = df["c"].iloc[-1], df["c"].iloc[-2]
    return f"{emoji} <b>{name}</b>: {last:,.{dec}f} {unit} ({(last / prev - 1) * 100:+.2f}%)"


def main() -> None:
    now = datetime.now(TZ)
    lines, charts = [], []
    jobs = [(a, lambda t=a[2]: fetch_yf(t)) for a in GLOBAL_ASSETS] + \
           [(a, lambda t=a[2]: tgju_history(t)) for a in IRR_ASSETS]

    for (emoji, name, key, unit, dec, label), loader in jobs:
        try:
            df = loader()
            lines.append(line(emoji, name, df, unit, dec))
            charts.append((label, chart_png(label, df, dec)))
        except Exception as e:  # keep the report alive if one asset fails
            print(f"[{name}] {e}")
            lines.append(f"{emoji} <b>{name}</b>: ⚠️ دریافت داده ناموفق")

    header = f"📊 <b>SAINVEST_ | نمودار روزانه بازار</b>\n🗓 {jalali(now)} · {now:%Y-%m-%d}"
    send_text("\n".join([header, "", *lines, "", "@GoldSAinvest"]))
    send_charts(charts)


if __name__ == "__main__":
    main()
