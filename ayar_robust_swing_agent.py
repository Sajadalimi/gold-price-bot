# -*- coding: utf-8 -*-
"""
SAINVEST_ | Robust + Swing daily agent — عیار, فزر, سینرژی   (data: oxtapus / TSETMC)
=======================================================================================
Needs: ayar_common.py (same folder).   Env: BOT_TOKEN, CHAT_ID
Optional env: SYMBOLS="عیار,فزر,سینرژی"   PRICE_BARS=180   DRY_RUN=1

Indicator logic = line-by-line port of Robust.mq5 (v9.00) and Swing.mq5 (v4.0) (c) FARID HELALAT,
taken unchanged from tse_robust_swing.py (calc_swing / calc_robust).

What this agent adds around it
  * data from oxtapus (ox.tsetmc.daily_prices, adjusted prices when the installed version supports it)
  * the Robust state of the LAST bar only knows the close of the bar BEFORE it (MQL logic: the flip is
    detected on the next bar). So the agent also previews one synthetic next bar built from today's close:
    if today's close breaks the trailing line the report says "signal on today's close — act next bar".
  * one chart per symbol (candles, Robust band/trail/mid, buy/sell markers, Swing panel) sent as ONE album
    with a short Persian caption.
"""

import os
import sys
import json
import logging
import datetime as dt

import numpy as np
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import ayar_common as C

PERIOD_SEC = 86400
UNSET_BUFFER = 0.0
BARS = int(os.getenv("PRICE_BARS", "180"))
SYMBOLS = [s.strip() for s in os.getenv("SYMBOLS", "عیار,فزر,سینرژی").split(",") if s.strip()]
EN_NAME = {"عیار": "Ayar", "فزر": "Fezar", "سینرژی": "Synergy"}     # chart labels (matplotlib has no Persian shaping)
log = logging.getLogger("robust_swing")


# =============================================================================
# 1) INDICATORS  — unchanged port of Swing.mq5 / Robust.mq5
# =============================================================================
def calc_swing(close):
    """Swing.mq5 : Wilder RSI(14) smoothed by an efficiency-ratio adaptive filter.
    Returns (rsi=b2, line=b0). b0 is NaN where MQL leaves EMPTY_VALUE."""
    close = np.asarray(close, dtype=float)
    n = len(close)
    if n < 21:
        raise ValueError("Swing needs at least 21 bars")

    gain, loss, rsi = np.zeros(n), np.zeros(n), np.zeros(n)   # b3, b4, b2

    def _rsi(g, l):
        if l != 0.0:
            return 100.0 - 100.0 / (1.0 + g / l)
        return 100.0 if g != 0.0 else 50.0

    x = y = 0.0
    for i in range(1, 15):
        d = close[i] - close[i - 1]
        if d > 0.0:
            x += d
        else:
            y -= d
    gain[14], loss[14] = x / 14.0, y / 14.0
    rsi[14] = _rsi(gain[14], loss[14])
    for i in range(15, n):
        d = close[i] - close[i - 1]
        gain[i] = (gain[i - 1] * 13.0 + (d if d > 0.0 else 0.0)) / 14.0
        loss[i] = (loss[i - 1] * 13.0 + (-d if d < 0.0 else 0.0)) / 14.0
        rsi[i] = _rsi(gain[i], loss[i])

    line = np.full(n, np.nan)                                  # b0
    line[16] = rsi[16]
    for i in range(17, n):
        nn = abs(rsi[i] - rsi[i - 1]) + abs(rsi[i - 1] - rsi[i - 2]) + abs(rsi[i - 2] - rsi[i - 3])
        e = abs(rsi[i] - rsi[i - 3]) / nn if nn != 0.0 else 0.0
        k = e * 0.7777777777777778 + 0.2222222222222222
        line[i] = line[i - 1] + k * k * (rsi[i] - line[i - 1])
    return rsi, line


def calc_robust(ts, high, low, close, period_sec=PERIOD_SEC, unset=UNSET_BUFFER):
    """Robust.mq5.  ts = bar open time in epoch seconds.
    Returns dict: a0 upper line, a1 its colour idx (0 DeepSkyBlue, 1 Tomato), a2 middle line,
    a4 lower line, a5 its colour idx, state (+1 bullish, -1 bearish, 0 undefined), a6, a9, x0 helpers."""
    ts = np.asarray(ts, dtype=np.int64)
    high, low, close = (np.asarray(v, dtype=float) for v in (high, low, close))
    n = len(close)
    if n < 30:
        raise ValueError("Robust needs at least 30 bars")

    a7, a8 = np.full(n, np.nan), np.full(n, np.nan)
    a7[7] = a8[7] = close[7]
    for c in range(8, n):
        v = np.abs(np.diff(close[c - 8:c + 1])).sum()
        r = abs(close[c] - close[c - 8]) / v if v != 0.0 else 0.0
        k = r * 0.5333333333333333 + 0.1333333333333333
        a7[c] = close[c] * k * k + a7[c - 1] * (1.0 - k * k)
        k = r * 0.2 + 0.1333333333333333
        a8[c] = close[c] * k * k + a8[c - 1] * (1.0 - k * k)

    tr = np.zeros(n)
    tr[1:] = np.maximum(high[1:], close[:-1]) - np.minimum(low[1:], close[:-1])
    a10, a11 = np.full(n, np.nan), np.full(n, np.nan)
    a10[14] = tr[1:15].sum() / 14.0
    for c in range(15, n):
        a10[c] = a10[c - 1] + (tr[c] - tr[c - 14]) / 14.0
    if n > 200:
        a11[200] = tr[1:201].sum() / 200.0
        for c in range(201, n):
            a11[c] = a11[c - 1] + (tr[c] - tr[c - 200]) / 200.0
    x0 = np.where(~np.isnan(a11), a11, np.where(~np.isnan(a10), a10, 0.0))

    a6 = np.full(n, unset, dtype=float)
    a9 = np.full(n, unset, dtype=float)
    for c in range(14, n):
        a6[c] = max(a7[c], a8[c]) + x0[c]
        a9[c] = min(a7[c], a8[c]) - x0[c]

    a0, a2, a4 = np.zeros(n), np.zeros(n), np.zeros(n)
    a1, a5 = np.zeros(n), np.zeros(n)
    state = np.zeros(n, dtype=int)
    q0, t0 = 0, 0
    for c in range(14, n):
        j = c - 1
        mx, mn = max(a7[c], a8[c]), min(a7[c], a8[c])
        mid = (mx + mn) / 2.0
        if q0 == 61:
            if close[j] < a4[j] - x0[j] * 0.1:
                a0[c], a2[c], a4[c] = a6[c], mid, mn
                a1[j], a5[j], a1[c], a5[c] = 1.0, 0.0, 1.0, 0.0
                q0, t0 = 173, ts[j]
            else:
                a0[c], a2[c] = mx, mid
                a4[c] = max(a4[j], a9[c]) if ts[c] - t0 > period_sec else a9[c]
                a1[c], a5[c] = 0.0, 1.0
        elif q0 == 173:
            if close[j] > a0[j] + x0[j] * 0.1:
                a0[c], a2[c], a4[c] = mx, mid, a9[c]
                a1[j], a5[j], a1[c], a5[c] = 0.0, 1.0, 0.0, 1.0
                q0, t0 = 61, ts[j]
            else:
                a0[c] = min(a0[j], a6[c]) if ts[c] - t0 > period_sec else a6[c]
                a2[c], a4[c] = mid, mn
                a1[c], a5[c] = 1.0, 0.0
        else:
            if close[j] > a6[j] + x0[j] * 0.1:
                a0[c], a2[c], a4[c] = mx, mid, a9[c]
                a1[c], a5[c] = 0.0, 1.0
                q0, t0 = 61, ts[j]
            elif close[j] < a9[j] - x0[j] * 0.1:
                a0[c], a2[c], a4[c] = a6[c], mid, mn
                a1[c], a5[c] = 1.0, 0.0
                q0, t0 = 173, ts[j]
        state[c] = 1 if q0 == 61 else (-1 if q0 == 173 else 0)
    return dict(a0=a0, a1=a1, a2=a2, a4=a4, a5=a5, state=state, a6=a6, a9=a9, x0=x0)


# =============================================================================
# 2) DATA (oxtapus)
# =============================================================================
def _pick(cols, *names):
    for nm in names:
        for low, orig in cols.items():
            if low == nm:
                return orig
    return None


def fetch_ohlc(symbol):
    """Daily candles of one TSETMC symbol via oxtapus. Returns (df, meta)."""
    import oxtapus as ox
    import jdatetime

    ns = getattr(ox, "tsetmc", None)
    fn = ns.daily_prices if ns is not None and hasattr(ns, "daily_prices") else getattr(ox, "daily_prices", None)
    if fn is None:
        raise AttributeError(f"oxtapus {getattr(ox, '__version__', '?')} has no tsetmc.daily_prices")

    end = dt.datetime.now(C.TEHRAN).date()
    start = end - dt.timedelta(days=C.LOOKBACK_DAYS)
    jl = lambda d: jdatetime.date.fromgregorian(date=d).strftime("%Y/%m/%d")  # noqa: E731
    res, err, adj_used = None, None, False
    for adjusted in (True, False):
        for s_, e_ in ((jl(start), jl(end)), (start.isoformat(), end.isoformat())):
            kw = dict(start=s_, end=e_, progress=False)
            if adjusted:
                kw["adjusted"] = True
            try:
                res = fn([symbol], **kw)
                adj_used = adjusted
                break
            except Exception as e:  # noqa: BLE001
                err = e
        if res is not None:
            break
    if res is None:
        raise err
    if hasattr(res, "data") and not hasattr(res, "to_dict"):
        res = res.data
    raw = pd.DataFrame(res.to_dict(as_series=False))
    if raw.empty:
        raise ValueError("oxtapus returned no rows")
    cols = {str(c).lower(): c for c in raw.columns}

    dcol = _pick(cols, "trading_date", "date", "j_date", "jalali_date")
    ccol = _pick(cols, "adj_close_price", "adjusted_close_price", "final_price", "closing_price", "close_price", "close")
    hcol = _pick(cols, "adj_high_price", "high_price", "max_price", "high")
    lcol = _pick(cols, "adj_low_price", "low_price", "min_price", "low")
    ocol = _pick(cols, "adj_open_price", "open_price", "first_price", "open")
    vcol = _pick(cols, "trade_volume", "volume")
    scol = _pick(cols, "symbol")
    if dcol is None or ccol is None:
        raise ValueError(f"unexpected oxtapus columns: {list(raw.columns)}")

    if scol is not None:
        norm = raw[scol].astype(str).str.replace("ي", "ی").str.replace("ك", "ک")
        if (norm == symbol).any():
            raw = raw[norm == symbol]
    num = lambda c: pd.to_numeric(raw[c], errors="coerce").to_numpy(float)  # noqa: E731
    close = num(ccol)
    df = pd.DataFrame({
        "date": C._parse_dates(raw[dcol]),
        "close": close,
        "high": num(hcol) if hcol else close,
        "low": num(lcol) if lcol else close,
        "open": num(ocol) if ocol else np.nan,
        "volume": num(vcol) if vcol else np.nan,
    })
    df = df.dropna(subset=["date", "close"])
    if vcol:
        df = df[~(df["volume"] <= 0)]
    df = df[df["close"] > 0].sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    df["open"] = df["open"].fillna(df["close"].shift(1)).fillna(df["close"])
    df["high"] = np.maximum.reduce([df["high"], df["open"], df["close"]])
    df["low"] = np.minimum.reduce([df["low"], df["open"], df["close"]])
    if len(df) < 60:
        raise ValueError(f"only {len(df)} bars for '{symbol}' (check the symbol spelling)")
    df["jdate"] = [C.jalali(d.date()) for d in df["date"]]
    meta = {"adjusted": adj_used, "has_hl": bool(hcol and lcol), "close_col": ccol}
    return df, meta


# =============================================================================
# 3) ANALYSIS
# =============================================================================
def analyze(df):
    ts = df["date"].to_numpy().astype("datetime64[s]").astype(np.int64)
    rob = calc_robust(ts, df.high, df.low, df.close)
    _, swing = calc_swing(df.close)

    st = int(rob["state"][-1])
    # preview: one synthetic next bar built from today's close -> does today's close break the trail?
    ext = calc_robust(np.append(ts, ts[-1] + PERIOD_SEC), np.append(df.high, df.close.iloc[-1]),
                      np.append(df.low, df.close.iloc[-1]), np.append(df.close, df.close.iloc[-1]))
    st_next = int(ext["state"][-1])
    pending = st_next if (st != 0 and st_next != st) else 0

    flips = np.where((rob["state"][1:] != rob["state"][:-1]) & (rob["state"][:-1] != 0))[0] + 1
    last_flip = int(flips[-1]) if len(flips) else None
    stop = float(rob["a4"][-1] if st == 1 else rob["a0"][-1])
    return {"rob": rob, "swing": swing, "state": st, "pending": pending, "flips": flips,
            "last_flip": last_flip, "stop": stop}


# =============================================================================
# 4) CHART (matplotlib)
# =============================================================================
BLUE, RED, GOLD, CORAL = "#0B8BD9", "#E4452F", "#D9A400", "#F26B4B"
UPC, DNC = "#2E9E6B", "#C0392B"
CREAM, INK, GRID, MUTED = "#FAF5E9", "#1F2933", "#E8DFCB", "#8A8473"


def _segs(ax, x, y, col, palette, mask, lw):
    for idx, color in palette.items():
        segs = [[(x[k - 1], y[k - 1]), (x[k], y[k])] for k in range(1, len(x))
                if mask[k] and mask[k - 1] and col[k] == idx]
        if segs:
            ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, zorder=3))


def render(df, a, name_en, out, now, bars=BARS):
    n = len(df)
    lo = max(0, n - bars)
    d = df.iloc[lo:].reset_index(drop=True)
    m = len(d)
    x = np.arange(m)
    gidx = np.arange(lo, n)
    rob, swing = a["rob"], a["swing"]
    sl = slice(lo, n)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 10), sharex=True, facecolor=CREAM,
                                   gridspec_kw={"height_ratios": [7, 3], "hspace": 0.04})
    for ax in (ax1, ax2):
        ax.set_facecolor(CREAM)
        ax.grid(color=GRID, lw=.8)
        ax.yaxis.tick_right()
        for s in ax.spines.values():
            s.set_color(GRID)

    up = d.close >= d.open
    colors = np.where(up, UPC, DNC)
    ax1.vlines(x, d.low, d.high, colors=colors, lw=1, alpha=.7, zorder=2)
    body_lo = np.minimum(d.open, d.close)
    body_h = np.maximum(np.abs(d.close - d.open), d.close * 0.0006)
    ax1.bar(x, body_h, bottom=body_lo, width=.62, color=colors, alpha=.55, zorder=2)

    r_mask = gidx >= 17
    pal = {0: BLUE, 1: RED}
    _segs(ax1, x, rob["a0"][sl], rob["a1"][sl], pal, r_mask, 2.8)
    _segs(ax1, x, rob["a4"][sl], rob["a5"][sl], pal, r_mask, 2.8)
    _segs(ax1, x, rob["a2"][sl], np.zeros(m), {0: GOLD}, r_mask, 1.8)

    stt = rob["state"]
    fl = np.where((stt[1:] != stt[:-1]) & (stt[:-1] != 0))[0] + 1
    for want, color, mk in ((1, UPC, "^"), (-1, DNC, "v")):
        idx = [f - 1 - lo for f in fl if stt[f] == want and f - 1 >= lo]
        if idx:
            ys = [d["low"].iloc[k] * 0.975 if want == 1 else d["high"].iloc[k] * 1.025 for k in idx]
            ax1.scatter(idx, ys, marker=mk, s=170, color=color, edgecolor=INK, linewidths=1, zorder=5)
    if a["pending"]:
        want = a["pending"]
        yv = d["low"].iloc[-1] * 0.96 if want == 1 else d["high"].iloc[-1] * 1.04
        ax1.scatter([m - 1], [yv], marker="*", s=420, color=UPC if want == 1 else DNC, edgecolor=INK,
                    linewidths=1.2, zorder=6)
        ax1.annotate(f"{'BUY' if want == 1 else 'SELL'} signal on today's close\n(act on next bar)",
                     (m - 1, yv), textcoords="offset points", xytext=(-14, -34 if want == 1 else 22),
                     ha="right", fontsize=11, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=INK, alpha=.9))

    s_mask = (gidx >= 20) & ~np.isnan(swing[sl])
    age = (now - pd.Timestamp(df["date"].iloc[-1]).to_pydatetime()).total_seconds()
    s_col = np.ones(m)
    if (1 if age > PERIOD_SEC * 0.95 else 0) == 0:
        s_col[-1] = 0.0
    _segs(ax2, x, np.nan_to_num(swing[sl]), s_col, {1: CORAL, 0: GOLD}, s_mask, 2.8)
    for lvl in (60, 40):
        ax2.axhline(lvl, color=MUTED, lw=1, ls="-.")
        ax2.text(0.4, lvl, str(lvl), color=MUTED, va="bottom", fontsize=11)
    sv = swing[sl][s_mask]
    ax2.set_ylim(min(sv.min(), 40) - 6, max(sv.max(), 60) + 6)
    ax2.set_ylabel("Swing")
    ax1.set_ylabel("Price (adjusted)" if a.get("adjusted") else "Price")
    ax1.yaxis.set_label_position("right")
    ax2.yaxis.set_label_position("right")

    step = max(1, m // 9)
    tv = list(range(m - 1, -1, -step))[::-1]
    ax2.set_xticks(tv)
    ax2.set_xticklabels([d["jdate"].iloc[i] for i in tv])
    ax1.set_xlim(-1, m + 3)
    ax1.set_ylim(d["low"].min() * 0.93, d["high"].max() * 1.05)

    st = a["state"]
    sw = float(swing[-1])
    zone = "above 60" if sw > 60 else ("below 40" if sw < 40 else "40-60")
    last, prev = df.iloc[-1], df.iloc[-2]
    chg = (last.close / prev.close - 1) * 100
    card = [f"Robust trend: {'UP ▲' if st == 1 else 'DOWN ▼'}",
            f"Trail stop: {a['stop']:,.0f}",
            f"Price: {last.close:,.0f} ({chg:+.2f}%)",
            f"Swing: {sw:.1f} ({zone})"]
    if a["last_flip"] is not None:
        fi = a["last_flip"]
        card.append(f"Last flip: {df['jdate'].iloc[fi]} ({n - 1 - fi} bars ago)")
    if a["pending"]:
        card.append(f"NEW {'BUY' if a['pending'] == 1 else 'SELL'} signal (today's close)")
    ax1.text(0.012, 0.985, "\n".join(card), transform=ax1.transAxes, va="top", ha="left", fontsize=12,
             family="monospace", color=INK,
             bbox=dict(boxstyle="round,pad=0.6", facecolor="white", edgecolor=GRID, alpha=.9), zorder=10)

    handles = [Line2D([0], [0], color=BLUE, lw=3, label="Robust band / trail (up)"),
               Line2D([0], [0], color=RED, lw=3, label="Robust band / trail (down)"),
               Line2D([0], [0], color=GOLD, lw=2, label="Robust mid"),
               Line2D([0], [0], marker="^", color="w", markerfacecolor=UPC, markeredgecolor=INK, ms=11, label="Buy"),
               Line2D([0], [0], marker="v", color="w", markerfacecolor=DNC, markeredgecolor=INK, ms=11, label="Sell"),
               Line2D([0], [0], color=CORAL, lw=3, label="Swing")]
    ax1.legend(handles=handles, loc="upper right", ncol=6, fontsize=9.5, framealpha=.92)
    ax1.set_title(f"{name_en} · Robust + Swing · D1 · EOD {now.strftime('%Y-%m-%d %H:%M')}",
                  loc="left", fontsize=19, fontweight="bold", color=INK)
    fig.text(0.012, 0.012, "Data: TSETMC via oxtapus · Robust/Swing © Farid Helalat · not investment advice",
             fontsize=9.5, color=MUTED)
    fig.text(0.99, 0.012, "SAINVEST_", fontsize=15, color=GOLD, ha="right", fontweight="bold")
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=CREAM)
    plt.close(fig)
    return out


# =============================================================================
# 5) TELEGRAM
# =============================================================================
def block(sym, df, a):
    st, sw = a["state"], float(a["swing"][-1])
    last, prev = df.iloc[-1], df.iloc[-2]
    chg = (last.close / prev.close - 1) * 100
    zone = "بالای ۶۰" if sw > 60 else ("زیر ۴۰" if sw < 40 else "بین ۴۰ و ۶۰")
    lines = [f"{'🟢' if st == 1 else '🔴'} <b>{sym}</b> — روند Robust: <b>{'صعودی ▲' if st == 1 else 'نزولی ▼'}</b> | Swing: {sw:.0f} ({zone})",
             f"قیمت {last.close:,.0f} ({chg:+.1f}٪) | حد تریل {a['stop']:,.0f}"]
    if a["last_flip"] is not None:
        fi = a["last_flip"]
        lines.append(f"تغییر روند: {df['jdate'].iloc[fi]} ({len(df) - 1 - fi} کندل پیش)")
    if a["pending"]:
        lines.append(f"🚨 <b>سیگنال {'خرید' if a['pending'] == 1 else 'فروش'}</b> روی کلوز امروز — اجرا در کندل بعد")
    sd = C.stale_days(last["date"])
    if sd > 4:
        lines.append(f"⚠️ آخرین کندل {sd} روز قبل است")
    return "\n".join(lines)


def tg_album(paths, caption):
    url = f"https://api.telegram.org/bot{C.BOT_TOKEN}/sendMediaGroup"
    media, files = [], {}
    try:
        for i, p in enumerate(paths):
            files[f"photo{i}"] = open(p, "rb")
            item = {"type": "photo", "media": f"attach://photo{i}"}
            if i == 0:
                item.update(caption=caption[:1024], parse_mode="HTML")
            media.append(item)
        r = requests.post(url, data={"chat_id": C.CHAT_ID, "media": json.dumps(media)}, files=files, timeout=120)
        if r.status_code != 200:
            log.error("Telegram album error: %s", r.text)
        r.raise_for_status()
    finally:
        for f in files.values():
            f.close()


# =============================================================================
def run():
    now = dt.datetime.now(C.TEHRAN).replace(tzinfo=None)
    paths, blocks, failed = [], [], []
    for sym in SYMBOLS:
        try:
            df, meta = fetch_ohlc(sym)
            a = analyze(df)
            a["adjusted"] = meta["adjusted"]
            out = f"robust_swing_{EN_NAME.get(sym, sym)}.png"
            render(df, a, EN_NAME.get(sym, sym), out, now)
            paths.append(out)
            b = block(sym, df, a)
            if not meta["has_hl"]:
                b += "\n⚠️ های/لو در داده نبود؛ Robust با قیمت پایانی تقریب زده شد"
            blocks.append(b)
            log.info("%s ok: %d bars, adjusted=%s, close col=%s", sym, len(df), meta["adjusted"], meta["close_col"])
        except Exception as e:  # noqa: BLE001
            log.exception("%s failed", sym)
            failed.append(f"⚠️ {sym}: {type(e).__name__} {str(e)[:120]}")

    if not paths:
        raise RuntimeError(" | ".join(failed) or "no symbols")
    head = f"📈 <b>Robust + Swing | روزانه</b> · {C.jalali(now.date())}"
    caption = "\n\n".join([head] + blocks + failed)
    print(caption)
    if C.DRY_RUN:
        return
    if len(paths) == 1:
        C.tg_photo(paths[0], caption)
    else:
        tg_album(paths, caption)


def main():
    logging.basicConfig(level=logging.INFO)
    try:
        run()
    except Exception as e:  # noqa: BLE001
        log.exception("agent failed")
        if C.BOT_TOKEN and C.CHAT_ID and not C.DRY_RUN:
            try:
                C.tg_text(f"⚠️ ایجنت Robust+Swing با خطا مواجه شد:\n{type(e).__name__}: {e}"[:3500])
            except Exception:  # noqa: BLE001
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
