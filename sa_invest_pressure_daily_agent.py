#!/usr/bin/env python3
"""
SA Invest — Daily Pressure Agent (Brent, 18k Gold, USD/IRR)
Buying/Selling-Pressure indicator (CLV x volume) + 4 confirmations + level signals (L1/L2/L3),
ported from the Pine v6 "SA Invest" dashboard. Output: 4 branded images -> Telegram (image only).
  1) Daily dashboard (all assets)   2-4) Signal map per asset

Env : BOT_TOKEN, CHAT_ID      DRY_RUN=1 -> no Telegram      --demo -> synthetic data (offline test)
Deps: numpy pandas matplotlib requests yfinance "algotik_tse>=1.8.0" arabic-reshaper python-bidi
Needs sa_common.py (shared SA Invest kit: logo + name on every image) in the same folder.

Volume note: Brent (Yahoo) has volume. TGJU series for 18k gold and USD have none -> volume = 1 per bar
(equal-weight CLV pressure), the Volume confirmation is switched off and 2 of 3 confirmations are required.
Independent reconstruction; not a copy of any proprietary indicator. Not investment advice.
"""
import os
import sys
import json
import time
import datetime as dt

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.colors import to_rgba
from matplotlib.patches import FancyBboxPatch
import requests

import sa_common as sc

# ─────────────────────────────── CONFIG ────────────────────────────────────
LENGTH1, LENGTH2 = 40, 10                 # pressure window / signal-line EMA
BULL_TH, BEAR_TH = (20.0, 40.0, 60.0), (-20.0, -40.0, -60.0)
REARM, WAIT = 5.0, 3                      # hysteresis / bars a crossing stays valid
EMA_LEN, VOL_LEN, VOL_MULT = 50, 20, 1.0
MIN_CONF = 3                              # of 4 (scaled to 2 of 3 when volume is unavailable)
START = os.getenv("START_DATE", "2019-10-01")
LAST_N = 250                              # bars shown in the signal map
SIGS = ["bull1", "bull2", "bull3", "bear1", "bear2", "bear3"]
GOLD = "#D4AF37"
BULL, BEAR, NEUT = sc.CHEAP, sc.RICH, sc.MUTED
DRY_RUN = os.getenv("DRY_RUN") == "1"


# ─────────────────────────────── DATA ──────────────────────────────────────
def _naive_index(idx):
    idx = pd.DatetimeIndex(idx)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def prep(df):
    """Any OHLC(V) frame -> columns o,h,l,c,v (+ has_vol flag in attrs)."""
    df = df.copy()
    df.columns = [str(c).lower() for c in df.columns]
    df.index = _naive_index(df.index)
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["open", "high", "low", "close"])
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    v = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0) if "volume" in df else pd.Series(0.0, index=df.index)
    out = pd.DataFrame({"o": df["open"], "h": df["high"], "l": df["low"], "c": df["close"], "v": v})
    out = out[~out.index.duplicated(keep="last")].sort_index()
    has_vol = bool((out["v"].tail(250) > 0).mean() > 0.8)
    if not has_vol:
        out["v"] = 1.0                    # equal-weight pressure
    else:
        out["v"] = out["v"].where(out["v"] > 0, np.nan).ffill().fillna(1.0)
    out.attrs["has_vol"] = has_vol
    return out


def closed_bars_only(d):
    has_vol = d.attrs.get("has_vol", False)
    if d.index[-1].date() >= dt.datetime.now(dt.timezone.utc).date():
        d = d.iloc[:-1]
    if (dt.datetime.now(dt.timezone.utc).date() - d.index[-1].date()).days > 6:
        raise RuntimeError(f"stale data, last bar = {d.index[-1].date()}")
    d.attrs["has_vol"] = has_vol
    return d


def load_brent():
    import yfinance as yf
    err = None
    for _ in range(3):
        try:
            h = yf.Ticker("BZ=F").history(start=START, auto_adjust=False)
            if len(h):
                return prep(h), "USD/bbl"
        except Exception as e:           # transient network errors
            err = e
        time.sleep(3)
    raise RuntimeError(f"no Brent data: {err}")


def load_gold18():
    import algotik_tse as att
    df = att.get_tgju_history("gold-18k", date_format="gregorian", progress=False)
    if df is None or df.empty:
        raise RuntimeError("TGJU gold-18k returned no data")
    return prep(df), str(df.attrs.get("unit", "Rial"))


def load_usd():
    import algotik_tse as att
    df = att.get_currency("dollar", date_format="gregorian", progress=False)
    if df is None or df.empty:
        raise RuntimeError("TGJU dollar returned no data")
    return prep(df), "Rial"


ASSETS = [
    dict(key="brent", name="Brent Crude", fa="نفت برنت", dec=2, loader=load_brent, src="Yahoo Finance"),
    dict(key="gold18", name="18k Gold", fa="طلای ۱۸ عیار", dec=0, loader=load_gold18, src="TGJU"),
    dict(key="usd", name="USD / IRR", fa="دلار آزاد", dec=0, loader=load_usd, src="TGJU"),
]


def demo_data(a, n=900, seed=0):
    rng = np.random.default_rng(seed + len(a["key"]))
    ret = rng.normal(0.0004, 0.012, n) + 0.004 * np.sin(np.arange(n) / 40)
    c = 80 * np.exp(np.cumsum(ret)) if a["key"] == "brent" else 5e6 * np.exp(np.cumsum(ret))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.003, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, n)))
    idx = pd.bdate_range(end=pd.Timestamp.now().normalize() - pd.Timedelta(days=1), periods=n)
    df = pd.DataFrame({"open": o, "high": h, "low": l, "close": c}, index=idx)
    if a["key"] == "brent":
        df["volume"] = rng.lognormal(12, 0.5, n)
    return prep(df), ("USD/bbl" if a["key"] == "brent" else "Rial")


# ───────────────────────── INDICATOR + CONFIRMATIONS ───────────────────────
def compute(d):
    has_vol = d.attrs["has_vol"]
    rng = d.h - d.l
    clv = ((2 * d.c - d.h - d.l) / rng).where(rng > 0, 0.0)
    sum_v = d.v.rolling(LENGTH1).sum()
    p = (100 * (d.v * clv).rolling(LENGTH1).sum() / sum_v).where(sum_v > 0).clip(-100, 100).ffill()
    ps = p.ewm(span=LENGTH2, adjust=False).mean()
    ema = d.c.ewm(span=EMA_LEN, adjust=False).mean()
    vol_ok = (d.v > d.v.rolling(VOL_LEN).mean() * VOL_MULT) if has_vol else pd.Series(False, index=d.index)
    f = pd.DataFrame({
        "b_trend": d.c > ema, "s_trend": d.c < ema,
        "b_mom": (ps > 0) & (ps > ps.shift(1)), "s_mom": (ps < 0) & (ps < ps.shift(1)),
        "vol_ok": vol_ok, "b_can": d.c > d.o, "s_can": d.c < d.o,
    })
    vol_i = vol_ok.astype(int) if has_vol else 0
    cb = f.b_trend.astype(int) + f.b_mom.astype(int) + f.b_can.astype(int) + vol_i
    cs = f.s_trend.astype(int) + f.s_mom.astype(int) + f.s_can.astype(int) + vol_i
    enabled = 4 if has_vol else 3
    req = max(1, int(round(MIN_CONF * enabled / 4)))
    return d.assign(p=p, ps=ps, ema=ema, conf_bull=cb, conf_bear=cs, **f.to_dict("series")), req, enabled


def level_signal(p, th, bullish, ok):
    n = len(p)
    out = np.zeros(n, dtype=bool)
    armed, cross_bar = True, None
    for i in range(1, n):
        if np.isnan(p[i]) or np.isnan(p[i - 1]):
            continue
        crossed = (p[i] > th and p[i - 1] <= th) if bullish else (p[i] < th and p[i - 1] >= th)
        if crossed:
            cross_bar = i
        in_zone = p[i] > th if bullish else p[i] < th
        pending = cross_bar is not None and (i - cross_bar) <= WAIT and in_zone
        fire = armed and pending and ok[i]
        if fire:
            armed, cross_bar = False, None
        if (p[i] < th - REARM) if bullish else (p[i] > th + REARM):
            armed = True
        out[i] = fire
    return out


def signals(d, req):
    p, warm = d.p.values, np.arange(len(d)) >= LENGTH1
    ok_b, ok_s = (d.conf_bull.values >= req) & warm, (d.conf_bear.values >= req) & warm
    S = {}
    for k, th in enumerate(BULL_TH, 1):
        S[f"bull{k}"] = level_signal(p, th, True, ok_b)
    for k, th in enumerate(BEAR_TH, 1):
        S[f"bear{k}"] = level_signal(p, th, False, ok_s)
    return S


def zone_of(p):
    if p >= BULL_TH[2]: return "Strong Buying (L3)"
    if p >= BULL_TH[1]: return "Buying (L2)"
    if p >= BULL_TH[0]: return "Mild Buying (L1)"
    if p <= BEAR_TH[2]: return "Strong Selling (L3)"
    if p <= BEAR_TH[1]: return "Selling (L2)"
    if p <= BEAR_TH[0]: return "Mild Selling (L1)"
    return "Neutral"


def zone_color(p):
    return BULL if p >= BULL_TH[0] else BEAR if p <= BEAR_TH[0] else NEUT


def analyze(a, loaded):
    raw, unit = loaded
    d = closed_bars_only(raw)
    if len(d) < LENGTH1 + 60:
        raise RuntimeError(f"not enough history: {len(d)} bars")
    d, req, enabled = compute(d)
    S = signals(d, req)
    n = len(d)
    last_i, last_nm = -1, None
    for nm in SIGS:
        ii = np.where(S[nm])[0]
        if ii.size and ii[-1] > last_i:
            last_i, last_nm = int(ii[-1]), nm
    return dict(a=a, d=d, S=S, unit=unit, req=req, enabled=enabled, has_vol=d.attrs["has_vol"],
                last_i=last_i, last_nm=last_nm, n=n)


# ─────────────────────────────── VISUALS ───────────────────────────────────
def fmt_price(v, dec):
    return f"{v:,.{dec}f}"


def rgba(col, al):
    return to_rgba(col, al)


def strength_color(p):
    if np.isnan(p): return (0, 0, 0, 0)
    if p >= BULL_TH[2]: return rgba(BULL, 1)
    if p >= BULL_TH[1]: return rgba(BULL, .75)
    if p >= BULL_TH[0]: return rgba(BULL, .5)
    if p <= BEAR_TH[2]: return rgba(BEAR, 1)
    if p <= BEAR_TH[1]: return rgba(BEAR, .75)
    if p <= BEAR_TH[0]: return rgba(BEAR, .5)
    return rgba(sc.MUTED, .35)


def signal_text(r):
    if r["last_nm"] is None:
        return "No signal yet", NEUT, "-"
    d, i, nm = r["d"], r["last_i"], r["last_nm"]
    bull = nm.startswith("bull")
    ago = r["n"] - 1 - i
    return (f"{'BUY' if bull else 'SELL'} L{nm[-1]}", BULL if bull else BEAR,
            f"{d.index[i]:%Y-%m-%d}  ·  {ago} bar{'s' if ago != 1 else ''} ago")


def draw_gauge(ax, p, ps):
    ax.set_xlim(-100, 100); ax.set_ylim(0, 1); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_yticks([])
    edges = [-100, -60, -40, -20, 20, 40, 60, 100]
    cols = [(BEAR, 1), (BEAR, .75), (BEAR, .5), (sc.MUTED, .3), (BULL, .5), (BULL, .75), (BULL, 1)]
    for lo, hi, (c, al) in zip(edges[:-1], edges[1:], cols):
        ax.barh(0.5, hi - lo, left=lo, height=0.7, color=rgba(c, al), edgecolor=sc.BG, linewidth=1.2)
    ax.plot([ps, ps], [0.12, 0.88], color=GOLD, lw=2.2, solid_capstyle="round", zorder=5)
    ax.plot([p], [1.22], marker="v", ms=12, color=sc.FG, clip_on=False, zorder=6)
    ax.set_xticks([-60, -40, -20, 0, 20, 40, 60])
    ax.tick_params(axis="x", length=0, labelsize=8, pad=3)


def draw_mark(ax, x, y, ok, enabled, good, fs=15):
    if not enabled:
        ax.text(x, y, "–", transform=ax.transAxes, ha="center", va="center", fontsize=fs, color=sc.GRID)
    else:
        ax.text(x, y, "✓" if ok else "✗", transform=ax.transAxes, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=good if ok else rgba(sc.MUTED, .55))


def dashboard(results, last_date):
    k = len(results)
    size = (14, 2.75 * k + 1.7)
    fig, gs = sc.canvas("Daily Pressure Dashboard", k, 1, size=size, hspace=.16,
                        sub=f"Buying / Selling Pressure  ·  Length1 = {LENGTH1}  ·  Length2 = {LENGTH2}  ·  "
                            f"data to {last_date:%Y-%m-%d}")
    for row, r in enumerate(results):
        ax = fig.add_subplot(gs[row, 0])
        ax.axis("off")
        ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.02", transform=ax.transAxes,
                                    fc=sc.PANEL, ec=sc.GRID, lw=1.2, clip_on=False))
        T = lambda x, y, s, **kw: ax.text(x, y, s, transform=ax.transAxes, **kw)  # noqa: E731
        d, a = r["d"], r["a"]
        p, ps = float(d.p.iloc[-1]), float(d.ps.iloc[-1])
        zc = zone_color(p)
        chg = d.c.iloc[-1] / d.c.iloc[-2] - 1
        # left block: asset + price
        T(0.022, 0.80, a["name"], fontsize=19, fontweight="bold", color=sc.FG, va="center")
        T(0.022, 0.62, sc.fa(a["fa"]), fontsize=12.5, color=sc.MUTED, va="center")
        T(0.022, 0.38, fmt_price(d.c.iloc[-1], a["dec"]), fontsize=21, fontweight="bold", color=sc.FG, va="center")
        T(0.022, 0.17, f"{chg * 100:+.2f}%  ·  {r['unit']}", fontsize=11, color=BULL if chg >= 0 else BEAR, va="center")
        # middle: gauge
        T(0.285, 0.90, "PRESSURE" + ("  (volume-weighted)" if r["has_vol"] else "  (equal-weight)"),
          fontsize=8.5, color=sc.MUTED, va="center")
        T(0.285, 0.72, f"{p:+.1f}", fontsize=24, fontweight="bold", color=zc, va="center")
        T(0.372, 0.72, zone_of(p), fontsize=12.5, fontweight="bold", color=zc, va="center")
        g = ax.inset_axes([0.285, 0.30, 0.335, 0.20])
        draw_gauge(g, p, ps)
        T(0.285, 0.07, f"Signal line (EMA {LENGTH2}): {ps:+.1f}", fontsize=8.5, color=GOLD, va="center")
        # right: last signal + confirmations
        txt, sc_col, when = signal_text(r)
        T(0.675, 0.90, "LAST SIGNAL", fontsize=8.5, color=sc.MUTED, va="center")
        T(0.675, 0.74, txt, fontsize=17, fontweight="bold", color=sc_col, va="center")
        T(0.79, 0.74, when, fontsize=9.5, color=sc.MUTED, va="center")
        names = ["Trend", "Momentum", "Volume", "Candle"]
        xs = [0.755, 0.830, 0.900, 0.960]
        for nx, nm_ in zip(xs, names):
            T(nx, 0.50, nm_, fontsize=8.5, color=sc.MUTED, ha="center", va="center")
        row_b = [d.b_trend.iloc[-1], d.b_mom.iloc[-1], d.vol_ok.iloc[-1], d.b_can.iloc[-1]]
        row_s = [d.s_trend.iloc[-1], d.s_mom.iloc[-1], d.vol_ok.iloc[-1], d.s_can.iloc[-1]]
        en = [True, True, r["has_vol"], True]
        T(0.675, 0.32, f"BUY  {int(d.conf_bull.iloc[-1])}/{r['req']}", fontsize=10, fontweight="bold",
          color=BULL if d.conf_bull.iloc[-1] >= r["req"] else sc.MUTED, va="center")
        T(0.675, 0.12, f"SELL {int(d.conf_bear.iloc[-1])}/{r['req']}", fontsize=10, fontweight="bold",
          color=BEAR if d.conf_bear.iloc[-1] >= r["req"] else sc.MUTED, va="center")
        for nx, okb, oks, e in zip(xs, row_b, row_s, en):
            draw_mark(ax, nx, 0.32, bool(okb), e, BULL)
            draw_mark(ax, nx, 0.12, bool(oks), e, BEAR)
    return sc.save(fig, "sa_invest_pressure_dashboard.png")


def asset_chart(r):
    a, d, S = r["a"], r["d"], r["S"]
    n = len(d)
    lo = max(0, n - LAST_N)
    x = d.iloc[lo:]
    p, ps = float(d.p.iloc[-1]), float(d.ps.iloc[-1])
    zc = zone_color(p)
    fig, gs = sc.canvas(f"{a['name']}  —  Buying / Selling Pressure", 2, 1, size=(14, 9.2), hratios=[3, 2], hspace=.08,
                        sub=f"Signal map  ·  last {len(x)} daily bars  ·  confirmations ≥ {r['req']}/{r['enabled']}"
                            f"  ·  {'volume-weighted' if r['has_vol'] else 'equal-weight (no volume)'}")
    ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    ax1.plot(x.index, x.c, color=sc.FG, lw=1.6, label="Close")
    ax1.plot(x.index, x.ema, color=GOLD, lw=1.2, label=f"EMA {EMA_LEN}")
    ax1.fill_between(x.index, x.c, x.c.min() * 0.98, color=sc.FG, alpha=0.04)
    style = {1: ("o", 40), 2: ("^", 95), 3: ("D", 120)}
    for nm in SIGS:
        ii = np.where(S[nm])[0]
        ii = ii[ii >= lo]
        if not ii.size:
            continue
        bull, lvl = nm.startswith("bull"), int(nm[-1])
        mk, sz = style[lvl]
        if not bull and lvl == 2:
            mk = "v"
        yy = d.l.values[ii] * (0.995 if bull else 1.0) if bull else d.h.values[ii]
        ax1.scatter(d.index[ii], yy, marker=mk, s=sz, color=BULL if bull else BEAR, zorder=5,
                    edgecolors=sc.BG, linewidths=0.6)
        for t, y in zip(ii, yy):
            ax1.annotate(str(lvl), (d.index[t], y), textcoords="offset points", xytext=(0, -12 if bull else 9),
                         ha="center", fontsize=8, color=sc.MUTED)
    y0, y1 = ax1.get_ylim()
    ax1.set_ylim(y0, y1 + (y1 - y0) * 0.24)          # headroom for the status box
    ax1.set_ylabel(f"Price ({r['unit']})")
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: fmt_price(v, a["dec"] if a["dec"] else 0)))
    ax1.legend(loc="upper left", fontsize=9)
    plt.setp(ax1.get_xticklabels(), visible=False)
    txt, scol, when = signal_text(r)
    ax1.text(0.995, 0.965, f"Pressure {p:+.1f}  ·  {zone_of(p)}\nLast: {txt}  ({when})", transform=ax1.transAxes,
             ha="right", va="top", fontsize=10.5, fontweight="bold", color=zc,
             bbox=dict(boxstyle="round,pad=0.5", fc=sc.PANEL, ec=sc.GRID))
    ax2.bar(x.index, x.p, width=0.9, color=[strength_color(v) for v in x.p], zorder=2)
    ax2.plot(x.index, x.ps, color=GOLD, lw=1.7, label=f"Signal (EMA {LENGTH2})", zorder=3)
    for th in BULL_TH:
        ax2.axhline(th, color=BULL, lw=0.8, ls="--", alpha=0.5)
    for th in BEAR_TH:
        ax2.axhline(th, color=BEAR, lw=0.8, ls="--", alpha=0.5)
    ax2.axhline(0, color=sc.MUTED, lw=0.8)
    for nm in SIGS:
        ii = np.where(S[nm])[0]
        ii = ii[ii >= lo]
        if ii.size:
            bull, lvl = nm.startswith("bull"), int(nm[-1])
            mk, sz = style[lvl]
            ax2.scatter(d.index[ii], d.p.values[ii], marker=("v" if (not bull and lvl == 2) else mk), s=sz * .8,
                        color=BULL if bull else BEAR, zorder=6, edgecolors=sc.BG, linewidths=0.6)
    ax2.set_ylim(-100, 100)
    ax2.set_ylabel("Pressure")
    ax2.legend(loc="lower left", fontsize=9)
    ax2.set_xlim(x.index[0], x.index[-1] + pd.Timedelta(days=6))
    ax1.set_xlim(ax2.get_xlim())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    return sc.save(fig, f"sa_invest_pressure_{a['key']}.png")


# ─────────────────────────────── TELEGRAM ──────────────────────────────────
def send_album(paths):
    token, chat = os.getenv("BOT_TOKEN", "").strip(), os.getenv("CHAT_ID", "").strip()
    if DRY_RUN or not token or not chat:
        print("[no telegram]", [str(p) for p in paths])
        return
    files, media = {}, []
    for i, p in enumerate(paths):
        files[f"f{i}"] = open(p, "rb")
        media.append({"type": "photo", "media": f"attach://f{i}"})      # images only, no caption
    try:
        for attempt in range(3):
            for f in files.values():
                f.seek(0)
            try:
                r = requests.post(f"https://api.telegram.org/bot{token}/sendMediaGroup",
                                  data={"chat_id": chat, "media": json.dumps(media)}, files=files, timeout=120)
                if r.ok:
                    return
                print("telegram:", r.status_code, r.text[:200])
            except Exception as e:
                print("telegram error:", e)
            time.sleep(4)
        raise RuntimeError("telegram send failed")
    finally:
        for f in files.values():
            f.close()


# ─────────────────────────────────  MAIN  ──────────────────────────────────
def main():
    demo = "--demo" in sys.argv
    sc.set_style()
    results, errors = [], []
    for a in ASSETS:
        try:
            results.append(analyze(a, demo_data(a) if demo else a["loader"]()))
            print(f"[ok] {a['name']}: pressure {results[-1]['d'].p.iloc[-1]:+.1f}, last {results[-1]['last_nm']}")
        except Exception as e:  # keep going; report at the end
            errors.append(f"{a['name']}: {type(e).__name__}: {e}")
            print("[fail]", errors[-1])
    if not results:
        raise RuntimeError("; ".join(errors))
    last_date = max(r["d"].index[-1] for r in results)
    sc.set_footer("SA Invest  |  Sources: " + ", ".join(sorted({r["a"]["src"] for r in results}))
                  + "  |  Independent reconstruction · not investment advice")
    paths = [dashboard(results, last_date)] + [asset_chart(r) for r in results]
    send_album(paths)
    if errors:
        sys.exit("some assets failed: " + " | ".join(errors))


if __name__ == "__main__":
    import matplotlib.ticker  # noqa: F401
    main()
