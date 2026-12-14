#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SA Invest · Gold Funds Trading-Value Monitor  (v2)

oxtapus (TSETMC) -> daily trading value of every gold fund -> 3 moving averages (5/15/60),
% distance from the MAs and an activity Z-score -> regime -> what Ayar did historically after
that regime -> branded charts -> Telegram (images only).

  data/gold_funds.txt         optional: one symbol per line (overrides auto-discovery)
  data/gold_trade_value.csv   cache (symbol,date,value,volume,close,est) - committed back by the workflow
  pip install arabic-reshaper python-bidi      (correct Persian fund names on charts)
  python gold_funds_agent.py [--no-send] [--cache-only]

Method (no parameter optimisation, so nothing to over-fit):
  dev5  = ln(MA5 / MA60)     dev15 = ln(MA15 / MA60)
  Z     = mean( z(dev5), z(dev15) )   z = rolling 250-session z-score (past data only)
  Regime: OVERHEATED Z>=2 | HOT 1..2 | NORMAL -1..1 | COLD -2..-1 | DEAD <=-2
  Evidence: Ayar forward 10/20-session return after each regime, with a t-stat that
            corrects for overlapping windows.
"""
import argparse
import datetime as dt
import os
import re
import sys
import traceback
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore")

import jdatetime
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

import sa_common as sa

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
except Exception:  # falls back to sa.fa
    arabic_reshaper = None

DATA = Path("data")
CACHE = DATA / "gold_trade_value.csv"
FUNDS_FILE = DATA / "gold_funds.txt"
START_DEFAULT = "1399/10/01"
RIAL_TO_BT = 1e10                      # rial -> billion toman
FALLBACK = ["عیار", "مثقال", "طلا", "زر", "کهربا", "گوهر", "آلتون", "نفیس", "جواهر", "زرفام", "ناب", "لوتوس"]
AYAR = "عیار"
MAS = (5, 15, 60)
Z_WIN, Z_MIN = 250, 120                # z-score window / minimum history
HIST_N = 250                           # sessions on the dashboard
H1, H2 = 10, 20                        # forward-return horizons (sessions)
MIN_N = 20                             # minimum observations to trust a regime
WORKERS = 4
PURPLE = "#c792ea"
VALUE_COLS = ("trade_value", "value", "trading_value", "total_trade_value", "transaction_value")
ID_KEYS = ("isin", "instrument_id", "ins_code", "provider_id", "id")
FAILED = []


# ─────────────────────────── helpers ───────────────────────────
def norm(s):
    return str(s).replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ").replace("\u200f", "").strip()


def fa(s):
    """Persian label for matplotlib: reshape + bidi (fixes reversed names)."""
    s = str(s)
    if arabic_reshaper is not None:
        return get_display(arabic_reshaper.reshape(s))
    return sa.fa(s)


def jtoday():
    return jdatetime.date.fromgregorian(date=dt.date.today()).strftime("%Y/%m/%d")


def to_jalali_str(ts):
    return jdatetime.date.fromgregorian(date=pd.Timestamp(ts).date()).strftime("%Y/%m/%d")


def fmt_bt(v):
    if v is None or not np.isfinite(v):
        return "–"
    return f"{v / 1000:.1f}T" if v >= 1000 else f"{v:,.0f}B"


def P(v, f="{:+.1%}"):
    return "–" if v is None or not np.isfinite(v) else f.format(v)


def sgn_col(v):
    return None if v is None or not np.isfinite(v) else (sa.CHEAP if v >= 0 else sa.RICH)


# ─────────────────────────── data ───────────────────────────
def parse_dates(s):
    sample = s.dropna().iloc[0]
    if isinstance(sample, str) and re.match(r"^1[34]\d\d[/-]\d", sample):
        def j(x):
            y, m, d = [int(p) for p in re.split(r"[/-]", str(x))[:3]]
            return pd.Timestamp(jdatetime.date(y, m, d).togregorian())
        return s.map(j)
    if not isinstance(sample, str) and pd.api.types.is_integer_dtype(s) and 13000101 <= int(sample) <= 15001231:
        def j(x):
            x = int(x)
            return pd.Timestamp(jdatetime.date(x // 10000, x // 100 % 100, x % 100).togregorian())
        return s.map(j)
    return pd.to_datetime(s)


def normalize(raw):
    d = raw.copy()
    vol = d["trade_volume"] if "trade_volume" in d else d.get("volume")
    px = d["close_price"] if "close_price" in d else d.get("final_price")
    if vol is None or px is None or "trading_date" not in d or "symbol" not in d:
        raise RuntimeError(f"unexpected oxtapus schema: {list(d.columns)}")
    vcol = next((c for c in VALUE_COLS if c in d), None)
    value = pd.to_numeric(d[vcol], errors="coerce") if vcol else pd.to_numeric(px, errors="coerce") * pd.to_numeric(vol, errors="coerce")
    out = pd.DataFrame({
        "symbol": d["symbol"].map(norm),
        "date": parse_dates(d["trading_date"]),
        "value": value,
        "volume": pd.to_numeric(vol, errors="coerce"),
        "close": pd.to_numeric(px, errors="coerce"),
        "est": vcol is None,
    })
    return out.dropna(subset=["date", "value"])


def load_cache():
    if CACHE.exists():
        d = pd.read_csv(CACHE, parse_dates=["date"])
        d["est"] = d["est"].astype(bool)
        return d
    return pd.DataFrame(columns=["symbol", "date", "value", "volume", "close", "est"])


def discover_funds(ox):
    try:
        mw = pd.DataFrame(ox.tsetmc.market_watch(["etf"]).to_dicts())
    except Exception as e:
        print(f"market_watch failed: {e}")
        return [], {}
    if mw.empty:
        return [], {}
    sym_col = "symbol" if "symbol" in mw else mw.columns[0]
    txt = [c for c in mw.columns if not pd.api.types.is_numeric_dtype(mw[c]) and not pd.api.types.is_bool_dtype(mw[c])]
    hit = pd.Series(False, index=mw.index)
    for c in txt:
        hit |= mw[c].astype(str).map(norm).str.contains("طلا|gold", case=False, regex=True)
    # identifiers come from the same call (one market_watch instead of two)
    keys = [k for k in ID_KEYS if k in mw.columns] or [c for c in mw.columns if "isin" in c.lower() or c.lower().endswith("id")]
    ids = {}
    for rec in mw.to_dict("records"):
        for k in keys:
            if rec.get(k) not in (None, ""):
                ids.setdefault(norm(rec[sym_col]), str(rec[k]))
                break
    return sorted({norm(s) for s in mw.loc[hit, sym_col]}), ids


def variants(sym):
    v = [sym]
    if " " in sym:
        v += [sym.replace(" ", ""), sym.replace(" ", "\u200c")]
    return v


def fetch_one(ox, s, start, end, ids):
    err = None
    for name in [ids.get(s)] + variants(s):
        if not name:
            continue
        try:
            df = pd.DataFrame(ox.tsetmc.daily_prices([name], start=start, end=end).to_dicts())
            if df.empty:
                err = "empty result"
                continue
            df["symbol"] = s
            return normalize(df), None
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:100]}"
    return None, err


def fetch(ox, symbols, start, end, ids):
    """Parallel first pass; anything that failed is retried sequentially (in case the client is not thread-safe)."""
    frames, retry = [], []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for s, (df, err) in zip(symbols, pool.map(lambda x: fetch_one(ox, x, start, end, ids), symbols)):
            (frames if df is not None else retry).append(df if df is not None else s)
    for s in retry:
        df, err = fetch_one(ox, s, start, end, ids)
        if df is None:
            FAILED.append(s)
            print(f"  FAILED {s}: {err}")
        else:
            frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def read_funds():
    if FUNDS_FILE.exists():
        return [norm(x) for x in FUNDS_FILE.read_text(encoding="utf-8").splitlines() if x.strip()]
    return []


def refresh(cache, cache_only):
    if cache_only:
        return cache
    try:
        import oxtapus as ox
    except Exception as e:
        print(f"oxtapus unavailable ({e}); using cache")
        return cache
    listed = read_funds()
    found, ids = ([], {}) if listed else discover_funds(ox)
    funds = listed or found or (sorted(cache.symbol.unique()) if len(cache) else FALLBACK)
    print(f"gold funds requested: {len(funds)}")
    have = set(cache.symbol) if len(cache) else set()
    known = [s for s in funds if s in have]
    fresh = [s for s in funds if s not in have]
    start = to_jalali_str(cache.date.max() - pd.Timedelta(days=10)) if len(cache) else START_DEFAULT
    parts = []
    if known:
        parts.append(fetch(ox, known, start, jtoday(), ids))
    if fresh:
        parts.append(fetch(ox, fresh, START_DEFAULT, jtoday(), ids))
    parts = [x for x in parts if len(x)]
    print(f"fetched {sum(len(x) for x in parts)} rows; failed: {FAILED}")
    if not parts:
        return cache
    merged = pd.concat([cache] + parts, ignore_index=True).drop_duplicates(["symbol", "date"], keep="last")
    merged["date"] = pd.to_datetime(merged["date"])
    for c in ("value", "volume", "close"):
        merged[c] = pd.to_numeric(merged[c], errors="coerce")
    merged["est"] = merged["est"].astype(bool)
    merged = merged.sort_values(["symbol", "date"])
    DATA.mkdir(exist_ok=True)
    merged.to_csv(CACHE, index=False)
    return merged


def prepare(d):
    d = d.copy()
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d = d[d.value > 0]
    V = d.pivot_table(index="date", columns="symbol", values="value", aggfunc="sum").sort_index() / RIAL_TO_BT
    return V[V.sum(axis=1) > 0]


def drop_partial(V):
    """Today's session is incomplete until the market closes; an unfinished day would fake a 'cold' reading."""
    now = dt.datetime.now(ZoneInfo("Asia/Tehran"))
    if len(V) and V.index[-1].date() == now.date() and now.hour < 13:
        print("dropping today's unfinished session")
        return V.iloc[:-1]
    return V


# ─────────────────────────── analytics ───────────────────────────
def zscore(x):
    m = x.rolling(Z_WIN, min_periods=Z_MIN).mean()
    s = x.rolling(Z_WIN, min_periods=Z_MIN).std()
    return (x - m) / s.replace(0, np.nan)


def activity(y):
    """3 MAs -> log-distance of MA5 and MA15 from MA60 -> z-scores -> composite Z."""
    ma = {w: y.rolling(w, min_periods=w).mean() for w in MAS}
    ok = (ma[5] > 0) & (ma[15] > 0) & (ma[60] > 0)
    z5 = zscore(np.log((ma[5] / ma[60]).where(ok)))
    z15 = zscore(np.log((ma[15] / ma[60]).where(ok)))
    return ma, z5, z15, (z5 + z15) / 2


def regimes():
    return [("OVERHEATED", 2.0, np.inf, sa.RICH), ("HOT", 1.0, 2.0, sa.AMBER), ("NORMAL", -1.0, 1.0, sa.FG),
            ("COLD", -2.0, -1.0, sa.BLUE), ("DEAD", -np.inf, -2.0, PURPLE)]


def regime_of(z):
    if z is None or not np.isfinite(z):
        return None
    for name, lo, hi, _ in regimes():
        if lo <= z < hi:
            return name
    return "OVERHEATED" if z >= 2 else "DEAD"


def rcolor(name):
    return {n: c for n, _, _, c in regimes()}.get(name, sa.MUTED)


def analyze(total):
    ma, z5, z15, z = activity(total)
    zs = z.dropna()
    if zs.empty:
        raise SystemExit(f"Not enough history for the z-score (need ~{60 + Z_MIN} sessions)")
    last = float(total.iloc[-1])
    m = {w: float(ma[w].iloc[-1]) for w in MAS}
    return dict(total=total, ma=ma, z5=z5, z15=z15, z=z, zl=float(zs.iloc[-1]), regime=regime_of(zs.iloc[-1]),
                last=last, mlast=m, dist={w: last / m[w] - 1 for w in MAS},
                pct=float((total.tail(250) <= last).mean()),
                align="5 > 15 > 60" if m[5] > m[15] > m[60] else "5 < 15 < 60" if m[5] < m[15] < m[60] else "mixed MAs",
                nobs=0)


def fwd_stats(z, price):
    """Ayar forward returns grouped by the regime in force at the close (z uses past data only -> no look-ahead)."""
    df = pd.concat([z.rename("z"), price.rename("p")], axis=1, join="inner").dropna()
    df["f1"] = df.p.shift(-H1) / df.p - 1
    df["f2"] = df.p.shift(-H2) / df.p - 1
    df["reg"] = df.z.map(regime_of)
    b1 = df.f1.dropna()
    out = {}
    for name in [r[0] for r in regimes()] + ["ALL"]:
        g = df if name == "ALL" else df[df.reg == name]
        g1, g2 = g.f1.dropna(), g.f2.dropna()
        n = len(g1)
        t = np.nan
        if name != "ALL" and n > 2 and g1.std(ddof=1) > 0:
            t = (g1.mean() - b1.mean()) / (g1.std(ddof=1) / np.sqrt(max(n / H1, 1.0)))   # overlap-adjusted
        out[name] = dict(n=n, m1=g1.mean() if n else np.nan, hit1=(g1 > 0).mean() if n else np.nan,
                         m2=g2.mean() if len(g2) else np.nan, t=t)
    return out, df


# ─────────────────────────── drawing helpers ───────────────────────────
def jticks(ax, idx, step=2):
    pos, lab, last = [], [], None
    for i, d in enumerate(idx):
        j = jdatetime.date.fromgregorian(date=d.date())
        if (j.year, j.month) != last:
            pos.append(i)
            lab.append(f"{j.year}/{j.month:02d}")
            last = (j.year, j.month)
    if len(pos) > 1 and pos[1] < 8:
        pos, lab = pos[1:], lab[1:]
    ax.set_xticks(pos[::step])
    ax.set_xticklabels(lab[::step], fontsize=9)


def cards(ax, items):
    ax.axis("off"); ax.grid(False); ax.set_facecolor(sa.BG); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    n = len(items)
    gap = .0187
    w = (1 - gap * (n - 1)) / n
    for i, (lab_, val, col, sub) in enumerate(items):
        x0 = i * (w + gap)
        ax.add_patch(plt.Rectangle((x0, .04), w, .92, fc=sa.PANEL, ec=sa.GRID, lw=1))
        ax.text(x0 + w / 2, .80, lab_, ha="center", va="center", color=sa.MUTED, fontsize=9.5, fontweight="bold")
        ax.text(x0 + w / 2, .47, val, ha="center", va="center", color=col, fontweight="bold",
                fontsize=min(23, 23 * 8 / max(len(val), 1)))
        ax.text(x0 + w / 2, .15, sub, ha="center", va="center", color=sa.MUTED, fontsize=9.5 if len(sub) < 28 else 8.5)


# ─────────────────────────── figures ───────────────────────────
def fig_dashboard(V, A, expected):
    total = A["total"]
    n = min(HIST_N, len(total))
    idx = total.index[-n:]
    x = np.arange(n)
    ma = {w: A["ma"][w].loc[idx].values for w in MAS}
    t = total.loc[idx].values
    zl = A["z"].loc[idx].values
    zc = rcolor(A["regime"])
    d, ml = A["dist"], A["mlast"]
    of = f" of {expected}" if expected and expected != len(V.columns) else ""
    fig, gs = sa.canvas("GOLD FUNDS · ACTIVITY MONITOR", 4, 1, size=(14, 10.4), hratios=[.3, 1.7, .72, .72], hspace=.3,
                        sub=f"{len(V.columns)}{of} gold funds combined · last session {fmt_bt(A['last'])} · {to_jalali_str(V.index[-1])} · B = billion Toman, T = trillion")
    cards(fig.add_subplot(gs[0, 0]), [
        ("REGIME", A["regime"], zc, A["align"]),
        ("ACTIVITY Z-SCORE", f"{A['zl']:+.2f}", zc, f"1Y percentile {A['pct']:.0%}"),
        ("TODAY vs MA5", f"{d[5]:+.0%}", sgn_col(d[5]), f"MA5 = {fmt_bt(ml[5])}"),
        ("TODAY vs MA15", f"{d[15]:+.0%}", sgn_col(d[15]), f"MA15 = {fmt_bt(ml[15])}"),
        ("TODAY vs MA60", f"{d[60]:+.0%}", sgn_col(d[60]), f"MA60 = {fmt_bt(ml[60])}")])

    ax = fig.add_subplot(gs[1, 0])
    ax.bar(x, t, width=.8, color=sa.MUTED, alpha=.28, linewidth=0)
    ax.fill_between(x, ma[5], ma[60], where=ma[5] >= ma[60], color=sa.CHEAP, alpha=.13, interpolate=True)
    ax.fill_between(x, ma[5], ma[60], where=ma[5] < ma[60], color=sa.RICH, alpha=.13, interpolate=True)
    for w, c in ((5, sa.BLUE), (15, sa.AMBER), (60, PURPLE)):
        ax.plot(x, ma[w], color=c, lw=2.3 if w == 60 else 1.8, label=f"MA {w}")
        ax.text(n - 1 + n * .01, ma[w][-1], f"{w}", color=c, fontsize=9.5, va="center", fontweight="bold")
    ax.set_xlim(-1, n - 1 + n * .045)
    ax.set_ylim(0, max(np.nanmax(ma[5]), np.nanpercentile(t, 97)) * 1.12)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_bt(v)))
    ax.set_title("Daily trading value with MA 5 / 15 / 60  (green band: MA5 above MA60 · red: below)", fontsize=11)
    ax.legend(loc="upper left", ncol=3, fontsize=9)
    ax.tick_params(labelbottom=False)

    ax = fig.add_subplot(gs[2, 0], sharex=ax)
    d5, d15 = ma[5] / ma[60] - 1, ma[15] / ma[60] - 1
    ax.axhline(0, color=sa.FG, lw=.8, alpha=.6)
    ax.fill_between(x, d5, 0, color=sa.BLUE, alpha=.14)
    ax.plot(x, d5, color=sa.BLUE, lw=1.7, label="MA5 vs MA60")
    ax.plot(x, d15, color=sa.AMBER, lw=1.5, label="MA15 vs MA60")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0%}"))
    ax.set_title("% distance of the short MAs from MA60", fontsize=11)
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    ax.tick_params(labelbottom=False)

    ax = fig.add_subplot(gs[3, 0], sharex=ax)
    zc_ = np.clip(zl, -3.5, 3.5)
    ax.axhspan(-1, 1, color=sa.MUTED, alpha=.10)
    for v, c in ((2, sa.RICH), (-2, sa.RICH), (1, sa.AMBER), (-1, sa.AMBER)):
        ax.axhline(v, color=c, lw=.8, ls=":")
    ax.axhline(0, color=sa.FG, lw=.8, alpha=.6)
    ax.plot(x, zc_, color=sa.FG, lw=1.5)
    ax.fill_between(x, zc_, 1, where=zc_ > 1, color=sa.AMBER, alpha=.55, interpolate=True)
    ax.fill_between(x, zc_, -1, where=zc_ < -1, color=sa.BLUE, alpha=.55, interpolate=True)
    ax.scatter([x[-1]], [zc_[-1]], s=50, color=zc, edgecolor=sa.BG, zorder=5)
    ax.annotate(f"{A['zl']:+.2f}", (x[-1], zc_[-1]), xytext=(-8, 9), textcoords="offset points", ha="right", color=sa.FG, fontweight="bold")
    for yy, lbl in ((2.75, "OVERHEATED"), (1.5, "HOT"), (-1.5, "COLD"), (-2.75, "DEAD")):
        ax.text(.006, yy, lbl, transform=ax.get_yaxis_transform(), color=sa.MUTED, fontsize=8, va="center", alpha=.8)
    ax.set_ylim(-3.5, 3.5)
    ax.set_title("Activity Z-score = average of z(ln MA5/MA60) and z(ln MA15/MA60), 250-session window", fontsize=11)
    jticks(ax, idx)
    return sa.save(fig, "01_dashboard.png")


def fig_history(A, S):
    names = [r[0] for r in regimes()]
    cur = A["regime"]
    st, al = S[cur], S["ALL"]
    fig, gs = sa.canvas("AYAR AFTER EACH ACTIVITY REGIME", 2, 2, size=(14, 8.2), ratios=[1.25, 1], hratios=[.34, 1.6], hspace=.25,
                        sub=f"Ayar return {H1} / {H2} sessions after the close in each regime · {A['nobs']} sessions · overlapping windows, indicative only")
    if st["n"] < MIN_N or not np.isfinite(st["t"]):
        ev, evc = "THIN DATA", sa.MUTED
    elif abs(st["t"]) >= 2:
        ev, evc = "SIGNIFICANT", sa.CHEAP
    else:
        ev, evc = "WEAK", sa.AMBER
    ax = fig.add_subplot(gs[0, :])
    cards(ax, [("REGIME NOW", cur, rcolor(cur), f"Z {A['zl']:+.2f}"),
               (f"AYAR {H1}D AFTER THIS REGIME", P(st["m1"]), sgn_col(st["m1"]), f"all days {P(al['m1'])}"),
               (f"HIT RATE {H1}D", P(st["hit1"], "{:.0%}"), sa.FG, f"all days {P(al['hit1'], '{:.0%}')}"),
               ("EVIDENCE", ev, evc, f"t = {P(st['t'], '{:+.1f}')} · N = {st['n']}")])

    ax = fig.add_subplot(gs[1, 0])
    xs = np.arange(len(names))
    w = .38
    ax.axvspan(names.index(cur) - .5, names.index(cur) + .5, color=sa.FG, alpha=.07)
    for i, nm in enumerate(names):
        s = S[nm]
        a = .3 if s["n"] < MIN_N else .95
        for off, key, al_ in ((-w / 2, "m1", a), (w / 2, "m2", a * .5)):
            v = s[key]
            if np.isfinite(v):
                ax.bar(i + off, v, w, color=rcolor(nm), alpha=al_, linewidth=0)
                ax.text(i + off, v, f"{v:+.1%}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, color=sa.FG)
    ax.axhline(0, color=sa.FG, lw=.8, alpha=.6)
    if np.isfinite(al["m1"]):
        ax.axhline(al["m1"], color=sa.MUTED, lw=1, ls="--")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{nm}\nN={S[nm]['n']}" for nm in names], fontsize=9)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0%}"))
    ax.set_title(f"Mean Ayar return after regime  (solid = {H1}D · light = {H2}D · dashed = all-days {H1}D)", fontsize=11)
    ax.legend(handles=[Patch(color=sa.MUTED, label=f"{H1}D"), Patch(color=sa.MUTED, alpha=.5, label=f"{H2}D")], loc="upper left", fontsize=9)

    ax = fig.add_subplot(gs[1, 1])
    hdr = ["Regime", "N", f"{H1}D mean", "Hit rate", f"{H2}D mean", "t-stat"]
    cx = [.14, .31, .48, .65, .82, .95]
    rows, cols = [], []
    for nm in names + ["ALL"]:
        s = S[nm]
        rows.append([nm, str(s["n"]), P(s["m1"]), P(s["hit1"], "{:.0%}"), P(s["m2"]), P(s["t"], "{:+.1f}") if nm != "ALL" else "–"])
        cols.append([rcolor(nm) if nm != "ALL" else sa.BLUE, None, sgn_col(s["m1"]), None, sgn_col(s["m2"]),
                     sa.CHEAP if np.isfinite(s["t"]) and abs(s["t"]) >= 2 else None])
    sa.draw_table(ax, hdr, rows, cx, cols, fs=10.5, bold_rows=(names.index(cur),))
    return sa.save(fig, "02_ayar_history.png")


def fig_ranking(V, A, colors):
    T = A
    data = []
    for s in V.columns:
        y = V[s].fillna(0)
        ma, _, _, z = activity(y)
        zv = z.iloc[-1]
        data.append(dict(s=s, last=y.iloc[-1], a5=ma[5].iloc[-1], a20=y.tail(20).mean(), a60=ma[60].iloc[-1],
                         dist=(ma[5].iloc[-1] / ma[60].iloc[-1] - 1) if ma[60].iloc[-1] > 0 else np.nan, z=zv))
    data.sort(key=lambda r: -r["a20"])
    tot20 = A["total"].tail(20).mean()
    hdr = ["Fund", "Last day", "5D avg", "20D avg", "60D avg", "Share 20D", "5D vs 60D", "Z", "Regime"]
    cx = [.07, .17, .27, .37, .47, .58, .69, .79, .91]
    dT = A["mlast"][5] / A["mlast"][60] - 1
    rows = [["TOTAL", fmt_bt(A["last"]), fmt_bt(A["mlast"][5]), fmt_bt(tot20), fmt_bt(A["mlast"][60]), "100%", P(dT, "{:+.0%}"),
             f"{A['zl']:+.2f}", A["regime"]]]
    cols = [[sa.BLUE, None, None, None, None, None, sgn_col(dT), rcolor(A["regime"]), rcolor(A["regime"])]]
    for r in data:
        reg = regime_of(r["z"])
        rows.append([fa(r["s"]), fmt_bt(r["last"]), fmt_bt(r["a5"]), fmt_bt(r["a20"]), fmt_bt(r["a60"]),
                     f"{r['a20'] / tot20:.1%}", P(r["dist"], "{:+.0%}"), P(r["z"], "{:+.2f}"), reg or "n/a"])
        cols.append([colors[r["s"]], None, None, None, None, None, sgn_col(r["dist"]), rcolor(reg), rcolor(reg)])
    n = len(rows)
    h = min(max(5.0, 1.9 + .42 * (n + 1)), 13)
    fig, gs = sa.canvas("FUND RANKING · TRADING VALUE", 1, 1, size=(14, h),
                        sub="B = billion Toman · T = trillion Toman · sorted by 20-day average · Z = activity z-score of each fund")
    sa.draw_table(fig.add_subplot(gs[0, 0]), hdr, rows, cx, cols, fs=11.5 if n < 14 else 10, bold_rows=(0,))
    return sa.save(fig, "03_ranking.png")


# ─────────────────────────── main ───────────────────────────
def run(args):
    sa.set_style()
    data = refresh(load_cache(), args.cache_only)
    if data.empty:
        raise SystemExit("No gold-fund data: oxtapus fetch failed and data/gold_trade_value.csv is empty")
    V = drop_partial(prepare(data))
    order = list(V.fillna(0).tail(60).mean().sort_values(ascending=False).index)
    colors = {s: sa.PALETTE[i % len(sa.PALETTE)] for i, s in enumerate(order)}
    est = bool(data["est"].any()) if "est" in data else False
    last = V.index[-1]
    sa.set_footer(f"{sa.BRAND_NAME} · Gold Funds Monitor · TSETMC via oxtapus · {len(V.columns)} funds · data to "
                  f"{to_jalali_str(last)}{' · value≈price×volume' if est else ''} · {dt.date.today().isoformat()}")
    total = V.fillna(0).sum(axis=1)
    A = analyze(total)
    pr = data[data.symbol == norm(AYAR)].drop_duplicates("date").set_index("date")["close"].astype(float).sort_index()
    pr = pr[(pr > 0) & (pr.index <= last)]
    S = None
    if len(pr) >= Z_MIN + H2 + 60:
        S, dfh = fwd_stats(A["z"], pr)
        A["nobs"] = len(dfh)
    print(f"regime={A['regime']} Z={A['zl']:+.2f} dist5/15/60={[round(A['dist'][w], 3) for w in MAS]} history={'ok' if S else 'skipped'}")

    expected = len(read_funds()) or len(V.columns)
    if FAILED or len(V.columns) < expected:
        missing = sorted(set(read_funds()) - set(V.columns))
        sa.OUT.mkdir(exist_ok=True)
        (sa.OUT / "missing_funds.txt").write_text("\n".join(missing), encoding="utf-8")
        print(f"MISSING {len(missing)} funds: {missing}")

    paths = [fig_dashboard(V, A, expected)]
    if S:
        paths.append(fig_history(A, S))
    paths.append(fig_ranking(V, A, colors))
    print("figures:", [str(p) for p in paths])

    token, chat = os.getenv("BOT_TOKEN"), os.getenv("CHAT_ID")
    if args.no_send or not (token and chat):
        print("Telegram skipped")
        return
    sa.tg_album(token, chat, paths, f"{sa.BRAND_NAME} · Gold Funds Monitor · {to_jalali_str(last)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-send", action="store_true")
    ap.add_argument("--cache-only", action="store_true")
    args = ap.parse_args()
    try:
        run(args)
    except BaseException as e:
        traceback.print_exc()
        token, chat = os.getenv("BOT_TOKEN"), os.getenv("CHAT_ID")
        if token and chat and not args.no_send:
            try:
                sa.tg_text(token, chat, f"{sa.BRAND_NAME} gold agent failed: {type(e).__name__}: {str(e)[:300]}")
            except Exception:
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
