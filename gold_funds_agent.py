#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SA Invest · Ayar (عیار) Trading-Value Signal  (v3, Ayar only)

oxtapus (TSETMC) -> Ayar daily trading value + price -> 3 MAs (5/15/60) of trading value,
% distance from MA60, activity Z-score -> market state -> BUY / HOLD / SELL for Ayar
-> walk-forward validation vs buy & hold -> branded charts -> Telegram (images only).

  data/gold_trade_value.csv   cache (symbol,date,value,volume,close,est) - committed back by the workflow
  python gold_funds_agent.py [--no-send] [--cache-only] [--sell-only]   (default: 4 images incl. SELL validation)

Signal (all thresholds fixed in advance, nothing is optimised):
  Activity  : Z = mean( z(ln MA5/MA60), z(ln MA15/MA60) ) of Ayar trading value, 250-session z-score
              HOT Z>=+1 | NORMAL | COLD Z<=-1
  Trend     : Ayar price above / below its own MA60
  State     : 3 activity x 2 trend = 6 states
  Evidence  : for each state, Ayar's average 10-session forward return vs all days, with an
              overlap-corrected t-stat, using ONLY returns already realised at that date
  Signal    : BUY if t >= +1 | SELL (cash) if t <= -1 | otherwise HOLD the current position
              (a state needs >= 60 observations, and >= 250 realised observations overall)
"""
import argparse
import datetime as dt
import os
import re
import sys
import traceback
import warnings
from math import comb
from pathlib import Path
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore")

import jdatetime
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator

import sa_common as sa

DATA = Path("data")
CACHE = DATA / "gold_trade_value.csv"
START_DEFAULT = "1399/10/01"
RIAL_TO_BT = 1e10                      # rial -> billion toman
AYAR = "عیار"
MAS = (5, 15, 60)
Z_WIN, Z_MIN = 250, 120
PRICE_MA = 60
ACT_HI, ACT_LO = 1.0, -1.0
H = 10                                 # forward-return horizon (sessions)
MIN_N = 60                             # min observations per state
START_OBS = 250                        # realised observations before the first signal
T_THR = 1.0
COST = 0.003                           # per switch
HIST_N = 250
PURPLE = "#c792ea"
VALUE_COLS = ("trade_value", "value", "trading_value", "total_trade_value", "transaction_value")
ID_KEYS = ("isin", "instrument_id", "ins_code", "provider_id", "id")
ACT_NAME = {2: "HOT", 1: "NORMAL", 0: "COLD"}


# ─────────────────────────── helpers ───────────────────────────
def norm(s):
    return str(s).replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ").replace("\u200f", "").strip()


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


def id_map(ox):
    try:
        mw = pd.DataFrame(ox.tsetmc.market_watch(["etf"]).to_dicts())
    except Exception as e:
        print(f"market_watch failed: {e}")
        return {}
    if mw.empty:
        return {}
    sym_col = "symbol" if "symbol" in mw else mw.columns[0]
    keys = [k for k in ID_KEYS if k in mw.columns] or [c for c in mw.columns if "isin" in c.lower() or c.lower().endswith("id")]
    ids = {}
    for rec in mw.to_dict("records"):
        for k in keys:
            if rec.get(k) not in (None, ""):
                ids.setdefault(norm(rec[sym_col]), str(rec[k]))
                break
    return ids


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


def refresh(cache, cache_only):
    """Only Ayar is fetched (one request), incremental with a 10-day overlap."""
    if cache_only:
        return cache
    try:
        import oxtapus as ox
    except Exception as e:
        print(f"oxtapus unavailable ({e}); using cache")
        return cache
    sym = norm(AYAR)
    mine = cache[cache.symbol == sym] if len(cache) else cache
    start = to_jalali_str(mine.date.max() - pd.Timedelta(days=10)) if len(mine) else START_DEFAULT
    df, err = fetch_one(ox, sym, start, jtoday(), id_map(ox))
    if df is None:
        print(f"FAILED {sym}: {err}; using cache")
        return cache
    print(f"fetched {len(df)} rows for {sym}")
    merged = pd.concat([cache, df], ignore_index=True).drop_duplicates(["symbol", "date"], keep="last")
    merged["date"] = pd.to_datetime(merged["date"])
    for c in ("value", "volume", "close"):
        merged[c] = pd.to_numeric(merged[c], errors="coerce")
    merged["est"] = merged["est"].astype(bool)
    merged = merged.sort_values(["symbol", "date"])
    DATA.mkdir(exist_ok=True)
    merged.to_csv(CACHE, index=False)
    return merged


def load_series(data):
    d = data[data.symbol == norm(AYAR)].copy()
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d["close"] = pd.to_numeric(d["close"], errors="coerce")
    d = d.drop_duplicates("date").set_index("date").sort_index()
    d = d[(d.value > 0) & (d.close > 0)]
    if d.empty:
        raise SystemExit("No Ayar data: oxtapus fetch failed and the cache has no Ayar rows")
    est = bool(d["est"].any())
    now = dt.datetime.now(ZoneInfo("Asia/Tehran"))
    if d.index[-1].date() == now.date() and now.hour < 13:      # unfinished session would fake a 'cold' reading
        print("dropping today's unfinished session")
        d = d.iloc[:-1]
    return d["value"] / RIAL_TO_BT, d["close"].astype(float), est


# ─────────────────────────── analytics ───────────────────────────
def zscore(x):
    m = x.rolling(Z_WIN, min_periods=Z_MIN).mean()
    s = x.rolling(Z_WIN, min_periods=Z_MIN).std()
    return (x - m) / s.replace(0, np.nan)


def activity(y):
    ma = {w: y.rolling(w, min_periods=w).mean() for w in MAS}
    ok = (ma[5] > 0) & (ma[15] > 0) & (ma[60] > 0)
    z5 = zscore(np.log((ma[5] / ma[60]).where(ok)))
    z15 = zscore(np.log((ma[15] / ma[60]).where(ok)))
    return ma, z5, z15, (z5 + z15) / 2


def perf(r, pos):
    if len(r) < 5:
        return dict(ret=np.nan, sharpe=np.nan, dd=np.nan, tim=np.nan)
    eq = np.cumprod(1 + r)
    sd = r.std(ddof=1)
    return dict(ret=float(eq[-1] - 1), sharpe=float(r.mean() / sd * np.sqrt(250)) if sd > 0 else 0.0,
                dd=float((eq / np.maximum.accumulate(eq) - 1).min()), tim=float(np.mean(pos)))


def cell_t(S1, S2, N, c, h=H):
    n = N[c]
    if n < 3:
        return np.nan
    m = S1[c] / n
    sd = np.sqrt(max((S2[c] - n * m * m) / (n - 1), 0))
    if sd == 0:
        return np.nan
    allm = S1.sum() / N.sum()
    return (m - allm) / (sd / np.sqrt(max(n / h, 1.0)))       # n/h: overlapping windows


def walk_forward(df):
    """At each date the state's evidence uses only forward returns already realised (obs i <= t-H)."""
    n = len(df)
    z, pma, p = df.z.values, df.pma.values, df.p.values
    ok = np.isfinite(z) & np.isfinite(pma)
    act = np.where(z >= ACT_HI, 2, np.where(z <= ACT_LO, 0, 1))
    up = (p > pma).astype(int)
    cell = np.where(ok, act * 2 + up, -1)
    f = np.full(n, np.nan)
    f[:-H] = p[H:] / p[:-H] - 1
    f = np.where(ok, f, np.nan)
    r = np.r_[0.0, p[1:] / p[:-1] - 1]
    S1, S2, N, HC = np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6)
    sig = np.zeros(n, int)
    tst = np.full(n, np.nan)
    ncell = np.zeros(n, int)
    first = None
    for t in range(n):
        i = t - H
        if i >= 0 and np.isfinite(f[i]):
            c = cell[i]
            S1[c] += f[i]; S2[c] += f[i] ** 2; N[c] += 1; HC[c] += f[i] > 0
        if cell[t] < 0 or N.sum() < START_OBS:
            continue
        if first is None:
            first = t
        c = cell[t]
        ncell[t] = int(N[c])
        if N[c] < MIN_N:
            continue
        tv = cell_t(S1, S2, N, c)
        tst[t] = tv
        if np.isfinite(tv):
            sig[t] = 1 if tv >= T_THR else -1 if tv <= -T_THR else 0
    if first is None:
        raise SystemExit(f"Not enough history (need ~{START_OBS + H + Z_MIN + 60} sessions)")
    pos = np.ones(n)
    for t in range(n):
        pos[t] = 1.0 if sig[t] == 1 else 0.0 if sig[t] == -1 else (pos[t - 1] if t else 1.0)
    ppos = np.r_[1.0, pos[:-1]]
    sr = ppos * r - COST * np.abs(np.diff(np.r_[1.0, ppos]))
    e = first
    s_, b_ = perf(sr[e:], ppos[e:]), perf(r[e:], np.ones(n - e))
    if s_["tim"] > .985:
        ver, vc = "NO TRADES", sa.MUTED
    elif s_["sharpe"] >= b_["sharpe"]:
        ver, vc = "USEFUL", sa.CHEAP
    elif s_["sharpe"] >= .7 * b_["sharpe"] and s_["dd"] > .7 * b_["dd"]:
        ver, vc = "RISK FILTER", sa.AMBER
    else:
        ver, vc = "NO EDGE", sa.RICH
    return dict(sig=sig, pos=pos, ppos=ppos, tst=tst, ncell=ncell, cell=cell, e=e, r=r, sr=sr,
                st=(S1, S2, N, HC), strat=s_, bh=b_, verdict=ver, vcol=vc)


def analyze(v, p):
    ma, z5, z15, z = activity(v)
    pma = p.rolling(PRICE_MA, min_periods=PRICE_MA).mean()
    df = pd.concat([v.rename("v"), p.rename("p"), z.rename("z"), pma.rename("pma")], axis=1).dropna(subset=["v", "p"])
    for w in MAS:
        df[f"ma{w}"] = ma[w].reindex(df.index)
    if not np.isfinite(df.z.iloc[-1]):
        raise SystemExit(f"Not enough history for the z-score (need ~{60 + Z_MIN} sessions)")
    W = walk_forward(df)
    last = df.iloc[-1]
    c = int(W["cell"][-1])
    S1, S2, N, HC = W["st"]
    return dict(df=df, W=W, last=last, zl=float(last.z), act=ACT_NAME[c // 2], up=bool(c % 2), c=c,
                vdist={w: last.v / last[f"ma{w}"] - 1 for w in MAS}, pdist=float(last.p / last.pma - 1),
                align="5 > 15 > 60" if last.ma5 > last.ma15 > last.ma60 else "5 < 15 < 60" if last.ma5 < last.ma15 < last.ma60 else "mixed MAs",
                cmean=S1[c] / N[c] if N[c] else np.nan, allmean=S1.sum() / N.sum(), tcur=float(W["tst"][-1]),
                ncur=int(W["ncell"][-1]), sig=int(W["sig"][-1]), pos=float(W["pos"][-1]))


def signal_log(A):
    W, df = A["W"], A["df"]
    pos, p, idx = W["pos"], df.p.values, df.index
    ch = [t for t in range(max(W["e"], 1), len(pos)) if pos[t] != pos[t - 1]]
    rows = []
    for k, t in enumerate(ch):
        o = k + 1 == len(ch)
        t2 = len(pos) - 1 if o else ch[k + 1]
        mv = p[t2] / p[t] - 1
        buy = pos[t] == 1
        rows.append(dict(date=idx[t], sig="BUY" if buy else "SELL", price=p[t], held=t2 - t, move=mv, open=o,
                         right=None if o else (mv > 0 if buy else mv < 0)))
    return rows


# ─────────────────────────── drawing helpers ───────────────────────────
def jticks(ax, idx, step=2):
    pos, lab, last = [], [], None
    for i, d in enumerate(idx):
        j = jdatetime.date.fromgregorian(date=d.date())
        if (j.year, j.month) != last:
            pos.append(i); lab.append(f"{j.year}/{j.month:02d}"); last = (j.year, j.month)
    if len(pos) > 1 and pos[1] < 8:
        pos, lab = pos[1:], lab[1:]
    step = max(step, int(np.ceil(len(pos) / 8)))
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
        ax.text(x0 + w / 2, .15, sub, ha="center", va="center", color=sa.MUTED, fontsize=9.5 if len(sub) < 28 else 8)


def sig_view(A):
    s, pos = A["sig"], A["pos"]
    name = "BUY" if s == 1 else "SELL" if s == -1 else "HOLD"
    col = sa.CHEAP if s == 1 else sa.RICH if s == -1 else sa.AMBER
    sub = ("long Ayar" if s == 1 else "exit to cash" if s == -1 else ("stay long" if pos == 1 else "stay in cash")) + f" · {A['W']['verdict']}"
    return name, col, sub


# ─────────────────────────── figures ───────────────────────────
def fig_dashboard(A, est):
    df, W = A["df"], A["W"]
    n = min(HIST_N, len(df))
    d = df.iloc[-n:]
    idx, x = d.index, np.arange(n)
    ma = {w: d[f"ma{w}"].values for w in MAS}
    t = d.v.values
    zl = d.z.values
    pr, pma = d.p.values, d.pma.values
    pos = W["pos"][-n:]
    off = len(df) - n
    zc = {"HOT": sa.AMBER, "NORMAL": sa.FG, "COLD": sa.BLUE}[A["act"]]
    sname, scol, ssub = sig_view(A)
    ev, evc = ("THIN DATA", sa.MUTED) if A["ncur"] < MIN_N or not np.isfinite(A["tcur"]) else \
        (("SIGNIFICANT", sa.CHEAP) if abs(A["tcur"]) >= 2 else ("WEAK", sa.AMBER) if abs(A["tcur"]) >= T_THR else ("NO EDGE", sa.MUTED))
    fig, gs = sa.canvas("AYAR · TRADING VALUE SIGNAL", 5, 1, size=(14, 13), hratios=[.5, 1.5, .6, .75, 1.1], hspace=.32,
                        sub=f"Ayar trading value & price · last session {fmt_bt(A['last'].v)} · {to_jalali_str(idx[-1])} · B = billion Toman, T = trillion")
    cards(fig.add_subplot(gs[0, 0]), [
        ("SIGNAL", sname, scol, ssub),
        ("ACTIVITY", A["act"], zc, f"Z {A['zl']:+.2f} · MA {A['align']}"),
        ("PRICE vs MA60", f"{A['pdist']:+.0%}", sgn_col(A["pdist"]), "above MA60" if A["up"] else "below MA60"),
        (f"STATE {H}D MEAN", P(A["cmean"]), sgn_col(A["cmean"]), f"all days {P(A['allmean'])}"),
        ("EVIDENCE", ev, evc, f"t = {P(A['tcur'], '{:+.1f}')} · N = {A['ncur']}")])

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
    ax.set_title("Ayar daily trading value with MA 5 / 15 / 60  (green band: MA5 above MA60 · red: below)", fontsize=11)
    ax.legend(loc="upper left", ncol=3, fontsize=9)
    ax.tick_params(labelbottom=False)

    ax = fig.add_subplot(gs[2, 0], sharex=ax)
    ax.axhline(0, color=sa.FG, lw=.8, alpha=.6)
    ax.fill_between(x, ma[5] / ma[60] - 1, 0, color=sa.BLUE, alpha=.14)
    ax.plot(x, ma[5] / ma[60] - 1, color=sa.BLUE, lw=1.7, label="MA5 vs MA60")
    ax.plot(x, ma[15] / ma[60] - 1, color=sa.AMBER, lw=1.5, label="MA15 vs MA60")
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0%}"))
    ax.set_title("% distance of the short MAs from MA60", fontsize=11)
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    ax.tick_params(labelbottom=False)

    ax = fig.add_subplot(gs[3, 0], sharex=ax)
    zc_ = np.clip(zl, -3.5, 3.5)
    ax.axhspan(ACT_LO, ACT_HI, color=sa.MUTED, alpha=.10)
    for v_ in (ACT_HI, ACT_LO):
        ax.axhline(v_, color=sa.AMBER, lw=.8, ls=":")
    ax.axhline(0, color=sa.FG, lw=.8, alpha=.6)
    ax.plot(x, zc_, color=sa.FG, lw=1.5)
    ax.fill_between(x, zc_, ACT_HI, where=zc_ > ACT_HI, color=sa.AMBER, alpha=.55, interpolate=True)
    ax.fill_between(x, zc_, ACT_LO, where=zc_ < ACT_LO, color=sa.BLUE, alpha=.55, interpolate=True)
    ax.scatter([x[-1]], [zc_[-1]], s=50, color=zc, edgecolor=sa.BG, zorder=5)
    ax.annotate(f"{A['zl']:+.2f}", (x[-1], zc_[-1]), xytext=(-8, 9), textcoords="offset points", ha="right", color=sa.FG, fontweight="bold")
    for yy, lbl in ((2.3, "HOT"), (0, "NORMAL"), (-2.3, "COLD")):
        ax.text(.006, yy, lbl, transform=ax.get_yaxis_transform(), color=sa.MUTED, fontsize=8, va="center", alpha=.8)
    ax.set_ylim(-3.5, 3.5)
    ax.set_title("Activity Z-score = average of z(ln MA5/MA60) and z(ln MA15/MA60), 250-session window", fontsize=11)
    ax.tick_params(labelbottom=False)

    ax = fig.add_subplot(gs[4, 0], sharex=ax)
    lo, hi = np.nanmin(pr) * .96, np.nanmax(pr) * 1.04
    live = np.arange(n) + off >= W["e"]
    ax.fill_between(x, lo, hi, where=(pos == 1) & live, color=sa.CHEAP, alpha=.14, step="post")
    ax.fill_between(x, lo, hi, where=(pos == 0) & live, color=sa.RICH, alpha=.14, step="post")
    ax.plot(x, pr, color=sa.FG, lw=1.8, label="Ayar price")
    ax.plot(x, pma, color=PURPLE, lw=1.6, ls="--", label="price MA60")
    for k in range(1, n):
        if live[k] and pos[k] != pos[k - 1]:
            b = pos[k] == 1
            ax.scatter([k], [pr[k]], marker="^" if b else "v", s=90, color=sa.CHEAP if b else sa.RICH, edgecolor=sa.BG, zorder=6)
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:,.0f}K"))
    ax.set_title("Ayar price · green = long, red = cash (walk-forward signal) · ▲ buy ▼ sell", fontsize=11)
    ax.legend(loc="upper left", ncol=2, fontsize=9)
    jticks(ax, idx)
    return sa.save(fig, "01_ayar_signal.png")


def fig_evidence(A):
    W = A["W"]
    S1, S2, N, HC = W["st"]
    s, b = W["strat"], W["bh"]
    n_oos = len(A["df"]) - W["e"]
    fig, gs = sa.canvas("SIGNAL VALIDATION · WALK-FORWARD", 2, 2, size=(14, 8.4), ratios=[1, 1.15], hratios=[.34, 1.6], hspace=.25,
                        sub=f"Rules fixed in advance, no optimisation · each day uses only returns already realised · cost {COST:.1%} per switch · {n_oos} out-of-sample sessions")
    cards(fig.add_subplot(gs[0, :]), [
        ("RELIABILITY", W["verdict"], W["vcol"], "vs buy & hold"),
        ("OOS RETURN", P(s["ret"], "{:+.0%}"), sgn_col(s["ret"] - b["ret"]), f"buy&hold {P(b['ret'], '{:+.0%}')}"),
        ("OOS SHARPE", P(s["sharpe"], "{:+.2f}"), sa.CHEAP if s["sharpe"] >= b["sharpe"] else sa.AMBER, f"buy&hold {P(b['sharpe'], '{:+.2f}')}"),
        ("MAX DRAWDOWN", P(s["dd"], "{:.0%}"), sa.CHEAP if s["dd"] >= b["dd"] else sa.AMBER, f"buy&hold {P(b['dd'], '{:.0%}')}"),
        ("TIME IN MARKET", P(s["tim"], "{:.0%}"), sa.FG, "buy&hold 100%")])

    ax = fig.add_subplot(gs[1, 0])
    ax.axis("off"); ax.grid(False); ax.set_facecolor(sa.BG); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    x0, cw, ch = .22, .37, .27
    ax.text(x0 + cw / 2, .96, "PRICE ABOVE MA60", ha="center", color=sa.MUTED, fontsize=9.5, fontweight="bold")
    ax.text(x0 + cw * 1.5 + .02, .96, "PRICE BELOW MA60", ha="center", color=sa.MUTED, fontsize=9.5, fontweight="bold")
    for ri, act in enumerate((2, 1, 0)):
        y0 = .64 - ri * (ch + .03)
        ax.text(.0, y0 + ch / 2, ACT_NAME[act], ha="left", va="center", color=sa.FG, fontsize=11, fontweight="bold")
        for ci, up in enumerate((1, 0)):
            c = act * 2 + up
            xx = x0 + ci * (cw + .02)
            n_ = N[c]
            ax.add_patch(plt.Rectangle((xx, y0), cw, ch, fc=sa.PANEL, ec=sa.GRID, lw=1))
            cur = c == A["c"]
            if n_ < MIN_N:
                ax.text(xx + cw / 2, y0 + ch / 2, f"N = {int(n_)} < {MIN_N}", ha="center", va="center", color=sa.MUTED, fontsize=10)
            else:
                m, tv = S1[c] / n_, cell_t(S1, S2, N, c)
                if np.isfinite(tv):
                    ax.add_patch(plt.Rectangle((xx, y0), cw, ch, fc=sa.CHEAP if tv > 0 else sa.RICH, alpha=min(abs(tv) / 3, 1) * .4, lw=0))
                ax.text(xx + cw / 2, y0 + ch * .68, P(m), ha="center", va="center", color=sgn_col(m), fontsize=16, fontweight="bold")
                ax.text(xx + cw / 2, y0 + ch * .38, f"hit {HC[c] / n_:.0%} · N = {int(n_)}", ha="center", va="center", color=sa.FG, fontsize=9)
                ax.text(xx + cw / 2, y0 + ch * .15, f"t = {P(tv, '{:+.1f}')}", ha="center", va="center", fontsize=9.5,
                        color=sa.CHEAP if tv >= T_THR else sa.RICH if tv <= -T_THR else sa.MUTED)
            if cur:
                ax.add_patch(plt.Rectangle((xx, y0), cw, ch, fc="none", ec=sa.FG, lw=2.2))
    ax.text(.5, .01, f"Ayar mean {H}-session forward return per state · t vs all days ({P(A['allmean'])}) · white frame = today",
            ha="center", color=sa.MUTED, fontsize=8.5)

    ax = fig.add_subplot(gs[1, 1])
    e = W["e"]
    eq = np.cumprod(1 + W["sr"][e:]) * 100
    bh = np.cumprod(1 + W["r"][e:]) * 100
    xs = np.arange(len(eq))
    ax.plot(xs, bh, color=sa.MUTED, lw=1.7, label="Buy & hold")
    ax.plot(xs, eq, color=sa.CHEAP, lw=2.3, label="Signal strategy")
    ax.set_ylabel("Equity (start = 100)")
    ax.legend(loc="upper left")
    jticks(ax, A["df"].index[e:], step=3)
    ax.set_title("Out-of-sample equity", fontsize=11)
    return sa.save(fig, "02_validation.png")


def fig_log(A, rows):
    rows = rows[-12:][::-1]
    done = [r for r in rows if r["right"] is not None]
    hit = f"{np.mean([r['right'] for r in done]):.0%} of closed signals were right" if done else "no closed signals yet"
    hdr = ["Date", "Signal", "Ayar price", "Sessions", "Price move after", "Result"]
    cx = [.10, .26, .42, .58, .75, .91]
    tab, cols = [], []
    for r in rows:
        res = "OPEN" if r["open"] else "RIGHT" if r["right"] else "WRONG"
        tab.append([to_jalali_str(r["date"]), r["sig"], f"{r['price']:,.0f}", str(r["held"]), P(r["move"]), res])
        cols.append([None, sa.CHEAP if r["sig"] == "BUY" else sa.RICH, None, None, None,
                     sa.MUTED if r["open"] else sa.CHEAP if r["right"] else sa.RICH])
    h = min(max(4.2, 1.9 + .42 * (len(tab) + 1)), 9)
    fig, gs = sa.canvas("SIGNAL LOG · AYAR", 1, 1, size=(14, h),
                        sub=f"Last {len(tab)} position changes (newest first) · move = Ayar price change until the next signal · {hit}")
    sa.draw_table(fig.add_subplot(gs[0, 0]), hdr, tab, cx, cols, fs=11.5)
    return sa.save(fig, "03_signal_log.png")


# ─────────────────────────── SELL validation ───────────────────────────
def binom_sf(k, n, p0):
    return sum(comb(n, i) * p0 ** i * (1 - p0) ** (n - i) for i in range(k, n + 1))


def sell_stats(A):
    """Every SELL = position switch long -> cash (out-of-sample). 'Correct' = Ayar price lower afterwards."""
    W, df = A["W"], A["df"]
    pos, p, idx, e = W["pos"], df.p.values, df.index, W["e"]
    n = len(p)
    rng = range(max(e, 1), n)
    ev = [t for t in rng if pos[t] == 0 and pos[t - 1] == 1]
    buys = [t for t in rng if pos[t] == 1 and pos[t - 1] == 0]
    rows = []
    for t in ev:
        nb = next((b for b in buys if b > t), None)
        t2 = n - 1 if nb is None else nb
        r = dict(date=idx[t], open=nb is None, until=p[t2] / p[t] - 1)
        for h in (5, 10, 20):
            r[f"m{h}"] = p[t + h] / p[t] - 1 if t + h < n else np.nan
        rows.append(r)
    out = []
    for key, lab, h in (("m5", "5D", 5), ("m10", "10D", 10), ("m20", "20D", 20), ("until", "Until next BUY", None)):
        v = np.array([r[key] for r in rows if np.isfinite(r[key]) and not (key == "until" and r["open"])])
        if h:
            allv = p[e + h:] / p[e:-h] - 1
            base_dn, base_m = float((allv < 0).mean()), float(allv.mean())
        else:
            base_dn = base_m = np.nan
        k = int((v < 0).sum())
        out.append(dict(lab=lab, n=len(v), frac=k / len(v) if len(v) else np.nan, mean=float(v.mean()) if len(v) else np.nan,
                        med=float(np.median(v)) if len(v) else np.nan, base_dn=base_dn, base_m=base_m,
                        pval=binom_sf(k, len(v), base_dn) if len(v) and np.isfinite(base_dn) else np.nan))
    return rows, out


def fig_sell(A):
    rows, tab = sell_stats(A)
    if not rows:
        raise SystemExit("No SELL switches in the out-of-sample period")
    t10, tu = tab[1], tab[3]
    reliable = t10["n"] >= 10 and np.isfinite(t10["pval"]) and t10["pval"] < .10 and t10["mean"] < 0
    ver, vc = ("THIN DATA", sa.MUTED) if t10["n"] < 10 else (("RELIABLE", sa.CHEAP) if reliable else ("NOT RELIABLE", sa.RICH))
    fig, gs = sa.canvas("SELL SIGNAL VALIDATION · AYAR", 2, 2, size=(14, 8.2), ratios=[1.2, 1], hratios=[.34, 1.6], hspace=.3,
                        sub=f"{len(rows)} SELL switches out-of-sample · correct = Ayar price lower afterwards · compared with the base rate of ALL days")
    cards(fig.add_subplot(gs[0, :]), [
        ("SELL EVENTS", str(len(rows)), sa.FG, f"{tu['n']} closed · {len(rows) - tu['n']} open"),
        ("PRICE LOWER AFTER 10D", P(t10["frac"], "{:.0%}"), sa.CHEAP if t10["frac"] > t10["base_dn"] else sa.RICH, f"all days {P(t10['base_dn'], '{:.0%}')}"),
        ("AVG MOVE AFTER 10D", P(t10["mean"]), sa.CHEAP if t10["mean"] < 0 else sa.RICH, f"all days {P(t10['base_m'])}"),
        ("UNTIL NEXT BUY", P(tu["frac"], "{:.0%}"), sa.CHEAP if tu["frac"] >= .5 else sa.RICH, f"correct · avg move {P(tu['mean'])}"),
        ("SELL RELIABILITY", ver, vc, f"p = {P(t10['pval'], '{:.2f}')} vs base rate")])
    ax = fig.add_subplot(gs[1, 0])
    xs = np.arange(len(rows))
    vals = np.array([r["until"] for r in rows])
    for i, r in enumerate(rows):
        ax.bar(i, r["until"], color=sa.CHEAP if r["until"] < 0 else sa.RICH, alpha=.45 if r["open"] else .95, linewidth=0)
    ax.axhline(0, color=sa.FG, lw=.8, alpha=.6)
    ax.set_xticks(xs)
    ax.set_xticklabels([to_jalali_str(r["date"])[2:] for r in rows], rotation=60, ha="right", fontsize=8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0%}"))
    ax.set_title("Ayar price move after each SELL until the next BUY  (green = price fell = correct · pale = still open)", fontsize=10.5)
    ax = fig.add_subplot(gs[1, 1])
    hdr = ["Horizon", "N", "Price fell", "Avg move", "Median", "All days fell", "p-value"]
    cx = [.11, .24, .37, .51, .65, .79, .94]
    body, cols = [], []
    for t in tab:
        body.append([t["lab"], str(t["n"]), P(t["frac"], "{:.0%}"), P(t["mean"]), P(t["med"]), P(t["base_dn"], "{:.0%}"), P(t["pval"], "{:.2f}")])
        cols.append([None, None, None if not np.isfinite(t["base_dn"]) else (sa.CHEAP if t["frac"] > t["base_dn"] else sa.RICH),
                     sa.CHEAP if t["mean"] < 0 else sa.RICH, sa.CHEAP if t["med"] < 0 else sa.RICH, None,
                     sa.CHEAP if np.isfinite(t["pval"]) and t["pval"] < .1 else None])
    sa.draw_table(ax, hdr, body, cx, cols, fs=10)
    return sa.save(fig, "04_sell_validation.png")


# ─────────────────────────── main ───────────────────────────
def run(args):
    sa.set_style()
    data = refresh(load_cache(), args.cache_only)
    if data.empty:
        raise SystemExit("No data: oxtapus fetch failed and data/gold_trade_value.csv is empty")
    v, p, est = load_series(data)
    A = analyze(v, p)
    last = A["df"].index[-1]
    sa.set_footer(f"{sa.BRAND_NAME} · Ayar Trading-Value Signal · TSETMC via oxtapus · data to {to_jalali_str(last)}"
                  f"{' · value≈price×volume' if est else ''} · {dt.date.today().isoformat()}")
    W = A["W"]
    print(f"signal={'BUY' if A['sig'] == 1 else 'SELL' if A['sig'] == -1 else 'HOLD'} pos={A['pos']:.0f} act={A['act']} "
          f"Z={A['zl']:+.2f} price/MA60={A['pdist']:+.1%} t={A['tcur']:+.2f} N={A['ncur']} verdict={W['verdict']} "
          f"OOS sharpe={W['strat']['sharpe']:+.2f} vs bh={W['bh']['sharpe']:+.2f}")
    if args.sell_only:
        rows_, tab_ = sell_stats(A)
        for t in tab_:
            print(f"SELL {t['lab']}: N={t['n']} price fell {t['frac']:.0%} (all days {t['base_dn']:.0%}) avg move {t['mean']:+.1%} median {t['med']:+.1%} p={t['pval']:.2f}")
        paths = [fig_sell(A)]
    else:
        paths = [fig_dashboard(A, est), fig_evidence(A)]
        rows = signal_log(A)
        if rows:
            paths.append(fig_log(A, rows))
        if sell_stats(A)[0]:
            paths.append(fig_sell(A))
    print("figures:", [str(x) for x in paths])
    token, chat = os.getenv("BOT_TOKEN"), os.getenv("CHAT_ID")
    if args.no_send or not (token and chat):
        print("Telegram skipped")
        return
    sa.tg_album(token, chat, paths, f"{sa.BRAND_NAME} · Ayar Trading-Value Signal · {to_jalali_str(last)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-send", action="store_true")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--sell-only", action="store_true", help="only the SELL-signal validation image")
    args = ap.parse_args()
    try:
        run(args)
    except BaseException as e:
        traceback.print_exc()
        token, chat = os.getenv("BOT_TOKEN"), os.getenv("CHAT_ID")
        if token and chat and not args.no_send:
            try:
                sa.tg_text(token, chat, f"{sa.BRAND_NAME} Ayar agent failed: {type(e).__name__}: {str(e)[:300]}")
            except Exception:
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
