#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SA Invest · Gold Funds Trading-Value Monitor
  oxtapus (TSETMC) -> daily trading value of every gold fund -> branded charts -> Telegram

  data/gold_funds.txt         optional: one symbol per line (overrides auto-discovery)
  data/gold_trade_value.csv   cache (symbol,date,value,volume,close,est) - committed back by the workflow
  python gold_funds_agent.py [--no-send] [--cache-only]
"""
import argparse
import datetime as dt
import os
import re
import sys
import traceback
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import jdatetime
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter, MultipleLocator

import sa_common as sa

DATA = Path("data")
CACHE = DATA / "gold_trade_value.csv"
FUNDS_FILE = DATA / "gold_funds.txt"
START_DEFAULT = "1399/10/01"
RIAL_TO_BT = 1e10          # rial -> billion toman
FALLBACK = ["عیار", "مثقال", "طلا", "زر", "کهربا", "گوهر", "آلتون", "نفیس", "جواهر", "زرفام", "ناب", "لوتوس"]
AYAR = "عیار"             # price reference for signal optimisation
HIST_N = 500              # sessions shown on the history chart
TEST_N = 250              # out-of-sample sessions
COST = 0.002              # per-switch trading cost
FMAX, SMAX = 25, 150      # MA search grid (fast 2..FMAX, slow ..SMAX)
VALUE_COLS = ("trade_value", "value", "trading_value", "total_trade_value", "transaction_value")


def norm(s):
    return (str(s).replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ").replace("\u200f", "").strip())


def jtoday():
    return jdatetime.date.fromgregorian(date=dt.date.today()).strftime("%Y/%m/%d")


def to_jalali_str(ts):
    return jdatetime.date.fromgregorian(date=pd.Timestamp(ts).date()).strftime("%Y/%m/%d")


def fmt_bt(v):
    return f"{v / 1000:.1f}T" if v >= 1000 else f"{v:,.0f}B"


# ─────────────────────────── data ───────────────────────────
def parse_dates(s):
    s = s.dropna() if False else s
    sample = s.dropna().iloc[0]
    if isinstance(sample, str):
        if re.match(r"^1[34]\d\d[/-]\d", sample):
            def j(x):
                y, m, d = [int(p) for p in re.split(r"[/-]", str(x))[:3]]
                return pd.Timestamp(jdatetime.date(y, m, d).togregorian())
            return s.map(j)
    elif pd.api.types.is_integer_dtype(s) and 13000101 <= int(sample) <= 15001231:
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
        return []
    if mw.empty:
        return []
    print("market_watch columns:", list(mw.columns))
    sym_col = "symbol" if "symbol" in mw else mw.columns[0]
    txt = [c for c in mw.columns if not pd.api.types.is_numeric_dtype(mw[c]) and not pd.api.types.is_bool_dtype(mw[c])]
    hit = pd.Series(False, index=mw.index)
    for c in txt:
        hit |= mw[c].astype(str).map(norm).str.contains("طلا|gold", case=False, regex=True)
    return sorted({norm(s) for s in mw.loc[hit, sym_col]})


def variants(sym):
    v = [sym]
    if " " in sym:
        v += [sym.replace(" ", ""), sym.replace(" ", "\u200c")]
    return v


def fetch(ox, symbols, start, end):
    frames = []
    for s in symbols:
        err = None
        for name in variants(s):
            try:
                df = pd.DataFrame(ox.tsetmc.daily_prices([name], start=start, end=end).to_dicts())
                if df.empty:
                    continue
                df["symbol"] = s
                frames.append(normalize(df))
                err = None
                break
            except Exception as e:
                err = e
        if err is not None:
            print(f"  {s}: {type(err).__name__}: {str(err)[:120]}")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=load_cache().columns)


def refresh(cache, cache_only):
    if cache_only:
        return cache
    try:
        import oxtapus as ox
    except Exception as e:
        print(f"oxtapus unavailable ({e}); using cache")
        return cache
    if FUNDS_FILE.exists():
        funds = [norm(x) for x in FUNDS_FILE.read_text(encoding="utf-8").splitlines() if x.strip()]
    else:
        funds = discover_funds(ox) or (sorted(cache.symbol.unique()) if len(cache) else FALLBACK)
    print("gold funds:", funds)
    start = (to_jalali_str(cache.date.max() - pd.Timedelta(days=10)) if len(cache) else START_DEFAULT)
    new = fetch(ox, funds, start, jtoday())
    print(f"fetched {len(new)} rows since {start}")
    if new.empty:
        return cache
    # symbols new to the cache need full history
    fresh = [s for s in funds if s not in set(cache.symbol)] if len(cache) else []
    if fresh:
        new = pd.concat([new, fetch(ox, fresh, START_DEFAULT, jtoday())], ignore_index=True)
    merged = pd.concat([cache, new], ignore_index=True).drop_duplicates(["symbol", "date"], keep="last")
    merged["date"] = pd.to_datetime(merged["date"])
    for c in ("value", "volume", "close"):
        merged[c] = pd.to_numeric(merged[c], errors="coerce")
    merged["est"] = merged["est"].astype(bool)
    merged = merged.sort_values(["symbol", "date"])
    DATA.mkdir(exist_ok=True)
    merged.to_csv(CACHE, index=False)
    return merged


# ─────────────────────────── analytics ───────────────────────────
def prepare(d):
    d = d.copy()
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d = d[d.value > 0].copy()
    V = d.pivot_table(index="date", columns="symbol", values="value", aggfunc="sum").sort_index() / RIAL_TO_BT
    V = V[V.sum(axis=1) > 0]
    J = pd.Series([jdatetime.date.fromgregorian(date=x.date()) for x in V.index], index=V.index)
    jx = np.array([j.year + (j.month - 1) / 12 + (j.day - 1) / 365 for j in J])
    jym = pd.Series([(j.year, j.month) for j in J], index=V.index)
    return V, jx, jym


def tfmt(ax, step=1):
    ax.xaxis.set_major_locator(MultipleLocator(step))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(round(x))}"))


def stats_of(s):
    s = s.fillna(0)
    return dict(last=s.iloc[-1], a5=s.tail(5).mean(), a20=s.tail(20).mean(), a60=s.tail(60).mean(), a250=s.tail(250).mean())


# ─────────────────────────── figures ───────────────────────────
def fig_dashboard(V, jx, colors):
    total = V.fillna(0).sum(axis=1)
    st = stats_of(total)
    pct = float((total.tail(250) <= total.iloc[-1]).mean())
    lt = np.log(total.rolling(5, min_periods=3).mean().replace(0, np.nan))
    z = ((lt - lt.rolling(120, min_periods=60).mean()) / lt.rolling(120, min_periods=60).std()).values
    fig, gs = sa.canvas("GOLD FUNDS · TRADING VALUE MONITOR", 2, 2, size=(14, 8.4), ratios=[1.9, 1], hratios=[.42, 1.6], hspace=.22,
                        sub=f"All gold ETFs combined · daily trading value in billion Toman · as of {V.index[-1].date()}")
    ax = fig.add_subplot(gs[0, :]); ax.axis("off"); ax.grid(False); ax.set_facecolor(sa.BG)
    cards = [("LAST DAY", fmt_bt(st["last"]), st["last"] / st["a20"] - 1, "vs 20D avg"),
             ("5D AVG", fmt_bt(st["a5"]), st["a5"] / st["a20"] - 1, "vs 20D avg"),
             ("20D AVG", fmt_bt(st["a20"]), st["a20"] / st["a60"] - 1, "vs 60D avg"),
             ("60D AVG", fmt_bt(st["a60"]), st["a60"] / st["a250"] - 1, "vs 1Y avg"),
             ("1Y PERCENTILE", f"{pct:.0%}", None, "of last day")]
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    w = .185
    for i, (lab_, val, ch, sub) in enumerate(cards):
        x0 = i * (w + .0187)
        ax.add_patch(plt.Rectangle((x0, 0.04), w, .92, fc=sa.PANEL, ec=sa.GRID, lw=1))
        ax.text(x0 + w / 2, .80, lab_, ha="center", va="center", color=sa.MUTED, fontsize=9.5, fontweight="bold")
        ax.text(x0 + w / 2, .47, val, ha="center", va="center", color=sa.FG, fontsize=22, fontweight="bold")
        if ch is not None:
            ax.text(x0 + w / 2, .15, f"{ch:+.0%} {sub}", ha="center", va="center",
                    color=sa.CHEAP if ch >= 0 else sa.RICH, fontsize=9.5)
    M = V.fillna(0).rolling(20, min_periods=5).mean()
    top = list(V.tail(60).fillna(0).mean().sort_values(ascending=False).index[:8])
    other = M.drop(columns=top).sum(axis=1) if len(M.columns) > len(top) else None
    arrs = [M[s].values for s in top] + ([other.values] if other is not None else [])
    labs = [sa.fa(x) for x in top] + (["Others"] if other is not None else [])
    cols = [colors[s] for s in top] + ([sa.MUTED] if other is not None else [])
    ax = fig.add_subplot(gs[1, 0])
    ax.stackplot(jx, *arrs, colors=cols, labels=labs, alpha=.9, linewidth=0)
    ax.plot(jx, total.rolling(20, min_periods=5).mean().values, color=sa.FG, lw=1.2)
    ax.set_title("Trading value by fund (20-day average)"); ax.set_ylabel("B Toman")
    ax.legend(loc="upper left", ncol=3, fontsize=8); tfmt(ax)
    ax = fig.add_subplot(gs[1, 1])
    ax.axhspan(-1, 1, color=sa.MUTED, alpha=.10)
    for v in (-2, 2): ax.axhline(v, color=sa.RICH, lw=.8, ls=":")
    for v in (-1, 1): ax.axhline(v, color=sa.AMBER, lw=.8, ls=":")
    ax.axhline(0, color=sa.FG, lw=.8, alpha=.6)
    ax.plot(jx, z, color=sa.BLUE, lw=1.4)
    ax.fill_between(jx, z, 1, where=z > 1, color=sa.BLUE, alpha=.5, interpolate=True)
    ax.fill_between(jx, z, -1, where=z < -1, color=sa.AMBER, alpha=.5, interpolate=True)
    zl = z[~np.isnan(z)][-1]
    ax.scatter([jx[-1]], [zl], s=46, color=sa.FG, zorder=5)
    ax.annotate(f"{zl:+.2f}", (jx[-1], zl), xytext=(-8, 10), textcoords="offset points", ha="right", color=sa.FG, fontweight="bold")
    ax.set_ylim(-3.5, 3.5); ax.set_title("Activity z-score (5D avg vs 120D)"); tfmt(ax)
    return sa.save(fig, "04_dashboard.png")


def fig_ranking(V, colors):
    total = V.fillna(0).sum(axis=1)
    T = stats_of(total)
    rows_data = []
    for s in V.columns:
        st = stats_of(V[s])
        rows_data.append((s, st))
    rows_data.sort(key=lambda x: -x[1]["a20"])
    hdr = ["Fund", "Last day", "5D avg", "20D avg", "60D avg", "1Y avg", "Share 20D", "20D vs 60D"]
    cx = [.07, .20, .31, .42, .53, .64, .76, .90]
    rows = [["TOTAL", fmt_bt(T["last"]), fmt_bt(T["a5"]), fmt_bt(T["a20"]), fmt_bt(T["a60"]), fmt_bt(T["a250"]), "100%",
             f"{T['a20'] / T['a60'] - 1:+.0%}"]]
    cols = [[sa.BLUE, None, None, None, None, None, None, sa.CHEAP if T["a20"] >= T["a60"] else sa.RICH]]
    for s, st in rows_data:
        ch = st["a20"] / st["a60"] - 1 if st["a60"] > 0 else np.nan
        rows.append([sa.fa(s), fmt_bt(st["last"]), fmt_bt(st["a5"]), fmt_bt(st["a20"]), fmt_bt(st["a60"]), fmt_bt(st["a250"]),
                     f"{st['a20'] / T['a20']:.1%}", "n/a" if np.isnan(ch) else f"{ch:+.0%}"])
        cols.append([colors[s], None, None, None, None, None, None, None if np.isnan(ch) else (sa.CHEAP if ch >= 0 else sa.RICH)])
    n = len(rows)
    h = min(max(5.0, 1.9 + .42 * (n + 1)), 13)
    fig, gs = sa.canvas("FUND RANKING · TRADING VALUE", 1, 1, size=(14, h),
                        sub="B = billion Toman · T = trillion Toman · sorted by 20-day average")
    ax = fig.add_subplot(gs[0, 0])
    sa.draw_table(ax, hdr, rows, cx, cols, fs=11.5 if n < 14 else 10, bold_rows=(0,))
    return sa.save(fig, "05_ranking.png")


def monthly(V, jym):
    g = V.fillna(0).groupby(jym.values).sum()
    g.index = [f"{y}/{m:02d}" for y, m in g.index]
    return g


def fig_share(V, jym, colors):
    M = monthly(V, jym).tail(24)
    top = list(M.sum().sort_values(ascending=False).index[:8])
    other = M.drop(columns=top).sum(axis=1) if len(M.columns) > len(top) else None
    parts = {s: M[s] for s in top}
    if other is not None:
        parts["Others"] = other
    P = pd.DataFrame(parts)
    S = P.div(P.sum(axis=1), axis=0) * 100
    fig, gs = sa.canvas("MARKET SHARE BY FUND", 1, 2, size=(14, 7.6), ratios=[1.7, 1],
                        sub="Share of monthly trading value (Jalali months, last 24) · total monthly value on the right")
    ax = fig.add_subplot(gs[0, 0])
    bottom = np.zeros(len(S))
    for s in S.columns:
        ax.bar(range(len(S)), S[s].values, bottom=bottom, color=colors.get(s, sa.MUTED), label=sa.fa(s), width=.82)
        bottom += S[s].values
    ax.set_xticks(range(0, len(S), 3)); ax.set_xticklabels(S.index[::3], rotation=0, fontsize=8.5)
    ax.set_ylim(0, 100); ax.set_ylabel("%"); ax.legend(ncol=3, fontsize=8, loc="lower left"); ax.grid(False)
    ax = fig.add_subplot(gs[0, 1])
    tot = P.sum(axis=1)
    ax.bar(range(len(tot)), tot.values, color=sa.BLUE, width=.8)
    ax.set_xticks(range(0, len(tot), 4)); ax.set_xticklabels(tot.index[::4], fontsize=8.5)
    ax.set_ylabel("B Toman"); ax.set_title("Monthly total")
    return sa.save(fig, "06_market_share.png")


def fig_heat(V, jym):
    M = monthly(V, jym).tail(18)
    order = M.sum().sort_values(ascending=False).index
    M = M[order].T
    n = len(M)
    fig, gs = sa.canvas("MONTHLY TRADING VALUE HEATMAP", 1, 1, size=(14, min(max(5.5, 2.0 + .4 * n), 12)),
                        sub="Rows: funds · Columns: Jalali months · colour on log scale · B = billion Toman, T = trillion", left=.08)
    ax = fig.add_subplot(gs[0, 0])
    L = np.log10(M.values + 1)
    ax.imshow(L, cmap="viridis", aspect="auto", norm=Normalize(0, max(L.max(), 1)))
    for i in range(n):
        for j in range(M.shape[1]):
            v = M.values[i, j]
            ax.text(j, i, fmt_bt(v) if v > 0 else "–", ha="center", va="center", fontsize=8,
                    color="white" if L[i, j] < L.max() * .6 else "black")
    ax.set_xticks(range(M.shape[1])); ax.set_xticklabels(M.columns, rotation=45, ha="right", fontsize=8.5)
    ax.set_yticks(range(n)); ax.set_yticklabels([sa.fa(x) for x in M.index], fontsize=10)
    ax.grid(False); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return sa.save(fig, "07_heatmap.png")


def fig_funds(V, jx, colors):
    order = list(V.fillna(0).tail(20).mean().sort_values(ascending=False).index)
    per = 12
    paths = []
    pages = -(-len(order) // per)
    for pg in range(pages):
        sub = order[pg * per:(pg + 1) * per]
        nr = -(-len(sub) // 4)
        fig, gs = sa.canvas("TRADING VALUE HISTORY · ALL GOLD FUNDS" + (f"  ({pg + 1}/{pages})" if pages > 1 else ""),
                            nr, 4, size=(14, max(5.2, 2.4 + 2.1 * nr)), hspace=.55, wspace=.28,
                            sub="Daily value (bars) and 20-day average (line) · B Toman · sorted by 20D average")
        for i, s in enumerate(sub):
            ax = fig.add_subplot(gs[i // 4, i % 4])
            y = V[s]
            ok = y.notna().values
            ax.bar(jx[ok], y.values[ok], width=.004, color=colors[s], alpha=.35)
            ma = y.fillna(0).rolling(20, min_periods=5).mean()
            ax.plot(jx[ok], ma.values[ok], color=colors[s], lw=1.8)
            st = stats_of(y)
            ax.set_title(f"{sa.fa(s)}  ·  {fmt_bt(st['a20'])}", fontsize=10.5, color=colors[s])
            ax.set_xlim(jx[ok].min() - .05, jx.max() + .05)
            tfmt(ax, 1 if jx.max() - jx.min() < 6 else 2)
            ax.tick_params(labelsize=8)
        paths.append(sa.save(fig, f"08_funds_{pg + 1}.png"))
    return paths


# ─────────────────────────── signal engine ───────────────────────────
def ma_arr(x, w):
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = np.full(len(x), np.nan)
    out[w - 1:] = (c[w:] - c[:-w]) / w
    return out


def perf(r, pos):
    if len(r) < 5:
        return dict(ret=np.nan, sharpe=np.nan, dd=np.nan, trades=0)
    eq = np.cumprod(1 + r)
    sd = r.std(ddof=1)
    return dict(ret=float(eq[-1] - 1), sharpe=float(r.mean() / sd * np.sqrt(250)) if sd > 0 else 0.0,
                dd=float((eq / np.maximum.accumulate(eq) - 1).min()),
                trades=int(((pos[1:] == 1) & (pos[:-1] == 0)).sum() + (pos[0] == 1)))


def optimize(total, price):
    """Pick the (mode, fast, slow) MA pair on trading value that best times Ayar's price (train), report out-of-sample."""
    df = pd.concat([total.rename("v"), price.rename("p")], axis=1).dropna()
    n = len(df)
    if n < SMAX + 150:
        return None
    v, p = df.v.values.astype(float), df.p.values.astype(float)
    r = np.r_[0.0, p[1:] / p[:-1] - 1]
    test_n = min(TEST_N, (n - SMAX) // 3)
    split = n - test_n
    mas = {w: ma_arr(v, w) for w in range(2, SMAX + 1)}
    fs, ss = list(range(2, FMAX + 1)), list(range(5, SMAX + 1))
    tr = {m: np.full((len(fs), len(ss)), np.nan) for m in (1, -1)}
    te = {m: np.full((len(fs), len(ss)), np.nan) for m in (1, -1)}
    best = None
    for m in (1, -1):
        for i, f in enumerate(fs):
            for j, sl in enumerate(ss):
                if sl <= f + 2:
                    continue
                d = mas[f] - mas[sl]
                sig = np.where(np.isnan(d), 0.0, (m * d > 0).astype(float))
                pos = np.r_[0.0, sig[:-1]]
                sr = pos * r - COST * np.abs(np.diff(np.r_[0.0, pos]))
                a, b = perf(sr[SMAX:split], pos[SMAX:split]), perf(sr[split:], pos[split:])
                te[m][i, j] = b["sharpe"]
                if a["trades"] >= 6:
                    tr[m][i, j] = a["sharpe"]
                    if best is None or a["sharpe"] > best["train"]["sharpe"]:
                        best = dict(mode=m, f=f, s=sl, train=a, test=b)
    if best is None:
        return None
    m, f, sl = best["mode"], best["f"], best["s"]
    d = mas[f] - mas[sl]
    sig = np.where(np.isnan(d), 0.0, (m * d > 0).astype(float))
    pos = np.r_[0.0, sig[:-1]]
    sr = pos * r - COST * np.abs(np.diff(np.r_[0.0, pos]))
    bh = perf(r[split:], np.ones(n - split))
    k = n - 1
    while k > 0 and sig[k - 1] == sig[-1]:
        k -= 1
    best.update(bh=bh, df=df, r=r, sr=sr, pos=pos, sig=sig, split=split, since=df.index[k], sessions=n - k,
                fast=mas[f], slow=mas[sl], grids=(tr[m], te[m]), fs=fs, ss=ss, long=bool(sig[-1]))
    return best


def ma_state(total):
    a, b, c = (total.rolling(w).mean().iloc[-1] for w in (5, 15, 60))
    if a > b > c:
        return "5 > 15 > 60", "EXPANDING", sa.CHEAP
    if a < b < c:
        return "5 < 15 < 60", "CONTRACTING", sa.RICH
    return "MIXED", "NEUTRAL", sa.AMBER


def cards(ax, items):
    ax.axis("off"); ax.grid(False); ax.set_facecolor(sa.BG); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    n = len(items)
    w = (1 - .0187 * (n - 1)) / n
    for i, (lab_, val, col, sub) in enumerate(items):
        x0 = i * (w + .0187)
        ax.add_patch(plt.Rectangle((x0, .04), w, .92, fc=sa.PANEL, ec=sa.GRID, lw=1))
        ax.text(x0 + w / 2, .80, lab_, ha="center", va="center", color=sa.MUTED, fontsize=9.5, fontweight="bold")
        ax.text(x0 + w / 2, .47, val, ha="center", va="center", color=col, fontsize=23, fontweight="bold")
        ax.text(x0 + w / 2, .15, sub, ha="center", va="center", color=sa.MUTED, fontsize=9.5)


def fig_signal(V, jx, O):
    total = V.fillna(0).sum(axis=1)
    jser = pd.Series(jx, index=V.index)
    s5, s15, s60 = (total.rolling(w).mean() for w in (5, 15, 60))
    st_a, st_b, st_c = ma_state(total)
    fig, gs = sa.canvas("GOLD FUNDS · TRADING VALUE SIGNAL", 2, 1, size=(14, 8.4), hratios=[.34, 1.7], hspace=.12,
                        sub=f"Total trading value of {len(V.columns)} gold funds (B Toman) · MA 5 / 15 / 60 and optimised pair · as of {to_jalali_str(V.index[-1])}")
    if O:
        buy = O["long"]
        mode = "Momentum" if O["mode"] == 1 else "Contrarian"
        items = [("SIGNAL", "BUY" if buy else "SELL", sa.CHEAP if buy else sa.RICH, "long Ayar" if buy else "exit to cash"),
                 ("SINCE", to_jalali_str(O["since"]), sa.FG, f"{O['sessions']} sessions"),
                 ("BEST MA PAIR", f"{O['f']} / {O['s']}", sa.BLUE, mode),
                 ("MA 5 / 15 / 60", st_b, st_c, st_a),
                 ("OUT-OF-SAMPLE SHARPE", f"{O['test']['sharpe']:+.2f}", sa.CHEAP if O["test"]["sharpe"] > O["bh"]["sharpe"] else sa.AMBER,
                  f"buy&hold {O['bh']['sharpe']:+.2f}")]
    else:
        items = [("SIGNAL", "N/A", sa.MUTED, "no Ayar price history"), ("MA 5 / 15 / 60", st_b, st_c, st_a)]
    cards(fig.add_subplot(gs[0, 0]), items)
    ax = fig.add_subplot(gs[1, 0])
    idx = V.index[-HIST_N:]
    x = jser.loc[idx].values
    ax.bar(x, total.loc[idx].values, width=.0028, color=sa.MUTED, alpha=.35)
    for ser, c, lbl in ((s5, sa.BLUE, "MA 5"), (s15, sa.AMBER, "MA 15"), (s60, "#c792ea", "MA 60")):
        ax.plot(x, ser.loc[idx].values, color=c, lw=1.7, label=lbl)
    if O:
        df = O["df"]
        fa_ = pd.Series(O["fast"], index=df.index).reindex(idx)
        sl_ = pd.Series(O["slow"], index=df.index).reindex(idx)
        ax.plot(x, fa_.values, color=sa.FG, lw=2.6, label=f"Best fast MA {O['f']}")
        ax.plot(x, sl_.values, color=sa.FG, lw=2.0, ls="--", label=f"Best slow MA {O['s']}")
        sg = pd.Series(O["sig"], index=df.index)
        ch = sg.diff().fillna(0)
        for d_ in ch.index[ch != 0]:
            if d_ in jser.index and d_ in idx:
                up = ch[d_] > 0
                ax.scatter([jser[d_]], [fa_.get(d_, np.nan)], marker="^" if up else "v", s=120,
                           color=sa.CHEAP if up else sa.RICH, edgecolor=sa.BG, zorder=6)
    ax.set_ylabel("B Toman"); ax.legend(loc="upper left", ncol=3, fontsize=9); tfmt(ax, 1 if HIST_N < 900 else 2)
    ax.set_xlim(x.min() - .02, x.max() + .02)
    lo_ = np.nanmin([s5.loc[idx].min(), s15.loc[idx].min(), s60.loc[idx].min()])
    ax.set_ylim(lo_ * .8, total.loc[idx].max() * 1.05)
    return sa.save(fig, "01_signal.png")


def fig_price_equity(V, jx, O):
    jser = pd.Series(jx, index=V.index)
    df = O["df"]
    x = jser.reindex(df.index).values
    st = SMAX
    fig, gs = sa.canvas("AYAR PRICE · SIGNAL BACKTEST", 2, 2, size=(14, 8.4), ratios=[2.2, 1], hspace=.28,
                        sub=f"Signal from trading value MA {O['f']}/{O['s']} ({'momentum' if O['mode'] == 1 else 'contrarian'}) applied to Ayar price · cost {COST:.1%} per switch")
    ax = fig.add_subplot(gs[0, 0])
    p = df.p.values
    ax.plot(x[st:], p[st:] / 1e3, color=sa.FG, lw=1.6)
    lo, hi = np.nanmin(p[st:] / 1e3), np.nanmax(p[st:] / 1e3)
    ax.fill_between(x[st:], lo, hi, where=O["pos"][st:] == 1, color=sa.CHEAP, alpha=.14, step="post")
    ax.axvline(x[O["split"]], color=sa.AMBER, ls=":", lw=1.2)
    ax.text(x[O["split"]], hi, " out-of-sample", color=sa.AMBER, fontsize=9, va="top")
    ax.set_ylabel("Ayar price (K IRR)"); ax.set_title("Ayar price · green = long"); tfmt(ax)
    ax = fig.add_subplot(gs[1, 0])
    eq = np.cumprod(1 + O["sr"][st:]) * 100
    bh = np.cumprod(1 + O["r"][st:]) * 100
    ax.plot(x[st:], eq, color=sa.CHEAP, lw=2, label="Signal strategy")
    ax.plot(x[st:], bh, color=sa.MUTED, lw=1.5, label="Buy & hold")
    ax.axvline(x[O["split"]], color=sa.AMBER, ls=":", lw=1.2)
    ax.set_yscale("log"); ax.set_ylabel("Equity (start = 100, log)"); ax.legend(loc="upper left"); tfmt(ax)
    ax = fig.add_subplot(gs[:, 1])
    a, b, h = O["train"], O["test"], O["bh"]
    hdr = ["", "Train", "Test (OOS)", "Buy&Hold OOS"]
    cx = [.12, .38, .62, .88]
    rows = [["Return", f"{a['ret']:+.0%}", f"{b['ret']:+.0%}", f"{h['ret']:+.0%}"],
            ["Sharpe", f"{a['sharpe']:+.2f}", f"{b['sharpe']:+.2f}", f"{h['sharpe']:+.2f}"],
            ["Max DD", f"{a['dd']:.0%}", f"{b['dd']:.0%}", f"{h['dd']:.0%}"],
            ["Entries", str(a["trades"]), str(b["trades"]), "–"]]
    cols = [[None] * 4, [None, None, sa.CHEAP if b["sharpe"] > h["sharpe"] else sa.AMBER, None], [None] * 4, [None] * 4]
    sa.draw_table(ax, hdr, rows, cx, cols, fs=11)
    ax.set_ylim(.45, 1)
    return sa.save(fig, "02_price_equity.png")


def fig_optimization(O):
    tr, te = O["grids"]
    fig, gs = sa.canvas("MA PAIR OPTIMISATION", 1, 2, size=(14, 7.2),
                        sub=f"Sharpe of Ayar timing by trading-value MA pair · {'momentum' if O['mode'] == 1 else 'contrarian'} rule · star = selected {O['f']}/{O['s']}")
    for k, (G, ttl) in enumerate(((tr, "Train sample (selection)"), (te, "Out-of-sample (validation)"))):
        ax = fig.add_subplot(gs[0, k])
        im = ax.imshow(np.clip(G, -2, 3), origin="lower", aspect="auto", cmap="RdYlGn", vmin=-2, vmax=3,
                       extent=[O["ss"][0] - .5, O["ss"][-1] + .5, O["fs"][0] - .5, O["fs"][-1] + .5])
        ax.scatter([O["s"]], [O["f"]], marker="*", s=260, color=sa.FG, edgecolor=sa.BG, zorder=5)
        ax.set_xlabel("Slow MA (sessions)"); ax.set_ylabel("Fast MA (sessions)"); ax.set_title(ttl); ax.grid(False)
        cb = fig.colorbar(im, ax=ax, fraction=.04, pad=.02); cb.ax.tick_params(colors=sa.MUTED, labelsize=8)
    return sa.save(fig, "03_optimization.png")


# ─────────────────────────── main ───────────────────────────
def run(args):
    sa.set_style()
    cache = load_cache()
    data = refresh(cache, args.cache_only)
    if data.empty:
        raise SystemExit("No gold-fund data: oxtapus fetch failed and data/gold_trade_value.csv is empty")
    V, jx, jym = prepare(data)
    order = list(V.fillna(0).tail(60).mean().sort_values(ascending=False).index)
    colors = {s: sa.PALETTE[i % len(sa.PALETTE)] for i, s in enumerate(order)}
    est = bool(data["est"].any()) if "est" in data else False
    last = V.index[-1]
    sa.set_footer(f"{sa.BRAND_NAME} · Gold Funds Monitor · TSETMC via oxtapus · {len(V.columns)} funds · data to "
                  f"{to_jalali_str(last)}{' · value≈price×volume' if est else ''} · {dt.date.today().isoformat()}")
    total = V.fillna(0).sum(axis=1)
    pr = data[data.symbol == norm(AYAR)].drop_duplicates("date").set_index("date")["close"].astype(float).sort_index()
    O = optimize(total, pr[pr > 0]) if len(pr) else None
    if O:
        print(f"best: mode={O['mode']} fast={O['f']} slow={O['s']} train={O['train']['sharpe']:.2f} test={O['test']['sharpe']:.2f} long={O['long']}")
    else:
        print("optimisation skipped (Ayar price history missing/short)")
    paths = [fig_signal(V, jx, O)]
    if O:
        paths += [fig_price_equity(V, jx, O), fig_optimization(O)]
    paths += [fig_dashboard(V, jx, colors), fig_ranking(V, colors)]
    if args.full:
        paths += [fig_share(V, jym, colors), fig_heat(V, jym)] + fig_funds(V, jx, colors)
    print("figures:", [str(p) for p in paths])
    token, chat = os.getenv("BOT_TOKEN"), os.getenv("CHAT_ID")
    if args.no_send or not (token and chat):
        print("Telegram skipped")
        return
    tag = "" if not O else (" · BUY" if O["long"] else " · SELL")
    sa.tg_album(token, chat, paths, f"{sa.BRAND_NAME} · Gold Funds Trading Value{tag} · {to_jalali_str(last)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-send", action="store_true")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--full", action="store_true", help="also send share, heatmap and per-fund history pages")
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
