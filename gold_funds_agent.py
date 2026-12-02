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


def fetch(ox, symbols, start, end):
    frames = []
    for s in symbols:
        try:
            df = pd.DataFrame(ox.tsetmc.daily_prices([s], start=start, end=end).to_dicts())
            if df.empty:
                continue
            if "symbol" not in df:
                df["symbol"] = s
            frames.append(normalize(df))
        except Exception as e:
            print(f"  {s}: {type(e).__name__}: {str(e)[:120]}")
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
    return sa.save(fig, "01_dashboard.png")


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
    return sa.save(fig, "02_ranking.png")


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
    return sa.save(fig, "03_market_share.png")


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
    return sa.save(fig, "04_heatmap.png")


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
        paths.append(sa.save(fig, f"05_funds_{pg + 1}.png"))
    return paths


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
    paths = [fig_dashboard(V, jx, colors), fig_ranking(V, colors), fig_share(V, jym, colors), fig_heat(V, jym)]
    paths += fig_funds(V, jx, colors)
    print("figures:", [str(p) for p in paths])
    token, chat = os.getenv("BOT_TOKEN"), os.getenv("CHAT_ID")
    if args.no_send or not (token and chat):
        print("Telegram skipped")
        return
    sa.tg_album(token, chat, paths, f"{sa.BRAND_NAME} · Gold Funds Trading Value · {to_jalali_str(last)}")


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
