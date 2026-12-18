#!/usr/bin/env python3
"""
SA Invest — Pressure Agent (Ayar Gold Fund)
Reconstructed Buying/Selling-Pressure indicator + confirmations + historical backtest.
Data: oxtapus (TSETMC). Output: 2 professional images -> Telegram (BOT_TOKEN / CHAT_ID).
NOTE: independent approximation of an unknown proprietary indicator.
Run `python sa_invest_pressure_agent.py --demo` to test offline with synthetic data.
"""
import os
import sys
import datetime as dt

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch
import requests

# ─────────────────────────────── CONFIG ────────────────────────────────────
SYMBOL      = "عیار"
START_DATE  = os.getenv("START_DATE", "1398/01/01")   # Jalali; oxtapus accepts it
LENGTH1     = 40          # pressure window
LENGTH2     = 10          # signal-line EMA
BULL_TH     = (20.0, 40.0, 60.0)
BEAR_TH     = (-20.0, -40.0, -60.0)
REARM       = 5.0         # hysteresis to re-arm a level
WAIT        = 3           # bars a crossing stays valid while waiting for confirmations
EMA_LEN     = 50          # trend confirmation
VOL_LEN     = 20          # relative-volume confirmation
VOL_MULT    = 1.0
MIN_CONF    = 3           # confirmations required (out of 4)
COST_RT     = float(os.getenv("COST_RT", "0.005"))   # round-trip cost (fees+slippage) assumption
OUT_DIR     = "out"
LOGO_PATH   = os.getenv("LOGO_PATH", "assets/logo.png")  # optional; fallback = drawn badge

BG, PANEL, GRID, TEXT, MUTED = "#0B1220", "#101B30", "#22304B", "#E6EDF7", "#8EA0BF"
GOLD, BULL, BEAR, ORANGE = "#D4AF37", "#00C878", "#FF3B4E", "#FFA533"
SIGS = ["bull1", "bull2", "bull3", "bear1", "bear2", "bear3"]


# ─────────────────────────────── DATA ──────────────────────────────────────
def synthetic(n=1400, seed=7):
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0012, 0.012, n) + 0.004 * np.sin(np.arange(n) / 45)
    c = 1000 * np.exp(np.cumsum(ret))
    o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.003, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.004, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.004, n)))
    v = rng.lognormal(12, 0.5, n) * (1 + 0.5 * np.abs(ret) / 0.012)
    idx = pd.bdate_range("2019-10-01", periods=n)
    return pd.DataFrame({"o": o, "h": h, "l": l, "c": c, "v": v}, index=idx)


def _norm(txt):
    return str(txt).replace("ي", "ی").replace("ك", "ک").replace("\u200c", "").strip()


def _frame_to_ohlcv(raw):
    d = pd.DataFrame(raw.to_dict(as_series=False))
    d["trading_date"] = pd.to_datetime(d["trading_date"])
    # last traded price is the true 'close' for CLV; fall back to TSETMC closing price
    c = d["last_price"].where(d["last_price"] > 0, d["close_price"])
    out = pd.DataFrame({
        "o": d["open_price"].where(d["open_price"] > 0),
        "h": d["high_price"], "l": d["low_price"], "c": c,
        "v": d["trade_volume"].astype(float),
    })
    out.index = d["trading_date"]
    out = out[(out["v"] > 0) & (out["c"] > 0) & (out["h"] > 0) & (out["l"] > 0)]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    out["o"] = out["o"].fillna(out["c"].shift(1)).fillna(out["c"])
    return out


def load_data():
    if "--demo" in sys.argv:
        return synthetic()
    from oxtapus import Client, Settings
    kw = dict(connect_timeout=20, read_timeout=90, retry_max_attempts=6, retry_base_delay=1.0,
              retry_max_delay=20, retry_total_delay_budget=150, requests_per_second=1, concurrency=1,
              progress=False)
    if os.getenv("PROXY_URL"):                      # optional: route through an Iranian proxy
        kw["proxy"] = os.getenv("PROXY_URL")
    with Client(Settings(**kw)) as client:
        ident = os.getenv("INSTRUMENT_CODE") or SYMBOL   # numeric TSETMC code bypasses symbol search
        res = client.market.fetch_daily_prices([ident], start=START_DATE)
        if not res.data.is_empty():
            return _frame_to_ohlcv(res.data)
        for f in res.failures:                       # show the real reason in the Actions log
            print(f"[oxtapus failure] item={f.item} type={f.error_type} retries={f.retry_count} msg={f.message}")
        # Fallback: symbol may be ambiguous -> try every exact search match, keep the most active one
        found = client.instruments.search(SYMBOL).data
        print("[search result]", found.select([c for c in ("symbol", "instrument_name", "tsetmc_instrument_code")
                                               if c in found.columns]).head(10))
        cand = found.filter(pl_col_norm(found) == _norm(SYMBOL)) if not found.is_empty() else found
        if cand.is_empty():
            cand = found.head(5)
        best = None
        for code in cand["tsetmc_instrument_code"].to_list():
            r = client.market.fetch_daily_prices([str(code)], start=START_DATE)
            if r.data.is_empty():
                continue
            df = _frame_to_ohlcv(r.data)
            key = (df.index[-1], len(df))
            if best is None or key > best[0]:
                best = (key, df, code)
        if best is None:
            raise RuntimeError("Could not fetch Ayar data; see [oxtapus failure] lines above")
        print(f"[using instrument code] {best[2]}")
        return best[1]


def pl_col_norm(frame):
    import polars as pl
    return frame["symbol"].map_elements(_norm, return_dtype=pl.String)


# ───────────────────────── INDICATOR + CONFIRMATIONS ───────────────────────
def compute(d):
    rng = d.h - d.l
    clv = ((2 * d.c - d.h - d.l) / rng).where(rng > 0, 0.0)
    dv = d.v * clv
    sum_dv, sum_v = dv.rolling(LENGTH1).sum(), d.v.rolling(LENGTH1).sum()
    p = (100 * sum_dv / sum_v).where(sum_v > 0).clip(-100, 100).ffill()
    ps = p.ewm(span=LENGTH2, adjust=False).mean()
    ema = d.c.ewm(span=EMA_LEN, adjust=False).mean()
    vol_ok = d.v > d.v.rolling(VOL_LEN).mean() * VOL_MULT
    mom_up = (ps > 0) & (ps > ps.shift(1))
    mom_dn = (ps < 0) & (ps < ps.shift(1))
    conf_bull = ((d.c > ema).astype(int) + mom_up.astype(int) + vol_ok.astype(int)
                 + (d.c > d.o).astype(int))
    conf_bear = ((d.c < ema).astype(int) + mom_dn.astype(int) + vol_ok.astype(int)
                 + (d.c < d.o).astype(int))
    return d.assign(clv=clv, p=p, ps=ps, ema=ema, conf_bull=conf_bull, conf_bear=conf_bear)


def level_signal(p, th, bullish, ok):
    """Independent trigger per level: crossing + confirmation window + re-arm hysteresis."""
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
        back = p[i] < th - REARM if bullish else p[i] > th + REARM
        if back:
            armed = True
        out[i] = fire
    return out


def signals(d):
    p = d.p.values
    ok_b = (d.conf_bull.values >= MIN_CONF) & (np.arange(len(d)) >= LENGTH1)
    ok_s = (d.conf_bear.values >= MIN_CONF) & (np.arange(len(d)) >= LENGTH1)
    S = {}
    for k, th in enumerate(BULL_TH, 1):
        S[f"bull{k}"] = level_signal(p, th, True, ok_b)
    for k, th in enumerate(BEAR_TH, 1):
        S[f"bear{k}"] = level_signal(p, th, False, ok_s)
    return S


# ─────────────────────────────── BACKTEST ──────────────────────────────────
def backtest(d, S):
    """Long-only (no shorting). Signal at close t -> fill at next open. Exit on any bear signal."""
    o, c, n = d.o.values, d.c.values, len(d)
    buy = S["bull1"] | S["bull2"] | S["bull3"]
    sell = S["bear1"] | S["bear2"] | S["bear3"]
    half = COST_RT / 2
    r, pos, trades = np.zeros(n), np.zeros(n, dtype=bool), []
    inpos, ei = False, None
    for t in range(1, n):
        if buy[t - 1] and not inpos:
            inpos, ei = True, t
            r[t] = (1 + (c[t] / o[t] - 1)) * (1 - half) - 1
            pos[t] = True
        elif sell[t - 1] and inpos:
            r[t] = (1 + (o[t] / c[t - 1] - 1)) * (1 - half) - 1
            trades.append((ei, t, (o[t] / o[ei]) * (1 - COST_RT) - 1, False))
            inpos = False
        elif inpos:
            r[t] = c[t] / c[t - 1] - 1
            pos[t] = True
    if inpos:
        trades.append((ei, n - 1, (c[-1] / o[ei]) * (1 - COST_RT) - 1, True))
    start = int(np.argmax(~np.isnan(d.p.values))) + 1
    bh = np.zeros(n)
    bh[1:] = c[1:] / c[:-1] - 1
    return dict(r=r, bh=bh, pos=pos, trades=trades, start=start, in_pos=inpos, entry_i=ei)


def perf(r, idx):
    eq = np.cumprod(1 + r)
    years = max((idx[-1] - idx[0]).days / 365.25, 1e-9)
    ann = len(r) / years
    dd = eq / np.maximum.accumulate(eq) - 1
    sd = r.std(ddof=1)
    return dict(total=eq[-1] - 1, cagr=eq[-1] ** (1 / years) - 1, vol=sd * np.sqrt(ann),
                sharpe=(r.mean() / sd * np.sqrt(ann)) if sd > 0 else np.nan,
                maxdd=dd.min(), eq=eq, dd=dd)


def trade_stats(trades):
    if not trades:
        return dict(n=0, win=np.nan, pf=np.nan, avg=np.nan, hold=np.nan)
    rets = np.array([t[2] for t in trades])
    gain, loss = rets[rets > 0].sum(), -rets[rets < 0].sum()
    return dict(n=len(rets), win=(rets > 0).mean(), pf=(gain / loss) if loss > 0 else np.inf,
                avg=rets.mean(), hold=np.mean([t[1] - t[0] for t in trades]))


def signal_quality(d, S):
    o, c, n = d.o.values, d.c.values, len(d)
    rows = []
    for name in SIGS:
        idx, sgn = np.where(S[name])[0], (1 if name.startswith("bull") else -1)
        res = {}
        for h in (5, 10, 20):
            rr = [sgn * (c[t + h] / o[t + 1] - 1) for t in idx if t + h <= n - 1]
            res[h] = (np.mean(rr), np.mean(np.array(rr) > 0)) if rr else (np.nan, np.nan)
        lab = f"{'BUY' if sgn == 1 else 'SELL'} L{name[-1]}"
        fm = lambda v: "-" if np.isnan(v) else f"{v*100:+.2f}%"
        rows.append([lab, str(len(idx)), fm(res[5][0]), fm(res[10][0]), fm(res[20][0]),
                     f"{res[10][1]*100:.0f}%" if idx.size else "-"])
    return rows


# ─────────────────────────────── VISUALS ───────────────────────────────────
def setup_style():
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": PANEL, "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": TEXT, "grid.color": GRID, "grid.alpha": 0.6, "grid.linewidth": 0.6,
        "font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
    })


def header(fig, title, subtitle):
    ax = fig.add_axes([0.03, 0.905, 0.19, 0.075])
    ax.axis("off")
    if os.path.exists(LOGO_PATH):
        ax.imshow(plt.imread(LOGO_PATH))
    else:
        ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.add_patch(FancyBboxPatch((0.0, 0.1), 0.26, 0.8, boxstyle="round,pad=0.0,rounding_size=0.12",
                                    fc=GOLD, ec="none"))
        ax.text(0.13, 0.5, "SA", ha="center", va="center", fontsize=19, fontweight="bold", color=BG)
        ax.text(0.31, 0.5, "SA Invest", ha="left", va="center", fontsize=19, fontweight="bold", color=TEXT)
    fig.text(0.97, 0.955, title, ha="right", va="center", fontsize=17, fontweight="bold")
    fig.text(0.97, 0.925, subtitle, ha="right", va="center", fontsize=10, color=MUTED)
    fig.add_artist(plt.Line2D([0.03, 0.97], [0.895, 0.895], color=GOLD, lw=1.2))
    fig.text(0.5, 0.5, "SA Invest", ha="center", va="center", fontsize=110, rotation=22,
             color=TEXT, alpha=0.035, fontweight="bold", zorder=0)


def footer(fig, last_date):
    fig.text(0.03, 0.012, f"SA Invest  |  Ayar Gold Fund  |  Source: TSETMC via oxtapus  |  "
             f"Data to {last_date:%Y-%m-%d}", fontsize=8.5, color=MUTED)
    fig.text(0.97, 0.012, "Reconstructed approximation. Not investment advice.", fontsize=8.5,
             color=MUTED, ha="right")


def strength_color(p):
    if np.isnan(p):
        return "#00000000"
    if p >= BULL_TH[2]: return BULL
    if p >= BULL_TH[1]: return BULL + "BF"
    if p >= BULL_TH[0]: return BULL + "80"
    if p <= BEAR_TH[2]: return BEAR
    if p <= BEAR_TH[1]: return BEAR + "BF"
    if p <= BEAR_TH[0]: return BEAR + "80"
    return "#8EA0BF55"


def chip(fig, x, label, value, color=TEXT):
    fig.text(x, 0.862, label, fontsize=8.5, color=MUTED, ha="left")
    fig.text(x, 0.835, value, fontsize=12.5, fontweight="bold", color=color, ha="left",
             bbox=dict(boxstyle="round,pad=0.35", fc=PANEL, ec=GRID))


def chart_signals(d, S, bt, path, last_n=420):
    n = len(d)
    lo = max(0, n - last_n)
    x = d.iloc[lo:]
    fig = plt.figure(figsize=(13, 9.6))
    header(fig, "Buying / Selling Pressure — Signal Map", f"Ayar Gold Fund  |  Length1={LENGTH1}  Length2={LENGTH2}  "
           f"Confirmations ≥ {MIN_CONF}/4")
    # status chips
    pl = d.p.iloc[-1]
    zone = ("Strong Buying (L3)" if pl >= BULL_TH[2] else "Buying (L2)" if pl >= BULL_TH[1] else
            "Mild Buying (L1)" if pl >= BULL_TH[0] else "Strong Selling (L3)" if pl <= BEAR_TH[2] else
            "Selling (L2)" if pl <= BEAR_TH[1] else "Mild Selling (L1)" if pl <= BEAR_TH[0] else "Neutral")
    zc = BULL if pl >= BULL_TH[0] else BEAR if pl <= BEAR_TH[0] else TEXT
    last_i, last_name = -1, None
    for nm in SIGS:
        ii = np.where(S[nm])[0]
        if ii.size and ii[-1] > last_i:
            last_i, last_name = ii[-1], nm
    if last_name:
        conf = d.conf_bull.iloc[last_i] if last_name.startswith("bull") else d.conf_bear.iloc[last_i]
        sig_txt = (f"{'BUY' if last_name.startswith('bull') else 'SELL'} L{last_name[-1]}  "
                   f"{d.index[last_i]:%Y-%m-%d}  ({conf}/4)")
        sig_col = BULL if last_name.startswith("bull") else BEAR
    else:
        sig_txt, sig_col = "No signal yet", MUTED
    if bt["in_pos"]:
        pos_txt, pos_col = f"LONG since {d.index[bt['entry_i']]:%Y-%m-%d}", BULL
    else:
        pos_txt, pos_col = "FLAT", MUTED
    chip(fig, 0.03, "PRESSURE", f"{pl:+.1f}", zc)
    chip(fig, 0.17, "ZONE", zone, zc)
    chip(fig, 0.42, "LATEST SIGNAL", sig_txt, sig_col)
    chip(fig, 0.75, "STRATEGY STATE", pos_txt, pos_col)

    gs = fig.add_gridspec(2, 1, height_ratios=[3, 2], left=0.06, right=0.97, top=0.80, bottom=0.07, hspace=0.07)
    ax1, ax2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1], sharex=None)
    ax1.plot(x.index, x.c, color=TEXT, lw=1.5, label="Close")
    ax1.plot(x.index, x.ema, color=GOLD, lw=1.1, label=f"EMA {EMA_LEN}")
    ax1.fill_between(x.index, x.c, x.c.min() * 0.97, color=TEXT, alpha=0.04)
    style = {1: ("o", 38), 2: ("^", 90), 3: ("D", 120)}
    for nm in SIGS:
        ii = np.where(S[nm])[0]
        ii = ii[ii >= lo]
        if not ii.size:
            continue
        bull, lvl = nm.startswith("bull"), int(nm[-1])
        mk, sz = style[lvl]
        mk = ("v" if (not bull and lvl == 2) else mk)
        yy = d.l.values[ii] * 0.985 if bull else d.h.values[ii] * 1.015
        ax1.scatter(d.index[ii], yy, marker=mk, s=sz, color=BULL if bull else BEAR, zorder=5,
                    edgecolors=BG, linewidths=0.6)
        for t, y in zip(ii, yy):
            ax1.annotate(str(lvl), (d.index[t], y), textcoords="offset points",
                         xytext=(0, -11 if bull else 9), ha="center", fontsize=7.5, color=MUTED)
    ax1.set_ylabel("Price (IRR)")
    ax1.grid(True); ax1.legend(loc="upper left", frameon=False, fontsize=9)
    plt.setp(ax1.get_xticklabels(), visible=False)

    ax2.bar(x.index, x.p, width=1.0, color=[strength_color(v) for v in x.p], zorder=2)
    ax2.plot(x.index, x.ps, color=ORANGE, lw=1.6, label=f"Signal (EMA {LENGTH2})", zorder=3)
    for th in BULL_TH:
        ax2.axhline(th, color=BULL, lw=0.8, ls="--", alpha=0.55)
    for th in BEAR_TH:
        ax2.axhline(th, color=BEAR, lw=0.8, ls="--", alpha=0.55)
    ax2.axhline(0, color=MUTED, lw=0.8)
    for nm in SIGS:
        ii = np.where(S[nm])[0]
        ii = ii[ii >= lo]
        if ii.size:
            bull, lvl = nm.startswith("bull"), int(nm[-1])
            mk, sz = style[lvl]
            ax2.scatter(d.index[ii], d.p.values[ii], marker=("v" if (not bull and lvl == 2) else mk),
                        s=sz * 0.8, color=BULL if bull else BEAR, zorder=6, edgecolors=BG, linewidths=0.6)
    ax2.set_ylim(-100, 100)
    ax2.set_ylabel("Pressure")
    ax2.grid(True); ax2.legend(loc="lower left", frameon=False, fontsize=9)
    ax2.set_xlim(x.index[0], x.index[-1] + pd.Timedelta(days=6))
    ax1.set_xlim(ax2.get_xlim())
    footer(fig, d.index[-1])
    fig.savefig(path, dpi=190, facecolor=BG)
    plt.close(fig)


def draw_table(ax, rows, cols, title, widths=None):
    ax.axis("off")
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=GOLD, pad=8)
    t = ax.table(cellText=rows, colLabels=cols, loc="upper center", cellLoc="center", colWidths=widths)
    t.auto_set_font_size(False); t.set_fontsize(9.5); t.scale(1, 1.75)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_facecolor("#16253F" if r == 0 else PANEL)
        cell.set_text_props(color=GOLD if r == 0 else TEXT, fontweight="bold" if (r == 0 or c == 0) else "normal")
        if r > 0 and c > 0:
            txt = cell.get_text().get_text()
            if txt.startswith("+"): cell.set_text_props(color=BULL)
            elif txt.startswith("-") and len(txt) > 1: cell.set_text_props(color=BEAR)


def chart_backtest(d, S, bt, path):
    s = bt["start"]
    idx = d.index[s:]
    strat, bh = perf(bt["r"][s:], idx), perf(bt["bh"][s:], idx)
    ts = trade_stats(bt["trades"])
    fig = plt.figure(figsize=(13, 10.2))
    header(fig, "Historical Backtest", f"Ayar Gold Fund  |  {idx[0]:%Y-%m-%d} to {idx[-1]:%Y-%m-%d}  |  "
           f"Long-only, next-open fills, cost {COST_RT*100:.2f}% round-trip")
    gs = fig.add_gridspec(3, 2, height_ratios=[3.2, 1.1, 2.6], left=0.06, right=0.97, top=0.865, bottom=0.06,
                          hspace=0.42, wspace=0.12)
    ax1, ax2 = fig.add_subplot(gs[0, :]), fig.add_subplot(gs[1, :], sharex=None)
    ax1.plot(idx, strat["eq"], color=GOLD, lw=2, label="SA Invest Pressure Strategy")
    ax1.plot(idx, bh["eq"], color=MUTED, lw=1.3, label="Buy & Hold")
    pos = bt["pos"][s:]
    ax1.fill_between(idx, ax1.get_ylim()[0] if False else min(strat["eq"].min(), bh["eq"].min()) * 0.98,
                     strat["eq"], where=pos, color=BULL, alpha=0.10, step="post")
    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    ax1.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax1.set_ylabel("Growth of 1 (log)")
    ax1.grid(True); ax1.legend(loc="upper left", frameon=False, fontsize=10)
    ax2.fill_between(idx, strat["dd"] * 100, 0, color=BEAR, alpha=0.45, label="Strategy")
    ax2.plot(idx, bh["dd"] * 100, color=MUTED, lw=1, label="Buy & Hold")
    ax2.set_ylabel("Drawdown %"); ax2.grid(True); ax2.legend(loc="lower left", frameon=False, fontsize=9)
    ax2.set_xlim(idx[0], idx[-1]); ax1.set_xlim(idx[0], idx[-1])
    plt.setp(ax1.get_xticklabels(), visible=False)

    f = lambda v, p=True: "n/a" if (v is None or np.isnan(v)) else (f"{v*100:+.1f}%" if p else f"{v:.2f}")
    exposure = pos.mean()
    rows = [["Total return", f(strat["total"]), f(bh["total"])],
            ["CAGR", f(strat["cagr"]), f(bh["cagr"])],
            ["Volatility (ann.)", f(strat["vol"]).lstrip("+"), f(bh["vol"]).lstrip("+")],
            ["Sharpe (rf = 0)", f(strat["sharpe"], False), f(bh["sharpe"], False)],
            ["Max drawdown", f(strat["maxdd"]), f(bh["maxdd"])],
            ["Time in market", f"{exposure*100:.0f}%", "100%"],
            ["Trades / win rate", f"{ts['n']} / {ts['win']*100:.0f}%" if ts["n"] else "0 / n/a", "-"],
            ["Profit factor | avg trade", ((f"{ts['pf']:.2f}" if np.isfinite(ts["pf"]) else "n/a") + f" | {ts['avg']*100:+.1f}%" if ts["n"] else "n/a"), "-"]]
    draw_table(fig.add_subplot(gs[2, 0]), rows, ["Metric", "Strategy", "Buy & Hold"], "Performance",
               widths=[0.44, 0.28, 0.28])
    draw_table(fig.add_subplot(gs[2, 1]), signal_quality(d, S),
               ["Signal", "N", "Avg 5d", "Avg 10d", "Avg 20d", "Hit 10d"],
               "Signal quality (direction-adjusted, from next open)", widths=[0.2, 0.1, 0.17, 0.17, 0.17, 0.19])
    footer(fig, d.index[-1])
    fig.savefig(path, dpi=190, facecolor=BG)
    plt.close(fig)


# ─────────────────────────────── TELEGRAM ──────────────────────────────────
def send_photo(path):
    token, chat = os.getenv("BOT_TOKEN"), os.getenv("CHAT_ID")
    if not token or not chat:
        print(f"[skip telegram] BOT_TOKEN/CHAT_ID not set -> {path}")
        return
    with open(path, "rb") as fh:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendPhoto", data={"chat_id": chat},
                          files={"photo": fh}, timeout=90)
    r.raise_for_status()


def main():
    setup_style()
    os.makedirs(OUT_DIR, exist_ok=True)
    d = compute(load_data())
    if len(d) < LENGTH1 + 60:
        raise RuntimeError(f"Not enough history: {len(d)} bars")
    S = signals(d)
    bt = backtest(d, S)
    p1, p2 = f"{OUT_DIR}/sa_invest_signals.png", f"{OUT_DIR}/sa_invest_backtest.png"
    chart_signals(d, S, bt, p1)
    chart_backtest(d, S, bt, p2)
    send_photo(p1)
    send_photo(p2)
    print("done:", {k: int(v.sum()) for k, v in S.items()}, "trades:", len(bt["trades"]))


if __name__ == "__main__":
    main()
