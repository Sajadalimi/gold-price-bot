# -*- coding: utf-8 -*-
"""
Technical layer
  1) robust_indicator(): faithful Python port of Robust.mq5 (© Farid Helalat, v9.00)
       - fast/slow adaptive MAs (efficiency-ratio, 8 bars)  = buffers a7 / a8
       - TR average: 14 bars until 200 bars are available, then 200 bars  = x0()
       - bands a6 = max(a7,a8)+x0 , a9 = min(a7,a8)-x0
       - SuperTrend-like state machine: q0 = 61 (up-trend), 173 (down-trend)
  2) fetch_history(): daily OHLC via oxtapus (TSETMC), adjusted with previous_close_price
  3) tech_models(): advanced technical scores + technical equilibrium price from the Excel snapshot
"""
import re
from datetime import date, timedelta
import numpy as np
import pandas as pd
from scipy.stats import norm

UP, DOWN = 61, 173


# ----------------------------------------------------------------------------
# 1) Robust indicator  (chronological arrays: index 0 = oldest bar)
# ----------------------------------------------------------------------------
def robust_indicator(high, low, close):
    h, l, c = (np.asarray(x, float) for x in (high, low, close))
    n = len(c)
    nan = np.nan
    out = dict(state=0, bars_since_flip=None, stop=nan, band=nan, atr=nan, fast=nan, slow=nan,
               dist_atr=nan, pending_break=False, state_series=np.zeros(n, int), stop_series=np.full(n, nan),
               edge_series=np.full(n, nan))
    if n < 40:
        return out
    a7 = np.full(n, nan); a8 = np.full(n, nan)
    a7[7] = a8[7] = c[7]
    for i in range(8, n):                                    # adaptive MAs
        v = np.abs(np.diff(c[i - 8:i + 1])).sum()
        r = abs(c[i] - c[i - 8]) / v if v != 0 else 0.0
        k = r * 0.5333333333333333 + 0.1333333333333333
        a7[i] = c[i] * k * k + a7[i - 1] * (1 - k * k)
        k = r * 0.2 + 0.1333333333333333
        a8[i] = c[i] * k * k + a8[i - 1] * (1 - k * k)
    tr = np.full(n, nan)
    tr[1:] = np.maximum(h[1:], c[:-1]) - np.minimum(l[1:], c[:-1])
    a10 = np.full(n, nan); a11 = np.full(n, nan)
    for i in range(14, n):
        a10[i] = tr[i - 13:i + 1].mean()
    if n > 200:
        for i in range(200, n):
            a11[i] = tr[i - 199:i + 1].mean()

    def x0(i):
        if not np.isnan(a11[i]): return a11[i]
        if not np.isnan(a10[i]): return a10[i]
        return 0.0

    a6 = np.full(n, nan); a9 = np.full(n, nan)
    a0 = np.full(n, nan); a4 = np.full(n, nan); a2 = np.full(n, nan)
    for i in range(14, n):
        a6[i] = max(a7[i], a8[i]) + x0(i)
        a9[i] = min(a7[i], a8[i]) - x0(i)
    q0, flip_i = 0, None
    st = np.zeros(n, int)
    for i in range(14, n):
        j = i - 1
        hi, lo = max(a7[i], a8[i]), min(a7[i], a8[i])
        if q0 == UP:
            if c[j] < a4[j] - x0(j) * 0.1:                    # break of the lower stop -> down-trend
                a0[i] = a6[i]; a4[i] = lo; a2[i] = (hi + lo) / 2.0
                q0, flip_i = DOWN, i
            else:
                a0[i] = hi; a4[i] = max(a4[j], a9[i]); a2[i] = (lo + hi) / 2.0
        elif q0 == DOWN:
            if c[j] > a0[j] + x0(j) * 0.1:                    # break of the upper stop -> up-trend
                a0[i] = hi; a4[i] = a9[i]; a2[i] = (lo + hi) / 2.0
                q0, flip_i = UP, i
            else:
                a0[i] = min(a0[j], a6[i]); a4[i] = lo; a2[i] = (hi + a4[i]) / 2.0
        else:
            if (not np.isnan(a6[j])) and c[j] > a6[j] + x0(j) * 0.1:
                a0[i] = hi; a4[i] = a9[i]; a2[i] = (lo + hi) / 2.0
                q0, flip_i = UP, i
            elif (not np.isnan(a9[j])) and c[j] < a9[j] - x0(j) * 0.1:
                a0[i] = a6[i]; a4[i] = lo; a2[i] = (hi + a4[i]) / 2.0
                q0, flip_i = DOWN, i
        st[i] = q0
    last = n - 1
    stop = a4[last] if q0 == UP else a0[last]                 # the protective (red/tomato) line
    edge = a0[last] if q0 == UP else a4[last]                 # the adaptive-MA edge (blue) line
    if q0 == UP:
        pend = bool(c[last] < a4[last] - x0(last) * 0.1)
        dist = (c[last] - stop) / x0(last) if x0(last) else nan
    elif q0 == DOWN:
        pend = bool(c[last] > a0[last] + x0(last) * 0.1)
        dist = (stop - c[last]) / x0(last) if x0(last) else nan
    else:
        pend, dist = False, nan
    out.update(state=q0, bars_since_flip=None if flip_i is None else last - flip_i, stop=stop, band=edge,
               atr=x0(last), fast=a7[last], slow=a8[last], dist_atr=dist, pending_break=pend, state_series=st,
               stop_series=np.where(st == UP, a4, np.where(st == DOWN, a0, nan)),
               edge_series=np.where(st == UP, a0, np.where(st == DOWN, a4, nan)))
    return out


def to_weekly(df):
    g = df.set_index("date").resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return g.reset_index()


# ----------------------------------------------------------------------------
# 2) History (oxtapus / TSETMC)
# ----------------------------------------------------------------------------
def _norm(s):
    return re.sub(r"\s+", " ", str(s).replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ")).strip()


def _adjust(g):
    """Back-adjust OHLC for capital increases / dividends using previous_close_price."""
    g = g.sort_values("date").reset_index(drop=True)
    ratio = (g["prev"] / g["close"].shift(1)).fillna(1.0)
    ratio = ratio.where((ratio - 1).abs() > 0.002, 1.0).where(ratio > 0, 1.0)
    f = ratio[::-1].cumprod()[::-1].shift(-1).fillna(1.0)        # product of ratios of all LATER days
    for col in ("open", "high", "low", "close"):
        g[col] = g[col] * f
    return g


def fetch_history(symbols, days=1000, budget_sec=300, workers=4, probe="فولاد"):
    """Daily OHLC via oxtapus. Fails FAST: one probe symbol first; if it fails the reason is printed and
    the Robust confirmation falls back to the Excel estimate (no more hour-long waits)."""
    import os, time
    from concurrent.futures import ThreadPoolExecutor, as_completed
    for k, v in (("OXTAPUS_RETRY_MAX_ATTEMPTS", "2"), ("OXTAPUS_RETRY_TOTAL_DELAY_BUDGET", "6"),
                 ("OXTAPUS_READ_TIMEOUT", "15"), ("OXTAPUS_CONNECT_TIMEOUT", "5")):
        os.environ.setdefault(k, v)
    try:
        from oxtapus.api.client import Client
    except Exception as e:
        print("oxtapus not available:", e)
        return {}
    end = date.today(); start = end - timedelta(days=days)

    def one(s):
        with Client() as c:
            r = c.market.fetch_daily_prices([s], start, end)
        if r.data.is_empty():
            why = "; ".join(f"{f.error_type}: {str(f.message)[:160]}" for f in r.failures) or "empty result"
            raise RuntimeError(why)
        return r.data.to_pandas()

    t0 = time.time()
    try:
        frames = [one(probe)]
        print(f"history probe OK ({probe}) in {time.time() - t0:.1f}s")
    except Exception as e:
        print(f"history probe FAILED ({probe}) -> skipping history. reason: {str(e)[:300]}")
        return {}
    syms = [x for x in dict.fromkeys(symbols) if x != probe]
    fails, first_err = 0, None
    ex = ThreadPoolExecutor(max_workers=workers)
    futs = {ex.submit(one, s): s for s in syms}
    try:
        for f in as_completed(futs, timeout=budget_sec):
            try:
                frames.append(f.result())
            except Exception as e:
                fails += 1
                first_err = first_err or f"{futs[f]}: {str(e)[:200]}"
    except Exception:
        print(f"history time budget ({budget_sec}s) exceeded")
    ex.shutdown(wait=False, cancel_futures=True)
    print(f"history: {len(frames)} ok, {fails} failed, {time.time() - t0:.0f}s" + (f" | first error -> {first_err}" if first_err else ""))
    raw = pd.concat([f for f in frames if f is not None and len(f)], ignore_index=True)
    raw["sym"] = raw["symbol"].map(_norm)
    out = {}
    for sym, g in raw.groupby("sym"):
        g = g.rename(columns={"trading_date": "date", "open_price": "open", "high_price": "high", "low_price": "low",
                              "close_price": "close", "previous_close_price": "prev"})
        g = g[["date", "open", "high", "low", "close", "prev"]].dropna(subset=["close", "high", "low"])
        g = g[g["close"] > 0].copy()
        g["date"] = pd.to_datetime(g["date"])
        if len(g) >= 60:
            out[sym] = _adjust(g)[["date", "open", "high", "low", "close"]]
    return out


def robust_confirmation(symbols, hist):
    """Daily + weekly Robust state for each symbol. Returns DataFrame indexed by symbol."""
    rows = {}
    for s in symbols:
        g = hist.get(_norm(s))
        if g is None:
            continue
        dd = robust_indicator(g["high"], g["low"], g["close"])
        wk = to_weekly(g)
        ww = robust_indicator(wk["high"], wk["low"], wk["close"]) if len(wk) > 45 else None
        rows[s] = dict(r_state=dd["state"], r_bars=dd["bars_since_flip"], r_stop=dd["stop"], r_atr=dd["atr"],
                       r_dist=dd["dist_atr"], r_pending=dd["pending_break"], r_last=float(g["close"].iloc[-1]),
                       r_week=(ww["state"] if ww else 0), r_src="oxtapus")
    return pd.DataFrame.from_dict(rows, orient="index")


def proxy_confirmation(d):
    """Fallback when no price history is reachable: approximate trend state from the Excel snapshot."""
    p, s20, s50, s200 = d["قیمت"], d["SMA-20D"], d["SMA-50D"], d["SMA-200D"]
    up = (p > s50) & (s50 > s200) & (p > s20 * 0.97)
    st = np.where(up, UP, DOWN)
    return pd.DataFrame({"r_state": st, "r_bars": np.nan, "r_stop": np.where(up, np.minimum(s20, s50) * 0.97, np.nan),
                         "r_atr": np.nan, "r_dist": np.nan, "r_pending": False, "r_last": p,
                         "r_week": np.where((p > s200), UP, DOWN), "r_src": "excel"}, index=d["سهم"])


# ----------------------------------------------------------------------------
# 3) Excel-based technical models
# ----------------------------------------------------------------------------
def _rz(s):
    s = pd.Series(s, dtype=float); n = s.notna().sum()
    if n < 5:
        return pd.Series(0.0, index=s.index)
    r = s.rank(pct=True)
    return pd.Series(norm.ppf(np.clip(r - 0.5 / n, 0.002, 0.998)), index=s.index).fillna(0.0)


def tech_models(d):
    """Advanced technical score and technical equilibrium price (all from the screener snapshot)."""
    t = pd.DataFrame(index=d.index)
    p = d["قیمت"]
    H = {k: p / d[f"%High-{k}D"] for k in (20, 50, 200)}         # %High = price / rolling high
    L = {k: p / d[f"%Low-{k}D"] for k in (20, 50, 200)}
    t["don_mid200"] = (H[200] + L[200]) / 2
    t["eq_tech"] = pd.concat([d["SMA-200D"], t["don_mid200"], (H[50] + L[50]) / 2], axis=1).mean(axis=1)
    t["dev_eq"] = p / t["eq_tech"] - 1                               # over/under-extension vs technical equilibrium
    t["pos50"] = (p - L[50]) / (H[50] - L[50])                       # Donchian/stochastic position
    t["pos200"] = (p - L[200]) / (H[200] - L[200])
    stack = ((p > d["SMA-20D"]).astype(int) + (d["SMA-20D"] > d["SMA-50D"]).astype(int) +
             (d["SMA-50D"] > d["SMA-200D"]).astype(int) + (p > d["SMA-200D"]).astype(int))
    t["stack"] = stack                                               # 0..4 trend alignment
    vol_m = d["Std Dev-36M"].fillna(d["Std Dev-60W"] * np.sqrt(52 / 12)).clip(lower=0.03)
    t["mom_adj"] = d["Ret-3M"] / (vol_m * np.sqrt(3))                # volatility-adjusted momentum
    t["vol_surge"] = d["Avg Val-20D"] / d["Avg Val-200D"]            # money-flow expansion
    t["vol_today"] = d["Volume"] / d["Avg Vol-20D"]
    t["range_ratio"] = d["Relative Range-1M"] / d["Relative Range-1Y"]  # volatility regime (compression < 1)
    heat = -((d["RSI"] - 62).abs() / 25 + (d["MFI"] - 60).abs() / 30) / 2   # prefer healthy 50-75 zone
    comp = (0.25 * _rz(stack + 0.0) + 0.20 * _rz(t["mom_adj"]) + 0.15 * _rz(t["pos50"]) + 0.12 * _rz(heat)
            + 0.13 * _rz(np.log(t["vol_surge"].clip(0.05, 20))) + 0.10 * -_rz(t["dev_eq"].clip(-0.8, 3))
            + 0.05 * -_rz(t["range_ratio"]))
    t["tech_score"] = (comp - comp.mean()) / (comp.std() + 1e-9)
    return t