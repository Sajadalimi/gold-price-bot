#!/usr/bin/env python3
"""
SAINVEST_ | Volatility Forecast Engine
=======================================
Forecasts FUTURE VOLATILITY of three assets and sends one professional
dashboard image (+ a short Persian caption) to Telegram:

    1) Gold 18k (Tehran, per gram)     -> TGJU via algotik_tse  (get_tgju_history "gold-18k")
    2) USD free market (Tehran)        -> TGJU via algotik_tse  (get_tgju_history "dollar")
    3) Gold ounce XAU/USD              -> yfinance     GC=F (fallback XAUUSD=X)

Methodology (all pure numpy/scipy - no `arch` dependency, nothing to break
on GitHub Actions)
--------------------------------------------------------------------------
Realized-variance proxy (daily, from OHLC):
    Rogers-Satchell range estimator + squared overnight gap, rescaled to the
    close-to-close variance level. Falls back to r^2 if H/L data is unusable.

Five forecasters:
    EWMA        RiskMetrics lambda=0.94 on squared returns
    RV-EWMA     same filter on the range-based realized-variance proxy
    GARCH-t     GARCH(1,1), Student-t QMLE (analytic multi-step term structure)
    GJR-GARCH-t GJR(1,1) Student-t, asymmetric shocks (sign of gamma is free,
                so the USD/IRR "inverse leverage" effect is captured too)
    HAR-RV      Corsi heterogeneous-autoregressive model (daily/weekly/monthly
                components) in logs with smearing correction, direct per-horizon

Ensemble:
    Rolling-origin OUT-OF-SAMPLE backtest (re-fit every 21 obs). Each model is
    scored with QLIKE (the loss that is robust to a noisy variance proxy) per
    horizon; ensemble weights are proportional to 1/QLIKE^2.
    The reported "ensemble vs naive" gain uses an expanding-weights scheme
    (weights at each block only use already-known past losses) so it is not
    flattered by look-ahead.

Uncertainty:
    Filtered-historical-simulation (FHS) on the GJR model: 20k paths x 63 days,
    bootstrapping standardized residuals. The resulting dispersion is anchored
    to the ensemble level -> P10/P25/P50/P75/P90 "volatility cone".

CLI
---
    python volatility_forecast_agent.py                 # real data + Telegram
    python volatility_forecast_agent.py --dry-run       # real data, only save PNG
    python volatility_forecast_agent.py --mock --dry-run  # synthetic data test

ENV: BOT_TOKEN, CHAT_ID   (no Navasan key needed any more)
"""

import os
import re
import sys
import argparse
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

warnings.filterwarnings("ignore")

# ============================================================================
# CONFIG
# ============================================================================
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

HORIZONS = [1, 5, 10, 21, 63]                 # trading days
H_LABEL = {1: "1D", 5: "1W", 10: "2W", 21: "1M", 63: "3M"}
HEADLINE_H = 21
MAX_H = 63

MODELS = ["EWMA", "RV-EWMA", "GARCH-t", "GJR-GARCH-t", "HAR-RV"]

YEARS_TGJU = 7
MAX_ROWS = 2200             # keep the most recent rows only
MAX_FIT_OBS = 1500          # fit window cap (regime-adaptive)
MIN_TRAIN = 400
OOS_OBS = 600               # out-of-sample evaluation span
REFIT_EVERY = 21
WINSOR_K = 12.0             # robust-sigma multiple for return clipping (fit only)
EWMA_LAMBDA = 0.94
MC_PATHS = 20000
HIST_SHOW = 150             # days of history shown in the cone panel
PCTL_LOOKBACK = 1250        # ~5y for percentile / long-run level

ASSETS = [
    dict(key="gold18", fa="طلای ۱۸ عیار", label="Gold 18K  (Tehran, per gram)", short="Gold 18K",
         source="tgju", names=["gold-18k", "geram18", "طلای ۱۸ عیار"],
         color="#B8860B", price_fmt="{:,.0f}", emoji="🟡", unit_txt=""),
    dict(key="usd", fa="دلار آزاد تهران", label="USD / IRT  (Tehran free market)", short="USD",
         source="tgju", names=["dollar", "usd", "دلار"],
         color="#1F6FB5", price_fmt="{:,.0f}", emoji="💵", unit_txt=""),
    dict(key="xau", fa="انس طلا", label="Gold  XAU / USD", short="XAU/USD",
         source="yfinance", tickers=["GC=F", "XAUUSD=X"], color="#D4A017", price_fmt="{:,.2f}", emoji="🥇"),
]

# light / cream theme (SAINVEST_ brand)
BG = "#FBF7EE"
PANEL = "#FFFFFF"
GRID = "#E6DFCF"
INK = "#1B2A41"
MUTED = "#6B7A90"
GREEN = "#2E9E6B"
RED = "#D1495B"
ORANGE = "#E08A1E"
MODEL_COLORS = {"EWMA": "#8E9AAF", "RV-EWMA": "#2A9D8F", "GARCH-t": "#6C8EBF",
                "GJR-GARCH-t": "#7B5EA7", "HAR-RV": "#E76F51"}
MODEL_MARKERS = {"EWMA": "o", "RV-EWMA": "s", "GARCH-t": "^", "GJR-GARCH-t": "D", "HAR-RV": "v"}


# ============================================================================
# DATA
# ============================================================================
def _tgju_columns(df):
    """Flatten MultiIndex columns and lower-case the OHLC names."""
    if isinstance(df.columns, pd.MultiIndex):
        for lv in range(df.columns.nlevels):
            vals = [str(v).strip().lower() for v in df.columns.get_level_values(lv)]
            if "close" in vals:
                df.columns = df.columns.get_level_values(lv)
                break
        else:
            df.columns = df.columns.get_level_values(-1)
    return df.rename(columns=lambda c: str(c).strip().lower())


def _tgju_dates(df):
    """Return a Gregorian DatetimeIndex whatever the library gave us
    (Timestamp, 'YYYY-MM-DD' string, Jalali string or jdatetime object)."""
    raw = df["date"].tolist() if "date" in df.columns else list(df.index)
    out = []
    for v in raw:
        try:
            if hasattr(v, "togregorian"):                       # jdatetime object
                g = v.togregorian()
                out.append(pd.Timestamp(g.date() if hasattr(g, "date") else g))
                continue
            if isinstance(v, str):
                m = re.match(r"^\s*(\d{4})[/-](\d{1,2})[/-](\d{1,2})", v)
                if m and int(m.group(1)) < 1700:                # Jalali string
                    import jdatetime
                    g = jdatetime.date(int(m.group(1)), int(m.group(2)), int(m.group(3))).togregorian()
                    out.append(pd.Timestamp(g))
                    continue
            out.append(pd.Timestamp(v))
        except Exception:  # noqa: BLE001
            out.append(pd.NaT)
    idx = pd.DatetimeIndex(out)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx.normalize()


def fetch_tgju(names, years=YEARS_TGJU):
    """Daily OHLC from TGJU through algotik_tse. `names` = candidate symbol
    names tried in order. Returns (DataFrame[open,high,low,close], unit_text)."""
    import algotik_tse as att
    fn = getattr(att, "get_tgju_history", None) or att.get_currency
    end = datetime.now()
    s, e = (end - timedelta(days=int(365.25 * years))).strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")
    attempts = [dict(start=s, end=e), dict(limit=3000), dict()]

    best, errs = None, []
    for nm in names:
        for kw in attempts:
            try:
                d = fn(nm, date_format="gregorian", progress=False, **kw)
            except Exception as ex:  # noqa: BLE001
                errs.append(f"{nm!r} {list(kw)}: {type(ex).__name__}: {ex}")
                continue
            if d is None or len(d) == 0:
                errs.append(f"{nm!r} {list(kw)}: empty")
                continue
            if best is None or len(d) > len(best[0]):
                best = (d, nm)
            if len(d) >= 500:
                break
        if best is not None and len(best[0]) >= 500:
            break

    if best is None:
        try:                                                    # help the user find the right slug
            cat = att.list_tgju_assets()
            mask = cat.astype(str).apply(lambda r: r.str.contains("18|dollar|دلار|Dollar", regex=True)).any(axis=1)
            print("TGJU catalog candidates:\n" + cat[mask].head(25).to_string(), file=sys.stderr)
        except Exception:  # noqa: BLE001
            pass
        raise RuntimeError("TGJU returned no data. " + " | ".join(errs[-6:]))

    df, used = best
    unit = str(getattr(df, "attrs", {}).get("unit", "") or "")
    print(f"  TGJU name={used!r} rows={len(df)} unit={unit!r}")
    df = _tgju_columns(df)
    df.index = _tgju_dates(df)
    if "close" not in df.columns:
        raise RuntimeError(f"no 'close' column in TGJU frame: {list(df.columns)}")
    for c in ["open", "high", "low"]:
        if c not in df.columns:
            df[c] = df["close"]
    df = df[["open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
    df = df[df.index.notna()]
    df = df[(df.index.year > 1990) & (df.index <= pd.Timestamp.today() + pd.Timedelta(days=2))]
    df = df[~df.index.duplicated(keep="last")].sort_index()

    unit_txt = unit
    if re.search(r"rial|ریال", unit, re.I):
        df = df / 10.0
        unit_txt = "Toman"
    elif re.search(r"toman|تومان", unit, re.I):
        unit_txt = "Toman"
    return df.tail(MAX_ROWS), unit_txt


def fetch_yfinance(tickers, years=10):
    import yfinance as yf
    end = datetime.utcnow()
    start = end - timedelta(days=int(365.25 * years))
    last_err = None
    for t in tickers:
        try:
            d = yf.download(t, start=start.strftime("%Y-%m-%d"), end=end.strftime("%Y-%m-%d"),
                            interval="1d", auto_adjust=True, progress=False)
            if d is None or d.empty:
                continue
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d = d.rename(columns=str.lower)[["open", "high", "low", "close"]].dropna(subset=["close"])
            d.index = pd.to_datetime(d.index).tz_localize(None).normalize()
            if len(d) > 500:
                print(f"  {tickers[0]}: using {t} ({len(d)} rows)")
                return d
        except Exception as e:  # noqa: BLE001
            last_err = e
    raise RuntimeError(f"yfinance failed for {tickers}: {last_err}")


def mock_ohlc(n, seed, base, daily_vol, asym=0.0):
    """Synthetic OHLC from a GJR-t process with intraday paths (for testing)."""
    rng = np.random.default_rng(seed)
    steps = 24
    omega, alpha, beta, gamma = 0.02 * daily_vol ** 2, 0.06, 0.90, asym
    s2 = daily_vol ** 2
    px = base
    rows = []
    for _ in range(n):
        nu = 6.0
        z = rng.standard_t(nu) / np.sqrt(nu / (nu - 2))
        sig = np.sqrt(s2)
        gap = rng.normal(0, 0.25 * sig)
        inc = rng.normal(0, sig / np.sqrt(steps), steps)
        inc = inc - inc.mean() + z * sig / steps  # day return ~ z*sig
        o = px * np.exp(gap)
        path = o * np.exp(np.cumsum(inc))
        c = path[-1]
        rows.append((o, max(o, path.max()), min(o, path.min()), c))
        r = np.log(c / px)
        s2 = omega + (alpha + gamma * (r < 0)) * r * r + beta * s2
        px = c
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    return pd.DataFrame(rows, index=idx, columns=["open", "high", "low", "close"])


def load_asset_frame(asset, mock):
    if mock:
        seeds = {"gold18": (11, 3.0e6, 0.009, 0.0), "usd": (22, 1.2e6, 0.011, -0.03), "xau": (33, 2500.0, 0.0085, 0.04)}
        s, base, vol, asym = seeds[asset["key"]]
        return mock_ohlc(1900, s, base, vol, asym)
    if asset["source"] == "tgju":
        df, unit_txt = fetch_tgju(asset["names"])
        asset["unit_txt"] = unit_txt
        return df
    return fetch_yfinance(asset["tickers"])


# ============================================================================
# PREPARATION
# ============================================================================
class AssetData:
    pass


def clean_ohlc(df):
    df = df.copy()
    for c in ["open", "high", "low", "close"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=["close"])
    df = df[df["close"] > 0]
    for c in ["open", "high", "low"]:
        df[c] = df[c].where(df[c] > 0, df["close"])
    both = df[["open", "high", "low", "close"]]
    df["high"] = both.max(axis=1)
    df["low"] = both.min(axis=1)
    df = df.sort_index()
    # stale quotes (holiday fill): unchanged close AND zero range
    stale = (df["close"].diff() == 0) & (df["high"] == df["low"])
    return df[~stale]


def prepare(df):
    df = clean_ohlc(df)
    if len(df) < MIN_TRAIN + 120:
        raise RuntimeError(f"not enough clean observations ({len(df)})")
    c, o, h, l = df["close"], df["open"], df["high"], df["low"]
    r = 100.0 * np.log(c / c.shift(1))
    use_range = bool(((h / l - 1.0) > 1e-6).mean() > 0.6)

    v = r ** 2
    range_note = "close-to-close"
    if use_range:
        rs = np.log(h / c) * np.log(h / o) + np.log(l / c) * np.log(l / o)
        gap = np.log(o / c.shift(1))
        v_rng = 1e4 * (rs.clip(lower=0) + gap ** 2)
        ratio = float(v_rng.iloc[1:].mean() / max(r.iloc[1:].pow(2).mean(), 1e-12))
        if 0.4 <= ratio <= 2.5:
            v = v_rng / ratio       # unbiased vs. close-to-close variance level
            range_note = "range (Rogers-Satchell + gap)"
    keep = r.notna()
    r, v, df = r[keep], v[keep], df[keep]

    med = float(np.median(r))
    rob = 1.4826 * float(np.median(np.abs(r - med)))
    rob = max(rob, 0.3 * float(r.std()), 1e-6)
    cap = WINSOR_K * rob

    D = AssetData()
    D.idx = df.index
    D.close = df["close"].values
    D.r = r.values
    D.rf = np.clip(r.values, -cap, cap)
    D.v = np.clip(np.nan_to_num(v.values, nan=0.0), 1e-6, cap ** 2)
    D.n = len(D.r)
    yrs = max((D.idx[-1] - D.idx[0]).days / 365.25, 0.5)
    D.ann = float(np.clip(round(D.n / yrs), 150, 366))
    D.range_note = range_note

    # HAR features (log of daily / weekly / monthly mean variance) and targets
    vs = pd.Series(D.v)
    feat = np.column_stack([np.log(vs.values),
                            np.log(vs.rolling(5).mean().values),
                            np.log(vs.rolling(22).mean().values)])
    D.F = feat
    cs = np.concatenate([[0.0], np.cumsum(D.v)])
    D.Y = {}
    for h_ in HORIZONS:
        y = np.full(D.n, np.nan)
        t = np.arange(0, D.n - h_)
        y[t] = (cs[t + 1 + h_] - cs[t + 1]) / h_
        D.Y[h_] = y
    D.naive = vs.rolling(21).mean().values
    return D


# ============================================================================
# MODELS
# ============================================================================
def ewma_filter(x, lam, var0):
    y = lfilter([1.0 - lam], [1.0, -lam], x, zi=[lam * var0])[0]
    return np.concatenate(([var0], y))


def garch_s2(r, omega, alpha, beta, gamma, var0):
    x = omega + (alpha + gamma * (r < 0)) * r * r
    y = lfilter([1.0], [1.0, -beta], x, zi=[beta * var0])[0]
    return np.concatenate(([var0], y))     # s2[t] = variance of r[t]; s2[n] = next-day


def _unpack(th, kind):
    if kind == "garch":
        omega, alpha, beta, nu = th
        return omega, alpha, beta, 0.0, nu
    return tuple(th)


def _nll(th, r, kind, var0):
    omega, alpha, beta, gamma, nu = _unpack(th, kind)
    s2 = np.maximum(garch_s2(r, omega, alpha, beta, gamma, var0)[:-1], 1e-8)
    z2 = r * r / s2
    ll = (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
          - 0.5 * np.log(s2) - 0.5 * (nu + 1) * np.log1p(z2 / (nu - 2)))
    val = -ll.mean()
    return val if np.isfinite(val) else 1e9


def fit_garch(r, kind):
    var0 = float(np.var(r))
    if not np.isfinite(var0) or var0 <= 0:
        return None
    lo_lr, hi_lr = 0.2 * var0, 5.0 * var0      # keep long-run variance sane
    if kind == "garch":
        bounds = [(1e-8, var0), (1e-4, 0.4), (0.4, 0.9995), (2.5, 60.0)]
        starts = [[0.05 * var0, 0.08, 0.90, 8.0], [0.10 * var0, 0.12, 0.82, 6.0]]
        pers = lambda th: th[1] + th[2]
        asym = None
    else:
        bounds = [(1e-8, var0), (1e-4, 0.4), (0.4, 0.9995), (-0.15, 0.6), (2.5, 60.0)]
        starts = [[0.05 * var0, 0.06, 0.90, 0.04, 8.0], [0.10 * var0, 0.04, 0.84, 0.10, 6.0]]
        pers = lambda th: th[1] + th[2] + 0.5 * th[3]
        asym = lambda th: th[1] + th[3]
    cons = [
        {"type": "ineq", "fun": lambda th: 0.9995 - pers(th)},
        {"type": "ineq", "fun": lambda th: th[0] - lo_lr * (1 - pers(th))},
        {"type": "ineq", "fun": lambda th: hi_lr * (1 - pers(th)) - th[0]},
    ]
    if asym is not None:
        cons.append({"type": "ineq", "fun": lambda th: asym(th)})
    best = None
    for x0 in starts:
        # make the start feasible w.r.t. the long-run variance band
        p0 = pers(x0)
        x0 = list(x0)
        x0[0] = float(np.clip(var0 * (1 - p0), lo_lr * (1 - p0) * 1.05, hi_lr * (1 - p0) * 0.95))
        try:
            res = minimize(_nll, x0, args=(r, kind, var0), method="SLSQP", bounds=bounds,
                           constraints=cons, options={"maxiter": 250, "ftol": 1e-9})
        except Exception:  # noqa: BLE001
            continue
        if not np.isfinite(res.fun) or pers(res.x) >= 0.99955:
            continue
        if best is None or res.fun < best.fun:
            best = res
    if best is None:
        return None
    omega, alpha, beta, gamma, nu = _unpack(best.x, kind)
    p = alpha + beta + 0.5 * gamma
    return dict(kind=kind, omega=omega, alpha=alpha, beta=beta, gamma=gamma, nu=nu, p=p, var0=var0)


def garch_avg_var(s2_next, par, h):
    p = par["p"]
    lr = par["omega"] / (1.0 - p)
    c = (1.0 - p ** h) / (h * (1.0 - p))
    return lr + (s2_next - lr) * c


def har_predict(D, a, h, times):
    lo = max(21, a - MAX_FIT_OBS)
    rows = np.arange(lo, a - h + 1)
    if len(rows) < 150:
        return None
    X = np.column_stack([np.ones(len(rows)), D.F[rows]])
    y = np.log(D.Y[h][rows])
    ok = np.isfinite(X).all(axis=1) & np.isfinite(y)
    if ok.sum() < 150:
        return None
    beta = np.linalg.lstsq(X[ok], y[ok], rcond=None)[0]
    s2 = float(np.var(y[ok] - X[ok] @ beta, ddof=4))
    Xp = np.column_stack([np.ones(len(times)), D.F[times]])
    return np.exp(Xp @ beta + 0.5 * s2)


def block_forecasts(D, a, e, keep_aux=False):
    """Forecasts issued at times t = a .. e-1 (info up to t). Returns
    {model: {h: array(len e-a)}} of average daily variance (%^2) over t+1..t+h."""
    n_t = e - a
    times = np.arange(a, e)
    lo = max(0, a + 1 - MAX_FIT_OBS)
    train = D.rf[lo:a + 1]
    seg = D.rf[lo:e]
    var0 = float(np.var(train))
    sl = slice(a - lo + 1, e - lo + 1)
    out = {m: {h: np.full(n_t, np.nan) for h in HORIZONS} for m in MODELS}
    aux = {}

    s2 = ewma_filter(seg ** 2, EWMA_LAMBDA, var0)[sl]
    for h in HORIZONS:
        out["EWMA"][h] = s2.copy()

    vseg = D.v[lo:e]
    s2v = ewma_filter(vseg, EWMA_LAMBDA, float(np.mean(D.v[lo:a + 1])))[sl]
    for h in HORIZONS:
        out["RV-EWMA"][h] = s2v.copy()

    for kind, name in (("garch", "GARCH-t"), ("gjr", "GJR-GARCH-t")):
        par = fit_garch(train, kind)
        if par is None:
            continue
        s2_full = garch_s2(seg, par["omega"], par["alpha"], par["beta"], par["gamma"], par["var0"])
        s2n = s2_full[sl]
        for h in HORIZONS:
            out[name][h] = garch_avg_var(s2n, par, h)
        if keep_aux and kind == "gjr":
            aux = dict(par=par, s2_full=s2_full, lo=lo, seg=seg)

    for h in HORIZONS:
        pr = har_predict(D, a, h, times)
        if pr is not None:
            out["HAR-RV"][h] = pr
    return (out, aux) if keep_aux else out


# ============================================================================
# OUT-OF-SAMPLE EVALUATION + ENSEMBLE
# ============================================================================
def qlike(F, Y):
    m = np.isfinite(F) & np.isfinite(Y) & (F > 0) & (Y > 0)
    if m.sum() < 40:
        return np.nan
    x = Y[m] / F[m]
    return float(np.mean(x - np.log(x) - 1.0))


def inv_sq_weights(losses):
    w = {}
    for m, l in losses.items():
        if np.isfinite(l) and l > 0:
            w[m] = 1.0 / (l ** 2)
    s = sum(w.values())
    return {m: v / s for m, v in w.items()} if s > 0 else {}


def combine(Fm, w, i=None):
    """Weighted variance forecast, renormalising over finite members."""
    num = den = 0.0
    for m, wt in w.items():
        f = Fm[m] if i is None else Fm[m][i]
        if np.isfinite(f):
            num += wt * f
            den += wt
    return num / den if den > 0 else np.nan


def oos_evaluate(D):
    T0 = max(MIN_TRAIN, D.n - OOS_OBS)
    T, blk, starts = [], [], []
    F = {m: {h: [] for h in HORIZONS} for m in MODELS}
    for k, a in enumerate(range(T0, D.n, REFIT_EVERY)):
        e = min(a + REFIT_EVERY, D.n)
        out = block_forecasts(D, a, e)
        starts.append(a)
        T.append(np.arange(a, e))
        blk.append(np.full(e - a, k))
        for m in MODELS:
            for h in HORIZONS:
                F[m][h].append(out[m][h])
    T = np.concatenate(T)
    blk = np.concatenate(blk)
    F = {m: {h: np.concatenate(F[m][h]) for h in HORIZONS} for m in MODELS}
    Y = {h: D.Y[h][T] for h in HORIZONS}
    naive = D.naive[T]
    return dict(T=T, blk=blk, starts=np.array(starts), F=F, Y=Y, naive=naive)


def score_and_weights(D, ev):
    """Per-horizon losses, final weights (all known OOS) and honest ensemble QLIKE."""
    T, blk, starts = ev["T"], ev["blk"], ev["starts"]
    res = {"loss": {}, "weights": {}, "ens_honest": {}, "naive": {}}
    for h in HORIZONS:
        known = np.isfinite(ev["Y"][h])
        losses = {m: qlike(ev["F"][m][h][known], ev["Y"][h][known]) for m in MODELS}
        res["loss"][h] = losses
        res["weights"][h] = inv_sq_weights(losses)
        res["naive"][h] = qlike(ev["naive"][known], ev["Y"][h][known])

        # honest ensemble: weights at block k only from losses already known at its origin
        ens = np.full(len(T), np.nan)
        for k, a in enumerate(starts):
            idx = np.where(blk == k)[0]
            past = np.where((blk < k) & (T + h <= a) & np.isfinite(ev["Y"][h]))[0]
            if len(past) >= 60:
                w = inv_sq_weights({m: qlike(ev["F"][m][h][past], ev["Y"][h][past]) for m in MODELS})
            else:
                w = {}
            if not w:
                w = {m: 1.0 / len(MODELS) for m in MODELS}
            for i in idx:
                ens[i] = combine({m: ev["F"][m][h] for m in MODELS}, w, i)
        res["ens_honest"][h] = qlike(ens[known], ev["Y"][h][known])
    return res


# ============================================================================
# FHS MONTE CARLO CONE
# ============================================================================
def fhs_cone(D, aux, ens_var, seed=42):
    par, s2_full, lo, seg = aux["par"], aux["s2_full"], aux["lo"], aux["seg"]
    z = seg / np.sqrt(np.maximum(s2_full[:-1], 1e-8))
    z = (z - z.mean()) / z.std()
    rng = np.random.default_rng(seed)
    P, H = MC_PATHS, MAX_H
    s2 = np.full(P, s2_full[-1])
    R = np.empty((P, H))
    for k in range(H):
        zz = z[rng.integers(0, len(z), P)]
        r = np.sqrt(s2) * zz
        R[:, k] = r
        s2 = par["omega"] + (par["alpha"] + par["gamma"] * (r < 0)) * r * r + par["beta"] * s2
    avg_var = np.cumsum(R ** 2, axis=1) / np.arange(1, H + 1)          # avg daily var to horizon h
    hs = np.arange(1, H + 1)
    ens_h = np.exp(np.interp(hs, HORIZONS, [np.log(ens_var[h]) for h in HORIZONS]))   # interpolated ens variance
    factor = np.sqrt(ens_h / avg_var.mean(axis=0))                      # anchor dispersion to ensemble level
    vol = np.sqrt(avg_var * D.ann)
    q = np.percentile(vol, [10, 25, 50, 75, 90], axis=0) * factor
    r1 = R[:, 0] * factor[0]
    d5, d95 = np.percentile(r1, [5, 95])
    return dict(h=hs, q=q, ens_vol=np.sqrt(ens_h * D.ann),
                d1_lo=(np.exp(d5 / 100) - 1) * 100, d1_hi=(np.exp(d95 / 100) - 1) * 100)


# ============================================================================
# PER-ASSET PIPELINE
# ============================================================================
def regime_of(pct):
    if pct < 20:
        return "Calm", "آرام", "🟢", GREEN
    if pct < 60:
        return "Normal", "نرمال", "🟡", "#B8A21E"
    if pct < 85:
        return "Elevated", "پرنوسان", "🟠", ORANGE
    return "Extreme", "بحرانی", "🔴", RED


def analyze_asset(asset, mock):
    print(f"\n=== {asset['short']} ===")
    D = prepare(load_asset_frame(asset, mock))
    print(f"  obs={D.n}  ann={D.ann:.0f}  proxy={D.range_note}  {D.idx[0].date()} -> {D.idx[-1].date()}")

    ev = oos_evaluate(D)
    sc = score_and_weights(D, ev)
    final, aux = block_forecasts(D, D.n - 1, D.n, keep_aux=True)

    model_var = {m: {h: float(final[m][h][0]) for h in HORIZONS} for m in MODELS}
    ens_var = {}
    for h in HORIZONS:
        w = sc["weights"][h] or {m: 1.0 / len(MODELS) for m in MODELS}
        ens_var[h] = combine({m: model_var[m][h] for m in MODELS}, w)
    if not aux:
        raise RuntimeError("GJR fit failed - cannot build cone")

    cone = fhs_cone(D, aux, ens_var)
    ann = D.ann
    to_vol = lambda var: float(np.sqrt(var * ann))

    # context
    rv21 = pd.Series(D.v).rolling(21).mean().pipe(lambda s: np.sqrt(s * ann)).values
    hist = rv21[-PCTL_LOOKBACK:]
    hist = hist[np.isfinite(hist)]
    ens21 = to_vol(ens_var[HEADLINE_H])
    pctl = float((hist < ens21).mean() * 100)
    cur_rv = float(rv21[-1])
    trend = (ens21 / cur_rv - 1.0) * 100
    lr_level = float(np.median(hist))
    reg_en, reg_fa, reg_emoji, reg_color = regime_of(pctl)

    s2_full, lo = aux["s2_full"], aux["lo"]
    cond = np.sqrt(s2_full[:-1] * ann)                  # in-sample GJR conditional vol (annualized)
    cond_dates = D.idx[lo:]
    n_show = min(HIST_SHOW, len(cond))

    best = min((l, m) for m, l in sc["loss"][HEADLINE_H].items() if np.isfinite(l))[1]
    gain = (1 - sc["ens_honest"][HEADLINE_H] / sc["naive"][HEADLINE_H]) * 100 \
        if np.isfinite(sc["naive"][HEADLINE_H]) and np.isfinite(sc["ens_honest"][HEADLINE_H]) else np.nan

    p_gjr = aux["par"]
    R = dict(
        asset=asset, D=D, ens_vol={h: to_vol(ens_var[h]) for h in HORIZONS},
        model_vol={m: {h: (to_vol(v) if np.isfinite(v) else np.nan) for h, v in model_var[m].items()} for m in MODELS},
        weights=sc["weights"], loss=sc["loss"], naive_loss=sc["naive"], ens_loss=sc["ens_honest"],
        cone=cone, ens21=ens21, daily_sigma=float(np.sqrt(ens_var[HEADLINE_H])), cur_rv=cur_rv,
        trend=trend, pctl=pctl, regime=(reg_en, reg_fa, reg_emoji, reg_color), lr_level=lr_level,
        rv_hist=rv21[-n_show:], cond_hist=cond[-n_show:], dates_hist=cond_dates[-n_show:],
        price=float(D.close[-1]), last_date=D.idx[-1], best=best, gain=gain, n_oos=len(ev["T"]),
        gjr=p_gjr,
    )
    print(f"  1M ens vol={ens21:.1f}%  RV21={cur_rv:.1f}%  pctl={pctl:.0f}  regime={reg_en}  "
          f"best={best}  gain vs naive={gain:.1f}%  gjr(a={p_gjr['alpha']:.3f},b={p_gjr['beta']:.3f},"
          f"g={p_gjr['gamma']:.3f},nu={p_gjr['nu']:.1f})")
    return R


# ============================================================================
# DASHBOARD
# ============================================================================
def style_axes(ax):
    ax.set_facecolor(PANEL)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, lw=0.7, alpha=0.9)
    ax.set_axisbelow(True)


def header_panel(ax, R):
    a = R["asset"]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((0.0, 0.0), 1.0, 1.0, boxstyle="round,pad=0,rounding_size=0.04",
                                fc=PANEL, ec=GRID, lw=1.2, transform=ax.transAxes))
    ax.add_patch(FancyBboxPatch((0.0, 0.0), 0.012, 1.0, boxstyle="square,pad=0", fc=a["color"], ec="none",
                                transform=ax.transAxes))
    ax.text(0.04, 0.86, a["label"], fontsize=14.5, fontweight="bold", color=INK, va="center")
    unit = f" {a['unit_txt']}" if a.get("unit_txt") else ""
    ax.text(0.04, 0.70, f"Last {a['price_fmt'].format(R['price'])}{unit}   |   data to {R['last_date'].date()}",
            fontsize=9.5, color=MUTED, va="center")

    ax.text(0.04, 0.38, f"{R['ens21']:.1f}%", fontsize=34, fontweight="bold", color=a["color"], va="center")
    ax.text(0.04, 0.12, "1M forecast vol (annualized)", fontsize=9.5, color=MUTED, va="center")

    ax.text(0.37, 0.50, f"±{R['daily_sigma']:.2f}%", fontsize=21, fontweight="bold", color=INK, va="center")
    ax.text(0.37, 0.30, "expected daily move", fontsize=8.6, color=MUTED, va="center")
    ax.text(0.37, 0.13, f"1D 90% range: {R['cone']['d1_lo']:+.2f}% / {R['cone']['d1_hi']:+.2f}%",
            fontsize=8.4, color=MUTED, va="center")

    reg_en, _, _, reg_color = R["regime"]
    ax.text(0.97, 0.80, f" {reg_en.upper()} ", fontsize=11.5, fontweight="bold", color="white", ha="right",
            va="center", bbox=dict(boxstyle="round,pad=0.35", fc=reg_color, ec="none"))
    ax.text(0.97, 0.56, f"percentile {R['pctl']:.0f} (5Y)", fontsize=9.5, color=INK, ha="right", va="center")
    arrow = "▲" if R["trend"] > 3 else ("▼" if R["trend"] < -3 else "►")
    tcol = RED if R["trend"] > 3 else (GREEN if R["trend"] < -3 else MUTED)
    ax.text(0.97, 0.36, f"{arrow} {R['trend']:+.0f}% vs 21D realized", fontsize=9.3,
            color=tcol, ha="right", va="center", fontweight="bold")
    ax.text(0.97, 0.16, f"long-run {R['lr_level']:.1f}%", fontsize=8.8,
            color=MUTED, ha="right", va="center")


def cone_panel(ax, R):
    style_axes(ax)
    a = R["asset"]
    n = len(R["rv_hist"])
    xh = np.arange(-n + 1, 1)
    ax.plot(xh, R["rv_hist"], color="#9AA7B8", lw=1.5, label="Realized vol (21D, range proxy)")
    ax.plot(xh, R["cond_hist"], color=a["color"], lw=1.9, label="GJR-GARCH conditional vol")
    c = R["cone"]
    h = c["h"]
    m = h >= 5          # a 1-4 day "average vol" is just |return|: its cone is meaninglessly wide
    ax.fill_between(h[m], c["q"][0][m], c["q"][4][m], color=a["color"], alpha=0.13, lw=0, label="P10–P90")
    ax.fill_between(h[m], c["q"][1][m], c["q"][3][m], color=a["color"], alpha=0.25, lw=0, label="P25–P75")
    ax.plot(h, c["ens_vol"], color=INK, lw=2.4, label="Ensemble forecast (avg vol to horizon)")
    ax.axvline(0, color=INK, lw=1.0, ls="--", alpha=0.6)
    ax.axhline(R["lr_level"], color=MUTED, lw=1.0, ls=":", alpha=0.8)
    ax.text(xh[0] + 2, R["lr_level"], "long-run", fontsize=8, color=MUTED, va="bottom", ha="left")
    ymax = max(np.nanmax(c["q"][4][4:]), np.nanmax(R["cond_hist"]), np.nanmax(R["rv_hist"])) * 1.08
    ax.set_ylim(0, ymax)
    ax.text(0.5, ymax * 0.97, "TODAY", fontsize=8.5, color=INK, ha="left", va="top", fontweight="bold")
    ax.annotate(f"{R['ens21']:.1f}%", (21, c["ens_vol"][20]), xytext=(21, c["ens_vol"][20] + ymax * 0.10),
                fontsize=9.5, fontweight="bold", color=INK, ha="center",
                arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
    ax.set_xticks([-150, -100, -50, 0, 21, 42, 63])
    ax.set_xticklabels(["-150d", "-100d", "-50d", "today", "+1M", "+2M", "+3M"])
    ax.set_ylabel("Annualized volatility (%)", fontsize=9.5, color=MUTED)
    ax.set_title("Volatility path & 3-month forecast cone", fontsize=11.5, fontweight="bold", color=INK, loc="left")
    ax.legend(loc="lower left", fontsize=7.8, frameon=True, facecolor=PANEL, edgecolor=GRID, ncol=1)


def term_panel(ax, R):
    style_axes(ax)
    a = R["asset"]
    x = np.arange(len(HORIZONS))
    c = R["cone"]
    lo = [c["q"][0][h - 1] for h in HORIZONS]
    hi = [c["q"][4][h - 1] for h in HORIZONS]
    ens = [R["ens_vol"][h] for h in HORIZONS]
    ax.fill_between(x[1:], lo[1:], hi[1:], color=a["color"], alpha=0.14, lw=0)
    ax.plot(x, ens, color=INK, lw=2.4, marker="o", ms=8, zorder=5, label="Ensemble")
    for m in MODELS:
        ax.scatter(x, [R["model_vol"][m][h] for h in HORIZONS], s=28, marker=MODEL_MARKERS[m],
                   color=MODEL_COLORS[m], alpha=0.9, zorder=4, label=m, edgecolor="white", lw=0.5)
    for xi, e in zip(x, ens):
        ax.annotate(f"{e:.1f}", (xi, e), xytext=(0, 11), textcoords="offset points", ha="center",
                    fontsize=9, fontweight="bold", color=INK)
    up_cur = R["cur_rv"] >= R["lr_level"]
    ax.axhline(R["cur_rv"], color=RED, lw=1.1, ls="--", alpha=0.8)
    ax.text(len(HORIZONS) - 0.42, R["cur_rv"], "realized 21D", fontsize=8, color=RED,
            va="bottom" if up_cur else "top", ha="left")
    ax.axhline(R["lr_level"], color=MUTED, lw=1.0, ls=":")
    ax.text(len(HORIZONS) - 0.42, R["lr_level"], "long-run", fontsize=8, color=MUTED,
            va="top" if up_cur else "bottom", ha="left")
    ax.set_xticks(x)
    ax.set_xticklabels([H_LABEL[h] for h in HORIZONS])
    ax.set_xlim(-0.35, len(HORIZONS) + 0.45)
    allv = [v for v in lo[1:] + hi[1:] + ens + [R["cur_rv"], R["lr_level"]] if np.isfinite(v)]
    pad = (max(allv) - min(allv)) * 0.18 + 1e-9
    ax.set_ylim(min(allv) - pad, max(allv) + pad)
    ax.set_ylabel("Vol, annualized (%)", fontsize=9.5, color=MUTED)
    ax.set_title("Term structure by model (band = P10–P90, from 1W)", fontsize=11.5, fontweight="bold",
                 color=INK, loc="left")


def weights_panel(ax, R):
    style_axes(ax)
    h = HEADLINE_H
    w = R["weights"][h]
    names = sorted(MODELS, key=lambda m: -w.get(m, 0))
    y = np.arange(len(names))[::-1] + 1.0
    for yi, m in zip(y, names):
        wt = w.get(m, 0.0)
        ax.barh(yi, wt * 100, color=MODEL_COLORS[m], height=0.62, alpha=0.92)
        ql = R["loss"][h].get(m, np.nan)
        ax.text(wt * 100 + 0.8, yi, f"{wt*100:.0f}%   QLIKE {ql:.3f}" if np.isfinite(ql) else "n/a",
                va="center", fontsize=8.8, color=INK)
    ax.barh(0.0, 0, height=0.1)
    nl = R["naive_loss"][h]
    ax.text(1.0, 0.0, f"Naive 21D benchmark   QLIKE {nl:.3f}" if np.isfinite(nl) else "", va="center",
            fontsize=8.8, color=MUTED)
    ax.set_yticks(list(y) + [0.0])
    ax.set_yticklabels(names + ["Benchmark"], fontsize=9, color=INK)
    wmax = max(w.values()) * 100 if w else 50
    ax.set_xlim(0, wmax * 2.25)
    ax.set_ylim(-0.6, len(names) + 0.6)
    ax.set_xlabel("Ensemble weight (%)  and  out-of-sample QLIKE (lower = better)", fontsize=9, color=MUTED)
    el = R["ens_loss"][h]
    gtxt = (f"Ensemble QLIKE {el:.3f}  ({R['gain']:+.0f}% vs naive 21D benchmark)"
            if np.isfinite(el) and np.isfinite(R["gain"]) else "")
    ax.set_title(f"Model weights, 1M horizon  (OOS n={R['n_oos']})", fontsize=11.5, fontweight="bold",
                 color=INK, loc="left", pad=17)
    if gtxt:
        ax.text(0.0, 1.025, gtxt, transform=ax.transAxes, fontsize=9.2, color=GREEN if R["gain"] > 0 else RED,
                fontweight="bold", va="bottom", ha="left")
    ax.grid(axis="y", visible=False)


def build_dashboard(results, path):
    n = len(results)
    fig = plt.figure(figsize=(7.4 * n, 15.2), dpi=100, facecolor=BG)
    gs = GridSpec(4, n, figure=fig, height_ratios=[1.35, 3.6, 2.7, 2.1], hspace=0.38, wspace=0.26,
                  left=0.065, right=0.985, top=0.895, bottom=0.075)
    now = datetime.now(timezone(timedelta(hours=3, minutes=30)))
    fig.text(0.065, 0.962, "SAINVEST_", fontsize=27, fontweight="bold", color=INK, va="center")
    fig.text(0.065, 0.929, "Volatility Forecast Engine  —  5-model ensemble + FHS Monte-Carlo cone",
             fontsize=12, color=MUTED, va="center")
    fig.text(0.985, 0.962, now.strftime("%Y-%m-%d  %H:%M Tehran"), fontsize=12, color=INK, ha="right",
             va="center", fontweight="bold")
    for j, R in enumerate(results):
        header_panel(fig.add_subplot(gs[0, j]), R)
        cone_panel(fig.add_subplot(gs[1, j]), R)
        axt = fig.add_subplot(gs[2, j])
        term_panel(axt, R)
        if j == 0:
            hdl, lbl = axt.get_legend_handles_labels()
            fig.legend(hdl, lbl, loc="center right", bbox_to_anchor=(0.985, 0.929), ncol=len(lbl),
                       frameon=False, fontsize=9.5, handletextpad=0.3, columnspacing=1.2)
        weights_panel(fig.add_subplot(gs[3, j]), R)
    notes = "; ".join(f"{R['asset']['short']}: {R['D'].range_note}, {R['D'].n} obs, {R['D'].ann:.0f}/yr" for R in results)
    fig.text(0.065, 0.030, "Vol = annualized st.dev. of log returns. Weights ∝ 1/QLIKE² from rolling-origin out-of-sample tests "
             "(re-fit every 21 obs); cone = filtered-historical-simulation, 20k paths, anchored to ensemble level.",
             fontsize=9.2, color=MUTED, va="center")
    fig.text(0.065, 0.012, f"Data: {notes}.   Statistical analysis only — not investment advice.",
             fontsize=9.2, color=MUTED, va="center")
    fig.savefig(path, dpi=100, facecolor=BG)
    plt.close(fig)
    print(f"\nDashboard saved: {path}")


# ============================================================================
# TELEGRAM CAPTION + SEND
# ============================================================================
def jalali_or_greg(dt):
    try:
        import jdatetime
        return jdatetime.date.fromgregorian(date=dt.date()).strftime("%Y/%m/%d")
    except Exception:  # noqa: BLE001
        return dt.strftime("%Y-%m-%d")


def build_caption(results, failed):
    now = datetime.now(timezone(timedelta(hours=3, minutes=30)))
    lines = [f"📊 <b>پیش‌بینی نوسان آتی | SAINVEST_</b>", f"📅 {jalali_or_greg(now)}", ""]
    for R in results:
        a = R["asset"]
        _, reg_fa, reg_emoji, _ = R["regime"]
        c = R["cone"]
        lo, hi = c["q"][0][HEADLINE_H - 1], c["q"][4][HEADLINE_H - 1]
        if R["trend"] > 3:
            tr = f"▲ افزایشی ({R['trend']:+.0f}٪ نسبت به نوسان ۲۱ روز اخیر)"
        elif R["trend"] < -3:
            tr = f"▼ کاهشی ({R['trend']:+.0f}٪ نسبت به نوسان ۲۱ روز اخیر)"
        else:
            tr = "► تقریباً بدون تغییر نسبت به نوسان ۲۱ روز اخیر"
        lines.append(f"{a['emoji']} <b>{a['fa']}</b> — {reg_emoji} {reg_fa}")
        lines.append(f"نوسان ۱ ماه آینده: <b>{R['ens21']:.1f}٪</b> سالانه (روزانه ±{R['daily_sigma']:.2f}٪) | بازه ۸۰٪: {lo:.0f}–{hi:.0f}٪")
        lines.append(f"{tr} | صدک ۵ ساله: {R['pctl']:.0f}")
        lines.append("")
    for f in failed:
        lines.append(f"⚠️ {f} در این اجرا محاسبه نشد (خطای داده).")
    lines.append("روش: ترکیب EWMA، GARCH، GJR-GARCH، HAR-RV و RV-EWMA با وزن‌دهی بر پایه خطای برون‌نمونه (QLIKE) و مخروط نوسان به روش شبیه‌سازی FHS.")
    lines.append("⚠️ تحلیل آماری است و توصیه سرمایه‌گذاری نیست.")
    cap = "\n".join(lines)
    if len(cap) > 1024:       # Telegram caption hard limit
        cap = "\n".join(l for l in lines if not l.startswith("روش:"))
    return cap[:1024]


def send_photo(path, caption):
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError("BOT_TOKEN / CHAT_ID not set")
    with open(path, "rb") as f:
        r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
                          data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                          files={"photo": f}, timeout=90)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


# ============================================================================
# MAIN
# ============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true", help="use synthetic data (test)")
    ap.add_argument("--dry-run", action="store_true", help="do not send to Telegram")
    ap.add_argument("--out", default="vol_forecast_dashboard.png")
    args = ap.parse_args()

    results, failed = [], []
    for asset in ASSETS:
        try:
            results.append(analyze_asset(asset, args.mock))
        except Exception as e:  # noqa: BLE001
            print(f"!! {asset['short']} failed: {type(e).__name__}: {e}", file=sys.stderr)
            failed.append(asset["fa"])
    if not results:
        print("No asset could be analysed.", file=sys.stderr)
        sys.exit(1)

    build_dashboard(results, args.out)
    caption = build_caption(results, failed)
    print("\n--- CAPTION ---\n" + caption + f"\n({len(caption)} chars)")
    if args.dry_run:
        return
    send_photo(args.out, caption)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
