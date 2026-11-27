"""
Price-Path Convexity agent (SAINVEST_)

Implements the convexity measure of Gulen & Woeppel,
"Price-Path Convexity and Short-Horizon Return Predictability"
(Journal of Financial and Quantitative Analysis, DOI 10.1017/S0022109025101725),
equation (1):

    CON = [ (P_1 + P_N) / 2  -  mean(P_1..P_N) ] / [ (P_1 + P_N) / 2 ]

computed on daily closing PRICE LEVELS (not returns) over a window of N closes.
Positive = convex path (late acceleration), negative = concave path.
Windows: 5, 10 and 21 trading days (1 month); forward holding period = window.

Assets: Gold ounce (COMEX GC=F), Gold 18k, USD (free market), Ayar gold fund.

IMPORTANT: the paper's evidence is cross-sectional (stocks) and aggregate (S&P 500).
For a single asset the same tests are run in time-series form (expanding-window
quintiles, HAC predictive regression, out-of-sample R2 + Clark-West) and the
result is reported as-is, including when it is not significant.

Usage:
    python price_path_convexity_agent.py               # live data -> Telegram
    python price_path_convexity_agent.py --synthetic   # offline self-test, no Telegram
    python price_path_convexity_agent.py --no-send     # live data, only save PNG
"""

import matplotlib
matplotlib.use("Agg")

import os
import sys
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy import stats as sps
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

log = logging.getLogger("convexity")

# ============================================================
# CONFIG
# ============================================================

TEHRAN = ZoneInfo("Asia/Tehran")
LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "3000"))
MIN_OBS = int(os.getenv("MIN_OBS", "150"))          # below this: no statistics
WARMUP = 60                                          # min history for expanding quintiles
WINDOWS = [5, 10, 21]                                # N = holding period (trading days)
PRIMARY_N = 21
OUT_PNG = "price_path_convexity.png"

AYAR_SYMBOL = "عیار"
AYAR_INS_CODE = "34144395039913458"

ASSETS = [
    # key, English label (chart), Persian label (caption)
    ("gold_oz", "Gold Ounce (COMEX GC=F)", "انس طلا"),
    ("gold18", "Gold 18k (TGJU)", "طلای ۱۸ عیار"),
    ("usd", "USD - free market (TGJU)", "دلار آزاد"),
    ("ayar", "Ayar Gold Fund (TSE)", "صندوق عیار"),
]

# theme (cream / ink)
BG = "#FAF6EC"
INK = "#1F2430"
MUTED = "#6B7280"
GRID = "#E4DCC8"
TEAL = "#0F766E"
RED = "#B4412E"
AMBER = "#C98A1B"
BLUE = "#2F5D8C"


# ============================================================
# CORE MATH
# ============================================================

def convexity(prices: pd.Series, n: int) -> pd.Series:
    """Paper eq.(1) on a rolling window of n daily closes (price levels)."""
    p = prices.astype(float)
    first = p.shift(n - 1)
    last = p
    mid = (first + last) / 2.0
    mean = p.rolling(n).mean()
    return (mid - mean) / mid


def window_convexity(window) -> float:
    """Convexity of one explicit window of closes (used for tests)."""
    w = np.asarray(window, dtype=float)
    mid = (w[0] + w[-1]) / 2.0
    return (mid - w.mean()) / mid


def acceleration(prices: pd.Series, n: int) -> pd.Series:
    """Quadratic coefficient of price on time over the window (Greenwood et al. 2019 style),
    scaled by mean price. Used only to report the correlation with convexity."""
    t = np.arange(n, dtype=float) - (n - 1) / 2.0
    X = np.column_stack([np.ones(n), t, t ** 2])
    w = np.linalg.pinv(X)[2]                       # weights for the t^2 coefficient
    p = prices.astype(float).values
    c2 = np.full(len(p), np.nan)
    if len(p) >= n:
        c2[n - 1:] = np.convolve(p, w[::-1], mode="valid")
    mean = prices.rolling(n).mean().values
    return pd.Series(c2 / mean, index=prices.index)


def auto_lag(T: int) -> int:
    return int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0)))


def ols_hac(y, X, lags):
    """OLS with Newey-West (Bartlett) HAC covariance. Returns beta, cov, t, r2."""
    y = np.asarray(y, float)
    X = np.asarray(X, float)
    n, k = X.shape
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for l in range(1, lags + 1):
        w = 1.0 - l / (lags + 1.0)
        G = Xe[l:].T @ Xe[:-l]
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    t = np.divide(b, se, out=np.full_like(b, np.nan), where=se > 0)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - np.sum(e ** 2) / ss_tot if ss_tot > 0 else np.nan
    return b, V, t, r2


def zscore(a):
    a = np.asarray(a, float)
    s = a.std(ddof=1)
    return (a - a.mean()) / s if s > 0 else a * 0.0


def oos_r2_clark_west(x, y, pos, h):
    """Expanding-window predictive regression of y on x (Campbell-Thompson R2_OS,
    Clark-West MSPE-adjusted test). Training only uses observations whose forward
    return was already realised at forecast time. Returns (R2_OS, CW t, one-sided p)."""
    m = len(x)
    start = max(int(0.5 * m), 100)
    if m - start < 50:
        return np.nan, np.nan, np.nan
    cx, cy = np.cumsum(x), np.cumsum(y)
    cxx, cxy = np.cumsum(x * x), np.cumsum(x * y)
    r, rhat, rbar = [], [], []
    for j in range(start, m):
        k = np.searchsorted(pos, pos[j] - h, side="right") - 1   # last realised obs
        n = k + 1
        if n < 60:
            continue
        xb, yb = cx[k] / n, cy[k] / n
        sxx = cxx[k] - n * xb * xb
        if sxx <= 0:
            continue
        beta = (cxy[k] - n * xb * yb) / sxx
        r.append(y[j])
        rhat.append(yb + beta * (x[j] - xb))
        rbar.append(yb)
    if len(r) < 50:
        return np.nan, np.nan, np.nan
    r, rhat, rbar = map(np.array, (r, rhat, rbar))
    sse_m = np.sum((r - rhat) ** 2)
    sse_b = np.sum((r - rbar) ** 2)
    r2os = 1.0 - sse_m / sse_b
    f = (r - rbar) ** 2 - ((r - rhat) ** 2 - (rbar - rhat) ** 2)
    b, V, t, _ = ols_hac(f, np.ones((len(f), 1)), max(h, auto_lag(len(f))))
    p = 1.0 - sps.norm.cdf(t[0])
    return r2os, t[0], p


# ============================================================
# PER-ASSET ANALYSIS
# ============================================================

def analyze_window(prices: pd.Series, n: int) -> dict:
    con = convexity(prices, n)
    fwd = prices.shift(-n) / prices - 1.0           # forward n-day return
    lag = prices / prices.shift(n) - 1.0            # trailing n-day return (reversal control)
    acc = acceleration(prices, n)

    cur = con.dropna().iloc[-1]
    hist = con.dropna()
    pct = float((hist <= cur).mean() * 100.0)
    zc = float((cur - hist.mean()) / hist.std(ddof=1))

    res = {
        "n": n, "con_now": float(cur), "pctile": pct, "z": zc,
        "corr_acc": float(con.corr(acc)),
        "corr_lag": float(con.corr(lag)),
        "stats_ok": False,
    }

    df = pd.DataFrame({"x": con, "y": fwd, "lag": lag}).dropna()
    pos = np.array([prices.index.get_loc(i) for i in df.index])
    if len(df) < MIN_OBS:
        return res

    L = max(n, auto_lag(len(df)))
    x = zscore(df["x"].values)
    y = df["y"].values

    # --- predictive regression (paper: aggregate test, standardised x) ---
    X = np.column_stack([np.ones(len(x)), x])
    b, V, t, r2 = ols_hac(y, X, L)
    res.update(beta=b[1] * 100, beta_t=t[1], r2_is=r2 * 100)

    # --- controlling for trailing return (short-term reversal) ---
    X2 = np.column_stack([np.ones(len(x)), x, zscore(df["lag"].values)])
    b2, V2, t2, _ = ols_hac(y, X2, L)
    res.update(beta_ctrl=b2[1] * 100, beta_ctrl_t=t2[1])

    # --- out-of-sample ---
    r2os, cwt, cwp = oos_r2_clark_west(df["x"].values, y, pos, n)
    res.update(r2_os=r2os * 100 if np.isfinite(r2os) else np.nan, cw_t=cwt, cw_p=cwp)

    # --- expanding-window quintiles (no look-ahead): Q1 = lowest convexity ---
    xs = df["x"].values
    q = np.full(len(xs), -1)
    for i in range(WARMUP, len(xs)):
        rank = (xs[: i + 1] <= xs[i]).mean()
        q[i] = min(int(rank * 5), 4)
    m = q >= 0
    if m.sum() >= MIN_OBS // 2:
        D = np.column_stack([(q[m] == k).astype(float) for k in range(5)])
        yb = y[m]
        if (D.sum(axis=0) > 5).all():
            bq, Vq, tq, _ = ols_hac(yb, D, L)
            c = np.array([1, 0, 0, 0, -1.0])
            spread = c @ bq
            se = np.sqrt(c @ Vq @ c)
            res.update(
                q_means=bq * 100,
                q_counts=D.sum(axis=0).astype(int),
                spread=spread * 100,                  # Q1 - Q5, % per n-day holding period
                spread_t=spread / se if se > 0 else np.nan,
            )
        qnow = min(int(pct / 100.0 * 5), 4)
        sel = y[m][q[m] == qnow]
        if len(sel) >= 15:
            res["cond"] = {
                "qnow": qnow, "n": int(len(sel)),
                "mean": float(sel.mean() * 100), "hit": float((sel > 0).mean() * 100),
                "base_mean": float(y[m].mean() * 100), "base_hit": float((y[m] > 0).mean() * 100),
            }
    res["stats_ok"] = True
    res["nobs"] = len(df)
    return res


def analyze_asset(prices: pd.Series) -> dict:
    out = {"windows": {}}
    for n in WINDOWS:
        out["windows"][n] = analyze_window(prices, n)
    return out


def verdict(w: dict) -> str:
    """Paper predicts a NEGATIVE relation: high convexity -> lower future returns."""
    if not w.get("stats_ok"):
        return "insufficient data"
    t = w["beta_t"]
    if np.isfinite(t) and t <= -1.96:
        return "supported"
    if np.isfinite(t) and t >= 1.96:
        return "opposite sign"
    return "not significant"


# ============================================================
# DATA
# ============================================================

def _flatten(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def _to_close_series(df: pd.DataFrame, name: str) -> pd.Series:
    df = df.copy()
    cols = {c.lower(): c for c in df.columns}
    close_col = None
    for cand in ("adj close", "close", "last", "final", "closing", "close_price"):
        if cand in cols:
            close_col = cols[cand]
            break
    if close_col is None:
        raise ValueError(f"{name}: no close column in {list(df.columns)}")
    if not isinstance(df.index, pd.DatetimeIndex):
        for cand in ("date", "gdate", "g-date", "datetime"):
            if cand in cols:
                df.index = pd.to_datetime(df[cols[cand]])
                break
    s = pd.to_numeric(df[close_col], errors="coerce")
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index().dropna()
    s = s[s > 0]
    s.name = name
    return s


def fetch_gold_oz() -> pd.Series:
    import yfinance as yf
    for tk in ("GC=F", "XAUUSD=X"):
        try:
            df = yf.download(tk, period="12y", interval="1d", progress=False, auto_adjust=False)
            df = _flatten(df)
            if len(df) > 500:
                return _to_close_series(df, "gold_oz")
        except Exception as e:
            log.warning("yfinance %s failed: %s", tk, e)
    raise RuntimeError("gold ounce: no data from yfinance")


def fetch_tgju(slugs, name) -> pd.Series:
    import algotik_tse as att
    last = None
    for slug in slugs:
        try:
            df = att.get_currency(name=slug, limit=LOOKBACK_DAYS, date_format="gregorian",
                                  ascending=True, progress=False)
            if df is not None and len(df) > 100:
                log.info("%s: using TGJU slug %s (%d rows)", name, slug, len(df))
                return _to_close_series(df, name)
        except Exception as e:
            last = e
            log.warning("TGJU slug %s failed: %s", slug, e)
    raise RuntimeError(f"{name}: no TGJU data ({last})")


def fetch_ayar() -> pd.Series:
    import algotik_tse as att
    try:
        df = att.get_history(symbol=AYAR_SYMBOL, ins_code=AYAR_INS_CODE, asset_type="fund")
        s = _to_close_series(df, "ayar")
        if len(s) > 100:
            log.info("ayar: TSETMC history %d rows", len(s))
            return s
    except Exception as e:
        log.warning("Ayar TSETMC history failed: %s", e)
    log.info("ayar: falling back to TGJU ime_fund_ayar (short history)")
    return fetch_tgju(["ime_fund_ayar"], "ayar")


def load_prices() -> dict:
    loaders = {
        "gold_oz": fetch_gold_oz,
        "gold18": lambda: fetch_tgju(["geram18", "gold_18k", "18ayar"], "gold18"),
        "usd": lambda: fetch_tgju(["dollar", "price_dollar_rl", "usd"], "usd"),
        "ayar": fetch_ayar,
    }
    out = {}
    for key, fn in loaders.items():
        try:
            out[key] = fn()
        except Exception as e:
            log.error("asset %s skipped: %s", key, e)
    if not out:
        raise RuntimeError("no asset data could be loaded")
    return out


def synthetic_prices() -> dict:
    rng = np.random.default_rng(7)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=2600)
    out = {}
    for key, (mu, sg) in {"gold_oz": (0.0004, 0.010), "gold18": (0.0006, 0.012),
                          "usd": (0.0008, 0.008), "ayar": (0.0005, 0.011)}.items():
        n = 2600 if key != "ayar" else 700
        r = rng.normal(mu, sg, n)
        s = pd.Series(100 * np.exp(np.cumsum(r)), index=idx[-n:], name=key)
        out[key] = s
    return out


# ============================================================
# CHART
# ============================================================

def style_ax(ax):
    ax.set_facecolor(BG)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, lw=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def fmt_t(t):
    return "n/a" if t is None or not np.isfinite(t) else f"{t:+.2f}"


def build_chart(prices: dict, results: dict, path: str):
    keys = [a for a in ASSETS if a[0] in results]
    nrow = len(keys)
    fig = plt.figure(figsize=(18, 4.0 * nrow + 6.6), facecolor=BG)
    gs = GridSpec(nrow + 2, 3, figure=fig,
                  height_ratios=[0.55] + [1] * nrow + [1.55],
                  hspace=0.55, wspace=0.22, left=0.05, right=0.97, top=0.975, bottom=0.03)

    # header
    axh = fig.add_subplot(gs[0, :])
    axh.axis("off")
    now = datetime.now(TEHRAN).strftime("%Y-%m-%d %H:%M")
    axh.text(0, 0.80, "Price-Path Convexity Monitor", fontsize=30, fontweight="bold", color=INK,
             va="top")
    axh.text(0, 0.22, "Gulen & Woeppel (JFQA 2025): CON = [ (P1 + PN)/2 - mean(P1..PN) ] / [ (P1 + PN)/2 ]"
             "   |   daily closes, windows 5 / 10 / 21 days   |   paper signal: high convexity -> lower future return",
             fontsize=12, color=MUTED, va="top")
    axh.text(1, 0.80, f"SAINVEST_   {now} Tehran", fontsize=12, color=MUTED, ha="right", va="top")

    for r, (key, label, _fa) in enumerate(keys, start=1):
        p = prices[key]
        res = results[key]["windows"]
        w = res[PRIMARY_N]

        # ---- A: price path with chord & mean for the last PRIMARY_N closes
        ax = fig.add_subplot(gs[r, 0])
        style_ax(ax)
        tail = p.iloc[-(PRIMARY_N * 3):]
        ax.plot(tail.index, tail.values, color=INK, lw=1.4)
        win = p.iloc[-PRIMARY_N:]
        ax.plot(win.index, win.values, color=BLUE, lw=2.6)
        ax.plot([win.index[0], win.index[-1]], [win.iloc[0], win.iloc[-1]], color=AMBER, lw=1.8, ls="--",
                label="chord P1-PN")
        mid = (win.iloc[0] + win.iloc[-1]) / 2
        ax.hlines(win.mean(), win.index[0], win.index[-1], color=RED, lw=1.8, label="mean price")
        ax.scatter([win.index[len(win) // 2]], [mid], color=AMBER, zorder=5, s=36)
        ax.set_title(f"{label}\nlast {PRIMARY_N} closes (blue): chord vs mean", loc="left",
                     fontsize=12, color=INK, fontweight="bold")
        ax.legend(frameon=False, fontsize=9, loc="best")
        ax.tick_params(axis="x", rotation=25)

        # ---- B: convexity history with percentile bands
        ax = fig.add_subplot(gs[r, 1])
        style_ax(ax)
        con = convexity(p, PRIMARY_N).dropna()
        ch = con.iloc[-756:]
        lo, hi = np.percentile(con, 20), np.percentile(con, 80)
        ax.fill_between(ch.index, lo, hi, color=GRID, alpha=0.6, label="20-80th pctile band")
        ax.plot(ch.index, ch.values, color=INK, lw=1.1)
        ax.axhline(0, color=MUTED, lw=0.8)
        colr = RED if w["pctile"] >= 80 else (TEAL if w["pctile"] <= 20 else AMBER)
        ax.scatter([ch.index[-1]], [ch.iloc[-1]], color=colr, s=70, zorder=5)
        state = "CONVEX" if w["pctile"] >= 80 else ("CONCAVE" if w["pctile"] <= 20 else "near-linear")
        ax.set_title(f"{PRIMARY_N}d convexity  now {w['con_now']:+.3f}  |  pctile {w['pctile']:.0f}  |  "
                     f"z {w['z']:+.1f}  ->  {state}", loc="left", fontsize=12, color=colr, fontweight="bold")
        ax.legend(frameon=False, fontsize=9, loc="upper left")
        ax.tick_params(axis="x", rotation=25)

        # ---- C: forward return by convexity quintile (grouped by window)
        ax = fig.add_subplot(gs[r, 2])
        style_ax(ax)
        have = [n for n in WINDOWS if res[n].get("q_means") is not None]
        if have:
            width = 0.8 / len(have)
            shades = {5: "#9DB7D1", 10: "#5B86B0", 21: "#2F5D8C"}
            for gi, n in enumerate(have):
                qm = res[n]["q_means"]
                xs = np.arange(5) + gi * width - 0.4 + width / 2
                ax.bar(xs, qm, width=width * 0.92, color=shades[n], label=f"{n}d")
            ax.axhline(0, color=INK, lw=0.8)
            ax.set_xticks(range(5))
            ax.set_xticklabels(["Q1\nlow CON", "Q2", "Q3", "Q4", "Q5\nhigh CON"], fontsize=9)
            ax.set_ylabel("mean fwd return, % per holding period", fontsize=9, color=MUTED)
            sp = "  ".join(f"{n}d {res[n]['spread']:+.2f}% (t {fmt_t(res[n]['spread_t'])})" for n in have)
            ax.set_title(f"Fwd return by convexity quintile\nQ1-Q5:  {sp}", loc="left", fontsize=10.5,
                         color=INK, fontweight="bold")
            ax.legend(frameon=False, fontsize=9, ncol=3, loc="best")
        else:
            ax.axis("off")
            ax.text(0.5, 0.5, "insufficient history\nfor quintile test", ha="center", va="center",
                    fontsize=13, color=MUTED, transform=ax.transAxes)

    # ---- table
    axt = fig.add_subplot(gs[nrow + 1, :])
    axt.axis("off")
    cols = ["Asset", "Win", "CON now", "Pctile", "Beta %/1SD", "t (HAC)", "t (ctrl lag ret)",
            "R2 IS %", "R2 OOS %", "CW p", "Q1-Q5 %", "t", "Obs", "Paper sign?"]
    rows = []
    for key, label, _fa in keys:
        short = label.split(" (")[0]
        for n in WINDOWS:
            w = results[key]["windows"][n]
            if w.get("stats_ok"):
                rows.append([short, f"{n}d", f"{w['con_now']:+.3f}", f"{w['pctile']:.0f}",
                             f"{w['beta']:+.2f}", fmt_t(w["beta_t"]), fmt_t(w["beta_ctrl_t"]),
                             f"{w['r2_is']:.2f}",
                             "n/a" if not np.isfinite(w["r2_os"]) else f"{w['r2_os']:+.2f}",
                             "n/a" if not np.isfinite(w["cw_p"]) else f"{w['cw_p']:.2f}",
                             "n/a" if w.get("spread") is None else f"{w['spread']:+.2f}",
                             fmt_t(w.get("spread_t")), f"{w['nobs']}", verdict(w)])
            else:
                rows.append([short, f"{n}d", f"{w['con_now']:+.3f}", f"{w['pctile']:.0f}"] + ["-"] * 9 +
                            ["insufficient data"])
    tb = axt.table(cellText=rows, colLabels=cols, loc="upper center", cellLoc="center")
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    tb.scale(1, 1.55)
    for (ri, ci), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if ri == 0:
            cell.set_facecolor(INK)
            cell.get_text().set_color("white")
            cell.get_text().set_fontweight("bold")
        else:
            cell.set_facecolor("#FFFDF7" if (ri - 1) // len(WINDOWS) % 2 == 0 else "#F3ECDA")
            cell.get_text().set_color(INK)
            if ci == len(cols) - 1:
                v = rows[ri - 1][-1]
                cell.get_text().set_color(TEAL if v == "supported" else RED if v == "opposite sign" else MUTED)
                cell.get_text().set_fontweight("bold")
    axt.text(0, -0.02,
             "Beta: slope of forward n-day return on standardised convexity, Newey-West HAC t-stats. "
             "'ctrl lag ret' adds the trailing n-day return (short-term reversal control). "
             "R2 OOS: expanding window, Campbell-Thompson; CW p: Clark-West one-sided. "
             "Q1-Q5: expanding-window quintiles, no look-ahead. 'supported' = beta t <= -1.96 (paper's sign).\n"
             "Single-asset time-series test; the paper's evidence is cross-sectional (stocks) and S&P 500 aggregate. "
             "Statistical analysis, not investment advice.",
             fontsize=9.5, color=MUTED, va="top", transform=axt.transAxes, wrap=True)

    fig.savefig(path, dpi=110, facecolor=BG)
    plt.close(fig)


# ============================================================
# TELEGRAM
# ============================================================

def build_caption(results: dict, missing=()) -> str:
    """Short, decision-oriented caption: direction, historical backtest in the same state, confidence."""
    lines = ["📐 <b>انحنای مسیر قیمت — سیگنال ماهانه (۲۱ روزه)</b>", ""]
    for key, _en, fa in ASSETS:
        if key not in results:
            continue
        w = results[key]["windows"][PRIMARY_N]
        pc = w["pctile"]
        if pc >= 80:
            em, state, call = "🔴", "محدب", "تمایل به اصلاح"
        elif pc <= 20:
            em, state, call = "🟢", "مقعر", "تمایل به صعود"
        else:
            em, state, call = "⚪", "خنثی", "بدون سیگنال"
        lines.append(f"{em} <b>{fa}</b> — {state} (صدک {pc:.0f}) ← <b>{call}</b>")

        c = w.get("cond")
        if c:
            lines.append(f"   بک‌تست: در شرایط مشابه میانگین بازده ۲۱ روز بعد {c['mean']:+.1f}٪ "
                         f"(کل تاریخ {c['base_mean']:+.1f}٪)، مثبت‌شدن {c['hit']:.0f}٪ موارد (n={c['n']})")
        if call != "بدون سیگنال":
            v = verdict(w)
            conf = {"supported": "قوی (معنادار آماری)", "not significant": "ضعیف (معنادار نیست)",
                    "opposite sign": "برعکس مقاله؛ اتکا نکنید", "insufficient data": "داده کم"}[v]
            lines.append(f"   اعتبار سیگنال: {conf}")
        lines.append("")
    for fa in missing:
        lines.append(f"⚠️ {fa}: داده در دسترس نبود")
    lines.append("آزمون سری‌زمانی روی هر دارایی؛ مقاله اصلی روی سهام است. توصیه خرید/فروش نیست.")
    return "\n".join(lines).strip()[:1020]


def send_photo(path: str, caption: str):
    token, chat = os.environ["BOT_TOKEN"], os.environ["CHAT_ID"]
    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": chat, "caption": caption, "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        log.error("Telegram error: %s", r.text)
    r.raise_for_status()


# ============================================================
# MAIN
# ============================================================

def main(argv):
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    synthetic = "--synthetic" in argv
    send = not synthetic and "--no-send" not in argv

    prices = synthetic_prices() if synthetic else load_prices()
    results = {k: analyze_asset(p) for k, p in prices.items()}

    for k, r in results.items():
        for n, w in r["windows"].items():
            log.info("%s %2dd CON=%+.4f pct=%.0f beta_t=%s verdict=%s", k, n, w["con_now"],
                     w["pctile"], fmt_t(w.get("beta_t")), verdict(w))

    build_chart(prices, results, OUT_PNG)
    missing = [fa for k, _en, fa in ASSETS if k not in results]
    caption = build_caption(results, missing)
    print(caption)
    if send:
        send_photo(OUT_PNG, caption)
        print("Sent to Telegram.")


if __name__ == "__main__":
    main(sys.argv[1:])
