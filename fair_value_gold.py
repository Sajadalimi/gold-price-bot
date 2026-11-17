"""
SAINVEST_ | Gold Fair Value Agent  (v2 — chart report)
=======================================================
Daily multivariate fair-value model for gold (COMEX futures GC=F).

What changed vs v1
------------------
1. OUTPUT: one clean chart image (5 panels) + short Persian caption + one
   short Persian "simple explanation" message. (v1 was a long text report.)
2. BUG FIX: v1 forward-filled gold onto weekends/holidays, creating duplicate
   rows (2922 "trading days" for ~8y). Now the calendar is gold's own trading
   days, so horizons (5/10/20/60) are real trading days and the sample size
   is honest.
3. MODEL: log-price regression (gold vs log of price-type drivers) with
   Ridge as the primary estimator (handles collinearity) and OLS as a
   cross-check. Window 504d (~2y), refit daily, fully out-of-sample.
4. MORE DRIVERS (11 -> up to 15):
   + real 10Y yield & 10Y breakeven straight from FRED (TIP proxies are the
     fallback), + yield-curve slope (10Y-2Y), + USD/CNY (Asian demand),
   + MOVE (rates volatility), + credit-risk proxy (HYG/IEF).
   Optional drivers that fail to download are dropped automatically.
5. HONESTY METRICS: analog-day results are always shown next to the
   unconditional baseline, plus out-of-sample accuracy (MAPE) and the
   rank-correlation between "cheapness" and forward return (signal quality).

Env vars: BOT_TOKEN, CHAT_ID
Deps: numpy pandas requests yfinance statsmodels scikit-learn scipy matplotlib
"""

import os
import sys
import html
import math
import warnings
from io import StringIO
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.linear_model import RidgeCV
from scipy.stats import spearmanr

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

LOOKBACK_YEARS = 10
ROLLING_WINDOW = 504            # ~2 trading years
FORWARD_HORIZONS = [5, 10, 20, 60]
MIN_ANALOGS = 15
# Floor on alpha: leave-one-out CV on autocorrelated prices favours
# under-regularisation, so we only search moderately strong shrinkage.
RIDGE_ALPHAS = np.logspace(0.5, 3.5, 20)
CHART_FILE = "gold_fair_value_report.png"

TZ_TEHRAN = timezone(timedelta(hours=3, minutes=30))

YF_TICKERS = {
    "gold": ["GC=F", "XAUUSD=X"],
    "dxy": ["DX-Y.NYB", "DX=F"],
    "us10y": ["^TNX"],
    "us13w": ["^IRX"],
    "vix": ["^VIX"],
    "sp500": ["^GSPC"],
    "oil": ["CL=F"],
    "silver": ["SI=F"],
    "copper": ["HG=F"],
    "btc": ["BTC-USD"],
    # optional / used for proxies and extra drivers
    "tip": ["TIP"],
    "ief": ["IEF"],
    "hyg": ["HYG"],
    "move": ["^MOVE"],
    "cny": ["CNY=X"],
}
YF_OPTIONAL = {"tip", "ief", "hyg", "move", "cny"}

FRED_SERIES = {
    "real_yield": "DFII10",   # 10Y TIPS real yield
    "breakeven": "T10YIE",    # 10Y breakeven inflation
    "us2y": "DGS2",           # 2Y Treasury yield
}

LABEL_EN = {
    "nominal_yield": "US 10Y yield",
    "short_yield": "US 3M yield (Fed stance)",
    "real_yield": "US 10Y real yield",
    "breakeven": "Inflation expectations",
    "curve": "Curve slope (10Y-2Y)",
    "dxy": "US Dollar Index",
    "usdcny": "USD/CNY",
    "vix": "VIX",
    "move": "MOVE (rates vol)",
    "credit": "Credit risk (HYG/IEF)",
    "sp500": "S&P 500",
    "oil": "WTI crude",
    "silver": "Silver",
    "copper": "Copper",
    "btc": "Bitcoin",
}
LABEL_FA = {
    "nominal_yield": "بازده ۱۰ساله آمریکا",
    "short_yield": "بازده ۳ماهه (سیاست فدرال‌رزرو)",
    "real_yield": "بازده واقعی ۱۰ساله",
    "breakeven": "انتظارات تورمی",
    "curve": "شیب منحنی بازده (۱۰ساله منهای ۲ساله)",
    "dxy": "شاخص دلار (DXY)",
    "usdcny": "نرخ دلار/یوان",
    "vix": "شاخص ترس (VIX)",
    "move": "نوسان بازار اوراق (MOVE)",
    "credit": "ریسک اعتباری (HYG/IEF)",
    "sp500": "شاخص S&P 500",
    "oil": "نفت WTI",
    "silver": "نقره",
    "copper": "مس",
    "btc": "بیت‌کوین",
}

# Chart palette (SAINVEST_ light/cream theme)
BG = "#FBF7EE"
PANEL = "#FFFFFF"
INK = "#1F2933"
MUTED = "#7B8794"
GOLD = "#C9A227"
BLUE = "#1F6FB2"
GREEN = "#2E9E6B"
RED = "#C8473E"
GRID = "#E6E0D2"


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def _fetch_yf_close(name, candidates, start, end):
    for ticker in candidates:
        try:
            data = yf.download(ticker, start=start, end=end, interval="1d",
                               auto_adjust=True, progress=False)
            if data is None or data.empty:
                continue
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            close = data["Close"].dropna()
            if len(close) > 200:
                close.name = name
                print(f"  {name}: {ticker} ({len(close)} rows)")
                return close
        except Exception as e:
            print(f"  {name}: {ticker} failed ({e})")
    return None


def _fetch_fred(series_id, start):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(StringIO(r.text))
    dates = pd.to_datetime(df.iloc[:, 0])
    vals = pd.to_numeric(df[series_id], errors="coerce")
    s = pd.Series(vals.values, index=dates).dropna()
    return s[s.index >= pd.Timestamp(start)]


def fetch_all_data():
    end = datetime.now(timezone.utc).replace(tzinfo=None)
    start = end - timedelta(days=int(365.25 * LOOKBACK_YEARS))
    s_str, e_str = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")

    print("Fetching Yahoo Finance data...")
    series = {}
    for name, cands in YF_TICKERS.items():
        s = _fetch_yf_close(name, cands, s_str, e_str)
        if s is None:
            if name in YF_OPTIONAL:
                print(f"  {name}: unavailable -> optional, skipped")
                continue
            raise RuntimeError(f"Required series '{name}' could not be downloaded")
        series[name] = s

    print("Fetching FRED data...")
    for name, sid in FRED_SERIES.items():
        try:
            s = _fetch_fred(sid, s_str)
            if len(s) > 200:
                s.name = name
                series[name] = s
                print(f"  {name}: FRED {sid} ({len(s)} rows)")
        except Exception as e:
            print(f"  {name}: FRED {sid} failed ({e}) -> fallback proxy")

    df = pd.DataFrame(series).sort_index().ffill()
    # Calendar = gold's own trading days (fixes the v1 weekend-duplication bug)
    df = df.reindex(series["gold"].index)
    return df


def _clean_yield(s):
    # Yahoo has quoted ^TNX both as 4.15 and as 41.5 at different times
    return s.where(s <= 20, s / 10.0)


def build_features(df):
    """Returns (feature frame incl. log_gold & gold_px, predictor names)."""
    f = pd.DataFrame(index=df.index)
    f["gold_px"] = df["gold"]
    f["log_gold"] = np.log(df["gold"])

    nominal = _clean_yield(df["us10y"])
    short = _clean_yield(df["us13w"])
    f["nominal_yield"] = nominal
    f["short_yield"] = short

    if "real_yield" in df:
        f["real_yield"] = df["real_yield"]
    elif "tip" in df:
        f["real_yield"] = np.log(df["tip"])          # inverse proxy

    if "breakeven" in df:
        f["breakeven"] = df["breakeven"]
    elif "tip" in df and "ief" in df:
        f["breakeven"] = np.log(df["tip"] / df["ief"])

    f["curve"] = nominal - (df["us2y"] if "us2y" in df else short)

    f["dxy"] = np.log(df["dxy"])
    if "cny" in df:
        f["usdcny"] = np.log(df["cny"])
    f["vix"] = df["vix"]
    if "move" in df:
        f["move"] = df["move"]
    if "hyg" in df and "ief" in df:
        f["credit"] = np.log(df["hyg"] / df["ief"])
    f["sp500"] = np.log(df["sp500"])
    f["oil"] = np.log(df["oil"].clip(lower=1.0))      # 2020 negative print
    f["silver"] = np.log(df["silver"])
    f["copper"] = np.log(df["copper"])
    f["btc"] = np.log(df["btc"])

    predictors = [c for c in LABEL_EN if c in f.columns]
    f = f[["gold_px", "log_gold"] + predictors].replace([np.inf, -np.inf], np.nan).dropna()
    return f, predictors


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def rolling_fair_value(feat, predictors, window):
    """Daily-refit, fully out-of-sample. Primary = Ridge (standardised),
    cross-check = OLS. Everything is in log-price space."""
    X = feat[predictors].values
    y = feat["log_gold"].values
    n = len(feat)

    fv_r = np.full(n, np.nan)
    fv_o = np.full(n, np.nan)
    sigma = np.full(n, np.nan)
    final = None

    for t in range(window, n):
        Xtr, ytr = X[t - window:t], y[t - window:t]
        mu, sd = Xtr.mean(0), Xtr.std(0, ddof=1)
        sd[sd == 0] = 1.0
        ym, ysd = ytr.mean(), ytr.std(ddof=1)
        Xs, ys = (Xtr - mu) / sd, (ytr - ym) / ysd
        xt = (X[t] - mu) / sd

        ridge = RidgeCV(alphas=RIDGE_ALPHAS).fit(Xs, ys)
        pred_r = ridge.predict(xt[None, :])[0]
        res_r = ys - ridge.predict(Xs)

        A = np.column_stack([np.ones(window), Xs])
        beta, *_ = np.linalg.lstsq(A, ys, rcond=None)
        pred_o = beta[0] + xt @ beta[1:]

        fv_r[t] = pred_r * ysd + ym
        fv_o[t] = pred_o * ysd + ym
        sigma[t] = res_r.std(ddof=1) * ysd

        if t == n - 1:
            r2 = 1 - res_r.var(ddof=1) / ys.var(ddof=1)
            final = {
                "coef": ridge.coef_, "xt": xt, "ysd": ysd,
                "alpha": float(ridge.alpha_), "r2": float(r2),
                "window_X": feat[predictors].iloc[t - window:t],
            }

    res = pd.DataFrame({
        "price": feat["gold_px"],
        "fv": np.exp(fv_r),
        "fv_ols": np.exp(fv_o),
        "sigma": sigma,
    }, index=feat.index).dropna()
    res["resid"] = np.log(res["price"]) - np.log(res["fv"])
    res["z"] = res["resid"] / res["sigma"]
    return res, final


def driver_contributions(final, predictors):
    """Signed contribution of each driver to today's fair value vs the
    window-average fair value, in log-% points (~ % of price)."""
    c = final["coef"] * final["xt"] * final["ysd"] * 100.0
    return pd.Series(c, index=predictors)


def compute_vif(window_X):
    X = sm.add_constant(window_X)
    out = {}
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        out[col] = variance_inflation_factor(X.values, i)
    return pd.Series(out).sort_values(ascending=False)


def half_life(resid):
    r = resid.dropna()
    lag, now = r.shift(1).dropna(), r.iloc[1:]
    b = sm.OLS(now.values, sm.add_constant(lag.values)).fit().params[1]
    if b <= 0 or b >= 1:
        return float("nan")
    return -math.log(2) / math.log(b)


def analog_analysis(res, horizons):
    z = res["z"]
    az = np.abs(z)
    mag = np.select([az < 0.5, az < 1.0, az < 2.0], [0, 1, 2], 3)
    bucket = pd.Series(mag * np.sign(z), index=z.index)
    target = bucket.iloc[-1]

    out, base = {}, {}
    for h in horizons:
        fwd = (res["price"].shift(-h) / res["price"] - 1.0)
        valid = fwd.notna()
        allv = fwd[valid]
        base[h] = {"win": float((allv > 0).mean()), "mean": float(allv.mean())}
        sel = fwd[valid & (bucket == target)]
        if len(sel) >= MIN_ANALOGS:
            out[h] = {
                "n": len(sel), "mean": float(sel.mean()),
                "median": float(sel.median()), "win": float((sel > 0).mean()),
                "p25": float(sel.quantile(0.25)), "p75": float(sel.quantile(0.75)),
            }
        else:
            out[h] = {"n": len(sel)}
    return out, base


def signal_quality(res, h=20):
    fwd = (res["price"].shift(-h) / res["price"] - 1.0)
    m = fwd.notna()
    ic, _ = spearmanr(res.loc[m, "z"], fwd[m])
    return float(ic)


def analyze(raw):
    feat, predictors = build_features(raw)
    print(f"Dataset: {len(feat)} trading days, {len(predictors)} drivers, "
          f"{feat.index.min().date()} -> {feat.index.max().date()}")
    window = min(ROLLING_WINDOW, max(120, len(feat) - 300))
    if len(feat) < window + 150:
        raise RuntimeError("Not enough aligned history to run the model")

    res, final = rolling_fair_value(feat, predictors, window)
    contrib = driver_contributions(final, predictors)
    vif = compute_vif(final["window_X"])
    analog, base = analog_analysis(res, FORWARD_HORIZONS)
    ic = signal_quality(res, 20)

    try:
        adf_p = float(adfuller(res["resid"].dropna(), autolag="AIC")[1])
    except Exception:
        adf_p = float("nan")

    last = res.iloc[-1]
    meta = {
        "date": datetime.now(TZ_TEHRAN).strftime("%Y-%m-%d"),
        "n_days": len(feat), "n_pred": len(predictors), "window": window,
        "price": float(last["price"]), "fv": float(last["fv"]),
        "fv_ols": float(last["fv_ols"]), "sigma": float(last["sigma"]),
        "z": float(last["z"]), "dev": float(last["price"] / last["fv"] - 1.0),
        "ols_gap": float(last["fv_ols"] / last["fv"] - 1.0),
        "mape": float((res["price"] / res["fv"] - 1.0).abs().tail(504).mean()),
        "ic": ic, "adf_p": adf_p, "half_life": half_life(res["resid"]),
        "r2": final["r2"], "alpha": final["alpha"],
        "high_vif": int((vif > 10).sum()),
    }
    return res, contrib, analog, base, meta


# --------------------------------------------------------------------------
# Interpretation helpers
# --------------------------------------------------------------------------
def classify(z):
    az = abs(z)
    side = "گران" if z > 0 else "ارزان"
    if az < 0.5:
        return "⚪", "نزدیک به ارزش منصفانه"
    if az < 1.0:
        return ("🟠" if z > 0 else "🟢"), f"کمی {side}"
    if az < 2.0:
        return ("🔴" if z > 0 else "🟢"), f"به‌طور محسوس {side}"
    return ("🔴🔴" if z > 0 else "🟢🟢"), f"بسیار {side} (سطح آماری نادر)"


def status_color(z):
    az = abs(z)
    if az < 0.5:
        return MUTED
    return RED if z > 0 else GREEN


def signal_tier(ic):
    s = -ic   # negative correlation (cheap -> higher return) is the "right" sign
    if s < 0.05:
        return "ضعیف"
    if s < 0.15:
        return "متوسط"
    return "خوب"


def edge_at(analog, base, h):
    a = analog.get(h, {})
    if a.get("n", 0) < MIN_ANALOGS or "win" not in a:
        return None
    return (a["win"] - base[h]["win"]) * 100.0


def interpretation(meta, analog, base):
    z, dev = meta["z"], meta["dev"]
    if abs(z) < 0.5:
        return "قیمت نزدیک به ارزش مدل است؛ از نظر ارزش‌گذاری سیگنال خاصی وجود ندارد."
    side = "پایین‌تر" if z < 0 else "بالاتر"
    text = f"قیمت {abs(dev) * 100:.1f}٪ {side} از ارزش منصفانه مدل است."
    e = edge_at(analog, base, 20)
    if e is None:
        return text + " نمونه تاریخی مشابه برای قضاوت کافی نیست."
    confirm = (z < 0 and e > 3) or (z > 0 and e < -3)
    if confirm:
        text += " در موارد مشابه تاریخی، ۲۰ روز بعد معمولاً به‌سمت بازگشت به ارزش منصفانه حرکت شده است."
    else:
        text += (" اما در موارد مشابه تاریخی، این انحراف به‌تنهایی برتری قابل‌توجهی نسبت به حالت عادی "
                 "نشان نداده؛ آن را سیگنال کمکی ببینید، نه قطعی.")
    return text


# --------------------------------------------------------------------------
# Chart
# --------------------------------------------------------------------------
def _style_ax(ax):
    ax.set_facecolor(PANEL)
    ax.grid(True, color=GRID, linewidth=0.8, alpha=0.9)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(colors=INK, labelsize=9)


def make_chart(res, contrib, analog, base, meta, path):
    fig = plt.figure(figsize=(12, 14.5), facecolor=BG)
    gs = GridSpec(4, 2, figure=fig, height_ratios=[1.05, 3.3, 2.6, 2.4],
                  hspace=0.50, wspace=0.22, left=0.07, right=0.97, top=0.96, bottom=0.085)
    col = status_color(meta["z"])
    usd = FuncFormatter(lambda v, _: f"${v:,.0f}")

    # ---- Header / KPI strip
    axh = fig.add_subplot(gs[0, :])
    axh.axis("off")
    axh.set_xlim(0, 1)
    axh.set_ylim(0, 1)
    axh.text(0.0, 1.0, "SAINVEST_  |  Gold Fair Value Model", fontsize=19,
             fontweight="bold", color=INK, va="top")
    axh.text(1.0, 1.0, meta["date"], fontsize=11, color=MUTED, va="top", ha="right")
    kpis = [
        ("GOLD (GC=F)", f"${meta['price']:,.0f}", INK),
        ("MODEL FAIR VALUE", f"${meta['fv']:,.0f}", BLUE),
        ("DEVIATION", f"{meta['dev'] * 100:+.1f}%", col),
        ("Z-SCORE", f"{meta['z']:+.2f} σ", col),
    ]
    for i, (lab, val, c) in enumerate(kpis):
        x0 = i * 0.25 + 0.005
        axh.add_patch(FancyBboxPatch((x0, 0.02), 0.235, 0.58, boxstyle="round,pad=0.005,rounding_size=0.02",
                                     facecolor=PANEL, edgecolor=GRID, linewidth=1.2))
        axh.text(x0 + 0.1175, 0.46, lab, ha="center", fontsize=9, color=MUTED, fontweight="bold")
        axh.text(x0 + 0.1175, 0.16, val, ha="center", fontsize=20, color=c, fontweight="bold")

    # ---- Panel 1: price vs fair value with bands
    ax1 = fig.add_subplot(gs[1, :])
    _style_ax(ax1)
    d = res.tail(300)
    for k, a in [(2, 0.10), (1, 0.18)]:
        ax1.fill_between(d.index, d["fv"] * np.exp(-k * d["sigma"]), d["fv"] * np.exp(k * d["sigma"]),
                         color=GOLD, alpha=a, linewidth=0,
                         label=f"±{k}σ band")
    ax1.plot(d.index, d["fv"], color=BLUE, linewidth=1.8, linestyle="--", label="Fair value (Ridge)")
    ax1.plot(d.index, d["price"], color=INK, linewidth=2.0, label="Gold price")
    ax1.scatter([d.index[-1]], [d["price"].iloc[-1]], color=col, s=70, zorder=5)
    ax1.annotate(f"${meta['price']:,.0f}", (d.index[-1], d["price"].iloc[-1]),
                 textcoords="offset points", xytext=(-12, 16), ha="right",
                 fontsize=10, fontweight="bold", color=col,
                 bbox=dict(boxstyle="round,pad=0.25", fc=PANEL, ec=GRID))
    ax1.set_title("Gold vs model fair value (last 300 sessions)", loc="left",
                  fontsize=12, fontweight="bold", color=INK)
    ax1.yaxis.set_major_formatter(usd)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax1.legend(loc="upper left", fontsize=9, frameon=False, ncol=4)

    # ---- Panel 2: z-score history
    ax2 = fig.add_subplot(gs[2, 0])
    _style_ax(ax2)
    zd = res["z"].tail(750)
    ax2.axhspan(1, 4, color=RED, alpha=0.07)
    ax2.axhspan(-4, -1, color=GREEN, alpha=0.07)
    for lv, ls in [(0, "-"), (1, ":"), (-1, ":"), (2, "--"), (-2, "--")]:
        ax2.axhline(lv, color=MUTED, linewidth=0.9, linestyle=ls, alpha=0.8)
    ax2.plot(zd.index, zd.values, color=BLUE, linewidth=1.4)
    ax2.scatter([zd.index[-1]], [zd.iloc[-1]], color=col, s=60, zorder=5)
    lim = max(3.0, float(np.nanmax(np.abs(zd.values))) + 0.3)
    ax2.set_ylim(-lim, lim)
    ax2.set_title("Valuation Z-score (expensive ↑ / cheap ↓)", loc="left",
                  fontsize=12, fontweight="bold", color=INK)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))

    # ---- Panel 3: drivers
    ax3 = fig.add_subplot(gs[2, 1])
    _style_ax(ax3)
    top = contrib.reindex(contrib.abs().sort_values(ascending=False).index).head(9)[::-1]
    colors = [GREEN if v > 0 else RED for v in top.values]
    ax3.barh([LABEL_EN[k] for k in top.index], top.values, color=colors, alpha=0.9)
    ax3.axvline(0, color=INK, linewidth=1)
    span = float(np.abs(top.values).max()) if len(top) else 1.0
    for i, v in enumerate(top.values):
        ax3.text(v + (0.03 * span if v >= 0 else -0.03 * span), i, f"{v:+.1f}%",
                 va="center", ha="left" if v >= 0 else "right", fontsize=8.5, color=INK)
    ax3.set_xlim(-span * 1.3, span * 1.3)
    ax3.set_title("What drives fair value (% vs 2-yr average)", loc="left",
                  fontsize=12, fontweight="bold", color=INK)
    ax3.tick_params(axis="y", labelsize=8.5)

    # ---- Panels 4/5: history after similar readings vs baseline
    hs = FORWARD_HORIZONS
    x = np.arange(len(hs))
    w = 0.38
    ticklabels = [f"{h}d\n(n={analog[h]['n']})" for h in hs]

    ax4 = fig.add_subplot(gs[3, 0])
    _style_ax(ax4)
    b_win = [base[h]["win"] * 100 for h in hs]
    a_win = [analog[h]["win"] * 100 if "win" in analog[h] else np.nan for h in hs]
    ax4.bar(x - w / 2, b_win, w, color=MUTED, alpha=0.55, label="All days (baseline)")
    ax4.bar(x + w / 2, np.nan_to_num(a_win), w, color=GOLD, label="Similar readings")
    for i in range(len(hs)):
        ax4.text(x[i] - w / 2, b_win[i] + 1, f"{b_win[i]:.0f}%", ha="center", fontsize=8.5, color=MUTED)
        if not np.isnan(a_win[i]):
            ax4.text(x[i] + w / 2, a_win[i] + 1, f"{a_win[i]:.0f}%", ha="center",
                     fontsize=9, fontweight="bold", color=INK)
        else:
            ax4.text(x[i] + w / 2, 2, "n/a", ha="center", fontsize=8.5, color=MUTED)
    ax4.axhline(50, color=INK, linewidth=0.8, linestyle=":")
    ax4.set_ylim(0, 100)
    ax4.set_xticks(x)
    ax4.set_xticklabels(ticklabels, fontsize=9)
    ax4.set_title("Probability gold is higher after N sessions", loc="left",
                  fontsize=12, fontweight="bold", color=INK)
    ax4.legend(fontsize=8.5, frameon=False, loc="upper center", ncol=2)

    ax5 = fig.add_subplot(gs[3, 1])
    _style_ax(ax5)
    b_mean = [base[h]["mean"] * 100 for h in hs]
    a_mean = [analog[h]["mean"] * 100 if "mean" in analog[h] else np.nan for h in hs]
    ax5.bar(x - w / 2, b_mean, w, color=MUTED, alpha=0.55, label="All days (baseline)")
    ax5.bar(x + w / 2, np.nan_to_num(a_mean), w, color=BLUE, label="Similar readings")
    for i in range(len(hs)):
        ax5.text(x[i] - w / 2, b_mean[i], f"{b_mean[i]:+.1f}%", ha="center",
                 va="bottom" if b_mean[i] >= 0 else "top", fontsize=8.5, color=MUTED)
        if not np.isnan(a_mean[i]):
            ax5.text(x[i] + w / 2, a_mean[i], f"{a_mean[i]:+.1f}%", ha="center",
                     va="bottom" if a_mean[i] >= 0 else "top", fontsize=9, fontweight="bold", color=INK)
    ax5.axhline(0, color=INK, linewidth=1)
    ax5.set_xticks(x)
    ax5.set_xticklabels(ticklabels, fontsize=9)
    ax5.set_title("Average return after N sessions", loc="left",
                  fontsize=12, fontweight="bold", color=INK)
    ax5.legend(fontsize=8.5, frameon=False, loc="best")

    fig.text(0.07, 0.015,
             f"Ridge regression on {meta['n_pred']} macro/market drivers · {meta['window']}-day rolling window · "
             f"daily refit, out-of-sample · avg. fair-value error (2y): {meta['mape'] * 100:.1f}%.  "
             f"Statistical analysis only, not investment advice.",
             fontsize=8, color=MUTED, ha="left")

    fig.savefig(path, dpi=140, facecolor=BG)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Persian messages (no channel handle at the end — standing rule)
# --------------------------------------------------------------------------
def build_caption(meta, analog, base):
    emoji, label = classify(meta["z"])
    a20, a60 = analog.get(20, {}), analog.get(60, {})
    lines = [
        "🥇 <b>ارزش منصفانه طلا | SAINVEST_</b>",
        f"📅 {meta['date']}",
        "",
        f"قیمت فعلی: <b>${meta['price']:,.0f}</b>  |  ارزش منصفانه: <b>${meta['fv']:,.0f}</b>",
        f"انحراف: <b>{meta['dev'] * 100:+.1f}٪</b>  |  Z-Score: <b>{meta['z']:+.2f}σ</b>",
        f"{emoji} <b>{html.escape(label)}</b>",
    ]
    if "win" in a20 and "win" in a60:
        lines.append(
            f"احتمال رشد ۲۰ روزه: <b>{a20['win'] * 100:.0f}٪</b> (حالت عادی {base[20]['win'] * 100:.0f}٪) | "
            f"۶۰ روزه: <b>{a60['win'] * 100:.0f}٪</b> (حالت عادی {base[60]['win'] * 100:.0f}٪)"
        )
    lines += ["", f"💡 {html.escape(interpretation(meta, analog, base))}"]
    return "\n".join(lines)[:1000]


def build_details(contrib, analog, base, meta):
    ups = contrib[contrib > 0].sort_values(ascending=False).head(3)
    downs = contrib[contrib < 0].sort_values().head(3)

    def fmt_drivers(s):
        return "\n".join(f"  • {html.escape(LABEL_FA[k])}: {v:+.1f}٪" for k, v in s.items()) or "  —"

    lines = ["<b>📌 توضیح ساده</b>",
             "مدل با نگاه به ۲ سال اخیر بازارهای مرتبط (نرخ بهره، دلار، ریسک، فلزات، نفت و…) حساب می‌کند "
             "«با توجه به شرایط امروز، قیمت منطقی طلا چقدر است». فاصله قیمت واقعی تا این عدد، "
             "همان «ارزان/گران بودن» است.",
             "",
             "<b>🔧 عوامل مؤثر بر ارزش منصفانه امروز</b>",
             "بالابرنده (به نفع طلا):", fmt_drivers(ups),
             "پایین‌آورنده (به ضرر طلا):", fmt_drivers(downs),
             "",
             "<b>📊 تاریخ در شرایط مشابه چه گفته؟</b>"]
    for h in FORWARD_HORIZONS:
        a = analog[h]
        if "win" in a:
            lines.append(
                f"• {h} روز بعد: میانگین {a['mean'] * 100:+.1f}٪ (عادی {base[h]['mean'] * 100:+.1f}٪) | "
                f"رشد در {a['win'] * 100:.0f}٪ موارد (عادی {base[h]['win'] * 100:.0f}٪) | n={a['n']}"
            )
        else:
            lines.append(f"• {h} روز بعد: نمونه مشابه کافی نیست")
    lines.append("<i>نمونه‌ها همپوشان‌اند؛ تعداد دوره‌های مستقل واقعی کمتر از n است.</i>")

    hl = meta["half_life"]
    hl_txt = f"حدود {hl:.0f} روز معاملاتی" if not math.isnan(hl) else "قابل تخمین نیست"
    tier = signal_tier(meta["ic"])
    lines += [
        "",
        "<b>✅ اعتبار مدل</b>",
        f"• خطای میانگین ارزش منصفانه در ۲ سال اخیر (خارج از نمونه): {meta['mape'] * 100:.1f}٪",
        f"• کیفیت سیگنال «ارزانی ← بازده ۲۰ روز بعد»: <b>{tier}</b> (همبستگی رتبه‌ای {meta['ic']:+.2f})",
        f"• نیمه‌عمر بازگشت انحراف به میانگین: {hl_txt}",
        f"• تأیید مدل دوم (OLS): ارزش منصفانه {meta['ols_gap'] * 100:+.1f}٪ نسبت به Ridge",
        f"• تعداد متغیرهای مدل: {meta['n_pred']} | همخطی بالا در {meta['high_vif']} متغیر (با Ridge کنترل شده)",
        "",
        "⚠️ <i>تحلیل آماری بر پایه داده تاریخی است و توصیه سرمایه‌گذاری نیست. "
        "شوک‌های خبری و ژئوپلیتیک می‌توانند رابطه‌ها را تغییر دهند.</i>",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Telegram
# --------------------------------------------------------------------------
def _check_env():
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError("BOT_TOKEN / CHAT_ID environment variables are not set.")


def send_photo(path, caption):
    _check_env()
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


def send_message(text):
    _check_env()
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    while text:
        chunk = text[:4000]
        if len(text) > 4000:
            cut = chunk.rfind("\n")
            chunk = chunk[:cut] if cut > 0 else chunk
        r = requests.post(url, data={"chat_id": CHAT_ID, "text": chunk, "parse_mode": "HTML",
                                     "disable_web_page_preview": True}, timeout=30)
        if r.status_code != 200:
            print("Telegram error:", r.text)
        r.raise_for_status()
        text = text[len(chunk):].lstrip("\n")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    raw = fetch_all_data()
    res, contrib, analog, base, meta = analyze(raw)

    make_chart(res, contrib, analog, base, meta, CHART_FILE)
    caption = build_caption(meta, analog, base)
    details = build_details(contrib, analog, base, meta)
    print(caption)
    print(details)

    send_photo(CHART_FILE, caption)
    send_message(details)
    print("Report sent to Telegram successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

