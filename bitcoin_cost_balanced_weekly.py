#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SAINVEST_ | Bitcoin Weekly: All-in Production Cost & Balanced Price Models
===========================================================================
Runs every Monday (GitHub Actions). Produces TWO charts (light/cream theme,
English axis labels — same convention as the other SAINVEST_ reports):

  1) Bitcoin: All-in production cost vs weekly average price
  2) Bitcoin: Balanced Price vs weekly average price

Each chart carries the same four elements as the reference images:
  - BTC weekly average price
  - the fundamental curve (all-in cost / Balanced Price)
  - power-law regression      ln(y) = a + b * ln(t)     t = days since genesis
  - exponential regression    ln(y) = a + k * t         -> CAGR
  - info box: spot | weekly avg | equations | R^2 | fair value now

Then it sends the two images to Telegram as an album, followed by a long
Persian analysis message (valuation ratios, deviation z-scores, historical
analog forward-returns, miner-stress indicators, key levels, composite score).

DATA (no API key needed)
------------------------
- Coin Metrics Community API : PriceUSD, CapRealUSD, CapMrktCurUSD, SplyCur,
                               HashRate  (+ auto-discovery of a Coin-Days-
                               Destroyed metric, if the community catalog has one)
- blockchain.info            : hash-rate fallback
- yfinance (BTC-USD)         : spot price (falls back to last daily close)

MODEL NOTES  (read before trusting the numbers)
-----------------------------------------------
* All-in production cost is a MODEL, not an observed series:
      energy_cost/BTC = hashrate_TH * fleet_J_per_TH(t) * 24h * $/kWh
                        / daily_block_subsidy_BTC
      all_in          = energy_cost * ALL_IN_MULTIPLIER      (hardware
                        amortisation + hosting + opex + financing)
      then smoothed with a trailing COST_SMOOTH_DAYS mean.
  The fleet-efficiency anchors, electricity price and multiplier below are
  ASSUMPTIONS — tune EFFICIENCY_ANCHORS / ELECTRICITY_USD_KWH /
  ALL_IN_MULTIPLIER (or the same-named env vars) to calibrate.

* Balanced Price (David Puell) = Realized Price - Transferred Price, with
      Transferred Price = cumsum(CDD * price) / (supply * market_age_days)
  This needs daily Coin Days Destroyed. If the community API exposes it, the
  true Balanced Price is used. If not, the script falls back to Delta Price
  ((Realized Cap - Average Cap) / Supply) — the technical-analysis proxy for
  Balanced Price — and says so in the chart legend/title and in the report.

ENV
---
  BOT_TOKEN, CHAT_ID        Telegram (if missing: charts are saved, text printed)
  ELECTRICITY_USD_KWH       default 0.05
  ALL_IN_MULTIPLIER         default 1.30
"""

import os
import sys
import json
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

TZ_TEHRAN = timezone(timedelta(hours=3, minutes=30))
NOW_UTC = pd.Timestamp.now(tz="UTC").tz_localize(None)

GENESIS = pd.Timestamp("2009-01-03")
DATA_START = "2010-07-18"                     # first Coin Metrics BTC price day
CHART_START = pd.Timestamp("2014-01-01")      # same as the reference charts
PROJECTION_END = pd.Timestamp(year=NOW_UTC.year + 1, month=12, day=31)

ELECTRICITY_USD_KWH = float(os.getenv("ELECTRICITY_USD_KWH", "0.05"))
ALL_IN_MULTIPLIER = float(os.getenv("ALL_IN_MULTIPLIER", "1.30"))
COST_SMOOTH_DAYS = 90

# Fleet-average mining efficiency (J/TH) at 1 January of each year — ASSUMPTIONS.
EFFICIENCY_ANCHORS = {
    2014: 1500.0, 2015: 600.0, 2016: 300.0, 2017: 160.0, 2018: 110.0,
    2019: 85.0, 2020: 70.0, 2021: 55.0, 2022: 45.0, 2023: 38.0,
    2024: 31.0, 2025: 26.0, 2026: 22.0, 2027: 19.5, 2028: 17.5,
}

# (start_date, block subsidy in BTC). Next halving date is an estimate.
SUBSIDY_SCHEDULE = [
    ("2009-01-03", 50.0), ("2012-11-28", 25.0), ("2016-07-09", 12.5),
    ("2020-05-11", 6.25), ("2024-04-20", 3.125), ("2028-04-17", 1.5625),
]
BLOCKS_PER_DAY = 144

FORWARD_WEEKS = (4, 13, 26, 52)
ANALOG_FRACTION = 0.15          # nearest 15% of history by ratio distance

CM_BASE = "https://community-api.coinmetrics.io/v4"

REPORT_DIR = "reports"
CHART1 = os.path.join(REPORT_DIR, "btc_all_in_cost_vs_price.png")
CHART2 = os.path.join(REPORT_DIR, "btc_balanced_price_vs_price.png")

# Light / cream theme (brand convention)
BG = "#FBF6EA"
GRID = "#E3DAC6"
INK = "#1F2A44"
PRICE_C = "#1F2A44"
COST_C = "#E08A00"
BAL_C = "#0F7B6C"
PL_C = "#B3261E"
EXP_C = "#5C6B8A"


# ============================================================
# HTTP / DATA
# ============================================================
def cm_timeseries(metrics, start=DATA_START):
    """Coin Metrics community time series (daily), paginated."""
    url = f"{CM_BASE}/timeseries/asset-metrics"
    params = {
        "assets": "btc", "metrics": ",".join(metrics), "frequency": "1d",
        "start_time": start, "page_size": 10000,
    }
    rows, next_url = [], None
    while True:
        r = requests.get(next_url or url, params=None if next_url else params, timeout=90)
        if r.status_code != 200:
            raise RuntimeError(f"Coin Metrics HTTP {r.status_code} for {metrics}: {r.text[:200]}")
        j = r.json()
        rows.extend(j.get("data", []))
        next_url = j.get("next_page_url")
        if not next_url:
            break
    if not rows:
        raise RuntimeError(f"Coin Metrics returned no rows for {metrics}")
    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None).dt.normalize()
    df = df.drop(columns=[c for c in ("asset",) if c in df.columns]).set_index("time")
    df = df.apply(pd.to_numeric, errors="coerce")
    return df[~df.index.duplicated(keep="last")].sort_index()


def cm_metric(name):
    """One community metric as a Series, or None if unavailable (403 = paid metric)."""
    try:
        s = cm_timeseries([name])[name].dropna()
        print(f"  {name}: OK ({len(s)} days)")
        return s
    except Exception as e:
        print(f"  {name}: unavailable -> {e}")
        return None


def fetch_core():
    """PriceUSD / CapMrktCurUSD / CapRealUSD / SplyCur from the community API.
    CapRealUSD (and sometimes SplyCur) can be paid-only, so they are rebuilt from
    identities when missing:
        realized cap = market cap / MVRV        (CapMVRVCur is community)
        supply       = market cap / price
    """
    print("Fetching price / market cap / MVRV / supply from Coin Metrics...")
    price = cm_metric("PriceUSD")
    capm = cm_metric("CapMrktCurUSD")
    capr = cm_metric("CapRealUSD")
    mvrv = cm_metric("CapMVRVCur")
    supply = cm_metric("SplyCur")

    if capr is None and capm is not None and mvrv is not None:
        capr = (capm / mvrv).dropna()
        print("  CapRealUSD rebuilt as CapMrktCurUSD / CapMVRVCur")
    if supply is None and capm is not None and price is not None:
        supply = (capm / price).dropna()
        print("  SplyCur rebuilt as CapMrktCurUSD / PriceUSD")
    if capm is None and price is not None and supply is not None:
        capm = (price * supply).dropna()

    missing = [n for n, v in (("PriceUSD", price), ("CapMrktCurUSD", capm),
                              ("CapRealUSD", capr), ("SplyCur", supply)) if v is None]
    if missing:
        raise RuntimeError(f"Could not obtain required series from Coin Metrics: {missing}")

    return pd.DataFrame({"PriceUSD": price, "CapMrktCurUSD": capm,
                         "CapRealUSD": capr, "SplyCur": supply})


def fetch_hashrate_th():
    """Daily hash rate in TH/s (unit auto-detected)."""
    hr = None
    try:
        print("Fetching hash rate from Coin Metrics...")
        hr = cm_timeseries(["HashRate"])["HashRate"].dropna()
    except Exception as e:
        print(f"  Coin Metrics HashRate failed: {e}")

    if hr is None or hr.empty:
        print("Fetching hash rate from blockchain.info...")
        r = requests.get(
            "https://api.blockchain.info/charts/hash-rate",
            params={"timespan": "all", "format": "json", "sampled": "true"}, timeout=60)
        r.raise_for_status()
        vals = r.json()["values"]
        hr = pd.Series(
            [float(v["y"]) for v in vals],          # raw unit; detected below
            index=pd.to_datetime([v["x"] for v in vals], unit="s").normalize(),
        )
        hr = hr[~hr.index.duplicated(keep="last")].sort_index()
        hr = hr.resample("D").mean().interpolate()

    last = float(hr.iloc[-1])
    if last > 1e15:          # H/s
        hr_th = hr / 1e12
        unit = "H/s"
    elif last > 1e11:        # GH/s
        hr_th = hr / 1e3
        unit = "GH/s"
    else:                    # already TH/s
        hr_th = hr
        unit = "TH/s"
    print(f"  hash rate unit detected: {unit}; latest = {float(hr_th.iloc[-1]) / 1e6:,.0f} EH/s")
    return hr_th


def fetch_cdd():
    """Try to find a Coin-Days-Destroyed metric in the Coin Metrics community
    catalog. Returns a daily Series (coin-days) or None."""
    try:
        r = requests.get(f"{CM_BASE}/catalog/asset-metrics", params={"assets": "btc"}, timeout=60)
        r.raise_for_status()
        entries = r.json().get("data", [])
        candidates = []
        for e in entries:
            name = str(e.get("metric", ""))
            blob = " ".join(str(e.get(k, "")) for k in ("metric", "full_name", "display_name", "description")).lower()
            if name.upper() == "CDD" or "coin days destroyed" in blob or "coindays destroyed" in blob \
                    or "coin-days destroyed" in blob:
                candidates.append(name)
        print(f"  CDD candidates in community catalog: {candidates}")
        for name in candidates:
            try:
                s = cm_timeseries([name])[name].dropna()
                if len(s) > 1000:
                    print(f"  using CDD metric: {name}")
                    return s
            except Exception as e:
                print(f"  {name} failed: {e}")
    except Exception as e:
        print(f"  CDD discovery failed: {e}")
    return None


def fetch_spot(fallback):
    try:
        import yfinance as yf
        df = yf.download("BTC-USD", period="5d", interval="1d", progress=False, auto_adjust=True)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        v = float(df["Close"].dropna().iloc[-1])
        if v > 0:
            return v
    except Exception as e:
        print(f"  yfinance spot failed ({e}); using last daily close")
    return float(fallback)


# ============================================================
# SERIES CONSTRUCTION
# ============================================================
def subsidy_series(index):
    vals = np.full(len(index), np.nan)
    for start, sub in SUBSIDY_SCHEDULE:
        vals[np.asarray(index >= pd.Timestamp(start))] = sub
    return pd.Series(vals, index=index)


def efficiency_series(index):
    """Log-linear interpolation of fleet J/TH between January-1st anchors."""
    yrs = sorted(EFFICIENCY_ANCHORS)
    x = np.array([(pd.Timestamp(year=y, month=1, day=1) - GENESIS).days for y in yrs], float)
    y = np.log([EFFICIENCY_ANCHORS[k] for k in yrs])
    xi = np.asarray((pd.DatetimeIndex(index) - GENESIS).days, dtype=float)
    return pd.Series(np.exp(np.interp(xi, x, y)), index=index)


def build_cost_series(hashrate_th):
    """All-in production cost per BTC (USD), daily, smoothed."""
    idx = hashrate_th.index
    eff = efficiency_series(idx)
    kwh_day = hashrate_th * eff * 24.0 / 1000.0        # TH/s * J/TH = W ; W*24h/1000 = kWh/day
    energy_usd_day = kwh_day * ELECTRICITY_USD_KWH
    btc_day = subsidy_series(idx) * BLOCKS_PER_DAY
    energy_per_btc = energy_usd_day / btc_day
    all_in = energy_per_btc * ALL_IN_MULTIPLIER
    all_in = all_in.rolling(COST_SMOOTH_DAYS, min_periods=30).mean()
    return all_in.dropna(), energy_per_btc, eff


def build_balanced_series(core, cdd):
    """Returns (series, label, is_proxy)."""
    price = core["PriceUSD"]
    supply = core["SplyCur"]
    realized_price = core["CapRealUSD"] / supply

    if cdd is not None:
        d = pd.DataFrame({"cdd": cdd, "p": price, "s": supply}).dropna()
        age_days = (d.index - d.index[0]).days.astype(float) + 1.0
        transferred = (d["cdd"] * d["p"]).cumsum() / (d["s"] * age_days)
        bal = (realized_price.reindex(d.index) - transferred).dropna()
        return bal[bal > 0], "Balanced Price", False

    avg_cap = core["CapMrktCurUSD"].expanding().mean()
    delta_price = (core["CapRealUSD"] - avg_cap) / supply
    return delta_price[delta_price > 0].dropna(), "Balanced Price (Delta-Price proxy)", True


def to_weekly(s):
    return s.resample("W-SUN").mean().dropna()


# ============================================================
# REGRESSION
# ============================================================
def _r2(y, yhat):
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    return 1 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def days_since_genesis(dates):
    return np.asarray((pd.DatetimeIndex(dates) - GENESIS).days, dtype=float)


def fit_models(weekly, start=CHART_START):
    s = weekly[(weekly.index >= start) & (weekly > 0)].dropna()
    t = days_since_genesis(s.index)
    y = np.log(s.values)

    b, a = np.polyfit(np.log(t), y, 1)
    r2_pl = _r2(y, a + b * np.log(t))

    k, c = np.polyfit(t, y, 1)
    r2_ex = _r2(y, c + k * t)

    return {
        "pl": {"a": a, "b": b, "r2": r2_pl,
               "fn": lambda dates, a=a, b=b: np.exp(a + b * np.log(days_since_genesis(dates)))},
        "ex": {"c": c, "k": k, "r2": r2_ex, "cagr": float(np.exp(k * 365.25) - 1),
               "fn": lambda dates, c=c, k=k: np.exp(c + k * days_since_genesis(dates))},
        "fit_index": s.index,
    }


def fv_at(models, kind, date):
    return float(models[kind]["fn"](pd.DatetimeIndex([date]))[0])


# ============================================================
# CHART
# ============================================================
def _usd_fmt(v, _pos=None):
    if v >= 1000:
        return f"${v:,.0f}"
    return f"${v:g}"


def make_chart(path, title, metric_label, metric_color, metric_w, price_w, models,
               spot, wk_avg, metric_now, metric_name_short, is_proxy=False):
    os.makedirs(REPORT_DIR, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 7), dpi=150)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)

    p = price_w[price_w.index >= CHART_START]
    m = metric_w[metric_w.index >= CHART_START]

    proj_idx = pd.date_range(CHART_START, PROJECTION_END, freq="W-SUN")

    ax.plot(p.index, p.values, color=PRICE_C, lw=1.3, label="BTC weekly average price", zorder=3)
    ax.plot(m.index, m.values, color=metric_color, lw=2.6, label=metric_label, zorder=4)
    ax.plot(proj_idx, models["pl"]["fn"](proj_idx), color=PL_C, lw=1.8, ls="--",
            label="Power-law regression", zorder=2)
    ax.plot(proj_idx, models["ex"]["fn"](proj_idx), color=EXP_C, lw=1.8, ls=":",
            label="Exponential time regression", zorder=2)

    last_data = min(p.index.max(), m.index.max())
    ax.axvspan(last_data, PROJECTION_END, color="#EFE5CC", alpha=0.55, zorder=1, lw=0)
    ax.text(last_data + pd.Timedelta(days=12), 0.015, "projection", transform=ax.get_xaxis_transform(),
            fontsize=8.5, color="#8A7B57", style="italic")

    ax.set_yscale("log")
    lo = min(p.min(), m.min()) * 0.8
    end_idx = pd.DatetimeIndex([PROJECTION_END])
    hi = max(p.max(), m.max(), float(models["pl"]["fn"](end_idx)[0]),
             float(models["ex"]["fn"](end_idx)[0])) * 1.5
    ax.set_ylim(10 ** np.floor(np.log10(lo)), hi)
    ax.yaxis.set_major_locator(LogLocator(base=10, numticks=12))
    ax.yaxis.set_major_formatter(FuncFormatter(_usd_fmt))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(CHART_START, PROJECTION_END)
    ax.set_ylabel("USD (log scale)", color=INK, fontsize=11)
    ax.set_title(title, color=INK, fontsize=16, fontweight="bold", pad=14)
    ax.grid(which="major", color=GRID, lw=0.8, alpha=0.95)
    ax.grid(which="minor", axis="y", color=GRID, lw=0.4, alpha=0.35)
    ax.grid(which="minor", axis="x", visible=False)
    ax.tick_params(colors=INK)
    for sp in ax.spines.values():
        sp.set_color(GRID)

    leg = ax.legend(loc="upper left", frameon=True, facecolor=BG, edgecolor=GRID, fontsize=10)
    for t_ in leg.get_texts():
        t_.set_color(INK)

    pl, ex = models["pl"], models["ex"]
    fv_pl_now = fv_at(models, "pl", NOW_UTC)
    box = (
        f"Spot {spot:,.0f} | Weekly avg {wk_avg:,.0f}\n"
        f"{metric_name_short} ${metric_now:,.0f}\n"
        f"Power law: ln(y) = {pl['a']:.3f} + {pl['b']:.3f} ln(t)   R\u00b2={pl['r2']:.3f}\n"
        f"Exponential CAGR {ex['cagr'] * 100:.1f}%/yr   R\u00b2={ex['r2']:.3f}\n"
        f"Power-law fair value now ${fv_pl_now:,.0f}"
    )
    ax.text(0.985, 0.02, box, transform=ax.transAxes, ha="right", va="bottom", fontsize=9.5,
            color=INK, family="DejaVu Sans Mono",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#FFFFFF", edgecolor=GRID, alpha=0.92), zorder=6)

    foot = "SAINVEST_  |  t.me/GoldSAinvest   (t = days since genesis block)"
    if is_proxy:
        foot += "   |   Balanced Price shown via Delta-Price proxy"
    fig.text(0.012, 0.012, foot, fontsize=8.5, color="#8A7B57")

    fig.tight_layout(rect=[0, 0.025, 1, 1])
    fig.savefig(path, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved: {path}")


# ============================================================
# ANALYTICS
# ============================================================
def pct_rank(series, value):
    s = series.dropna()
    return float((s <= value).mean() * 100) if len(s) else float("nan")


def deviation_stats(price_w, metric_w, models, kind):
    """Deviation of PRICE from a regression fitted on the metric."""
    fv_hist = pd.Series(models[kind]["fn"](price_w.index), index=price_w.index)
    dev = np.log(price_w / fv_hist)
    dev = dev[dev.index >= CHART_START].dropna()
    cur = float(dev.iloc[-1])
    sd = float(dev.std())
    return {
        "dev_pct": float(np.exp(cur) - 1) * 100,
        "z": cur / sd if sd > 0 else float("nan"),
        "pct_rank": pct_rank(dev, cur),
    }


def analog_forward(price_w, ratio_w):
    df = pd.DataFrame({"p": price_w, "r": np.log(ratio_w)}).dropna()
    df = df[df.index >= CHART_START]
    cur = float(df["r"].iloc[-1])
    out = {}
    for h in FORWARD_WEEKS:
        fwd = df["p"].shift(-h) / df["p"] - 1
        pool = pd.DataFrame({"r": df["r"], "f": fwd}).dropna()
        if len(pool) < 40:
            out[h] = None
            continue
        d = (pool["r"] - cur).abs()
        samp = pool.loc[d <= d.quantile(ANALOG_FRACTION), "f"]
        if len(samp) < 8:
            out[h] = None
            continue
        out[h] = {
            "n": int(len(samp)), "win": float((samp > 0).mean() * 100),
            "median": float(samp.median() * 100),
            "p25": float(samp.quantile(0.25) * 100), "p75": float(samp.quantile(0.75) * 100),
        }
    return out


def composite_score(pcts):
    v = [x for x in pcts if not np.isnan(x)]
    return float(np.mean(v)) if v else float("nan")


def score_label(s):
    if s < 15:
        return "🟢🟢 ارزش‌گذاری بسیار پایین (ناحیه کف تاریخی)"
    if s < 35:
        return "🟢 ارزان نسبت به مدل‌ها"
    if s < 65:
        return "⚪ منصفانه / نزدیک به میانگین مدل‌ها"
    if s < 85:
        return "🟠 گران نسبت به مدل‌ها"
    return "🔴 بسیار گران (ناحیه داغ تاریخی)"


# ============================================================
# REPORT (Persian, Telegram HTML)
# ============================================================
def usd(x):
    return f"${x:,.0f}"


def sp(x, nd=1):
    return f"{x:+.{nd}f}%"


def fwd_lines(fwd):
    labels = {4: "۴ هفته", 13: "۱۳ هفته (~۳ ماه)", 26: "۲۶ هفته (~۶ ماه)", 52: "۵۲ هفته (~۱ سال)"}
    lines = []
    for h in FORWARD_WEEKS:
        r = fwd.get(h)
        if r is None:
            lines.append(f"• {labels[h]}: نمونه کافی نیست")
        else:
            lines.append(
                f"• {labels[h]}: احتمال بازده مثبت {r['win']:.0f}٪ | میانه {sp(r['median'], 0)} | "
                f"بازه ۲۵–۷۵٪: {sp(r['p25'], 0)} تا {sp(r['p75'], 0)} (n={r['n']})"
            )
    return lines


def build_report(ctx):
    L = []
    a = L.append
    date_str = datetime.now(TZ_TEHRAN).strftime("%Y-%m-%d")

    spot, wk = ctx["spot"], ctx["wk_avg"]
    cost, bal = ctx["cost_now"], ctx["bal_now"]

    a("🟠 <b>گزارش هفتگی بیت‌کوین | هزینه تولید و Balanced Price</b>")
    a(f"📅 {date_str} (دوشنبه) | SAINVEST_")
    a("")

    # ---- 1. snapshot
    a("<b>۱) وضعیت لحظه‌ای</b>")
    a(f"💰 قیمت لحظه‌ای: <b>{usd(spot)}</b> | میانگین ۷ روز اخیر: {usd(wk)}")
    a(f"⛏️ هزینه تولید All-in (مدل): <b>{usd(cost)}</b> → قیمت به هزینه: <b>{spot / cost:.2f}x</b> "
      f"(حاشیه سود ماینرها {sp((spot / cost - 1) * 100)})")
    bal_name = "Balanced Price" if not ctx["bal_proxy"] else "Balanced Price (پروکسی Delta Price)"
    a(f"⚖️ {bal_name}: <b>{usd(bal)}</b> → قیمت به Balanced: <b>{spot / bal:.2f}x</b>")
    if ctx["bal_proxy"]:
        a("<i>توجه: داده Coin Days Destroyed در دسترس نبود؛ به‌جای Balanced Price واقعی از Delta Price "
          "(پروکسی تکنیکالِ استاندارد آن) استفاده شده و مقیاسش با Balanced واقعی متفاوت است.</i>")
    a("")

    # ---- 2. regression models
    a("<b>۲) مدل‌های رگرسیون (ارزش منصفانه امروز و آینده)</b>")
    for tag, m in (("هزینه تولید", ctx["m_cost"]), ("Balanced", ctx["m_bal"])):
        pl, ex = m["pl"], m["ex"]
        a(f"▫️ <b>{tag}</b>")
        a(f"   Power-law: ارزش منصفانه امروز {usd(fv_at(m, 'pl', NOW_UTC))} | +۶ ماه {usd(fv_at(m, 'pl', NOW_UTC + pd.Timedelta(days=182)))} "
          f"| +۱ سال {usd(fv_at(m, 'pl', NOW_UTC + pd.Timedelta(days=365)))} (R²={pl['r2']:.3f}, شیب b={pl['b']:.2f})")
        a(f"   Exponential: امروز {usd(fv_at(m, 'ex', NOW_UTC))} | +۱ سال {usd(fv_at(m, 'ex', NOW_UTC + pd.Timedelta(days=365)))} "
          f"(CAGR {ex['cagr'] * 100:.1f}٪/سال, R²={ex['r2']:.3f})")
    a("<i>نکته: توان (b) در power-law در طول زمان کاهش می‌یابد؛ رشد نمایی بلندمدت را بیش‌برآورد و power-law را محافظه‌کارانه‌تر بدانید.</i>")
    a("")

    # ---- 3. deviations
    a("<b>۳) انحراف قیمت از مدل‌ها (در مقیاس لگاریتمی)</b>")
    rows = [
        ("Power-law هزینه تولید", ctx["dev_cost_pl"]),
        ("Exponential هزینه تولید", ctx["dev_cost_ex"]),
        ("Power-law Balanced", ctx["dev_bal_pl"]),
        ("Exponential Balanced", ctx["dev_bal_ex"]),
    ]
    for name, d in rows:
        a(f"• {name}: {sp(d['dev_pct'])} | z={d['z']:+.2f} | صدک تاریخی {d['pct_rank']:.0f}٪")
    a(f"• نسبت قیمت/هزینه تولید: صدک تاریخی {ctx['pct_ratio_cost']:.0f}٪ | نسبت قیمت/Balanced: صدک تاریخی {ctx['pct_ratio_bal']:.0f}٪")
    a("")

    # ---- 4. composite
    a("<b>۴) امتیاز ترکیبی ارزش‌گذاری</b>")
    a(f"میانگین صدک‌های ۶ شاخص بالا: <b>{ctx['score']:.0f} از ۱۰۰</b>")
    a(score_label(ctx["score"]))
    a("(۰ = ارزان‌ترین وضعیت تاریخی، ۱۰۰ = گران‌ترین؛ محاسبه درون‌نمونه‌ای از ۲۰۱۴ تا امروز)")
    a("")

    # ---- 5. analogs
    a("<b>۵) بک‌تست تاریخی (هفته‌های مشابه از نظر نسبت قیمت به هزینه تولید)</b>")
    L.extend(fwd_lines(ctx["fwd_cost"]))
    a("")
    a("<b>۶) بک‌تست تاریخی (هفته‌های مشابه از نظر نسبت قیمت به Balanced)</b>")
    L.extend(fwd_lines(ctx["fwd_bal"]))
    a("<i>پنجره‌ها هم‌پوشان‌اند؛ تعداد نمونه مستقل واقعی کمتر از n است. این‌ها فراوانی تاریخی‌اند، نه پیش‌بینی.</i>")
    a("")

    # ---- 7. miner stress
    a("<b>۷) وضعیت ماینرها و شبکه</b>")
    a(f"• هش‌ریت: {ctx['hash_eh']:,.0f} EH/s | تغییر ۳۰ روزه {sp(ctx['hash_chg30'])} | ۹۰ روزه {sp(ctx['hash_chg90'])}")
    a(f"• تغییر هزینه تولید مدل در ۹۰ روز اخیر: {sp(ctx['cost_chg90'])}")
    if spot < cost:
        a("🔴 قیمت زیر هزینه تولید است: فشار فروش ماینرها/ورشکستگی ماینرهای ضعیف‌تر محتمل است (تاریخاً نزدیک کف‌های چرخه‌ای، اما تایید نمی‌کند کف همین‌جاست).")
    elif spot < cost * 1.15:
        a("🟠 قیمت تا ۱۵٪ بالاتر از هزینه تولید است: حاشیه سود ماینرها بسیار نازک است.")
    else:
        a("🟢 حاشیه سود ماینرها مثبت و قابل‌توجه است.")
    a("")

    # ---- 8. levels
    a("<b>۸) سطوح کلیدی مدل‌ها (از بالا به پایین)</b>")
    for name, val in ctx["levels"]:
        a(f"• {name}: {usd(val)} ({sp((val / spot - 1) * 100)} نسبت به قیمت فعلی)")
    a("")

    # ---- 9. decision aid
    a("<b>۹) چطور از این گزارش برای تصمیم استفاده کنیم</b>")
    a("• هم‌گرایی: هرچه قیمت هم‌زمان نزدیک/زیر هزینه تولید، Balanced و power-law باشد، سیگنال ارزش‌گذاری قوی‌تر است؛ واگرایی بین مدل‌ها یعنی اطمینان کمتر.")
    a("• فاصله بین Balanced Price و هزینه تولید، ناحیه‌ای است که تاریخاً در کف‌های چرخه‌ای بیشتر بررسی می‌شود؛ سطح‌های زیر آن (Balanced / Exponential) سناریوی ریسک‌محور را نشان می‌دهند. حجم پوزیشن و حد ضرر را بر همین اساس تنظیم کنید.")
    a("• بالا بودن امتیاز ترکیبی به‌معنی سیگنال فروش قطعی نیست؛ در روندهای قوی قیمت مدت‌ها بالای مدل‌ها می‌ماند.")
    a("• این مدل‌ها افق میان‌مدت تا بلندمدت (ماه تا سال) را می‌سنجند و برای تایمینگ کوتاه‌مدت ابزار مناسبی نیستند؛ با مدیریت ریسک و حجم پوزیشن ترکیب کنید.")
    a("")
    a(f"ℹ️ فرضیات هزینه تولید: برق {ELECTRICITY_USD_KWH:.3f}$/kWh، ضریب All-in ×{ALL_IN_MULTIPLIER:.2f}، "
      f"راندمان ناوگان از جدول فرضی (اکنون ≈ {ctx['eff_now']:.0f} J/TH)، میانگین متحرک {COST_SMOOTH_DAYS} روزه. "
      "هزینه تولید مدل تخمینی است، نه رقم رسمی.")
    a("⚠️ این گزارش تحلیل آماری/مدلی است و توصیه سرمایه‌گذاری محسوب نمی‌شود.")
    a("")
    a("📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>")
    return "\n".join(L)


def build_caption(ctx):
    return (
        "🟠 <b>بیت‌کوین | هزینه تولید و Balanced Price</b>\n"
        f"💰 {usd(ctx['spot'])} | ⛏️ هزینه تولید {usd(ctx['cost_now'])} ({ctx['spot'] / ctx['cost_now']:.2f}x) | "
        f"⚖️ Balanced {usd(ctx['bal_now'])} ({ctx['spot'] / ctx['bal_now']:.2f}x)\n"
        f"🎯 امتیاز ترکیبی ارزش‌گذاری: {ctx['score']:.0f}/100\n"
        "تحلیل کامل در پیام بعدی 👇"
    )


# ============================================================
# TELEGRAM
# ============================================================
def send_album(paths, caption):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMediaGroup"
    files, media = {}, []
    handles = []
    try:
        for i, p in enumerate(paths):
            fh = open(p, "rb")
            handles.append(fh)
            files[f"photo{i}"] = fh
            item = {"type": "photo", "media": f"attach://photo{i}"}
            if i == 0:
                item["caption"] = caption[:1024]
                item["parse_mode"] = "HTML"
            media.append(item)
        r = requests.post(url, data={"chat_id": CHAT_ID, "media": json.dumps(media)}, files=files, timeout=120)
        if r.status_code != 200:
            print("Telegram album error:", r.text)
        r.raise_for_status()
    finally:
        for fh in handles:
            fh.close()


def send_text(text):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    max_len, chunks = 4000, []
    while text:
        if len(text) <= max_len:
            chunks.append(text)
            break
        cut = text.rfind("\n", 0, max_len)
        cut = cut if cut > 0 else max_len
        chunks.append(text[:cut])
        text = text[cut:]
    for ch in chunks:
        r = requests.post(url, data={"chat_id": CHAT_ID, "text": ch, "parse_mode": "HTML",
                                     "disable_web_page_preview": True}, timeout=30)
        if r.status_code != 200:
            print("Telegram text error:", r.text)
        r.raise_for_status()


# ============================================================
# MAIN
# ============================================================
def main():
    print("🚀 Starting weekly Bitcoin cost / Balanced Price analysis...")
    core = fetch_core()
    core = core.dropna(subset=["PriceUSD", "CapRealUSD", "SplyCur"])
    hashrate = fetch_hashrate_th()
    cdd = fetch_cdd()

    price_d = core["PriceUSD"]
    cost_d, energy_per_btc, eff = build_cost_series(hashrate)
    bal_d, bal_label, bal_proxy = build_balanced_series(core, cdd)

    price_w, cost_w, bal_w = to_weekly(price_d), to_weekly(cost_d), to_weekly(bal_d)

    m_cost = fit_models(cost_w)
    m_bal = fit_models(bal_w)

    spot = fetch_spot(price_d.iloc[-1])
    wk_avg = float(price_d.tail(7).mean())
    cost_now = float(cost_d.iloc[-1])
    bal_now = float(bal_d.iloc[-1])

    # ---- charts
    make_chart(CHART1, "Bitcoin: All-in production cost vs weekly average price",
               "All-in production cost", COST_C, cost_w, price_w, m_cost,
               spot, wk_avg, cost_now, "All-in production cost")
    make_chart(CHART2, "Bitcoin: Balanced Price vs weekly average price",
               bal_label, BAL_C, bal_w, price_w, m_bal,
               spot, wk_avg, bal_now, "Balanced Price" if not bal_proxy else "Balanced (Delta proxy)",
               is_proxy=bal_proxy)

    # ---- analytics
    dev_cost_pl = deviation_stats(price_w, cost_w, m_cost, "pl")
    dev_cost_ex = deviation_stats(price_w, cost_w, m_cost, "ex")
    dev_bal_pl = deviation_stats(price_w, bal_w, m_bal, "pl")
    dev_bal_ex = deviation_stats(price_w, bal_w, m_bal, "ex")

    ratio_cost_w = (price_w / cost_w).dropna()
    ratio_bal_w = (price_w / bal_w).dropna()
    ratio_cost_w = ratio_cost_w[ratio_cost_w.index >= CHART_START]
    ratio_bal_w = ratio_bal_w[ratio_bal_w.index >= CHART_START]
    cur_ratio_cost, cur_ratio_bal = spot / cost_now, spot / bal_now
    pct_ratio_cost = pct_rank(ratio_cost_w, cur_ratio_cost)
    pct_ratio_bal = pct_rank(ratio_bal_w, cur_ratio_bal)

    score = composite_score([
        dev_cost_pl["pct_rank"], dev_cost_ex["pct_rank"], dev_bal_pl["pct_rank"],
        dev_bal_ex["pct_rank"], pct_ratio_cost, pct_ratio_bal,
    ])

    fwd_cost = analog_forward(price_w, ratio_cost_w)
    fwd_bal = analog_forward(price_w, ratio_bal_w)

    hr_eh = float(hashrate.iloc[-1]) / 1e6
    def chg(s, days):
        if len(s) <= days:
            return float("nan")
        return (float(s.iloc[-1]) / float(s.iloc[-1 - days]) - 1) * 100

    levels = [
        ("Power-law هزینه تولید (ارزش منصفانه)", fv_at(m_cost, "pl", NOW_UTC)),
        ("Exponential هزینه تولید", fv_at(m_cost, "ex", NOW_UTC)),
        ("هزینه تولید All-in (مدل)", cost_now),
        ("Power-law Balanced", fv_at(m_bal, "pl", NOW_UTC)),
        ("Exponential Balanced", fv_at(m_bal, "ex", NOW_UTC)),
        ("Balanced Price" + (" (پروکسی)" if bal_proxy else ""), bal_now),
    ]
    levels.sort(key=lambda x: x[1], reverse=True)

    ctx = dict(
        spot=spot, wk_avg=wk_avg, cost_now=cost_now, bal_now=bal_now, bal_proxy=bal_proxy,
        m_cost=m_cost, m_bal=m_bal,
        dev_cost_pl=dev_cost_pl, dev_cost_ex=dev_cost_ex, dev_bal_pl=dev_bal_pl, dev_bal_ex=dev_bal_ex,
        pct_ratio_cost=pct_ratio_cost, pct_ratio_bal=pct_ratio_bal, score=score,
        fwd_cost=fwd_cost, fwd_bal=fwd_bal,
        hash_eh=hr_eh, hash_chg30=chg(hashrate, 30), hash_chg90=chg(hashrate, 90),
        cost_chg90=chg(cost_d, 90), levels=levels, eff_now=float(eff.iloc[-1]),
    )

    report = build_report(ctx)
    caption = build_caption(ctx)

    print("\n" + "=" * 70)
    print(caption)
    print(report.replace("<b>", "").replace("</b>", "").replace("<i>", "").replace("</i>", ""))
    print("=" * 70)

    if not BOT_TOKEN or not CHAT_ID:
        print("BOT_TOKEN / CHAT_ID not set — skipping Telegram send (charts saved in ./reports).")
        return

    send_album([CHART1, CHART2], caption)
    send_text(report)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        raise
