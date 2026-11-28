"""
SAINVEST_ | USD Technical Chart (SMA200 / SMMA110 / SMMA62 / LRC1180) + Liquidity-Parity Model
===========================================================================================
Two Telegram messages per run:

  1) Professional chart (photo + short Persian caption)
       - USD/IRR (Toman) daily close
       - SMA 200
       - SMMA 110 and SMMA 62 (Wilder smoothed MA, SMA-seeded like TradingView)
       - Linear Regression Channel over the last 1180 bars (mid line, ±1σ, ±2σ)

  2) Image + caption: "Liquidity x Velocity x Alpha" dollar model (from the user's
     spreadsheet) with live US M2 (FRED) and live gold price.

Data: algotik_tse.get_currency("dollar") (TGJU, works on GitHub Actions) with Navasan
usd_sell as a fallback only if TGJU fails.

Env: BOT_TOKEN, CHAT_ID  (optional: NAVASAN_API_KEY for fallback)
"""

import os
import sys
import io
import warnings
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")

TEHRAN = ZoneInfo("Asia/Tehran")

# ============================================================
# CONFIG - chart
# ============================================================
SMA_WINDOW = 200
SMMA_FAST = 62
SMMA_SLOW = 110
LRC_WINDOW = 1180
LRC_BANDS = (1.0, 2.0)          # standard deviations
FETCH_LIMIT = 3500              # daily rows requested from TGJU
CHART_EXTRA_BARS = 40           # padding before the LRC window start
CHART_FILE = "usd_ma_lrc_chart.png"
MODEL_CHART_FILE = "usd_liquidity_model.png"

# TGJU "dollar" is quoted in Rial; the model/spreadsheet works in Toman.
# Auto-detect: anything above this on the last close is treated as Rial (divide by 10).
# Override with env PRICE_DIVISOR (e.g. "1" or "10") if auto-detect ever guesses wrong.
RIAL_DETECT_THRESHOLD = 400_000

# ============================================================
# CONFIG - liquidity model
# ============================================================
VELOCITY_V = float(os.environ.get("VELOCITY_V", "1"))    # velocity factor (V)
TIME_FRAME_MONTHS = 300          # 2001 -> 2026 (1380 -> 1405)

# (kept from the sheet for reference; not used by any formula)
PEAK_M2_GDP = 0.818
CURRENT_M2_GDP = 0.4769

# --- US side ---
US_BASE_YEAR = 2001
US_BASE_GOLD = 282.3
US_BASE_LIQUIDITY_B = 5433.8     # $B (M2, 2001)

# Live inputs fetched at run time (FRED M2SL + yfinance gold).
# These are fallbacks, used only if a fetch fails. Override with env GOLD_USD / US_M2_B.
FALLBACK_GOLD_USD = 3723.15      # close on 2026-11-18
FALLBACK_US_M2_B = 23532.8       # FRED M2SL, Oct 2026
FALLBACK_US_M2_LABEL = "Oct 2026"

# --- Iran side (units are the sheet's units) ---
IRAN_BASE_YEAR = 1380
IRAN_TARGET_YEAR = 1405
IRAN_BASE_LIQUIDITY = 320957.0
IRAN_TARGET_LIQUIDITY = float(os.environ.get("IRAN_TARGET_LIQUIDITY", "300000000"))  # 1405 estimate
IRAN_LIQUIDITY_SENS = 0.10       # +-10% sensitivity shown on the chart
BASE_DOLLAR_1380_TOMAN = 792.0   # "BASE US 1380" in the sheet

# Sheet formula for "V-Adjusted Parity":
#   =96.09 * V / ((1 - alpha) + alpha / (1 + Ggold))
# 96.09 is a hard-coded base level in the sheet; update it here when you update the sheet.
PARITY_BASE = 96.09

SCENARIOS = [
    (0.0, "Monetary Base", "پایه پولی"),
    (0.1, "Stable", "باثبات"),
    (0.2, "Low Hedge", "پوشش کم"),
    (0.3, "Moderate Hedge", "پوشش متوسط"),
    (0.4, "Historical Avg", "میانگین تاریخی"),
    (0.5, "High Hedge", "پوشش بالا"),
    (0.6, "Crisis Mode", "حالت بحران"),
]


# ============================================================
# DATA
# ============================================================
def _normalize_frame(df):
    """Return a DataFrame with a DatetimeIndex and a numeric 'Close' column."""
    df = df.copy()
    if not isinstance(df.index, pd.DatetimeIndex):
        date_col = next((c for c in df.columns if str(c).lower() in ("date", "datetime", "time")), None)
        if date_col is not None:
            df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
            df = df.set_index(date_col)
        else:
            df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[~df.index.isna()]
    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)
    close_col = next((c for c in df.columns if str(c).lower() == "close"), None)
    if close_col is None:
        raise RuntimeError(f"ستون Close پیدا نشد. ستون‌ها: {list(df.columns)}")
    out = pd.DataFrame({"Close": pd.to_numeric(df[close_col], errors="coerce")})
    out = out.dropna().sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out


def fetch_from_tgju():
    import algotik_tse as att
    df = att.get_currency(
        name="dollar",
        limit=FETCH_LIMIT,
        date_format="gregorian",
        ascending=True,
        progress=False,
    )
    if df is None or len(df) == 0:
        raise RuntimeError("TGJU: داده خالی")
    return _normalize_frame(df)


def fetch_from_navasan():
    key = os.environ.get("NAVASAN_API_KEY", "").strip()
    if not key:
        raise RuntimeError("NAVASAN_API_KEY تنظیم نشده")
    end = datetime.utcnow()
    start = end - timedelta(days=3500)
    r = requests.get(
        "http://api.navasan.tech/ohlcSearch/",
        params={"api_key": key, "item": "usd_sell",
                "start": int(start.timestamp()), "end": int(end.timestamp())},
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    records = list(data.values()) if isinstance(data, dict) else data
    df = pd.DataFrame(records)
    df["Close"] = pd.to_numeric(df["close"], errors="coerce")
    df["date"] = pd.to_datetime(pd.to_numeric(df["timestamp"], errors="coerce"), unit="s").dt.normalize()
    df = df.dropna(subset=["Close", "date"]).drop_duplicates("date", keep="last").set_index("date").sort_index()
    return df[["Close"]]


def get_usd_toman():
    try:
        df = fetch_from_tgju()
        print(f"TGJU OK: {len(df)} rows")
    except Exception as e:
        print(f"TGJU failed ({e}); trying Navasan fallback...")
        df = fetch_from_navasan()
        print(f"Navasan OK: {len(df)} rows")

    forced = os.environ.get("PRICE_DIVISOR", "").strip()
    if forced:
        divisor = float(forced)
    else:
        divisor = 10.0 if df["Close"].iloc[-1] > RIAL_DETECT_THRESHOLD else 1.0
    print(f"Price divisor: {divisor}")
    df["Close"] = df["Close"] / divisor
    if len(df) < 300:
        raise RuntimeError(f"داده کافی نیست ({len(df)} ردیف)")
    return df


# ============================================================
# INDICATORS
# ============================================================
def smma(series, n):
    """Wilder smoothed moving average, seeded with the SMA of the first n values
    (matches TradingView's SMMA)."""
    arr = series.values.astype(float)
    out = np.full(len(arr), np.nan)
    if len(arr) < n:
        return pd.Series(out, index=series.index)
    out[n - 1] = arr[:n].mean()
    for i in range(n, len(arr)):
        out[i] = (out[i - 1] * (n - 1) + arr[i]) / n
    return pd.Series(out, index=series.index)


def linear_regression_channel(series, window, bands):
    """OLS line over the last `window` bars; band width = std of residuals."""
    w = min(window, len(series))
    y = series.iloc[-w:].values.astype(float)
    x = np.arange(w, dtype=float)
    slope, intercept = np.polyfit(x, y, 1)
    mid = intercept + slope * x
    std = float(np.std(y - mid, ddof=0))
    result = {
        "index": series.index[-w:],
        "mid": mid,
        "std": std,
        "slope_per_day": slope,
        "window": w,
        "bands": {k: (mid + k * std, mid - k * std) for k in bands},
    }
    r2 = 1 - np.sum((y - mid) ** 2) / np.sum((y - y.mean()) ** 2)
    result["r2"] = float(r2)
    result["z_now"] = float((y[-1] - mid[-1]) / std) if std > 0 else 0.0
    return result


def build_indicators(df):
    close = df["Close"]
    ind = pd.DataFrame({"Close": close})
    ind["SMA200"] = close.rolling(SMA_WINDOW).mean()
    ind["SMMA110"] = smma(close, SMMA_SLOW)
    ind["SMMA62"] = smma(close, SMMA_FAST)
    lrc = linear_regression_channel(close, LRC_WINDOW, LRC_BANDS)
    return ind, lrc


# ============================================================
# CHART
# ============================================================
def make_chart(ind, lrc, path=CHART_FILE):
    bg = "#FBF7EE"
    c_price, c_sma, c_fast, c_slow = "#14213D", "#E07A1F", "#2A9D8F", "#7B2CBF"
    c_lrc = "#C1121F"

    start = lrc["index"][0] - pd.Timedelta(days=CHART_EXTRA_BARS)
    view = ind[ind.index >= start]

    fig, ax = plt.subplots(figsize=(16, 9), dpi=150)
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)

    idx = lrc["index"]
    (u1, l1), (u2, l2) = lrc["bands"][1.0], lrc["bands"][2.0]
    ax.fill_between(idx, l2, u2, color=c_lrc, alpha=0.06, linewidth=0)
    ax.fill_between(idx, l1, u1, color=c_lrc, alpha=0.10, linewidth=0)
    ax.plot(idx, lrc["mid"], color=c_lrc, lw=1.6, ls="--", label=f"LRC {lrc['window']} (mid)")
    for arr in (u1, l1):
        ax.plot(idx, arr, color=c_lrc, lw=0.9, alpha=0.7)
    for arr in (u2, l2):
        ax.plot(idx, arr, color=c_lrc, lw=0.9, alpha=0.45, ls=":")

    ax.plot(view.index, view["Close"], color=c_price, lw=1.5, label="USD close", zorder=5)
    ax.plot(view.index, view["SMA200"], color=c_sma, lw=1.7, label=f"SMA {SMA_WINDOW}", zorder=4)
    ax.plot(view.index, view["SMMA110"], color=c_slow, lw=1.7, label=f"SMMA {SMMA_SLOW}", zorder=4)
    ax.plot(view.index, view["SMMA62"], color=c_fast, lw=1.7, label=f"SMMA {SMMA_FAST}", zorder=4)

    # right-edge value tags
    last_x = view.index[-1]
    tags = [
        (view["Close"].iloc[-1], c_price, "Price"),
        (view["SMA200"].iloc[-1], c_sma, f"SMA{SMA_WINDOW}"),
        (view["SMMA110"].iloc[-1], c_slow, f"SMMA{SMMA_SLOW}"),
        (view["SMMA62"].iloc[-1], c_fast, f"SMMA{SMMA_FAST}"),
        (u2[-1], c_lrc, "+2σ"), (u1[-1], c_lrc, "+1σ"),
        (lrc["mid"][-1], c_lrc, "LRC"),
        (l1[-1], c_lrc, "-1σ"), (l2[-1], c_lrc, "-2σ"),
    ]
    tags = sorted([t for t in tags if not pd.isna(t[0])], key=lambda t: t[0])
    y0, y1 = ax.get_ylim()
    min_gap = (y1 - y0) * 0.034
    adj = []
    for val, col, name in tags:
        adj.append(max(val, adj[-1] + min_gap) if adj else val)
    # shift the stack back down if pushing up overshoots the top
    overshoot = adj[-1] - (y1 - min_gap * 0.5)
    if overshoot > 0:
        adj = [a - overshoot for a in adj]
        for i in range(len(adj) - 2, -1, -1):
            adj[i] = min(adj[i], adj[i + 1] - min_gap)
    x_tag = last_x + pd.Timedelta(days=int(len(view) * 0.012))
    for (val, col, name), ypos in zip(tags, adj):
        ax.annotate(f" {name} {val:,.0f} ", xy=(last_x, val), xytext=(x_tag, ypos),
                    textcoords="data", color="white", fontsize=8.5, fontweight="bold",
                    va="center", ha="left",
                    bbox=dict(boxstyle="round,pad=0.25", fc=col, ec="none"),
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.8), annotation_clip=False)

    # info box
    p = ind["Close"].iloc[-1]

    def dist(v):
        return "n/a" if pd.isna(v) else f"{(p / v - 1) * 100:+.1f}%"

    info = (
        f"Price: {p:,.0f} Toman\n"
        f"vs SMA{SMA_WINDOW}: {dist(ind['SMA200'].iloc[-1])}\n"
        f"vs SMMA{SMMA_SLOW}: {dist(ind['SMMA110'].iloc[-1])}\n"
        f"vs SMMA{SMMA_FAST}: {dist(ind['SMMA62'].iloc[-1])}\n"
        f"LRC z-score: {lrc['z_now']:+.2f}σ   R²: {lrc['r2']:.2f}"
    )
    ax.text(0.012, 0.975, info, transform=ax.transAxes, va="top", ha="left", fontsize=10,
            family="monospace", color="#222",
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="#D9D2BF", alpha=0.92))

    ax.set_title("USD / IRR (Toman) | SMA200 · SMMA110 · SMMA62 · LRC 1180",
                 fontsize=17, fontweight="bold", color="#14213D", pad=14, loc="left")
    ax.text(1.0, 1.015, f"SAINVEST_  |  {ind.index[-1]:%Y-%m-%d}", transform=ax.transAxes,
            ha="right", fontsize=10, color="#6B6B6B")

    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=(4, 7, 10)))
    ax.grid(True, which="major", color="#DDD6C3", lw=0.8)
    ax.grid(True, which="minor", axis="x", color="#EAE4D3", lw=0.4)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#BDB6A3")
    ax.tick_params(colors="#444")
    ax.set_xlim(view.index[0], view.index[-1] + pd.Timedelta(days=int(len(view) * 0.12)))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07), frameon=False,
              fontsize=10, ncol=5)

    fig.tight_layout()
    fig.savefig(path, facecolor=bg, bbox_inches="tight")
    plt.close(fig)
    return path


def chart_caption(ind, lrc):
    p = ind["Close"].iloc[-1]
    sma200, s110, s62 = ind["SMA200"].iloc[-1], ind["SMMA110"].iloc[-1], ind["SMMA62"].iloc[-1]
    above = sum(1 for v in (sma200, s110, s62) if not pd.isna(v) and p > v)
    if above == 3:
        trend = "🟢 قیمت بالای هر سه میانگین است (روند صعودی)"
    elif above == 0:
        trend = "🔴 قیمت زیر هر سه میانگین است (روند نزولی)"
    else:
        trend = f"🟡 قیمت بالای {above} از ۳ میانگین است (وضعیت مختلط)"

    z = lrc["z_now"]
    if z >= 2:
        zone = "بالای باند +2σ کانال رگرسیون"
    elif z >= 1:
        zone = "بین +1σ و +2σ کانال"
    elif z > -1:
        zone = "داخل ±1σ کانال (محدوده عادی)"
    elif z > -2:
        zone = "بین -1σ و -2σ کانال"
    else:
        zone = "زیر باند -2σ کانال"

    def d(v):
        return "—" if pd.isna(v) else f"{(p / v - 1) * 100:+.1f}%"

    return (
        "💵 <b>تحلیل تکنیکال دلار (تومان)</b>\n"
        f"قیمت: <b>{p:,.0f}</b>\n"
        f"فاصله از SMA200: {d(sma200)} | SMMA110: {d(s110)} | SMMA62: {d(s62)}\n"
        f"{trend}\n"
        f"📐 LRC 1180: {z:+.2f}σ — {zone}"
    )


# ============================================================
# LIQUIDITY MODEL
# ============================================================
def fetch_us_m2():
    """Latest US M2 (FRED M2SL, $B, seasonally adjusted)."""
    forced = os.environ.get("US_M2_B", "").strip()
    if forced:
        return float(forced), "manual"
    try:
        r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv?id=M2SL", timeout=30)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        dcol, vcol = df.columns[0], df.columns[1]
        df[vcol] = pd.to_numeric(df[vcol], errors="coerce")
        df = df.dropna(subset=[vcol])
        label = pd.to_datetime(df[dcol].iloc[-1]).strftime("%b %Y")
        return float(df[vcol].iloc[-1]), label
    except Exception as e:
        print(f"FRED M2SL failed ({e}); using fallback.")
        return FALLBACK_US_M2_B, FALLBACK_US_M2_LABEL


def fetch_gold_usd():
    """Latest gold price per ounce (yfinance GC=F, fallback XAUUSD=X)."""
    forced = os.environ.get("GOLD_USD", "").strip()
    if forced:
        return float(forced)
    try:
        import yfinance as yf
        for ticker in ("GC=F", "XAUUSD=X"):
            d = yf.download(ticker, period="10d", interval="1d", progress=False, auto_adjust=True)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            s = d["Close"].dropna()
            if len(s):
                return float(s.iloc[-1])
    except Exception as e:
        print(f"Gold fetch failed ({e}); using fallback.")
    return FALLBACK_GOLD_USD


def liquidity_model(gold, us_liq, iran_liq=None, velocity=None):
    iran_liq = IRAN_TARGET_LIQUIDITY if iran_liq is None else iran_liq
    velocity = VELOCITY_V if velocity is None else velocity

    gold_ratio = gold / US_BASE_GOLD
    us_liq_ratio = us_liq / US_BASE_LIQUIDITY_B
    growth_gap = gold_ratio - us_liq_ratio                       # Ggold
    iran_ratio = iran_liq / IRAN_BASE_LIQUIDITY

    baseline_a = BASE_DOLLAR_1380_TOMAN * iran_ratio / us_liq_ratio
    v_adj_base = baseline_a * velocity
    slope = growth_gap / (1 + growth_gap)

    rows = []
    for alpha, en, fa in SCENARIOS:
        denom = (1 - alpha) + alpha / (1 + growth_gap)
        rows.append({"alpha": alpha, "en": en, "fa": fa,
                     "final": v_adj_base / denom,
                     "parity": PARITY_BASE * velocity / denom})

    return {
        "gold": gold, "us_liq": us_liq, "iran_liq": iran_liq, "velocity": velocity,
        "gold_ratio": gold_ratio, "us_liq_ratio": us_liq_ratio, "growth_gap": growth_gap,
        "iran_ratio": iran_ratio, "baseline_a": baseline_a, "v_adj_base": v_adj_base,
        "slope": slope, "rows": rows,
    }


def implied_alpha(model, price):
    """Alpha that makes the model price equal the market price."""
    if price <= 0 or model["slope"] == 0:
        return None
    return (1 - model["v_adj_base"] / price) / model["slope"]


def alpha_reading(alpha):
    """(English, Persian) description of where the market sits on the alpha ladder."""
    if alpha is None:
        return "n/a", "نامشخص"
    if alpha < 0:
        return "Below Monetary Base (cheap vs liquidity)", "زیر پایه پولی (ارزان‌تر از پاریته نقدینگی)"
    if alpha > 0.6:
        return "Above Crisis Mode", "بالاتر از حالت بحران"
    lo = min(SCENARIOS, key=lambda s: abs(s[0] - alpha))
    return f"Near {lo[1]} (α≈{lo[0]:.1f})", f"نزدیک {lo[2]} (α≈{lo[0]:.1f})"


def sensitivity_range(model):
    lo = liquidity_model(model["gold"], model["us_liq"], model["iran_liq"] * (1 - IRAN_LIQUIDITY_SENS), model["velocity"])
    hi = liquidity_model(model["gold"], model["us_liq"], model["iran_liq"] * (1 + IRAN_LIQUIDITY_SENS), model["velocity"])
    return lo["rows"][0]["final"], hi["rows"][0]["final"]


def make_model_chart(model, price, us_label, path="usd_liquidity_model.png"):
    from matplotlib.patches import FancyBboxPatch

    bg, ink, muted, card = "#FBF7EE", "#14213D", "#6B6B6B", "#FFFFFF"
    fig = plt.figure(figsize=(12, 10), dpi=170)
    fig.patch.set_facecolor(bg)

    # ---- header
    fig.text(0.05, 0.952, "USD / Toman  |  Liquidity Parity Model", fontsize=21, fontweight="bold", color=ink)
    fig.text(0.05, 0.922, "Money-supply growth × velocity × hedge factor (α)", fontsize=11.5, color=muted)
    fig.text(0.95, 0.952, "SAINVEST_", fontsize=12, fontweight="bold", color=ink, ha="right")
    fig.text(0.95, 0.925, f"{datetime.now(TEHRAN):%Y-%m-%d}", fontsize=10, color=muted, ha="right")

    # ---- KPI cards
    axc = fig.add_axes([0.05, 0.745, 0.90, 0.15])
    axc.set_xlim(0, 4); axc.set_ylim(0, 1); axc.axis("off")
    cards = [
        ("US M2 GROWTH", f"{model['us_liq_ratio']:.2f}x",
         f"\\${US_BASE_LIQUIDITY_B:,.0f}B → \\${model['us_liq']:,.0f}B ({us_label})"),
        ("GOLD GROWTH", f"{model['gold_ratio']:.2f}x", f"\\${US_BASE_GOLD:,.0f} → \\${model['gold']:,.0f} / oz"),
        ("GROWTH GAP (Ggold)", f"{model['growth_gap']:.2f}", "gold growth − M2 growth"),
        ("IRAN LIQUIDITY GROWTH", f"{model['iran_ratio']:,.0f}x",
         f"{IRAN_BASE_YEAR} → {IRAN_TARGET_YEAR} (estimate)"),
    ]
    for i, (lab, val, sub) in enumerate(cards):
        axc.add_patch(FancyBboxPatch((i + 0.03, 0.05), 0.94, 0.9, boxstyle="round,pad=0,rounding_size=0.03",
                                     fc=card, ec="#E2DBC8", lw=1.2))
        axc.text(i + 0.5, 0.80, lab, ha="center", va="center", fontsize=8.8, color=muted, fontweight="bold")
        axc.text(i + 0.5, 0.52, val, ha="center", va="center", fontsize=24, color=ink, fontweight="bold")
        axc.text(i + 0.5, 0.18, sub, ha="center", va="center", fontsize=8.3, color=muted)

    # ---- scenario ladder
    ax = fig.add_axes([0.25, 0.325, 0.66, 0.385])
    ax.set_facecolor(bg)
    rows = model["rows"]
    n = len(rows)
    ypos = np.arange(n)[::-1]
    palette = ["#2A9D8F", "#6BB38A", "#B7C16B", "#F2C14E", "#EE9B3A", "#E4572E", "#B5179E"]
    nearest = min(range(n), key=lambda i: abs(rows[i]["final"] - price))
    xmax = max(max(r["final"] for r in rows), price) * 1.22
    for i, r in enumerate(rows):
        is_n = i == nearest
        ax.barh(ypos[i], r["final"], height=0.62, color=palette[i], alpha=1.0 if is_n else 0.82,
                ec=ink if is_n else "none", lw=2 if is_n else 0, zorder=3)
        diff = (r["final"] / price - 1) * 100
        ax.text(r["final"] + xmax * 0.012, ypos[i], f"{r['final']:,.0f}   ({diff:+.0f}% vs market)",
                va="center", fontsize=10, color=ink, fontweight="bold" if is_n else "normal", zorder=6,
                bbox=dict(boxstyle="round,pad=0.15", fc=bg, ec="none"))
    ax.set_yticks(ypos)
    ax.set_yticklabels([f"α {r['alpha']:.1f}   {r['en']}" for r in rows], fontsize=10.5, color=ink)
    ax.set_xlim(0, xmax)
    ax.set_ylim(-0.7, n - 0.3)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:,.0f}k"))
    ax.tick_params(axis="x", colors=muted, labelsize=9)
    ax.tick_params(axis="y", length=0)
    ax.grid(True, axis="x", color="#E2DBC8", lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#BDB6A3")
    ax.set_xlabel("Model price, Toman per USD", fontsize=9.5, color=muted, labelpad=8)

    # market line + implied alpha marker
    ax.axvline(price, color=ink, lw=2, ls="--", zorder=5)
    ax.text(price, n - 0.18, f" Market {price:,.0f}", color="white", fontsize=10, fontweight="bold",
            ha="left", va="center", zorder=6, bbox=dict(boxstyle="round,pad=0.3", fc=ink, ec="none"))
    ia = implied_alpha(model, price)
    if ia is not None and -0.5 <= ia / 0.1 <= n - 0.5:
        y_imp = (n - 1) - ia / 0.1
        ax.scatter([price], [y_imp], s=130, marker="D", color="white", ec=ink, lw=2, zorder=7)

    # ---- reading strip
    en_read, _ = alpha_reading(ia)
    prem = (price / model["baseline_a"] - 1) * 100
    axr = fig.add_axes([0.05, 0.155, 0.90, 0.095])
    axr.set_xlim(0, 1); axr.set_ylim(0, 1); axr.axis("off")
    axr.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.02", fc=card, ec="#E2DBC8", lw=1.2))
    ia_txt = f"{ia:.2f}" if ia is not None else "n/a"
    axr.text(0.03, 0.68, "READING", fontsize=8.8, color=muted, fontweight="bold", va="center")
    axr.text(0.03, 0.30, f"Market sits at implied α = {ia_txt}  →  {en_read}", fontsize=12.5,
             color=ink, fontweight="bold", va="center")
    axr.text(0.97, 0.68, "PREMIUM OVER MONETARY BASE", fontsize=8.8, color=muted, fontweight="bold", va="center", ha="right")
    axr.text(0.97, 0.30, f"{prem:+.1f}%", fontsize=15, color="#B5179E" if prem > 0 else "#2A9D8F",
             fontweight="bold", va="center", ha="right")

    # ---- footer
    lo, hi = sensitivity_range(model)
    fig.text(0.05, 0.108, "Price = A × V ÷ [(1 − α) + α / (1 + Ggold)]", fontsize=10.5, color=ink, fontweight="bold")
    fig.text(0.05, 0.080,
             f"A = Base USD ({BASE_DOLLAR_1380_TOMAN:,.0f} Toman in {IRAN_BASE_YEAR}) × Iran liquidity growth ÷ US M2 growth "
             f"= {model['baseline_a']:,.0f} Toman   |   V = {model['velocity']:g}",
             fontsize=9, color=muted)
    fig.text(0.05, 0.054,
             f"Sensitivity: Iran liquidity ±{IRAN_LIQUIDITY_SENS * 100:.0f}% → Monetary Base {lo:,.0f} – {hi:,.0f} Toman",
             fontsize=9, color=muted)
    fig.text(0.05, 0.028,
             "Live inputs: US M2 (FRED) and gold (COMEX). Iran liquidity is an estimate. "
             "Statistical model, not investment advice.", fontsize=8.5, color=muted)

    fig.savefig(path, facecolor=bg)
    plt.close(fig)
    return path


def model_caption(model, price, us_label):
    ia = implied_alpha(model, price)
    _, fa_read = alpha_reading(ia)
    prem = (price / model["baseline_a"] - 1) * 100
    rows = model["rows"]
    ia_txt = f"{ia:.2f}" if ia is not None else "—"
    return (
        "🧮 <b>مدل نقدینگی دلار</b>\n"
        f"💵 دلار بازار: <b>{price:,.0f}</b> تومان\n"
        f"📍 آلفای ضمنی: <b>{ia_txt}</b> — {fa_read}\n"
        f"📊 اختلاف با پایه پولی: {prem:+.1f}%\n\n"
        f"• پایه پولی (α=0): {rows[0]['final']:,.0f}\n"
        f"• میانگین تاریخی (α=0.4): {rows[4]['final']:,.0f}\n"
        f"• حالت بحران (α=0.6): {rows[6]['final']:,.0f}\n\n"
        f"ورودی‌ها: M2 آمریکا {model['us_liq']:,.0f} میلیارد$ ({us_label}) | طلا {model['gold']:,.0f}$ | "
        f"نقدینگی ایران {IRAN_TARGET_YEAR}: {model['iran_liq']:,.0f}\n"
        "⚠️ مدل آماری است و توصیه سرمایه‌گذاری محسوب نمی‌شود."
    )


# ============================================================


# ============================================================
# TELEGRAM
# ============================================================
def send_photo(bot_token, chat_id, path, caption):
    url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": chat_id, "caption": caption[:1024], "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram sendPhoto error:", r.text)
    r.raise_for_status()


def send_text(bot_token, chat_id, text):
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    chunks, rest = [], text
    while rest:
        if len(rest) <= 4000:
            chunks.append(rest)
            break
        cut = rest.rfind("\n", 0, 4000)
        cut = cut if cut > 0 else 4000
        chunks.append(rest[:cut])
        rest = rest[cut:]
    for ch in chunks:
        r = requests.post(url, data={"chat_id": chat_id, "text": ch, "parse_mode": "HTML",
                                     "disable_web_page_preview": True}, timeout=30)
        if r.status_code != 200:
            print("Telegram sendMessage error:", r.text)
        r.raise_for_status()


# ============================================================
# MAIN
# ============================================================
def main():
    bot_token = os.environ["BOT_TOKEN"].strip()
    chat_id = os.environ["CHAT_ID"].strip()

    df = get_usd_toman()
    ind, lrc = build_indicators(df)
    price = float(ind["Close"].iloc[-1])
    print(f"Last close: {price:,.0f} | LRC window: {lrc['window']} | z: {lrc['z_now']:+.2f}")

    make_chart(ind, lrc)
    send_photo(bot_token, chat_id, CHART_FILE, chart_caption(ind, lrc))
    print("Chart sent.")

    gold = fetch_gold_usd()
    us_m2, us_label = fetch_us_m2()
    print(f"Gold: {gold:,.2f} | US M2: {us_m2:,.1f} ({us_label})")
    model = liquidity_model(gold, us_m2)
    make_model_chart(model, price, us_label, MODEL_CHART_FILE)
    send_photo(bot_token, chat_id, MODEL_CHART_FILE, model_caption(model, price, us_label))
    print("Model chart sent.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
