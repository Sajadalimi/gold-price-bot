"""
SAINVEST_ | USD (Toman) Long-Term Trend & Scenario Dashboard — Weekly
=====================================================================
- Data: TGJU via algotik_tse (att.get_currency("dollar")) — no API key.
  A CSV copy is kept in data/ as a fallback if the live fetch fails.
- Model: degree-2 polynomial regression in LOG space vs time -> trend line,
  residual sigma -> +-1/2/3 sigma bands, Z-score today.
- Backtest: past days with similar Z (+-0.3) -> forward 1/3/6-month returns
  (calendar-date matching). Reports the EFFECTIVE number of independent
  episodes (overlapping daily samples are clustered), not only raw n.
- Output: ONE image (price+bands, Z-score, scenario table) + short Persian caption.

ENV: BOT_TOKEN, CHAT_ID   |  optional: DRY_RUN=1, SKIP_FETCH=1, PRICE_DIVISOR
"""

import os
import sys
import warnings
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")
DRY_RUN = os.environ.get("DRY_RUN") == "1"
SKIP_FETCH = os.environ.get("SKIP_FETCH") == "1"

TGJU_NAMES = ["dollar", "price_dollar_rl", "دلار"]
FETCH_LIMIT = 4000
YEARS_OF_HISTORY = 8
POLY_DEGREE = 2
Z_TOLERANCE = 0.30
MIN_ANALOG_SAMPLES = 30
FORWARD_DAYS = {"1M": 30, "3M": 90, "6M": 180}
FA_HORIZON = {"1M": "۱ ماه", "3M": "۳ ماه", "6M": "۶ ماه"}
DATE_TOL_DAYS = 6
RIAL_THRESHOLD = 400_000   # آخرین قیمت بالاتر از این = ریال → تقسیم بر ۱۰

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)
CACHE_PATH = DATA_DIR / "usd_tgju_history.csv"
CHART_PATH = DATA_DIR / "usd_trend_dashboard.png"

CREAM = "#FBFAF6"
INK = "#1f2430"
MUTED = "#6b7280"
RED, BLUE, GREEN, PURPLE = "#c0392b", "#3b4cc0", "#2f9e75", "#6f42c1"


# ----------------------------------------------------------------------------
# 1. DATA (TGJU)
# ----------------------------------------------------------------------------
def fetch_tgju() -> pd.DataFrame:
    import algotik_tse as att
    last_err = None
    for name in TGJU_NAMES:
        try:
            print(f"TGJU get_currency(name={name!r}) ...")
            df = att.get_currency(name=name, limit=FETCH_LIMIT, date_format="gregorian",
                                  ascending=True, progress=False).copy()
            if df is None or df.empty:
                raise ValueError("empty")
            df.columns = [str(c).strip().capitalize() for c in df.columns]
            if "Close" not in df.columns:
                raise ValueError(f"no Close column: {list(df.columns)}")
            df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
            df = df.dropna(subset=["Close"])
            df = df[df["Close"] > 0]
            df.index = pd.to_datetime(df.index, errors="coerce").normalize()
            df = df[~df.index.isna()].sort_index()
            df = df[~df.index.duplicated(keep="last")]
            out = df[["Close"]].rename(columns={"Close": "close"})
            out.index.name = "date"
            print(f"  OK {len(out)} rows {out.index.min().date()} -> {out.index.max().date()}")
            return out
        except Exception as e:
            last_err = e
            print(f"  failed: {type(e).__name__}: {e}")
    raise RuntimeError(f"TGJU fetch failed: {last_err}")


def get_history() -> pd.DataFrame:
    df = None
    if not SKIP_FETCH:
        try:
            df = fetch_tgju()
            df.reset_index().to_csv(CACHE_PATH, index=False)
        except Exception as e:
            print(f"WARNING: live fetch failed, using cache: {e}")
    if df is None:
        if not CACHE_PATH.exists():
            raise RuntimeError("نه دریافت زنده از TGJU موفق بود، نه کش وجود دارد")
        df = pd.read_csv(CACHE_PATH, parse_dates=["date"]).set_index("date").sort_index()

    div = os.environ.get("PRICE_DIVISOR")
    if div:
        df["close"] = df["close"] / float(div)
    elif float(df["close"].iloc[-1]) > RIAL_THRESHOLD:
        print("Unit looks like Rial -> Toman (/10)")
        df["close"] = df["close"] / 10

    cutoff = df.index[-1] - pd.Timedelta(days=365 * YEARS_OF_HISTORY)
    df = df[df.index >= cutoff]
    if len(df) < 400:
        raise RuntimeError("داده تاریخی کافی نیست (حداقل ۴۰۰ روز)")
    print(f"History: {len(df)} rows, {df.index[0].date()} -> {df.index[-1].date()}")
    return df


# ----------------------------------------------------------------------------
# 2. TREND MODEL
# ----------------------------------------------------------------------------
def fit_trend(df: pd.DataFrame) -> dict:
    t0 = df.index[0]
    t = (df.index - t0).days.values.astype(float)
    y = np.log(df["close"].values.astype(float))
    coef = np.polyfit(t, y, POLY_DEGREE)
    poly = np.poly1d(coef)
    fit = poly(t)
    resid = y - fit
    sigma = float(resid.std(ddof=POLY_DEGREE + 1))
    r2 = 1 - float((resid ** 2).sum()) / float(((y - y.mean()) ** 2).sum())

    d = df.copy()
    d["trend"] = np.exp(fit)
    d["z"] = resid / sigma
    return {"d": d, "sigma": sigma, "r2": r2, "poly": poly, "t0": t0}


def trend_at(model, dates):
    t = (pd.DatetimeIndex(dates) - model["t0"]).days.values.astype(float)
    return np.exp(model["poly"](t))


# ----------------------------------------------------------------------------
# 3. ANALOG BACKTEST
# ----------------------------------------------------------------------------
def forward_returns(close: pd.Series, dates, horizon: int):
    idx = close.index
    dates = pd.DatetimeIndex(dates)
    targets = dates + pd.Timedelta(days=horizon)
    pos = idx.searchsorted(targets)
    ok = pos < len(idx)
    pos_ok = pos[ok]
    good = (idx[pos_ok] - targets[ok]).days <= DATE_TOL_DAYS
    base_dates = dates[ok][good]
    base = close.reindex(base_dates).values
    fut = close.values[pos_ok[good]]
    return base_dates, (fut / base - 1) * 100


def effective_episodes(dates, horizon: int) -> int:
    """تعداد دوره‌های مستقل: روزهای مشابهِ نزدیک به هم یک دوره حساب می‌شوند."""
    if len(dates) == 0:
        return 0
    dates = pd.DatetimeIndex(sorted(dates))
    gaps = np.diff(dates.values).astype("timedelta64[D]").astype(int)
    return int(1 + (gaps > horizon).sum())


def backtest(d: pd.DataFrame) -> dict:
    z_now = float(d["z"].iloc[-1])
    cutoff = d.index[-1] - pd.Timedelta(days=max(FORWARD_DAYS.values()) + DATE_TOL_DAYS)
    pool = d[d.index <= cutoff]
    analog = pool.index[(pool["z"] - z_now).abs() <= Z_TOLERANCE]
    out = {"n_analogs": int(len(analog)), "h": {}}
    for label, h in FORWARD_DAYS.items():
        bd, r = forward_returns(d["close"], analog, h)
        if len(r) < MIN_ANALOG_SAMPLES:
            out["h"][label] = None
            continue
        out["h"][label] = {
            "n": int(len(r)), "n_eff": effective_episodes(bd, h),
            "mean": float(r.mean()), "median": float(np.median(r)),
            "win": float((r > 0).mean() * 100),
            **{k: float(np.percentile(r, p)) for k, p in
               (("p10", 10), ("p25", 25), ("p75", 75), ("p90", 90))},
        }
    return out


# ----------------------------------------------------------------------------
# 4. CHART
# ----------------------------------------------------------------------------
def human(v, _=None):
    if v >= 1e6:
        return f"{v/1e6:g}M"
    if v >= 1e3:
        return f"{v/1e3:g}K"
    return f"{v:g}"


def zone(z: float):
    if z >= 3:
        return "Far above trend (> +3σ)", RED
    if z >= 2:
        return "Statistically expensive (+2σ to +3σ)", RED
    if z >= 1:
        return "Above trend (+1σ to +2σ)", "#d98324"
    if z > -1:
        return "Near trend (fair zone)", MUTED
    if z > -2:
        return "Below trend (-1σ to -2σ)", GREEN
    return "Statistically cheap (< -2σ)", GREEN


def make_chart(model, bt, path: Path):
    d, sig = model["d"], model["sigma"]
    last = d.iloc[-1]
    last_date = d.index[-1]
    price, trend_now, z = float(last["close"]), float(last["trend"]), float(last["z"])
    zlabel, zcol = zone(z)

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(14, 15), facecolor=CREAM)
    gs = fig.add_gridspec(4, 1, height_ratios=[0.55, 3.6, 1.5, 1.75], hspace=0.28,
                          left=0.06, right=0.93, top=0.97, bottom=0.04)

    # ---- header KPI strip ----
    axh = fig.add_subplot(gs[0])
    axh.axis("off")
    axh.text(0.0, 0.92, "USD / TOMAN — TREND & SCENARIOS", fontsize=17,
             fontweight="bold", color=INK, va="top")
    axh.text(0.0, 0.50, f"Source: TGJU  |  Last: {last_date.date()}  |  Log-quadratic trend, "
             f"R² = {model['r2']:.3f}", fontsize=9.5, color=MUTED, va="top")
    kpis = [("PRICE", f"{price:,.0f}", INK), ("TREND", f"{trend_now:,.0f}", INK),
            ("GAP", f"{(price/trend_now-1)*100:+.1f}%", zcol), ("Z-SCORE", f"{z:+.2f}", zcol)]
    for i, (k, v, c) in enumerate(kpis):
        x = 0.52 + i * 0.12
        axh.text(x, 0.88, k, fontsize=8.5, color=MUTED, fontweight="bold", va="top")
        axh.text(x, 0.58, v, fontsize=15, color=c, fontweight="bold", va="top")
    axh.text(0.52, 0.12, f"● {zlabel}", fontsize=10.5, color=zcol, fontweight="bold", va="top")

    # ---- price + bands ----
    ax1 = fig.add_subplot(gs[1])
    ax1.set_facecolor(CREAM)
    ax1.set_yscale("log")
    future = pd.date_range(last_date, last_date + pd.Timedelta(days=180), freq="7D")
    grid = d.index.append(future[1:])
    tr = trend_at(model, grid)
    ax1.fill_between(grid, tr * np.exp(-2 * sig), tr * np.exp(2 * sig), color="#e9e6dc", alpha=0.6, zorder=1)
    ax1.fill_between(grid, tr * np.exp(-sig), tr * np.exp(sig), color="#d9e2f3", alpha=0.7, zorder=1)
    for k, col, ls in ((1, BLUE, "--"), (2, RED, "--"), (3, "#9a9a9a", ":")):
        for s in (1, -1):
            ax1.plot(grid, tr * np.exp(s * k * sig), color=col, ls=ls, lw=0.9, zorder=2)
    ax1.plot(grid, tr, color="black", lw=2, zorder=4, label="Trend")
    ax1.plot(d.index, d["close"], color="#b8860b", lw=1.5, zorder=5, label="USD price")
    ax1.axvline(last_date, color=MUTED, lw=0.8, ls=":")
    ax1.scatter([last_date], [price], color=PURPLE, s=55, zorder=7)

    # right-edge tags (de-overlapped)
    xr = grid[-1] + pd.Timedelta(days=45)
    tags = [("+3σ", tr[-1] * np.exp(3 * sig), "#777"), ("+2σ", tr[-1] * np.exp(2 * sig), RED),
            ("+1σ", tr[-1] * np.exp(sig), BLUE), ("Trend", tr[-1], "black"),
            ("-1σ", tr[-1] * np.exp(-sig), BLUE), ("-2σ", tr[-1] * np.exp(-2 * sig), RED),
            ("-3σ", tr[-1] * np.exp(-3 * sig), "#777")]
    # de-overlap in log space: min gap between tags
    ys = [np.log(v) for _, v, _ in tags]
    gap = 0.14
    pos = ys[:]
    for i in range(len(pos) - 2, -1, -1):          # from top down
        pos[i] = max(pos[i], pos[i + 1] + gap)
    shift = (np.mean(ys) - np.mean(pos))
    pos = [p + shift for p in pos]
    for (name, v, c), yp in zip(tags, pos):
        ax1.annotate(f" {name} {v/1e3:,.0f}K", xy=(grid[-1], v), xytext=(xr, np.exp(yp)),
                     textcoords="data", color=c, fontsize=8, va="center", fontweight="bold",
                     arrowprops=dict(arrowstyle="-", color=c, lw=0.5, alpha=0.6))
    ax1.annotate(f"Now {price:,.0f}", (last_date, price), xytext=(-70, 28), textcoords="offset points",
                 color=PURPLE, fontweight="bold", fontsize=10,
                 arrowprops=dict(arrowstyle="-", color=PURPLE, lw=0.8))
    ax1.set_xlim(d.index[0], grid[-1] + pd.Timedelta(days=330))
    ax1.set_ylim(float(d["close"].min()) * 0.75, float((tr * np.exp(3 * sig)).max()) * 1.1)
    ax1.yaxis.set_major_formatter(FuncFormatter(human))
    ax1.yaxis.set_minor_formatter(FuncFormatter(human))
    ax1.tick_params(axis="y", which="minor", labelsize=7)
    ax1.grid(True, alpha=0.3, ls=":")
    ax1.set_ylabel("PRICE, TOMAN (LOG)", fontweight="bold", fontsize=9)
    ax1.legend(loc="upper left", frameon=False, fontsize=9)
    plt.setp(ax1.get_xticklabels(), visible=False)

    # ---- Z-score ----
    ax2 = fig.add_subplot(gs[2], sharex=ax1)
    ax2.set_facecolor(CREAM)
    zmax = max(3.5, float(d["z"].max()) + 0.4)
    zmin = min(-3.0, float(d["z"].min()) - 0.4)
    ax2.axhspan(2, zmax, color="#f6d9d6", alpha=0.6)
    ax2.axhspan(zmin, -2, color="#dcebe3", alpha=0.7)
    ax2.plot(d.index, d["z"], color="black", lw=1)
    for lv, c in ((0, "black"), (2, RED), (-2, GREEN)):
        ax2.axhline(lv, color=c, lw=0.9, ls="-" if lv == 0 else "--")
    ax2.scatter([last_date], [z], color=PURPLE, s=55, zorder=6)
    ax2.annotate(f"{z:+.2f}", (last_date, z), xytext=(8, 6), textcoords="offset points",
                 color=PURPLE, fontweight="bold")
    ax2.set_ylim(zmin, zmax)
    ax2.set_ylabel("Z-SCORE vs TREND", fontweight="bold", fontsize=9)
    ax2.grid(True, alpha=0.3, ls=":")
    ax2.xaxis.set_major_locator(mdates.YearLocator())
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    # ---- scenario table ----
    ax3 = fig.add_subplot(gs[3])
    ax3.axis("off")
    ax3.text(0.0, 1.0, f"HISTORICAL SCENARIOS — {bt['n_analogs']} past days with similar Z (±{Z_TOLERANCE})",
             fontsize=11.5, fontweight="bold", color=INK, va="top", transform=ax3.transAxes)
    cols = ["Horizon", "Pessimistic\n(P10)", "Cautious\n(P25)", "Median", "Optimistic\n(P75)",
            "Strong\n(P90)", "Up-prob.", "Indep.\nepisodes"]
    rows = []
    for lab in FORWARD_DAYS:
        r = bt["h"][lab]
        if r is None:
            rows.append([lab] + ["—"] * 7)
            continue
        cell = lambda k: f"{price*(1+r[k]/100):,.0f}\n({r[k]:+.1f}%)"
        rows.append([lab, cell("p10"), cell("p25"), cell("median"), cell("p75"), cell("p90"),
                     f"{r['win']:.0f}%", f"{r['n_eff']}"])
    tb = ax3.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center",
                   bbox=[0, 0.02, 1, 0.80])
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    for (ri, ci), cell in tb.get_celld().items():
        cell.set_edgecolor("#d8d4c8")
        if ri == 0:
            cell.set_facecolor("#ece8dc")
            cell.set_text_props(fontweight="bold", color=INK, fontsize=9)
        else:
            cell.set_facecolor("white" if ri % 2 else "#f6f4ec")
            if ci == 0:
                cell.set_text_props(fontweight="bold")
            if ci == 3:
                cell.set_text_props(fontweight="bold", color=PURPLE)
    fig.text(0.06, 0.012, "Statistical analysis, not a forecast or investment advice.  |  SAINVEST_ · t.me/GoldSAinvest",
             fontsize=8.5, color=MUTED)
    fig.savefig(path, dpi=130, facecolor=CREAM)
    plt.close(fig)
    print(f"Chart saved: {path}")


# ----------------------------------------------------------------------------
# 5. CAPTION + TELEGRAM
# ----------------------------------------------------------------------------
def caption(model, bt) -> str:
    last = model["d"].iloc[-1]
    z = float(last["z"])
    price, trend = float(last["close"]), float(last["trend"])
    emoji = "🔴" if z >= 2 else "🟠" if z >= 1 else "⚪" if z > -1 else "🟢"
    state = ("خیلی بالاتر از روند" if z >= 2 else "بالاتر از روند" if z >= 1 else
             "نزدیک روند" if z > -1 else "پایین‌تر از روند")
    lines = ["💵 <b>روند بلندمدت دلار (تومان) — هفتگی</b>",
             f"قیمت: <b>{price:,.0f}</b> | روند: {trend:,.0f}",
             f"{emoji} Z = <b>{z:+.2f}</b> — {state}"]
    r = bt["h"].get("3M")
    if r:
        lines.append(f"سناریوی ۳ ماهه (میانه): <b>{price*(1+r['median']/100):,.0f}</b> "
                     f"| بازه P10–P90: {price*(1+r['p10']/100):,.0f} تا {price*(1+r['p90']/100):,.0f}")
    return "\n".join(lines)


def send_photo(path: Path, cap: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": cap[:1024], "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


def main():
    print("🚀 USD trend dashboard (TGJU)")
    df = get_history()
    model = fit_trend(df)
    bt = backtest(model["d"])
    make_chart(model, bt, CHART_PATH)
    cap = caption(model, bt)
    print(cap)
    if DRY_RUN:
        print("DRY_RUN: Telegram skipped.")
        return
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError("BOT_TOKEN / CHAT_ID تنظیم نشده‌اند")
    send_photo(CHART_PATH, cap)
    print("Sent.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
