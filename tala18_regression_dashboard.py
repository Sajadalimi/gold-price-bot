"""
SAINVEST_ | TALA 18G Master Dashboard — Regression Channel & Z-Scores
=====================================================================
Daily agent (runs before 12:00 Tehran time via GitHub Actions) that:

1. Pulls the full OHLC history of 18k gold (per gram) from TGJU via
   algotik_tse (att.get_currency, no API key / no quota). A CSV copy is kept
   in the repo as a fallback if the live fetch fails.
2. Builds MONTHLY candles (as in the reference dashboard); Z-scores use DAILY closes.
3. Fits a log-linear regression trend on MONTHLY closes:
        ln(P) = a + b * t(months)
   -> monthly growth, annualized growth, residual sigma (log), R2 (log & price),
      MAPE (price space) — exactly the stats shown on the reference dashboard.
4. Builds the +-1/2/3 sigma channel around the trend and extends it to the
   forecast date (Dec 31 of the current year) -> FORECAST SUMMARY box.
5. Computes two Z-scores:
      - Regression Z-score : (ln P - trend) / residual sigma
      - Rolling Z-score    : 60-trading-day rolling z of ln P (short-term swing)
6. Historical-analog backtest: past weeks with a similar regression Z ->
   forward 4/13/26-week return distribution -> probabilistic price scenarios.
7. Renders ONE dashboard image (header KPIs, price channel, Rolling Z, Regression Z,
   scenario table; cream theme, English labels) and sends it with a SHORT Persian caption.
   Data source: TGJU only (algotik_tse), CSV cache as fallback.

ENV:
    BOT_TOKEN, CHAT_ID
Optional (testing):
    DRY_RUN=1     -> do not send to Telegram, only save PNG + print message
    SKIP_FETCH=1  -> use the cached CSV only (no live fetch)
"""

import os
import sys
import math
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
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

DRY_RUN = os.environ.get("DRY_RUN") == "1"
SKIP_FETCH = os.environ.get("SKIP_FETCH") == "1"

# نام‌های معتبر طلای ۱۸ عیار در algotik_tse (TGJU) — به ترتیب امتحان می‌شوند
GOLD18_NAMES = ["geram18", "gold-18k", "طلای ۱۸ عیار"]
HISTORY_LIMIT = 4000                  # آخرین N رکورد (≈ ۱۱ سال) — پوشش کامل از ۱۳۹۶

# TGJU قیمت را بر حسب ریال می‌دهد (مطابق نمودار مرجع). اگر آخرین قیمت کمتر از این
# مقدار بود، داده تومان فرض می‌شود و ×۱۰ می‌شود. (طلای ۱۸ ≈ ۲۵۰ میلیون ریال)
RIAL_SANITY_MIN = 1e8
TOMAN_TO_RIAL = 10   # برای تبدیل ریال→تومان در متن گزارش (نمایش)
ROLLING_DAYS = 60                     # پنجره Rolling Z (روز معاملاتی) برای نوسان‌گیری کوتاه‌مدت
ANALOG_Z_TOL = 0.30
ANALOG_ROLL_TOL = 0.30
MIN_ANALOG_SAMPLES = 30
FORWARD_DAYS = {"۱ ماه": 30, "۳ ماه": 90, "۶ ماه": 180}          # بک‌تست Regression Z
FORWARD_DAYS_SHORT = {"۱ هفته": 7, "۲ هفته": 14, "۱ ماه": 30}      # بک‌تست Rolling Z
MIN_SHORT_SAMPLES = 15
DATE_TOL_DAYS = 5

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)
CACHE_PATH = DATA_DIR / "tala18_history.csv"
CHART_PATH = DATA_DIR / "tala18_master_dashboard.png"

CREAM = "#FBFAF6"
CHANNEL_LINK = "📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>"


# ----------------------------------------------------------------------------
# 1. DATA (algotik_tse -> TGJU + CSV fallback cache)
# ----------------------------------------------------------------------------
def fetch_algotik() -> pd.DataFrame:
    import algotik_tse as att
    last_err = None
    for name in GOLD18_NAMES:
        try:
            print(f"Fetching algotik get_currency(name={name!r}, limit={HISTORY_LIMIT}) ...")
            df = att.get_currency(
                name=name,
                limit=HISTORY_LIMIT,
                date_format="gregorian",
                ascending=True,
                progress=False,
            ).copy()
            if df is None or df.empty:
                raise ValueError("empty")
            df.columns = [str(c).strip().capitalize() for c in df.columns]
            if "Close" not in df.columns:
                raise ValueError(f"ستون Close پیدا نشد: {list(df.columns)}")
            for c in ["Open", "High", "Low", "Close"]:
                if c not in df.columns:
                    df[c] = df["Close"]
                df[c] = pd.to_numeric(df[c], errors="coerce")
            df = df.dropna(subset=["Close"])
            df = df[df["Close"] > 0]
            idx = pd.to_datetime(df.index, errors="coerce")
            df = df.set_index(idx)
            df = df[~df.index.isna()].sort_index()
            df = df[~df.index.duplicated(keep="last")]
            out = df[["Open", "High", "Low", "Close"]].rename(columns=str.lower)
            out.index = out.index.normalize()
            out.index.name = "date"
            print(f"  OK: {len(out)} rows, {out.index.min().date()} -> {out.index.max().date()}")
            return out
        except Exception as e:
            last_err = e
            print(f"  name={name!r} failed: {type(e).__name__}: {e}")
    raise RuntimeError(f"دریافت طلای ۱۸ عیار از algotik ناموفق بود: {last_err}")


def load_cache() -> pd.DataFrame:
    if CACHE_PATH.exists():
        return pd.read_csv(CACHE_PATH, parse_dates=["date"]).set_index("date").sort_index()
    return pd.DataFrame(columns=["open", "high", "low", "close"])


def get_history() -> pd.DataFrame:
    df = None
    if not SKIP_FETCH:
        try:
            df = fetch_algotik()
            df.reset_index().to_csv(CACHE_PATH, index=False)
        except Exception as e:
            print(f"WARNING: live fetch failed, falling back to cache: {e}")
    if df is None:
        df = load_cache()
    if df.empty:
        raise RuntimeError("تاریخچه قیمت خالی است (نه دریافت زنده، نه کش)")

    df = df.copy()
    for c in ["open", "high", "low"]:
        df[c] = df[c].fillna(df["close"])
    df = df[df["close"] > 0]
    # تشخیص خودکار واحد: باید ریال باشد
    if float(df["close"].iloc[-1]) < RIAL_SANITY_MIN:
        print("Unit looks like Toman -> converting to Rial (x10)")
        df[["open", "high", "low", "close"]] *= 10
    df["high"] = df[["open", "high", "low", "close"]].max(axis=1)
    df["low"] = df[["open", "high", "low", "close"]].min(axis=1)
    print(f"History: {len(df)} daily rows, {df.index.min().date()} -> {df.index.max().date()}")
    if len(df) < 400:
        raise RuntimeError("داده تاریخی کافی برای رگرسیون بلندمدت وجود ندارد")
    return df


def month_end_resample(obj, how):
    try:
        return obj.resample("ME").agg(how)
    except ValueError:  # pandas < 2.2
        return obj.resample("M").agg(how)


# ----------------------------------------------------------------------------
# 2. REGRESSION  (ماهانه برای برازش و کندل؛ روزانه برای Z-Score)
# ----------------------------------------------------------------------------
DAYS_PER_MONTH = 30.4375


def fit_regression(daily: pd.DataFrame) -> dict:
    t0 = daily.index[0]

    # --- کندل‌های ماهانه (OHLC) ---
    monthly = month_end_resample(daily, {"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    # تاریخ واقعی آخرین روز داده در هر ماه (برای ماه جاری ناقص، همان آخرین روز موجود)
    real_last = pd.Series(daily.index, index=daily.index).groupby(daily.index.to_period("M")).max()
    monthly["real_date"] = [real_last[p] for p in monthly.index.to_period("M")]
    monthly["period_start"] = monthly.index.to_period("M").start_time

    # --- رگرسیون لگاریتمی روی کلوزهای ماهانه ---
    tm = ((monthly["real_date"] - t0).dt.days / DAYS_PER_MONTH).values.astype(float)
    ym = np.log(monthly["close"].values.astype(float))
    slope, intercept = np.polyfit(tm, ym, 1)

    fit_m = intercept + slope * tm
    sigma = float((ym - fit_m).std(ddof=2))
    r2_log = 1 - float(((ym - fit_m) ** 2).sum()) / float(((ym - ym.mean()) ** 2).sum())
    pm = monthly["close"].values.astype(float)
    pred_p = np.exp(fit_m)
    r2_price = 1 - float(((pm - pred_p) ** 2).sum()) / float(((pm - pm.mean()) ** 2).sum())
    mape = float(np.mean(np.abs((pm - pred_p) / pm)) * 100)

    def trend_at(ts):
        t = (pd.DatetimeIndex(ts) - t0).days / DAYS_PER_MONTH
        return np.exp(intercept + slope * np.asarray(t, dtype=float))

    # --- Z-Score ها روی داده روزانه ---
    d = daily.copy()
    d["trend"] = trend_at(d.index)
    d["ln_p"] = np.log(d["close"])
    d["z"] = (d["ln_p"] - np.log(d["trend"])) / sigma
    d["roll_mean"] = d["ln_p"].rolling(ROLLING_DAYS, min_periods=ROLLING_DAYS).mean()
    d["roll_std"] = d["ln_p"].rolling(ROLLING_DAYS, min_periods=ROLLING_DAYS).std()
    d["rolling_z"] = (d["ln_p"] - d["roll_mean"]) / d["roll_std"]

    return {
        "daily": d,
        "monthly": monthly,
        "t0": t0,
        "slope": float(slope),
        "intercept": float(intercept),
        "sigma": sigma,
        "r2_log": r2_log,
        "r2_price": r2_price,
        "mape": mape,
        "n_obs": int(len(monthly)),
        "monthly_growth": math.exp(slope) - 1,
        "annual_growth": math.exp(slope * 12) - 1,
        "trend_at": trend_at,
        "since": monthly.index[0],
    }


def forecast_summary(reg: dict, last_date: pd.Timestamp) -> dict:
    target = pd.Timestamp(year=last_date.year, month=12, day=31)
    if target <= last_date + pd.Timedelta(days=14):   # آخر سال نزدیک است -> سال بعد
        target = pd.Timestamp(year=last_date.year + 1, month=12, day=31)
    trend = float(reg["trend_at"]([target])[0])
    s = reg["sigma"]
    out = {"date": target, "trend": trend}
    for k in (1, 2, 3):
        out[f"+{k}"] = trend * math.exp(k * s)
        out[f"-{k}"] = trend * math.exp(-k * s)
    try:
        import jdatetime
        out["jalali_year"] = jdatetime.date.fromgregorian(date=target.date()).year
    except Exception:
        out["jalali_year"] = target.year - 621
    return out


# ----------------------------------------------------------------------------
# 3. HISTORICAL-ANALOG BACKTESTS (بر پایه تاریخ تقویمی، مقاوم به تعطیلی/خلأ داده)
# ----------------------------------------------------------------------------
def forward_returns(close: pd.Series, dates, horizon_days: int) -> np.ndarray:
    idx = close.index
    targets = pd.DatetimeIndex(dates) + pd.Timedelta(days=horizon_days)
    pos = idx.searchsorted(targets)
    ok = pos < len(idx)
    pos_ok = pos[ok]
    gap = (idx[pos_ok] - targets[ok]).days
    good = gap <= DATE_TOL_DAYS
    base = close.reindex(pd.DatetimeIndex(dates)[ok][good]).values
    fut = close.values[pos_ok[good]]
    return (fut / base - 1) * 100


def summarize(rets: np.ndarray, min_n: int):
    if len(rets) < min_n:
        return None
    return {
        "n": int(len(rets)),
        "mean": float(rets.mean()),
        "median": float(np.median(rets)),
        "win": float((rets > 0).mean() * 100),
        "p10": float(np.percentile(rets, 10)),
        "p25": float(np.percentile(rets, 25)),
        "p75": float(np.percentile(rets, 75)),
        "p90": float(np.percentile(rets, 90)),
    }


def analog_backtest(d: pd.DataFrame, col: str, horizons: dict, tol: float, min_n: int) -> dict:
    series = d[col].dropna()
    now = float(series.iloc[-1])
    max_h = max(horizons.values())
    cutoff = d.index[-1] - pd.Timedelta(days=max_h + DATE_TOL_DAYS)
    pool = series[series.index <= cutoff]
    analog_dates = pool[(pool - now).abs() <= tol].index
    out = {"z_now": now, "n_analogs": int(len(analog_dates)), "horizons": {}}
    for label, h in horizons.items():
        out["horizons"][label] = summarize(forward_returns(d["close"], analog_dates, h), min_n)
    return out


# ----------------------------------------------------------------------------
# 4. CHART
# ----------------------------------------------------------------------------
def draw_candles(ax, mo: pd.DataFrame):
    up, down = "#2f9e75", "#c0392b"
    width = 20.0  # days (کندل ماهانه)
    for _, row in mo.iterrows():
        color = up if row["close"] >= row["open"] else down
        x = mdates.date2num(row["period_start"] + pd.Timedelta(days=14.5))
        ax.plot([x, x], [row["low"], row["high"]], color=color, linewidth=0.9, zorder=3)
        lo, hi = sorted([row["open"], row["close"]])
        ax.add_patch(Rectangle((x - width / 2, lo), width, max(hi - lo, row["close"] * 0.0005),
                               facecolor=color, edgecolor=color, linewidth=0.5, zorder=4))


def human_axis(v, _pos):
    if v >= 1e9:
        return f"{v/1e9:g}B"
    if v >= 1e6:
        return f"{v/1e6:g}M"
    return f"{v:,.0f}"



def z_zone(z: float):
    if z >= 3:
        return "Far above channel (> +3σ)", "#c0392b"
    if z >= 2:
        return "Statistically expensive (+2σ to +3σ)", "#c0392b"
    if z >= 1:
        return "Above trend (+1σ to +2σ)", "#d98324"
    if z > -1:
        return "Near trend (fair zone)", "#6b7280"
    if z > -2:
        return "Below trend (-1σ to -2σ)", "#2f9e75"
    return "Statistically cheap (< -2σ)", "#2f9e75"


def draw_header(ax, reg: dict):
    ax.axis("off")
    last = reg["daily"].iloc[-1]
    price, trend, z = float(last["close"]), float(last["trend"]), float(last["z"])
    rz = last["rolling_z"]
    label, col = z_zone(z)
    ax.text(0.0, 0.95, "TALA 18G — REGRESSION & Z-SCORES", fontsize=16, fontweight="bold",
            color="#1f2430", va="top")
    ax.text(0.0, 0.50, f"Source: TGJU  |  Last: {reg['daily'].index[-1].date()}  |  prices in Rial / gram",
            fontsize=9.5, color="#6b7280", va="top")
    kp = [("PRICE (TOMAN)", toman(price), "#1f2430"), ("TREND (TOMAN)", toman(trend), "#1f2430"),
          ("REGRESSION Z", f"{z:+.2f}", col),
          ("ROLLING Z", f"{float(rz):+.2f}" if pd.notna(rz) else "—", "#6f42c1")]
    for i, (k, v, c) in enumerate(kp):
        x = 0.56 + i * 0.115
        ax.text(x, 0.92, k, fontsize=8.5, color="#6b7280", fontweight="bold", va="top")
        ax.text(x, 0.62, v, fontsize=14, color=c, fontweight="bold", va="top")
    ax.text(0.56, 0.14, f"● {label}", fontsize=11, color=col, fontweight="bold", va="top")


def draw_scenarios(ax, reg: dict, bt: dict, bt_short: dict):
    ax.axis("off")
    price = float(reg["daily"]["close"].iloc[-1])
    ax.text(0.0, 1.0, f"HISTORICAL SCENARIOS (TOMAN) — {bt['n_analogs']} past days with similar "
            f"Regression Z (±{ANALOG_Z_TOL})", fontsize=12, fontweight="bold", color="#1f2430",
            va="top", transform=ax.transAxes)
    cols = ["Horizon", "Pessimistic\n(P10)", "Cautious\n(P25)", "Median", "Optimistic\n(P75)",
            "Strong\n(P90)", "Up-prob."]
    rows = []
    for lab, res in bt["horizons"].items():
        en = {"۱ ماه": "1M", "۳ ماه": "3M", "۶ ماه": "6M"}.get(lab, lab)
        if res is None:
            rows.append([en] + ["—"] * 6)
            continue
        cell = lambda k: f"{toman(price * (1 + res[k] / 100))}\n({res[k]:+.1f}%)"
        rows.append([en, cell("p10"), cell("p25"), cell("median"), cell("p75"), cell("p90"), f"{res['win']:.0f}%"])
    tb = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center", bbox=[0, 0.08, 1, 0.74])
    tb.auto_set_font_size(False)
    tb.set_fontsize(10.5)
    for (ri, ci), c in tb.get_celld().items():
        c.set_edgecolor("#d8d4c8")
        if ri == 0:
            c.set_facecolor("#ece8dc")
            c.set_text_props(fontweight="bold", fontsize=9.5)
        else:
            c.set_facecolor("white" if ri % 2 else "#f6f4ec")
            if ci == 0:
                c.set_text_props(fontweight="bold")
            if ci == 3:
                c.set_text_props(fontweight="bold", color="#6f42c1")


def make_chart(reg: dict, fc: dict, bt: dict, bt_short: dict, path: Path):
    d = reg["daily"]
    mo = reg["monthly"]
    sigma = reg["sigma"]
    last = d.iloc[-1]
    last_date = d.index[-1]
    x_end = fc["date"] + pd.Timedelta(days=45)

    grid = pd.date_range(d.index[0], fc["date"], freq="7D")
    if grid[-1] != fc["date"]:
        grid = grid.append(pd.DatetimeIndex([fc["date"]]))
    trend_line = reg["trend_at"](grid)

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(16, 18), facecolor=CREAM)
    gs = fig.add_gridspec(5, 1, height_ratios=[0.55, 3.4, 1.15, 1.6, 1.5], hspace=0.3)
    draw_header(fig.add_subplot(gs[0]), reg)

    # ---------------- Panel 1: monthly candles + channel ----------------
    ax1 = fig.add_subplot(gs[1])
    ax1.set_facecolor(CREAM)
    ax1.set_yscale("log")

    ax1.plot(grid, trend_line, color="black", linewidth=2.0, label="Trend", zorder=5)
    styles = {1: ("#3b4cc0", "--", 0.9, "±1σ"), 2: ("#d9534f", "--", 0.9, "±2σ"), 3: ("#9a9a9a", ":", 1.0, "±3σ")}
    for k, (col, ls, lw, lab) in styles.items():
        ax1.plot(grid, trend_line * math.exp(k * sigma), color=col, linestyle=ls, linewidth=lw, zorder=2, label=lab)
        ax1.plot(grid, trend_line * math.exp(-k * sigma), color=col, linestyle=ls, linewidth=lw, zorder=2)

    draw_candles(ax1, mo)

    ax1.set_xlim(d.index[0] - pd.Timedelta(days=30), x_end)
    lo = float(min(mo["low"].min(), (trend_line * math.exp(-3 * sigma)).min()))
    hi = float(max(mo["high"].max(), fc["+3"]))
    ax1.set_ylim(lo * 0.85, hi * 1.15)
    ax1.yaxis.tick_right()
    ax1.yaxis.set_label_position("right")
    ax1.set_ylabel("PRICE (LOG SCALE)", fontweight="bold")
    ax1.yaxis.set_major_formatter(FuncFormatter(human_axis))
    ax1.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 3, 5), numticks=20))
    ax1.yaxis.set_minor_formatter(FuncFormatter(human_axis))
    ax1.tick_params(axis="y", which="minor", labelsize=7)
    ax1.grid(True, which="major", alpha=0.35, linestyle=":")
    plt.setp(ax1.get_xticklabels(), visible=False)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.70), frameon=False, fontsize=8)

    forecast_txt = (
        f"FORECAST SUMMARY (TARGET: END OF {fc['jalali_year']})\n"
        f"Forecast Date: {fc['date'].date()}\n"
        f"Trend: {fc['trend']:,.0f}\n"
        f"+1σ: {fc['+1']:,.0f}  |  -1σ: {fc['-1']:,.0f}\n"
        f"+2σ: {fc['+2']:,.0f}  |  -2σ: {fc['-2']:,.0f}\n"
        f"+3σ: {fc['+3']:,.0f}  |  -3σ: {fc['-3']:,.0f}\n"
        f"Last Real Close: {last['close']:,.0f}\n"
        f"Last Real Date: {last_date.date()}"
    )
    ax1.text(0.012, 0.985, forecast_txt, transform=ax1.transAxes, va="top", ha="left",
             fontsize=8.5, fontweight="bold", family="monospace",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#555", alpha=0.95), zorder=10)

    stats_txt = (
        f"REGRESSION STATISTICS (Since {reg['since'].year})\n"
        f"Observations: {reg['n_obs']}\n"
        f"Log Slope (Monthly): {reg['slope']:.6f}\n"
        f"Monthly Growth Rate: {reg['monthly_growth']*100:.2f}%\n"
        f"Annualized Growth Rate: {reg['annual_growth']*100:.2f}%\n"
        f"R² (log-space): {reg['r2_log']:.4f} | R² (price): {reg['r2_price']:.4f}\n"
        f"MAPE (price-space): {reg['mape']:.2f}%\n"
        f"Residual Sigma (log): {sigma:.6f}"
    )
    ax1.text(0.988, 0.015, stats_txt, transform=ax1.transAxes, va="bottom", ha="right",
             fontsize=8, family="monospace",
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor="#555", alpha=0.95), zorder=10)

    # ---------------- Panel 2: Rolling Z (short-term swing) ----------------
    ax2 = fig.add_subplot(gs[2], sharex=ax1)
    ax2.set_facecolor(CREAM)
    rz = d["rolling_z"]
    rmax = max(3.0, float(np.nanmax(rz)) + 0.4)
    rmin = min(-2.5, float(np.nanmin(rz)) - 0.3)
    ax2.axhspan(2, rmax, color="#f6d9d6", alpha=0.5)
    ax2.axhspan(rmin, -2, color="#e3ecf5", alpha=0.6)
    ax2.plot(d.index, rz, color="black", linewidth=0.9)
    ax2.axhline(0, color="black", linewidth=1.0)
    ax2.axhline(2, color="#d9534f", linestyle="--", linewidth=0.9)
    ax2.axhline(-2, color="#3b6ea5", linestyle="--", linewidth=0.9)
    rl = float(rz.iloc[-1]) if pd.notna(rz.iloc[-1]) else None
    if rl is not None:
        ax2.scatter([last_date], [rl], color="#6f42c1", s=40, zorder=6)
        ax2.annotate(f"{rl:.2f}", (last_date, rl), textcoords="offset points", xytext=(6, 6),
                     color="#6f42c1", fontweight="bold", fontsize=9)
    ax2.set_ylim(rmin, rmax)
    ax2.set_ylabel(f"Rolling Z-Score ({ROLLING_DAYS}D)", fontweight="bold")
    ax2.grid(True, alpha=0.3, linestyle=":")
    ax2.yaxis.tick_right()
    ax2.yaxis.set_label_position("right")
    plt.setp(ax2.get_xticklabels(), visible=False)

    # ---------------- Panel 3: Regression Z ----------------
    ax3 = fig.add_subplot(gs[3], sharex=ax1)
    ax3.set_facecolor(CREAM)
    zmax = max(4.0, float(np.nanmax(d["z"])) + 0.6)
    zmin = min(-2.5, float(np.nanmin(d["z"])) - 0.4)
    ax3.axhspan(2, zmax, color="#f6d9d6", alpha=0.55)
    ax3.axhspan(zmin, 0, color="#e3ecf5", alpha=0.55)
    ax3.plot(d.index, d["z"], color="black", linewidth=1.0)
    ax3.axhline(0, color="black", linewidth=1.0)
    ax3.axhline(2, color="#d9534f", linestyle="--", linewidth=0.9)
    ax3.axhline(-2, color="#3b6ea5", linestyle="--", linewidth=0.9)
    zl = float(last["z"])
    ax3.scatter([last_date], [zl], color="#6f42c1", s=60, zorder=6)
    ax3.annotate(f"{zl:.2f}", (last_date, zl), textcoords="offset points", xytext=(6, 8),
                 color="#6f42c1", fontweight="bold", fontsize=9)
    ax3.set_ylim(zmin, zmax)
    ax3.set_ylabel("Regression Z-Score", fontweight="bold")
    ax3.grid(True, alpha=0.3, linestyle=":")
    ax3.yaxis.tick_right()
    ax3.yaxis.set_label_position("right")
    ax3.xaxis.set_major_locator(mdates.YearLocator())
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    draw_scenarios(fig.add_subplot(gs[4]), reg, bt, bt_short)
    fig.text(0.5, 0.075, "Statistical analysis, not investment advice.  |  SAINVEST_ · t.me/GoldSAinvest",
             fontsize=9, color="#555", ha="center")
    fig.savefig(path, dpi=130, facecolor=CREAM, bbox_inches="tight")
    plt.close(fig)
    print(f"Chart saved: {path}")


# ----------------------------------------------------------------------------
# 5. PERSIAN REPORT
# ----------------------------------------------------------------------------
def toman(rial: float) -> str:
    return f"{rial / TOMAN_TO_RIAL:,.0f}"


def fmt_pct(x, plus=True):
    sign = "+" if (x >= 0 and plus) else ""
    return f"{sign}{x:.2f}٪"


def classify_z(z: float):
    if z >= 3:
        return "🔴🔴🔴", "خیلی بالاتر از کانال (فراتر از ۳σ)"
    if z >= 2:
        return "🔴🔴", "بالاتر از ۲σ مثبت (منطقه مقاومت قوی / گرانی آماری)"
    if z >= 1:
        return "🟠", "بین ۱σ و ۲σ مثبت (بالاتر از روند)"
    if z > 0.3:
        return "🟡", "کمی بالاتر از روند"
    if z >= -0.3:
        return "⚪", "روی خط روند (منصفانه)"
    if z > -1:
        return "🟡", "کمی پایین‌تر از روند"
    if z > -2:
        return "🟢", "بین ۱σ و ۲σ منفی (ارزان نسبت به روند)"
    return "🟢🟢", "پایین‌تر از ۲σ منفی (ارزانی آماری / کف کانال)"


def classify_rolling(rz: float):
    if rz >= 2:
        return "🔴", "کشیدگی افراطی رو به بالا نسبت به میانگین کوتاه‌مدت (Overextended)"
    if rz >= 1:
        return "🟠", "قوی‌تر از میانگین کوتاه‌مدت؛ روند صعودی کوتاه‌مدت سالم ولی هنوز افراطی نیست"
    if rz > -1:
        return "⚪", "نزدیک میانگین کوتاه‌مدت (بدون سیگنال افراطی)"
    if rz > -2:
        return "🟡", "زیر میانگین کوتاه‌مدت؛ پولبک/ضعف کوتاه‌مدت"
    return "🟢", "افت افراطی رو به پایین نسبت به میانگین کوتاه‌مدت؛ احتمال برگشت (بانس) بیشتر"


def combined_view(z: float, rz: float) -> str:
    if z >= 2 and rz >= 2:
        return "گرانی بلندمدت + کشیدگی کوتاه‌مدت هم‌زمان ← بیشترین ریسک اصلاح؛ خرید جدید پرریسک، مناسب مدیریت سود/کاهش حجم."
    if z >= 2 and rz < 1:
        return "از کانال بلندمدت گران است ولی فشار کوتاه‌مدت فروکش کرده ← اصلاح/تثبیت در حال انجام؛ منتظر تأیید بمانید."
    if z >= 2:
        return "سطح بلندمدت گران است ولی مومنتوم کوتاه‌مدت هنوز مثبت ← ادامه روند محتمل اما با ریسک بالا؛ حد ضرر نزدیک."
    if z < 1 and rz <= -1.5:
        return "قیمت از روند بلندمدت دور نشده ولی کوتاه‌مدت افت افراطی دارد ← ناحیه جذاب‌تر برای ورود پله‌ای (پولبک در روند)."
    if rz >= 2:
        return "رشد کوتاه‌مدت سریع‌تر از معمول است ← ورود جدید در سقف کوتاه‌مدت پرریسک؛ بهتر است منتظر پولبک بمانید."
    return "هیچ‌کدام از دو Z-Score در منطقه افراطی هم‌جهت نیستند ← سیگنال قوی وجود ندارد."


def build_message(reg: dict, fc: dict, bt: dict, bt_short: dict) -> str:
    d = reg["daily"]
    last = d.iloc[-1]
    price = float(last["close"])
    trend_now = float(last["trend"])
    z = float(last["z"])
    sigma = reg["sigma"]
    emoji, label = classify_z(z)
    dev_pct = (price / trend_now - 1) * 100

    z_prev = float(d["z"].iloc[-31]) if len(d) > 31 else z
    dz = z - z_prev
    if dz > 0.25:
        momentum = f"🔺 فاصله از روند در ۳۰ روز اخیر زیاد شده ({dz:+.2f} واحد Z)"
    elif dz < -0.25:
        momentum = f"🔻 فاصله از روند در ۳۰ روز اخیر کم شده ({dz:+.2f} واحد Z)"
    else:
        momentum = f"➖ فاصله از روند تقریباً ثابت ({dz:+.2f} واحد Z)"

    lv = {k: trend_now * math.exp(k * sigma) for k in (3, 2, 1, -1, -2, -3)}
    pct_rank = float((d["z"] < z).mean() * 100)
    now_str = dt.datetime.now(dt.timezone(dt.timedelta(hours=3, minutes=30))).strftime("%Y-%m-%d")

    L = []
    L.append("🥇 <b>داشبورد رگرسیون و Z-Score طلای ۱۸ عیار (هر گرم)</b>")
    L.append(f"📅 {now_str} | آخرین داده: {last.name.date()}")
    L.append("")
    L.append(f"💰 قیمت فعلی: <b>{toman(price)} تومان</b>")
    L.append(f"📈 خط روند امروز: {toman(trend_now)} تومان  (فاصله از روند: {fmt_pct(dev_pct)})")
    L.append(f"{emoji} <b>Regression Z-Score: {z:+.2f}</b> — {label}")
    L.append(f"رتبه صدکی Z در کل تاریخچه: {pct_rank:.0f}٪")
    L.append(momentum)
    L.append("")
    L.append("📐 <b>کانال انحراف معیار امروز (تومان):</b>")
    L.append(f"   +۳σ: {toman(lv[3])}")
    L.append(f"   +۲σ: {toman(lv[2])}  ← مقاومت کلیدی کانال")
    L.append(f"   +۱σ: {toman(lv[1])}")
    L.append(f"   روند: {toman(trend_now)}")
    L.append(f"   −۱σ: {toman(lv[-1])}")
    L.append(f"   −۲σ: {toman(lv[-2])}  ← حمایت کلیدی کانال")
    L.append(f"   −۳σ: {toman(lv[-3])}")
    L.append("")
    L.append(f"🎯 <b>پیش‌بینی کانال تا {fc['date'].date()} (پایان {fc['jalali_year']}):</b>")
    L.append(f"   روند: {toman(fc['trend'])} تومان")
    L.append(f"   ±۱σ: {toman(fc['-1'])} تا {toman(fc['+1'])}")
    L.append(f"   ±۲σ: {toman(fc['-2'])} تا {toman(fc['+2'])}")
    L.append(f"   ±۳σ: {toman(fc['-3'])} تا {toman(fc['+3'])}")
    L.append("")
    L.append(f"📊 <b>آمار رگرسیون (لگاریتمی، {reg['n_obs']} کندل ماهانه از {reg['since'].year}):</b>")
    L.append(f"   شیب لگاریتمی ماهانه: {reg['slope']:.6f}")
    L.append(f"   رشد ماهانه روند: {reg['monthly_growth']*100:.2f}٪ | رشد سالانه: {reg['annual_growth']*100:.2f}٪")
    L.append(f"   R² لگاریتمی: {reg['r2_log']:.4f} | R² قیمتی: {reg['r2_price']:.4f}")
    L.append(f"   MAPE: {reg['mape']:.2f}٪ | سیگمای باقیمانده (لگ): {sigma:.6f}")

    # ---------------- Rolling Z ----------------
    L.append("")
    L.append("━━━━━━━━━━━━━━━━━━━━")
    L.append(f"⚡ <b>Rolling Z-Score — نوسان‌گیری کوتاه‌مدت (پنجره {ROLLING_DAYS} روزه)</b>")
    rz = last["rolling_z"]
    if pd.isna(rz):
        L.append("داده کافی برای Rolling Z وجود ندارد.")
    else:
        rz = float(rz)
        r_emoji, r_label = classify_rolling(rz)
        rm, rs = float(last["roll_mean"]), float(last["roll_std"])
        rlv = {k: math.exp(rm + k * rs) for k in (2, 1, -1, -2)}
        rz_prev = float(d["rolling_z"].iloc[-6]) if len(d) > 6 and pd.notna(d["rolling_z"].iloc[-6]) else rz
        L.append(f"{r_emoji} <b>Rolling Z: {rz:+.2f}</b> (۵ روز قبل: {rz_prev:+.2f}) — {r_label}")
        L.append("سطوح قیمتی نوسان‌گیری (میانگین و انحراف معیار ۶۰ روز اخیر، تومان):")
        L.append(f"   +۲σ کوتاه‌مدت: {toman(rlv[2])}  ← سقف نوسان‌گیری")
        L.append(f"   +۱σ: {toman(rlv[1])}")
        L.append(f"   میانگین ۶۰ روزه: {toman(math.exp(rm))}")
        L.append(f"   −۱σ: {toman(rlv[-1])}")
        L.append(f"   −۲σ کوتاه‌مدت: {toman(rlv[-2])}  ← کف نوسان‌گیری")
        L.append("")
        L.append("🧭 <b>برداشت ترکیبی (Regression Z + Rolling Z):</b>")
        L.append(combined_view(z, rz))

        L.append("")
        L.append(f"🧪 بک‌تست Rolling Z — {bt_short['n_analogs']} روز مشابه (±{ANALOG_ROLL_TOL}):")
        if bt_short["n_analogs"] < MIN_SHORT_SAMPLES:
            L.append("⚠️ نمونه کافی نیست.")
        else:
            for h_label, res in bt_short["horizons"].items():
                if res is None:
                    L.append(f"   • {h_label}: داده کافی نیست")
                else:
                    L.append(f"   • {h_label}: میانگین {fmt_pct(res['mean'])} | میانه {fmt_pct(res['median'])} "
                             f"| احتمال مثبت {res['win']:.0f}٪ | بازه ۲۵–۷۵٪: [{fmt_pct(res['p25'])}, {fmt_pct(res['p75'])}] (n={res['n']})")

    L.append("")
    L.append("📘 <b>راهنمای خواندن پنل دوم (Rolling Z-Score):</b>")
    L.append("• این پنل فاصله قیمت را از <b>میانگین ۶۰ روز اخیر</b> (نه از روند بلندمدت) بر حسب انحراف معیار همان بازه نشان می‌دهد؛ "
             "برای همین برای نوسان‌گیری کوتاه‌مدت (چند روز تا چند هفته) با دقت بالاتری قابل استفاده است.")
    L.append("• بالای +۲: قیمت به‌طور افراطی از میانگین کوتاه‌مدت بالا رفته؛ ریسک اصلاح/استراحت قیمت زیاد است و خرید جدید پرریسک.")
    L.append("• پایین −۲: افت افراطی؛ احتمال برگشت به میانگین (بانس) بیشتر است.")
    L.append("• بین ۰ تا +۱ یا ۰ تا −۱: نوسان عادی. عبور از ۰ به بالا/پایین نشان‌دهنده تغییر سمت قیمت نسبت به میانگین کوتاه‌مدت است.")
    L.append("• در روند صعودی بلندمدت، Rolling Z اغلب مثبت می‌ماند؛ سیگنال خوب معمولاً <b>بازگشت از زیر ۱ یا نزدیک ۰ به بالا</b> (پولبک در روند) "
             "یا <b>برگشت از بالای ۲ به پایین</b> (پایان کشیدگی) است، نه صرفاً مثبت یا منفی بودن عدد.")
    L.append("• بهترین کاربرد: ترکیب با پنل سوم؛ اگر Regression Z هم بالای ۲ باشد و Rolling Z هم افراطی، ریسک اصلاح بیشترین مقدار را دارد.")

    # ---------------- Regression backtest ----------------
    L.append("")
    L.append("━━━━━━━━━━━━━━━━━━━━")
    L.append(f"🧪 <b>بک‌تست Regression Z</b> — {bt['n_analogs']} روز مشابه (±{ANALOG_Z_TOL}):")
    if bt["n_analogs"] < MIN_ANALOG_SAMPLES:
        L.append("⚠️ نمونه تاریخی کافی برای بک‌تست معتبر نیست.")
    else:
        for h_label, res in bt["horizons"].items():
            L.append(f"\n<b>افق {h_label}:</b>")
            if res is None:
                L.append("   داده کافی نیست.")
                continue
            L.append(f"   میانگین بازده {fmt_pct(res['mean'])} | میانه {fmt_pct(res['median'])} "
                     f"| احتمال بازده مثبت {res['win']:.0f}٪ (n={res['n']})")
            for name, key in [("بدبینانه (صدک ۱۰)", "p10"), ("محتاطانه (صدک ۲۵)", "p25"),
                              ("محتمل‌ترین (میانه)", "median"), ("خوش‌بینانه (صدک ۷۵)", "p75"),
                              ("جهش قوی (صدک ۹۰)", "p90")]:
                r = res[key]
                L.append(f"   • {name}: {toman(price * (1 + r / 100))} تومان ({fmt_pct(r)})")

    L.append("")
    L.append("ℹ️ خط روند و سیگما روی کل تاریخچه برازش شده‌اند (توصیفی است، نه مدل بدون Lookahead)؛ "
             "نمونه‌های بک‌تست روزانه هم‌پوشان هستند و تعداد مستقل واقعی خیلی کمتر از n است. "
             "قیمت طلا تابع دلار و تورم است و شوک‌های بیرونی می‌توانند کانال را بشکنند.")
    L.append("⚠️ این گزارش صرفاً تحلیل آماری/احتمالاتی است و توصیه سرمایه‌گذاری محسوب نمی‌شود.")
    L.append("")
    L.append(CHANNEL_LINK)
    return "\n".join(L)


def build_caption(reg: dict, fc: dict, bt: dict) -> str:
    last = reg["daily"].iloc[-1]
    price = float(last["close"])
    z = float(last["z"])
    emoji, label = classify_z(z)
    rz = last["rolling_z"]
    rz_txt = f"{float(rz):+.2f}" if pd.notna(rz) else "—"
    lines = [
        "🥇 <b>طلای ۱۸ عیار — کانال رگرسیون و Z-Score</b>",
        f"💰 {toman(price)} تومان | روند: {toman(float(last['trend']))}",
        f"{emoji} Z = <b>{z:+.2f}</b> | Rolling Z = <b>{rz_txt}</b>",
        label,
    ]
    r = bt["horizons"].get("۳ ماه")
    if r:
        lines.append(f"🎯 سناریوی ۳ ماهه (میانه): <b>{toman(price * (1 + r['median'] / 100))}</b> "
                     f"| بازه P10–P90: {toman(price * (1 + r['p10'] / 100))} تا {toman(price * (1 + r['p90'] / 100))}")
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# 6. TELEGRAM
# ----------------------------------------------------------------------------
def send_photo(path: Path, caption: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption[:1024], "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram photo error:", r.text)
    r.raise_for_status()


def send_text(text: str):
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


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    print("🚀 Starting TALA 18G regression dashboard...")
    daily = get_history()
    reg = fit_regression(daily)
    d = reg["daily"]
    fc = forecast_summary(reg, d.index[-1])
    bt = analog_backtest(d, "z", FORWARD_DAYS, ANALOG_Z_TOL, MIN_ANALOG_SAMPLES)
    bt_short = analog_backtest(d, "rolling_z", FORWARD_DAYS_SHORT, ANALOG_ROLL_TOL, MIN_SHORT_SAMPLES)

    make_chart(reg, fc, bt, bt_short, CHART_PATH)
    caption = build_caption(reg, fc, bt)
    print(caption)

    if DRY_RUN:
        print("DRY_RUN: Telegram skipped.")
        return
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError("BOT_TOKEN / CHAT_ID تنظیم نشده‌اند")
    send_photo(CHART_PATH, caption)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
