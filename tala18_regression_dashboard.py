"""
SAINVEST_ | TALA 18G Master Dashboard — Regression Channel & Z-Scores
=====================================================================
Daily agent (runs before 12:00 Tehran time via GitHub Actions) that:

1. Pulls the full OHLC history of 18k gold (per gram) from TGJU via
   algotik_tse (att.get_currency, no API key / no quota). A CSV copy is kept
   in the repo as a fallback if the live fetch fails.
2. Builds WEEKLY candles (Saturday-Friday weeks, matching the Iranian market).
3. Fits a log-linear regression trend on MONTHLY closes:
        ln(P) = a + b * t(months)
   -> monthly growth, annualized growth, residual sigma (log), R2 (log & price),
      MAPE (price space) — exactly the stats shown on the reference dashboard.
4. Builds the +-1/2/3 sigma channel around the trend and extends it to the
   forecast date (Dec 31 of the current year) -> FORECAST SUMMARY box.
5. Computes two Z-scores:
      - Regression Z-score : (ln P - trend) / residual sigma
      - Rolling Z-score    : 52-week rolling z of ln P
6. Historical-analog backtest: past weeks with a similar regression Z ->
   forward 4/13/26-week return distribution -> probabilistic price scenarios.
7. Renders the 3-panel dashboard (cream/light theme, English axis labels)
   and sends photo + Persian text report to Telegram.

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
ROLLING_WEEKS = 52
ANALOG_Z_TOL = 0.30
MIN_ANALOG_SAMPLES = 8
FORWARD_WEEKS = {"۱ ماه (۴ هفته)": 4, "۳ ماه (۱۳ هفته)": 13, "۶ ماه (۲۶ هفته)": 26}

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


def to_weekly(df: pd.DataFrame) -> pd.DataFrame:
    # هفته ایرانی: شنبه تا جمعه
    w = df.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return w


# ----------------------------------------------------------------------------
# 2. REGRESSION
# ----------------------------------------------------------------------------
DAYS_PER_MONTH = 30.4375


def fit_regression(daily: pd.DataFrame, weekly: pd.DataFrame) -> dict:
    t0 = weekly.index[0]

    try:
        monthly = daily["close"].resample("ME").last().dropna()
    except ValueError:  # pandas < 2.2
        monthly = daily["close"].resample("M").last().dropna()

    tm = ((monthly.index - t0).days / DAYS_PER_MONTH).values.astype(float)
    ym = np.log(monthly.values.astype(float))
    slope, intercept = np.polyfit(tm, ym, 1)

    fit_m = intercept + slope * tm
    resid_m = ym - fit_m
    sigma = float(resid_m.std(ddof=2))

    ss_res = float(((ym - fit_m) ** 2).sum())
    ss_tot = float(((ym - ym.mean()) ** 2).sum())
    r2_log = 1 - ss_res / ss_tot

    pm = monthly.values.astype(float)
    pred_p = np.exp(fit_m)
    r2_price = 1 - float(((pm - pred_p) ** 2).sum()) / float(((pm - pm.mean()) ** 2).sum())
    mape = float(np.mean(np.abs((pm - pred_p) / pm)) * 100)

    def trend_at(ts):
        t = (pd.DatetimeIndex(ts) - t0).days / DAYS_PER_MONTH
        return np.exp(intercept + slope * np.asarray(t, dtype=float))

    wk = weekly.copy()
    wk["trend"] = trend_at(wk.index)
    wk["ln_p"] = np.log(wk["close"])
    wk["z"] = (wk["ln_p"] - np.log(wk["trend"])) / sigma
    roll_mean = wk["ln_p"].rolling(ROLLING_WEEKS, min_periods=ROLLING_WEEKS).mean()
    roll_std = wk["ln_p"].rolling(ROLLING_WEEKS, min_periods=ROLLING_WEEKS).std()
    wk["rolling_z"] = (wk["ln_p"] - roll_mean) / roll_std

    monthly_growth = math.exp(slope) - 1
    annual_growth = math.exp(slope * 12) - 1

    return {
        "weekly": wk,
        "t0": t0,
        "slope": float(slope),
        "intercept": float(intercept),
        "sigma": sigma,
        "r2_log": r2_log,
        "r2_price": r2_price,
        "mape": mape,
        "n_obs": int(len(monthly)),
        "monthly_growth": monthly_growth,
        "annual_growth": annual_growth,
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
# 3. HISTORICAL-ANALOG BACKTEST
# ----------------------------------------------------------------------------
def analog_backtest(wk: pd.DataFrame) -> dict:
    z_now = float(wk["z"].iloc[-1])
    max_h = max(FORWARD_WEEKS.values())
    pool = wk.iloc[:-max_h]
    analogs = pool[(pool["z"] - z_now).abs() <= ANALOG_Z_TOL]
    out = {"z_now": z_now, "n_analogs": int(len(analogs)), "horizons": {}}

    close = wk["close"].values
    pos = {d: i for i, d in enumerate(wk.index)}
    for label, h in FORWARD_WEEKS.items():
        rets = []
        for d in analogs.index:
            i = pos[d]
            if i + h < len(close):
                rets.append((close[i + h] / close[i] - 1) * 100)
        rets = np.array(rets)
        if len(rets) >= MIN_ANALOG_SAMPLES:
            out["horizons"][label] = {
                "n": len(rets),
                "mean": float(rets.mean()),
                "median": float(np.median(rets)),
                "win": float((rets > 0).mean() * 100),
                "p10": float(np.percentile(rets, 10)),
                "p25": float(np.percentile(rets, 25)),
                "p75": float(np.percentile(rets, 75)),
                "p90": float(np.percentile(rets, 90)),
            }
        else:
            out["horizons"][label] = None
    return out


# ----------------------------------------------------------------------------
# 4. CHART
# ----------------------------------------------------------------------------
def draw_candles(ax, wk: pd.DataFrame):
    up, down = "#2f9e75", "#c0392b"
    width = 4.2  # days
    for d, row in wk.iterrows():
        color = up if row["close"] >= row["open"] else down
        x = mdates.date2num(d)
        ax.plot([x, x], [row["low"], row["high"]], color=color, linewidth=0.8, zorder=3)
        lo, hi = sorted([row["open"], row["close"]])
        ax.add_patch(Rectangle((x - width / 2, lo), width, max(hi - lo, row["close"] * 0.0004),
                               facecolor=color, edgecolor=color, linewidth=0.5, zorder=4))


def human_axis(v, _pos):
    if v >= 1e9:
        return f"{v/1e9:g}B"
    if v >= 1e6:
        return f"{v/1e6:g}M"
    return f"{v:,.0f}"


def make_chart(reg: dict, fc: dict, path: Path):
    wk = reg["weekly"]
    sigma = reg["sigma"]
    last = wk.iloc[-1]
    last_date = wk.index[-1]
    x_end = fc["date"] + pd.Timedelta(days=45)

    # خط روند تا تاریخ پیش‌بینی
    grid = pd.date_range(wk.index[0], fc["date"], freq="7D")
    trend_line = reg["trend_at"](grid)

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(16, 14), facecolor=CREAM)
    gs = fig.add_gridspec(3, 1, height_ratios=[3.4, 1.15, 1.6], hspace=0.12)

    # ---------------- Panel 1: price + channel ----------------
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor(CREAM)
    ax1.set_yscale("log")

    ax1.plot(grid, trend_line, color="black", linewidth=2.0, label="Trend", zorder=5)
    styles = {1: ("#3b4cc0", "--", 0.9), 2: ("#d9534f", "--", 0.9), 3: ("#9a9a9a", ":", 0.9)}
    for k, (col, ls, lw) in styles.items():
        ax1.plot(grid, trend_line * math.exp(k * sigma), color=col, linestyle=ls, linewidth=lw, zorder=2)
        ax1.plot(grid, trend_line * math.exp(-k * sigma), color=col, linestyle=ls, linewidth=lw, zorder=2)

    draw_candles(ax1, wk)

    ax1.set_xlim(wk.index[0] - pd.Timedelta(days=30), x_end)
    lo = float(min(wk["low"].min(), (trend_line * math.exp(-3 * sigma)).min()))
    hi = float(max(wk["high"].max(), fc["+3"]))
    ax1.set_ylim(lo * 0.85, hi * 1.15)
    ax1.yaxis.tick_right()
    ax1.yaxis.set_label_position("right")
    ax1.set_ylabel("PRICE (LOG SCALE)", fontweight="bold")
    ax1.yaxis.set_major_formatter(FuncFormatter(human_axis))
    ax1.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 3, 5), numticks=20))
    ax1.yaxis.set_minor_formatter(FuncFormatter(human_axis))
    ax1.tick_params(axis="y", which="minor", labelsize=7)
    ax1.grid(True, which="major", alpha=0.35, linestyle=":")
    ax1.set_title("TALA 18G MASTER DASHBOARD — REGRESSION CHANNEL & Z-SCORES",
                  fontsize=14, fontweight="bold", pad=10)
    plt.setp(ax1.get_xticklabels(), visible=False)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.74), frameon=False)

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

    # ---------------- Panel 2: rolling z ----------------
    ax2 = fig.add_subplot(gs[1], sharex=ax1)
    ax2.set_facecolor(CREAM)
    ax2.plot(wk.index, wk["rolling_z"], color="black", linewidth=1.0)
    ax2.axhline(0, color="black", linewidth=1.0)
    ax2.axhline(2, color="#d9534f", linestyle="--", linewidth=0.9, alpha=0.8)
    ax2.set_ylabel(f"Rolling Z-Score ({ROLLING_WEEKS}W)", fontweight="bold")
    ax2.grid(True, alpha=0.3, linestyle=":")
    ax2.yaxis.tick_right()
    ax2.yaxis.set_label_position("right")
    plt.setp(ax2.get_xticklabels(), visible=False)

    # ---------------- Panel 3: regression z ----------------
    ax3 = fig.add_subplot(gs[2], sharex=ax1)
    ax3.set_facecolor(CREAM)
    zmax = max(4.0, float(np.nanmax(wk["z"])) + 0.6)
    zmin = min(-2.5, float(np.nanmin(wk["z"])) - 0.4)
    ax3.axhspan(2, zmax, color="#f6d9d6", alpha=0.55)
    ax3.axhspan(zmin, 0, color="#e3ecf5", alpha=0.55)
    ax3.plot(wk.index, wk["z"], color="black", linewidth=1.1)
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

    fig.text(0.012, 0.115, "SAINVEST_ | t.me/GoldSAinvest", fontsize=9, color="#555")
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


def build_message(reg: dict, fc: dict, bt: dict) -> str:
    wk = reg["weekly"]
    last = wk.iloc[-1]
    price = float(last["close"])
    trend_now = float(last["trend"])
    z = float(last["z"])
    sigma = reg["sigma"]
    emoji, label = classify_z(z)
    dev_pct = (price / trend_now - 1) * 100

    z_4w = float(wk["z"].iloc[-5]) if len(wk) > 5 else z
    dz = z - z_4w
    if dz > 0.25:
        momentum = f"🔺 فاصله از روند در ۴ هفته اخیر زیاد شده ({dz:+.2f} واحد Z)"
    elif dz < -0.25:
        momentum = f"🔻 فاصله از روند در ۴ هفته اخیر کم شده ({dz:+.2f} واحد Z)"
    else:
        momentum = f"➖ فاصله از روند تقریباً ثابت ({dz:+.2f} واحد Z)"

    rz = last["rolling_z"]
    rz_txt = f"{rz:+.2f}" if pd.notna(rz) else "نامشخص"

    # سطوح امروز
    lv = {k: trend_now * math.exp(k * sigma) for k in (3, 2, 1, -1, -2, -3)}

    # درصد روزهایی که Z بالاتر/پایین‌تر از الان بوده
    pct_rank = float((wk["z"] < z).mean() * 100)

    now_str = dt.datetime.now(dt.timezone(dt.timedelta(hours=3, minutes=30))).strftime("%Y-%m-%d")

    L = []
    L.append("🥇 <b>داشبورد رگرسیون و Z-Score طلای ۱۸ عیار (هر گرم)</b>")
    L.append(f"📅 {now_str} | آخرین داده: {last.name.date()}")
    L.append("")
    L.append(f"💰 قیمت فعلی: <b>{toman(price)} تومان</b>")
    L.append(f"📈 خط روند امروز: {toman(trend_now)} تومان  (فاصله از روند: {fmt_pct(dev_pct)})")
    L.append(f"{emoji} <b>Regression Z-Score: {z:+.2f}</b> — {label}")
    L.append(f"رتبه صدکی Z در کل تاریخچه: {pct_rank:.0f}٪ | Rolling Z ({ROLLING_WEEKS} هفته): {rz_txt}")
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
    L.append(f"📊 <b>آمار رگرسیون (لگاریتمی، {reg['n_obs']} مشاهده ماهانه از {reg['since'].year}):</b>")
    L.append(f"   رشد ماهانه روند: {reg['monthly_growth']*100:.2f}٪ | رشد سالانه: {reg['annual_growth']*100:.1f}٪")
    L.append(f"   R² لگاریتمی: {reg['r2_log']:.4f} | R² قیمتی: {reg['r2_price']:.4f}")
    L.append(f"   MAPE: {reg['mape']:.1f}٪ | سیگمای باقیمانده (لگ): {sigma:.4f}")

    L.append("")
    L.append("━━━━━━━━━━━━━━━━━━━━")
    L.append(f"🧪 <b>بک‌تست تاریخی</b> — {bt['n_analogs']} هفته مشابه از نظر Z (±{ANALOG_Z_TOL}):")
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
             "نمونه‌های بک‌تست هفتگی هم‌پوشان هستند و تعداد مستقل واقعی کمتر از n است. "
             "قیمت‌ها از دلار و تورم متأثرند و شوک‌های بیرونی می‌توانند کانال را بشکنند.")
    L.append("⚠️ این گزارش صرفاً تحلیل آماری/احتمالاتی است و توصیه سرمایه‌گذاری محسوب نمی‌شود.")
    L.append("")
    L.append(CHANNEL_LINK)
    return "\n".join(L)


def build_caption(reg: dict, fc: dict) -> str:
    wk = reg["weekly"]
    last = wk.iloc[-1]
    emoji, label = classify_z(float(last["z"]))
    return (
        "🥇 <b>داشبورد رگرسیون طلای ۱۸ عیار</b>\n"
        f"💰 {toman(float(last['close']))} تومان | Z = <b>{float(last['z']):+.2f}</b> {emoji}\n"
        f"{label}\n\n"
        f"{CHANNEL_LINK}"
    )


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
    weekly = to_weekly(daily)
    reg = fit_regression(daily, weekly)
    fc = forecast_summary(reg, weekly.index[-1])
    bt = analog_backtest(reg["weekly"])

    make_chart(reg, fc, CHART_PATH)
    message = build_message(reg, fc, bt)
    caption = build_caption(reg, fc)
    print(message)

    if DRY_RUN:
        print("DRY_RUN: Telegram skipped.")
        return
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError("BOT_TOKEN / CHAT_ID تنظیم نشده‌اند")
    send_photo(CHART_PATH, caption)
    send_text(message)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
