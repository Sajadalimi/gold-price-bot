"""
SAINVEST_ | Gold / CPI Real Valuation Agent  (نسبت اسمی به حقیقی طلا)
========================================================================
ایده اصلی (بر پایه مفهوم ارزش اسمی vs ارزش حقیقی):
    Gold_CPI_Ratio(t) = GoldPrice_nominal(t) / CPI_index(t)

    وقتی این نسبت خیلی بالاتر از میانگین/میانه بلندمدت خودش (در فضای
    لگاریتمی) باشد یعنی طلا نسبت به قدرت خرید پول (تورم واقعی) به شدت
    "گران‌تر از تاریخ خودش" شده — دقیقاً مفهومی که در پست/نمودار مرجع
    (Real Gold Valuation, Log Scale ± σ) نشان داده شده بود.

این نسخه نسبت به نمودار ساده مرجع، این‌ها را اضافه می‌کند:
    1) Z-score و رتبه صدکی نسبت به کل تاریخچه در دسترس (قیمت طلا از yfinance
       با عمق تاریخی ~۲۰۰۰ به بعد، CPI از FRED با عمق تاریخی ۱۹۴۷ به بعد —
       بازه مشترک همان بازه قیمت طلاست)
    2) Z-score «بدون نگاه به آینده» (no-lookahead, expanding+shift(1))
       برای بک‌تست معتبر بدون Look-ahead Bias
    3) آزمون ایستایی ADF روی residual لگاریتمی نسبت
    4) نیمه‌عمر بازگشت به میانگین (Ornstein-Uhlenbeck half-life)
    5) بک‌تست احتمالاتی: در تاریخ، وقتی Z مشابه امروز بوده، طی
       ۶/۱۲/۲۴/۳۶ ماه بعد قیمت اسمی طلا و خود نسبت (اصلاح‌شده با تورم)
       چطور رفتار کرده -> میانگین/میانه/برد اطمینان/احتمال افت یا رشد
    6) شبیه‌سازی مونت‌کارلوی بازگشت به میانگین (OU process) برای
       ترسیم توزیع احتمالاتی قیمت طلا در افق ۱۲ ماهه، با فرض این‌که
       نسبت با نیمه‌عمر برآوردشده به سمت میانگین بلندمدت خودش می‌رود
       (و تورم آینده با میانگین تاریخی مدل می‌شود)
    7) نمودار مشابه تصویر مرجع (Log Scale ± σ Bands + نقاط تاریخی مهم)
    8) گزارش کامل فارسی + جمع‌بندی احتمالاتی درباره آینده قیمت انس طلا،
       ارسال به تلگرام (متن + عکس)، مطابق کانفیگ سایر ایجنت‌های ریپو
       (BOT_TOKEN / CHAT_ID)

منبع داده (کاملاً رایگان، بدون کلید API):
    - قیمت طلا (USD/oz): yfinance — تیکر اصلی GC=F (فیوچرز کامکس، از ~۲۰۰۰)
      با فال‌بک به XAUUSD=X. توجه: سری‌های قدیمی LBMA Gold Fixing در FRED
      (GOLDAMGBD228NLBM / GOLDPMGBD228NLBM) به‌خاطر تغییر مجوز ICE Benchmark
      Administration دیگر در دسترس نیستند (404) و به همین دلیل کنار گذاشته
      شدند.
    - CPI آمریکا (All Urban Consumers, SA): FRED series CPIAUCSL — ماهانه از ۱۹۴۷
      (مستقیم با pd.read_csv از fredgraph.csv، همان روش gold_view_agent.py)
"""

import os
import sys
import warnings
import datetime as dt

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from statsmodels.tsa.stattools import adfuller
import statsmodels.api as sm

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

GOLD_TICKER_CANDIDATES = ["GC=F", "XAUUSD=X"]  # هر دو $/oz هستند (بر خلاف GLD که مقیاسش فرق دارد)
FRED_CPI_SERIES = "CPIAUCSL"  # CPI-U, seasonally adjusted, 1982-84=100

MIN_HISTORY_YEARS = 15          # حداقل تاریخچه لازم برای مدل معتبر (yfinance از ~۲۰۰۰ داده دارد)
Z_ANALOG_TOLERANCE = 0.35       # تشابه Z برای شمردن یک ماه به‌عنوان "آنالوگ تاریخی"
MIN_ANALOG_SAMPLES = 8
FORWARD_HORIZONS_MONTHS = {"۶ ماه": 6, "۱۲ ماه": 12, "۲۴ ماه": 24, "۳۶ ماه": 36}

MC_SIMULATIONS = 8000
MC_HORIZON_MONTHS = 12
CPI_ASSUMED_ANNUAL_INFLATION = None  # None => از میانگین تاریخی ۱۰ سال اخیر خودش استفاده می‌شود

CHART_PATH = "gold_cpi_valuation.png"


# ---------------------------------------------------------------------------
# DATA FETCH  (FRED CSV endpoint — بدون کلید، همان روش gold_view_agent.py)
# ---------------------------------------------------------------------------
def fetch_fred_series(series_id: str) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(url, parse_dates=["observation_date"])
    df = df.rename(columns={"observation_date": "date", series_id: "value"})
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna().sort_values("date")
    return df.set_index("date")["value"]


def fetch_gold_daily() -> pd.Series:
    last_err = None
    for ticker in GOLD_TICKER_CANDIDATES:
        try:
            df = yf.download(ticker, period="max", interval="1d", auto_adjust=True, progress=False)
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            s = df["Close"].dropna()
            if getattr(s.index, "tz", None) is not None:
                s.index = s.index.tz_localize(None)
            s.index = pd.to_datetime(s.index).normalize()
            if len(s) > 500:
                print(f"Gold price series: using {ticker} ({len(s)} rows, {s.index.min().date()} -> {s.index.max().date()})")
                return s
        except Exception as e:
            last_err = e
            continue
    raise RuntimeError(f"Could not fetch gold price from yfinance: {last_err}")


def build_monthly_ratio() -> pd.DataFrame:
    gold_daily = fetch_gold_daily()
    cpi = fetch_fred_series(FRED_CPI_SERIES)

    # میانگین ماهانه قیمت طلا (برای هم‌فرکانس شدن با CPI ماهانه)
    gold_monthly = gold_daily.resample("MS").mean()
    cpi_monthly = cpi.resample("MS").mean()

    df = pd.concat({"gold": gold_monthly, "cpi": cpi_monthly}, axis=1).dropna()
    df = df.sort_index()

    if len(df) < MIN_HISTORY_YEARS * 12:
        raise RuntimeError("داده تاریخی کافی برای مدل‌سازی معتبر وجود ندارد")

    df["ratio"] = df["gold"] / df["cpi"]
    df["log_ratio"] = np.log(df["ratio"])
    print(f"Monthly dataset: {len(df)} months, {df.index.min().date()} -> {df.index.max().date()}")
    return df


# ---------------------------------------------------------------------------
# STATISTICS
# ---------------------------------------------------------------------------
def full_history_stats(df: pd.DataFrame) -> dict:
    log_ratio = df["log_ratio"]
    mean_log = log_ratio.mean()
    median_log = log_ratio.median()
    std_log = log_ratio.std()

    current_log = log_ratio.iloc[-1]
    current_ratio = df["ratio"].iloc[-1]
    z_full = (current_log - mean_log) / std_log if std_log > 0 else 0.0
    pct_rank = float((log_ratio < current_log).mean() * 100)

    return {
        "mean_log": mean_log, "median_log": median_log, "std_log": std_log,
        "mean_ratio": float(np.exp(mean_log)), "median_ratio": float(np.exp(median_log)),
        "current_ratio": float(current_ratio), "current_log": current_log,
        "z_full": float(z_full), "pct_rank": pct_rank,
    }


def expanding_no_lookahead_z(df: pd.DataFrame, min_periods=60) -> pd.Series:
    """Z-score هر ماه فقط با استفاده از اطلاعات تا ماه قبل (shift(1)) —
    برای این‌که بک‌تست احتمالاتی هیچ نگاهی به آینده نداشته باشد."""
    log_ratio = df["log_ratio"]
    exp_mean = log_ratio.expanding(min_periods=min_periods).mean().shift(1)
    exp_std = log_ratio.expanding(min_periods=min_periods).std().shift(1)
    z = (log_ratio - exp_mean) / exp_std
    return z


def adf_and_half_life(df: pd.DataFrame) -> dict:
    resid = df["log_ratio"] - df["log_ratio"].mean()
    resid = resid.dropna()

    stat, pvalue, *_ = adfuller(resid, autolag="AIC")

    r_lag = resid.shift(1).dropna()
    r_now = resid.loc[r_lag.index]
    model = sm.OLS(r_now, sm.add_constant(r_lag)).fit()
    b = model.params.iloc[1]
    if 0 < b < 1:
        half_life_months = -np.log(2) / np.log(b)
    else:
        half_life_months = float("nan")

    return {
        "adf_stat": stat, "adf_p": pvalue, "stationary": pvalue < 0.05,
        "half_life_months": half_life_months,
    }


def classify_zone(z: float) -> str:
    az = abs(z)
    if az < 0.5:
        return "منصفانه / نزدیک میانگین بلندمدت"
    elif az < 1.0:
        return ("کمی گران" if z > 0 else "کمی ارزان") + " نسبت به تاریخ خودش"
    elif az < 2.0:
        return ("به‌طور محسوس گران" if z > 0 else "به‌طور محسوس ارزان") + " (خارج از بازه ۱ انحراف معیار)"
    elif az < 3.0:
        return ("بسیار گران" if z > 0 else "بسیار ارزان") + " (خارج از بازه ۲ انحراف معیار — سطح نادر تاریخی)"
    else:
        return ("در حد رکورد‌های تاریخی گران" if z > 0 else "در حد رکوردهای تاریخی ارزان") + " (فراتر از ۳ انحراف معیار)"


# ---------------------------------------------------------------------------
# PROBABILISTIC ANALOG BACKTEST  (no-lookahead)
# ---------------------------------------------------------------------------
def analog_backtest(df: pd.DataFrame, z_series: pd.Series):
    current_z = z_series.iloc[-1]
    valid_z = z_series.dropna()

    max_h = max(FORWARD_HORIZONS_MONTHS.values())
    eligible = valid_z.iloc[:-max_h] if len(valid_z) > max_h else valid_z.iloc[0:0]

    analog_idx = eligible.index[(eligible - current_z).abs() <= Z_ANALOG_TOLERANCE]
    n_analogs = len(analog_idx)

    results = {}
    for label, h in FORWARD_HORIZONS_MONTHS.items():
        gold_fwd_rets = []
        ratio_fwd_rets = []
        for date in analog_idx:
            pos = df.index.get_loc(date)
            if pos + h >= len(df):
                continue
            gold_now = df["gold"].iloc[pos]
            gold_fut = df["gold"].iloc[pos + h]
            ratio_now = df["ratio"].iloc[pos]
            ratio_fut = df["ratio"].iloc[pos + h]
            gold_fwd_rets.append(gold_fut / gold_now - 1.0)
            ratio_fwd_rets.append(ratio_fut / ratio_now - 1.0)

        gold_fwd_rets = np.array(gold_fwd_rets)
        ratio_fwd_rets = np.array(ratio_fwd_rets)

        if len(gold_fwd_rets) >= MIN_ANALOG_SAMPLES:
            results[label] = {
                "n": len(gold_fwd_rets),
                "gold_mean": float(gold_fwd_rets.mean()),
                "gold_median": float(np.median(gold_fwd_rets)),
                "gold_p10": float(np.percentile(gold_fwd_rets, 10)),
                "gold_p90": float(np.percentile(gold_fwd_rets, 90)),
                "gold_win_rate": float((gold_fwd_rets > 0).mean() * 100),
                "ratio_mean": float(ratio_fwd_rets.mean()),
                "ratio_median": float(np.median(ratio_fwd_rets)),
                "ratio_correction_prob": float((ratio_fwd_rets < 0).mean() * 100),
            }
        else:
            results[label] = None

    return results, n_analogs, float(current_z)


# ---------------------------------------------------------------------------
# MONTE CARLO — OU MEAN-REVERSION SIMULATION FOR THE RATIO -> GOLD PRICE
# ---------------------------------------------------------------------------
def monte_carlo_ou_projection(df: pd.DataFrame, stats: dict, half_life_months: float):
    """
    مدل: log_ratio(t) یک فرآیند Ornstein-Uhlenbeck حول میانگین بلندمدت
    خودش است. اگر نیمه‌عمر معتبر (مثبت و معقول) باشد از آن استفاده
    می‌شود، وگرنه به‌صورت محافظه‌کارانه ۲۴ ماه فرض می‌شود. نوسان ماهانه
    از residual تاریخی برآورد می‌شود. CPI با میانگین رشد ماهانه ۱۰ سال
    اخیر خودش جلو برده می‌شود تا مسیر قیمت اسمی طلا به‌دست آید.
    """
    log_ratio = df["log_ratio"]
    resid = log_ratio - log_ratio.mean()
    resid_std = resid.std()

    if not np.isfinite(half_life_months) or half_life_months <= 0 or half_life_months > 240:
        half_life_months = 24.0
        hl_note = "نیمه‌عمر تاریخی قابل‌اتکا نبود؛ به‌صورت محافظه‌کارانه ۲۴ ماه فرض شد"
    else:
        hl_note = None

    theta = np.log(2) / half_life_months  # سرعت بازگشت به میانگین (ماهانه)
    mu = log_ratio.mean()
    sigma = resid_std * np.sqrt(2 * theta)  # کالیبراسیون واریانس OU پیوسته-گسسته تقریبی

    cpi_monthly_growth = df["cpi"].pct_change().tail(120).mean()  # میانگین ۱۰ سال اخیر
    if not np.isfinite(cpi_monthly_growth):
        cpi_monthly_growth = 0.0025  # fallback حدود ۳٪ سالانه

    n_sims = MC_SIMULATIONS
    n_steps = MC_HORIZON_MONTHS
    rng = np.random.default_rng(7)

    log_ratio_paths = np.zeros((n_steps + 1, n_sims))
    log_ratio_paths[0] = log_ratio.iloc[-1]

    for t in range(1, n_steps + 1):
        shocks = rng.standard_normal(n_sims)
        log_ratio_paths[t] = (
            log_ratio_paths[t - 1]
            + theta * (mu - log_ratio_paths[t - 1])
            + sigma * shocks
        )

    ratio_paths = np.exp(log_ratio_paths)
    current_cpi = df["cpi"].iloc[-1]
    cpi_path = current_cpi * (1 + cpi_monthly_growth) ** np.arange(n_steps + 1)
    gold_paths = ratio_paths * cpi_path[:, None]

    final_gold = gold_paths[-1]
    current_gold = df["gold"].iloc[-1]

    return {
        "current_gold": float(current_gold),
        "half_life_used": half_life_months,
        "half_life_note": hl_note,
        "cpi_monthly_growth": float(cpi_monthly_growth),
        "horizon_months": n_steps,
        "mean_gold_12m": float(final_gold.mean()),
        "median_gold_12m": float(np.median(final_gold)),
        "p10_gold_12m": float(np.percentile(final_gold, 10)),
        "p25_gold_12m": float(np.percentile(final_gold, 25)),
        "p75_gold_12m": float(np.percentile(final_gold, 75)),
        "p90_gold_12m": float(np.percentile(final_gold, 90)),
        "prob_below_current": float((final_gold < current_gold).mean() * 100),
        "prob_correction_10pct": float((final_gold < current_gold * 0.90).mean() * 100),
        "prob_correction_20pct": float((final_gold < current_gold * 0.80).mean() * 100),
    }


# ---------------------------------------------------------------------------
# CHART  (مشابه سبک نمودار مرجع: Log Scale ± σ Bands)
# ---------------------------------------------------------------------------
def build_chart(df: pd.DataFrame, stats: dict) -> str:
    fig, ax = plt.subplots(figsize=(13, 7), dpi=150)

    ratio = df["ratio"]
    dates = df.index

    ax.plot(dates, ratio, color="#C99A2E", linewidth=1.6, label="Gold / CPI Ratio")
    ax.set_yscale("log")

    mean_r = stats["mean_ratio"]
    median_r = stats["median_ratio"]
    std_log = stats["std_log"]

    ax.axhline(mean_r, color="gray", linestyle="--", linewidth=1, label=f"Log-Mean ({mean_r:.2f})")
    ax.axhline(median_r, color="dimgray", linestyle=":", linewidth=1, label=f"Median ({median_r:.2f})")

    colors = {1: "#f0b429", 2: "#e05252", 3: "#8b0000"}
    for k in [1, 2, 3]:
        upper = np.exp(stats["mean_log"] + k * std_log)
        lower = np.exp(stats["mean_log"] - k * std_log)
        ax.axhline(upper, color=colors[k], linestyle="--", linewidth=0.8, alpha=0.7)
        ax.axhline(lower, color=colors[k], linestyle="--", linewidth=0.8, alpha=0.7)

    ax.fill_between(dates, np.exp(stats["mean_log"] - std_log), np.exp(stats["mean_log"] + std_log),
                     color="green", alpha=0.05)

    current_date = dates[-1]
    current_val = ratio.iloc[-1]
    ax.scatter([current_date], [current_val], color="red", zorder=5, s=40)
    ax.annotate(
        f"Current ({current_date.strftime('%Y-%m')}): {current_val:.2f}\nZ = {stats['z_full']:+.2f}",
        xy=(current_date, current_val), xytext=(-160, 20), textcoords="offset points",
        fontsize=9, bbox=dict(boxstyle="round", fc="yellow", alpha=0.85),
        arrowprops=dict(arrowstyle="->", color="black"),
    )

    ax.set_title("Real Gold Valuation: Gold / CPI Ratio (Log Scale ± σ Bands)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Gold / CPI Ratio (Log Scale)")
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.25, which="both")

    fig.tight_layout()
    fig.savefig(CHART_PATH)
    plt.close(fig)
    return CHART_PATH


# ---------------------------------------------------------------------------
# REPORT (Persian, HTML for Telegram)
# ---------------------------------------------------------------------------
def fmt_pct(x):
    return f"{x*100:+.1f}%"


def build_report_text(df, stats, diag, backtest_results, n_analogs, current_z, mc):
    today_g = dt.date.today().strftime("%Y-%m-%d")
    zone = classify_zone(stats["z_full"])

    lines = []
    lines.append("🥇 <b>ارزش‌گذاری حقیقی طلا | نسبت طلا به CPI (ارزش اسمی vs ارزش حقیقی)</b>")
    lines.append(f"📅 {today_g}  |  داده تا: {df.index[-1].strftime('%Y-%m')}")
    lines.append("")
    lines.append(
        "مفهوم پایه: ارزش اسمی طلا (قیمت دلاری) لزوماً با ارزش حقیقی آن "
        "(قدرت خرید واقعی نسبت به تورم) برابر نیست. با تقسیم قیمت طلا بر "
        "شاخص CPI آمریکا، بخش «تورمی» تغییرات قیمت حذف می‌شود و آنچه "
        "می‌ماند، ارزان/گران بودن واقعی طلا نسبت به تاریخ خودش است."
    )
    lines.append("")
    lines.append(f"💰 قیمت طلا (میانگین ماه جاری): <b>${df['gold'].iloc[-1]:,.0f}</b>")
    lines.append(f"📊 نسبت طلا/CPI فعلی: <b>{stats['current_ratio']:.2f}</b>")
    lines.append(f"📏 میانگین لگاریتمی تاریخی (از {df.index[0].strftime('%Y')}): {stats['mean_ratio']:.2f}")
    lines.append(f"📏 میانه تاریخی: {stats['median_ratio']:.2f}")
    lines.append(f"📐 Z-score (کل تاریخچه): <b>{stats['z_full']:+.2f}σ</b>")
    lines.append(f"📈 رتبه صدکی: {stats['pct_rank']:.1f}٪ از کل تاریخ ارزان‌تر از الان بوده")
    lines.append(f"🎯 وضعیت: <b>{zone}</b>")
    lines.append("")

    lines.append("<b>🔬 تشخیص‌های آماری</b>")
    lines.append(
        f"آزمون ایستایی ADF روی انحراف لگاریتمی نسبت: p-value={diag['adf_p']:.3f} "
        f"({'ایستا / بازگشت به میانگین معتبر است' if diag['stationary'] else '⚠️ شواهد ایستایی ضعیف — احتمال تغییر رژیم بلندمدت'})"
    )
    if np.isfinite(diag["half_life_months"]):
        lines.append(f"نیمه‌عمر برآوردی بازگشت به میانگین: <b>{diag['half_life_months']:.0f} ماه</b> (≈ {diag['half_life_months']/12:.1f} سال)")
    else:
        lines.append("نیمه‌عمر بازگشت به میانگین قابل تخمین معتبر نبود")
    lines.append("")

    lines.append(f"<b>🎲 بک‌تست احتمالاتی</b> — بر پایه {n_analogs} ماه تاریخی با Z مشابه امروز (±{Z_ANALOG_TOLERANCE}), بدون look-ahead bias:")
    if n_analogs < MIN_ANALOG_SAMPLES:
        lines.append("⚠️ نمونه تاریخی کافی برای این سطح خاص از Z وجود ندارد؛ نتایج بک‌تست کم‌اعتبار است.")
    else:
        for label, res in backtest_results.items():
            if res is None:
                lines.append(f"• افق {label}: نمونه کافی نیست")
                continue
            lines.append(
                f"• افق {label} (n={res['n']}): بازده اسمی طلا → میانگین {fmt_pct(res['gold_mean'])} "
                f"| میانه {fmt_pct(res['gold_median'])} | احتمال رشد قیمت: {res['gold_win_rate']:.0f}٪ "
                f"| بازه ۱۰-۹۰٪: [{fmt_pct(res['gold_p10'])} , {fmt_pct(res['gold_p90'])}]"
            )
            lines.append(
                f"   → احتمال اصلاح خودِ نسبت (Gold/CPI) طی این افق: {res['ratio_correction_prob']:.0f}٪"
            )
    lines.append("")

    lines.append(f"<b>🧮 شبیه‌سازی مونت‌کارلو (بازگشت به میانگین، افق {mc['horizon_months']} ماهه, {MC_SIMULATIONS:,} مسیر)</b>")
    if mc.get("half_life_note"):
        lines.append(f"<i>{mc['half_life_note']}</i>")
    lines.append(
        f"میانگین پیش‌بینی قیمت طلا: <b>${mc['mean_gold_12m']:,.0f}</b> "
        f"({fmt_pct(mc['mean_gold_12m']/mc['current_gold']-1)} نسبت به الان)"
    )
    lines.append(f"میانه: ${mc['median_gold_12m']:,.0f}")
    lines.append(f"بازه ۲۵-۷۵٪: ${mc['p25_gold_12m']:,.0f} تا ${mc['p75_gold_12m']:,.0f}")
    lines.append(f"بازه ۱۰-۹۰٪: ${mc['p10_gold_12m']:,.0f} تا ${mc['p90_gold_12m']:,.0f}")
    lines.append(f"احتمال پایین‌تر بودن قیمت نسبت به امروز طی ۱۲ ماه: <b>{mc['prob_below_current']:.0f}٪</b>")
    lines.append(f"احتمال اصلاح ≥۱۰٪: {mc['prob_correction_10pct']:.0f}٪  |  احتمال اصلاح ≥۲۰٪: {mc['prob_correction_20pct']:.0f}٪")
    lines.append("")

    # جمع‌بندی نهایی
    lines.append("<b>🧭 جمع‌بندی و دیدگاه نسبت به آینده</b>")
    z = stats["z_full"]
    conclusion = []
    if z >= 2.5:
        conclusion.append(
            "طلا در حال حاضر از نظر ارزش حقیقی (نسبت به قدرت خرید دلار) در یکی از "
            "گران‌ترین سطوح تاریخ خودش قرار دارد — در محدوده‌ای قابل‌مقایسه یا فراتر از "
            "قله رکود تورمی ۱۹۸۰ و بحران بدهی ۲۰۱۱."
        )
        conclusion.append(
            "شواهد آماری (ADF + نیمه‌عمر مثبت) نشان می‌دهد این نسبت تاریخاً تمایل به "
            "بازگشت به میانگین داشته؛ این بازگشت می‌تواند از دو مسیر رخ دهد: "
            "(الف) اصلاح/تثبیت اسمی قیمت طلا، یا (ب) رشد شدید CPI (تورم بالا) که بدون "
            "افت قیمت طلا هم نسبت را پایین می‌آورد. کدام مسیر غالب شود به سیاست پولی، "
            "نرخ بهره واقعی و شوک‌های ژئوپلیتیک بستگی دارد که این مدل به‌تنهایی آن‌ها را "
            "پیش‌بینی نمی‌کند."
        )
    elif z >= 1.0:
        conclusion.append(
            "طلا به‌طور محسوسی بالاتر از میانگین بلندمدت ارزش حقیقی خودش معامله می‌شود؛ "
            "فضای رشد بیشتر همچنان هست ولی ریسک اصلاح یا حداقل توقف روند صعودی افزایش یافته."
        )
    elif z <= -1.0:
        conclusion.append(
            "طلا از نظر ارزش حقیقی نسبت به تاریخ خودش ارزان است؛ شواهد تاریخی بک‌تست "
            "معمولاً در چنین شرایطی به نفع بازده مثبت میان‌مدت طلاست."
        )
    else:
        conclusion.append("طلا در محدوده تعادلی/عادی ارزش‌گذاری حقیقی نسبت به تاریخ خودش قرار دارد.")

    conclusion.append(
        f"بر اساس بک‌تست تاریخی و شبیه‌سازی مونت‌کارلو، احتمال اینکه قیمت طلا طی "
        f"۱۲ ماه آینده پایین‌تر از سطح امروز باشد حدود {mc['prob_below_current']:.0f}٪ "
        f"برآورد می‌شود (نه قطعیت، صرفاً احتمال آماری بر پایه رفتار تاریخی نسبت مشابه)."
    )
    lines.extend(conclusion)
    lines.append("")
    lines.append(
        "⚠️ این گزارش صرفاً تحلیل آماری/احتمالاتی بر پایه رفتار تاریخی نسبت طلا به CPI "
        "است؛ رویدادهای برون‌زا (تصمیمات فدرال‌رزرو، جنگ، تحریم، بحران بدهی) می‌توانند "
        "این توزیع را به‌کلی جابه‌جا کنند و توصیه سرمایه‌گذاری قطعی محسوب نمی‌شود."
    )
    lines.append("\n📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# TELEGRAM
# ---------------------------------------------------------------------------
def send_telegram_text(text: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    max_len = 3800
    while text:
        chunk, text = (text, "") if len(text) <= max_len else (text[:text.rfind(chr(10), 0, max_len)], text[text.rfind(chr(10), 0, max_len):])
        r = requests.post(url, data={
            "chat_id": CHAT_ID, "text": chunk, "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }, timeout=30)
        if r.status_code != 200:
            print("Telegram text error:", r.text)
        r.raise_for_status()


def send_telegram_photo(path: str, caption: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={
            "chat_id": CHAT_ID, "caption": caption[:1024], "parse_mode": "HTML",
        }, files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram photo error:", r.text)
    r.raise_for_status()


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
def main():
    print("🚀 Starting Gold/CPI Real Valuation Agent...")

    df = build_monthly_ratio()
    stats = full_history_stats(df)
    diag = adf_and_half_life(df)

    z_series = expanding_no_lookahead_z(df)
    backtest_results, n_analogs, current_z_nolookahead = analog_backtest(df, z_series)

    mc = monte_carlo_ou_projection(df, stats, diag["half_life_months"])

    chart_path = build_chart(df, stats)

    report = build_report_text(df, stats, diag, backtest_results, n_analogs, current_z_nolookahead, mc)
    print(report.replace("<b>", "").replace("</b>", ""))

    short_caption = (
        f"🥇 نسبت طلا/CPI: {stats['current_ratio']:.2f} | Z={stats['z_full']:+.2f}σ\n"
        f"وضعیت: {classify_zone(stats['z_full'])}\n"
        f"جزئیات کامل در پیام بعدی 👇"
    )
    send_telegram_photo(chart_path, short_caption)
    send_telegram_text(report)

    print("✅ Sent to Telegram successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise
