# -*- coding: utf-8 -*-
"""
SAINVEST_ | USD/IRR Comprehensive Daily Agent
================================================
Merges three previously separate analytical views into ONE daily agentic
report + chart, sent to Telegram:

  1) Long-term log-price regression + sigma bands + Z-score valuation
     (from the "Regression Z-Score Dashboard" / "Complete Dashboard" logic)
  2) Short-term momentum: 20-week log-gradient + acceleration + GARCH(1,1)
     conditional volatility forecast
  3) Probabilistic / statistical layer (NEW, added per request):
       - Monte Carlo simulation (7 & 30 day, 95% CI)
       - Markov-chain state-transition price projection
       - Analog-day historical backtest: forward-return distribution for
         days whose long-term Z-score matched today's (no lookahead on the
         *forward* returns; the trend line itself is fit on full history,
         consistent with the existing dashboards in this repo)
       - Moving-average (20/50/200) empirical percentile zones
       - Distribution diagnostics: skewness, kurtosis, Jarque-Bera
         normality, Ljung-Box autocorrelation, ADF stationarity of
         detrended residuals

Data source
-----------
algotik_tse.get_currency("dollar", ...) — TGJU free-market USD/IRR sell
rate, matching the convention already used in agent.py / gold18 / usd
agents in this repo. (No Navasan key required for this agent.)

Output
------
- One chart (PNG): price + long-term trend + ±1/2/3σ bands, sent as a
  Telegram photo with a short caption.
- One detailed Persian text report (chunked at Telegram's 4096-char
  limit) with every section above.

Env vars required (GitHub Actions secrets):
  BOT_TOKEN, CHAT_ID

NOTE: GARCH fitting uses the `arch` package. If it's not installed or the
fit fails for any reason, that section degrades gracefully (skipped, not
faked) rather than crashing the whole report — same philosophy as the
CFTC-positioning fallback in gold_view_agent.py.
"""

import os
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import algotik_tse as att
from scipy import stats as scistats
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================

TEHRAN = timezone(timedelta(hours=3, minutes=30))

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

LOOKBACK_DAYS = int(os.getenv("USD_LOOKBACK_DAYS", "3000"))   # ~8+ years daily
GRADIENT_WINDOW_WEEKS = 20
FORECAST_HORIZON_DAYS = 180            # ~6 months, for the long-term band table
MC_HORIZONS = [7, 30]
MARKOV_STATES = 5
Z_ANALOG_TOLERANCE = 0.3
MIN_ANALOG_SAMPLES = 10
ANALOG_FORWARD_HORIZONS = {"۱ ماه": 30, "۳ ماه": 90, "۶ ماه": 180}
MA_WINDOWS = [20, 50, 200]

CHART_PATH = "usd_comprehensive_chart.png"


# ============================================================
# DATA
# ============================================================

def fetch_dollar_history() -> pd.DataFrame:
    print("Fetching USD/IRR history via algotik_tse ...")
    df = att.get_currency(
        name="dollar",
        limit=LOOKBACK_DAYS,
        date_format="gregorian",
        ascending=True,
        progress=False,
    ).copy()

    if df.empty:
        raise RuntimeError("No data returned for dollar from algotik_tse")

    date_col = None
    for c in df.columns:
        if str(c).strip().lower() in ("date", "jdate", "j-date", "tarikh"):
            date_col = c
            break

    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")

    if date_col is not None:
        df["date"] = pd.to_datetime(df[date_col], errors="coerce")
    else:
        df["date"] = pd.to_datetime(df.index, errors="coerce")

    df = df.dropna(subset=["Close", "date"]).sort_values("date")
    df = df.drop_duplicates(subset="date", keep="last").set_index("date")

    print(f"Fetched {len(df)} daily rows, {df.index.min().date()} to {df.index.max().date()}")
    return df[["Close"]]


def to_weekly(daily: pd.DataFrame) -> pd.DataFrame:
    weekly = daily["Close"].resample("W-FRI").last().dropna().to_frame("Close")
    weekly["LogClose"] = np.log(weekly["Close"])
    return weekly


# ============================================================
# 1) LONG-TERM TREND + SIGMA BANDS + Z-SCORE
# ============================================================

def long_term_trend_model(weekly: pd.DataFrame, horizon_days: int):
    df = weekly[["Close", "LogClose"]].dropna().copy()
    t = np.arange(len(df))
    y = df["LogClose"].values

    coeffs = np.polyfit(t, y, 1)          # linear fit in log-space
    slope, intercept = coeffs
    trend_log = slope * t + intercept
    df["Trend_Log"] = trend_log
    df["Trend"] = np.exp(trend_log)

    residuals = y - trend_log
    sigma = float(residuals.std())
    df["Residual"] = residuals
    df["ZScore"] = residuals / sigma if sigma > 0 else 0.0

    for k in (1, 2, 3):
        df[f"+{k}sig"] = np.exp(trend_log + k * sigma)
        df[f"-{k}sig"] = np.exp(trend_log - k * sigma)

    # forward projection to horizon_days
    last_t = t[-1]
    weeks_ahead = max(int(horizon_days / 7) + 1, 1)
    future_t = np.arange(last_t + 1, last_t + 1 + weeks_ahead)
    future_dates = pd.date_range(start=df.index[-1] + pd.Timedelta(weeks=1),
                                  periods=weeks_ahead, freq="W-FRI")
    future_log = slope * future_t + intercept
    future = pd.DataFrame(index=future_dates)
    future["Trend"] = np.exp(future_log)
    for k in (1, 2, 3):
        future[f"+{k}sig"] = np.exp(future_log + k * sigma)
        future[f"-{k}sig"] = np.exp(future_log - k * sigma)

    annual_growth_pct = (np.exp(slope * 52) - 1) * 100
    ss_res = np.sum(residuals ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan

    stats_out = {
        "current_z": float(df["ZScore"].iloc[-1]),
        "sigma": sigma,
        "annual_growth_pct": float(annual_growth_pct),
        "r2": float(r2),
        "last_close": float(df["Close"].iloc[-1]),
        "trend_now": float(df["Trend"].iloc[-1]),
        "target_trend": float(future["Trend"].iloc[-1]),
        "target_plus1": float(future["+1sig"].iloc[-1]),
        "target_minus1": float(future["-1sig"].iloc[-1]),
        "target_plus2": float(future["+2sig"].iloc[-1]),
        "target_minus2": float(future["-2sig"].iloc[-1]),
    }
    return df, future, stats_out


def classify_z(z: float):
    if z >= 2:
        return "خیلی بالاتر از روند بلندمدت (گران)", "🔴🔴"
    if z >= 1:
        return "بالاتر از روند بلندمدت", "🔴"
    if z >= 0.5:
        return "کمی بالاتر از روند", "🟠"
    if z > -0.5:
        return "نزدیک به روند (نرمال)", "⚪"
    if z > -1:
        return "کمی پایین‌تر از روند", "🟢"
    if z > -2:
        return "پایین‌تر از روند بلندمدت", "🟢🟢"
    return "خیلی پایین‌تر از روند بلندمدت (ارزان)", "🟢🟢🟢"


# ============================================================
# 2) SHORT-TERM MOMENTUM: GRADIENT + ACCELERATION + GARCH
# ============================================================

def gradient_and_acceleration(weekly: pd.DataFrame, window=GRADIENT_WINDOW_WEEKS):
    """
    گرادیان = شیب لگاریتمی قیمت در «window» هفته‌ی اخیر: یعنی قیمت طی این
    بازه به‌طور میانگین هر هفته چند درصد (پیوسته/لگاریتمی) تغییر کرده.
    برخلاف رگرسیون بلندمدت (که کل تاریخچه را یک‌جا خلاصه می‌کند)، این یک
    شاخص «رولینگ» و کوتاه‌مدت است، پس با تغییر رژیم بازار (شتاب گرفتن یا
    فروکش کردن رشد) نسبتاً سریع واکنش نشان می‌دهد.

    شتاب (Acceleration) = تغییر خودِ گرادیان هفته به هفته: مثبت یعنی
    مومنتوم صعودی در حال تقویت (یا مومنتوم نزولی در حال تضعیف)، منفی یعنی
    برعکس.
    """
    log_p = weekly["LogClose"]
    gradient = (log_p - log_p.shift(window)) / window
    accel = gradient.diff()
    return gradient, accel


def interpret_gradient(gradient: pd.Series, accel: pd.Series, current_price: float):
    """
    گرادیان فعلی را به زبان قابل‌فهم (نرخ هفتگی/ماهانه/سالانه) تبدیل می‌کند،
    شدت و جهت مومنتوم را طبقه‌بندی می‌کند، رتبه صدکی آن را نسبت به کل
    تاریخچه گرادیان محاسبه می‌کند (یعنی این سرعتِ رشد/افت چقدر نسبت به
    گذشته غیرعادی است)، و بر پایه تداوم فرضیِ همین گرادیان، سه پیش‌بینی
    برون‌یابی‌شده (۱ / ۳ / ۶ ماه آینده) می‌سازد.

    مهم: این یک برون‌یابی خطیِ ساده روی گرادیان فعلی است، نه یک مدل
    پیش‌بینی مستقل — فرض می‌کند سرعت فعلیِ تغییر قیمت بدون تغییر رژیم
    ادامه پیدا کند، که در بازار دلار ایران با شوک‌های سیاسی/تحریمی فرض
    محکمی نیست.
    """
    g_series = gradient.dropna()
    if g_series.empty:
        return None

    g = float(g_series.iloc[-1])
    a = float(accel.dropna().iloc[-1]) if not accel.dropna().empty else 0.0

    weekly_pct = (np.exp(g) - 1) * 100
    monthly_pct = (np.exp(g * (52 / 12)) - 1) * 100
    annual_pct = (np.exp(g * 52) - 1) * 100

    percentile_rank = float((g_series < g).mean() * 100)

    abs_annual = abs(annual_pct)
    if abs_annual < 10:
        strength = "ملایم"
    elif abs_annual < 30:
        strength = "متوسط"
    elif abs_annual < 60:
        strength = "قوی"
    else:
        strength = "بسیار قوی / شتابان"

    if g > 0.0005:
        direction = "صعودی"
        emoji = "🔺"
    elif g < -0.0005:
        direction = "نزولی"
        emoji = "🔻"
    else:
        direction = "خنثی/رنج"
        emoji = "➖"

    if a > 0.0002:
        accel_note = "مومنتوم در حال تقویت است (شتاب مثبت)" if g >= 0 else "روند نزولی در حال کند شدن است (شتاب مثبت روی گرادیان منفی)"
    elif a < -0.0002:
        accel_note = "مومنتوم در حال تضعیف است (شتاب منفی)" if g >= 0 else "روند نزولی در حال تشدید است (شتاب منفی روی گرادیان منفی)"
    else:
        accel_note = "شتاب محسوسی وجود ندارد؛ سرعت روند فعلی نسبتاً پایدار است"

    horizons_days = {"۱ ماه": 30, "۳ ماه": 90, "۶ ماه": 180}
    projections = {}
    for label, days in horizons_days.items():
        weeks = days / 7
        proj_price = current_price * np.exp(g * weeks)
        projections[label] = {
            "price": float(proj_price),
            "change_pct": float((proj_price - current_price) / current_price * 100),
        }

    return {
        "gradient": g,
        "acceleration": a,
        "weekly_pct": weekly_pct,
        "monthly_pct": monthly_pct,
        "annual_pct": annual_pct,
        "percentile_rank": percentile_rank,
        "strength": strength,
        "direction": direction,
        "emoji": emoji,
        "accel_note": accel_note,
        "projections": projections,
    }


def garch_volatility(weekly_log_returns: pd.Series):
    """Returns annualized conditional vol (last value) or None if unavailable."""
    try:
        from arch import arch_model
        am = arch_model(weekly_log_returns.dropna() * 100, vol="Garch", p=1, q=1, rescale=False)
        res = am.fit(disp="off", show_warning=False)
        ann_vol = (res.conditional_volatility / 100) * np.sqrt(52)
        return float(ann_vol.iloc[-1]) * 100, res
    except Exception as e:
        print(f"GARCH skipped: {e}")
        return None, None


# ============================================================
# 3) PROBABILISTIC LAYER
# ============================================================

def monte_carlo_simulation(prices: pd.Series, n_sims=3000, horizons=MC_HORIZONS):
    returns = np.log(prices / prices.shift(1)).dropna()
    daily_vol = float(returns.std())
    daily_drift = float(returns.mean())
    drift = daily_drift - 0.5 * daily_vol ** 2
    last_price = float(prices.iloc[-1])

    max_h = max(horizons)
    sim = np.zeros((max_h, n_sims))
    sim[0] = last_price
    for t in range(1, max_h):
        shock = np.random.standard_normal(n_sims)
        sim[t] = sim[t - 1] * np.exp(drift + daily_vol * shock)

    out = {}
    for h in horizons:
        path = sim[h - 1]
        out[h] = {
            "mean": float(path.mean()),
            "ci_lower": float(np.percentile(path, 2.5)),
            "ci_upper": float(np.percentile(path, 97.5)),
        }
    return out


def markov_chain_prediction(prices: pd.Series, n_states=MARKOV_STATES, n_days=30):
    returns = prices.pct_change().dropna().values
    percentiles = np.linspace(0, 100, n_states + 1)
    bins = np.percentile(returns, percentiles)
    state_idx = np.clip(np.digitize(returns, bins[:-1]) - 1, 0, n_states - 1)

    trans = np.zeros((n_states, n_states))
    for i in range(len(state_idx) - 1):
        trans[state_idx[i], state_idx[i + 1]] += 1
    row_sums = trans.sum(axis=1)
    trans = np.divide(trans, row_sums[:, None], where=row_sums[:, None] != 0)

    state_returns = np.array([
        returns[state_idx == s].mean() if np.any(state_idx == s) else 0.0
        for s in range(n_states)
    ])

    current_state = state_idx[-1]
    predicted = [float(prices.iloc[-1])]
    for _ in range(n_days):
        if trans[current_state].sum() > 0:
            next_state = np.random.choice(n_states, p=trans[current_state])
        else:
            next_state = np.random.randint(0, n_states)
        predicted.append(predicted[-1] * (1 + state_returns[next_state]))
        current_state = next_state
    return predicted[1:]


def analog_day_backtest(trend_df: pd.DataFrame, current_z: float):
    """
    Uses the weekly trend/Z-score series: finds past weeks whose Z was
    within tolerance of today's Z, then measures forward returns of the
    weekly Close at several horizons. Forward returns only look ahead of
    each analog date (not lookahead-biased), even though the trend line
    itself was fit on the whole sample (documented limitation, consistent
    with the existing dashboards in this repo).
    """
    df = trend_df.copy()
    df["t_idx"] = np.arange(len(df))
    max_h_weeks = max(ANALOG_FORWARD_HORIZONS.values()) // 7 + 1
    eligible = df.iloc[:-max_h_weeks] if len(df) > max_h_weeks else df.iloc[0:0]

    analogs = eligible[(eligible["ZScore"] - current_z).abs() <= Z_ANALOG_TOLERANCE]

    results = {}
    for label, days in ANALOG_FORWARD_HORIZONS.items():
        weeks_fwd = max(int(round(days / 7)), 1)
        rets = []
        for idx in analogs["t_idx"]:
            if idx + weeks_fwd < len(df):
                base = df["Close"].iloc[idx]
                fwd = df["Close"].iloc[idx + weeks_fwd]
                rets.append((fwd - base) / base * 100)
        rets = np.array(rets)
        if len(rets) >= MIN_ANALOG_SAMPLES:
            results[label] = {
                "n": len(rets),
                "mean": float(rets.mean()),
                "median": float(np.median(rets)),
                "win_rate": float((rets > 0).mean() * 100),
                "p10": float(np.percentile(rets, 10)),
                "p90": float(np.percentile(rets, 90)),
            }
        else:
            results[label] = None

    return results, len(analogs)


def moving_average_zones(daily_close: pd.Series, windows=MA_WINDOWS):
    out = {}
    for w in windows:
        ma = daily_close.rolling(w).mean()
        dist_pct = ((daily_close - ma) / ma * 100).dropna()
        if dist_pct.empty:
            continue
        current = dist_pct.iloc[-1]
        p90 = float(np.percentile(dist_pct, 90))
        p10 = float(np.percentile(dist_pct, 10))
        if current >= p90:
            zone = "🔴 منطقه گران تاریخی (صدک ۹۰+)"
        elif current <= p10:
            zone = "🟢 منطقه ارزان تاریخی (صدک ۱۰-)"
        else:
            zone = "⚪ خارج از مناطق افراطی"
        out[w] = {"current_pct": float(current), "p10": p10, "p90": p90, "zone": zone}
    return out


def distribution_diagnostics(daily_close: pd.Series):
    returns = daily_close.pct_change().dropna()
    diag = {
        "skew": float(scistats.skew(returns)),
        "kurtosis": float(scistats.kurtosis(returns)),
        "ann_vol_pct": float(returns.std() * np.sqrt(252) * 100),
    }
    try:
        _, jb_p = scistats.jarque_bera(returns)
        diag["jb_p"] = float(jb_p)
        diag["normal"] = jb_p > 0.05
    except Exception:
        diag["jb_p"], diag["normal"] = None, None
    try:
        lb = acorr_ljungbox(returns, lags=[10], return_df=True)
        diag["lb_p"] = float(lb["lb_pvalue"].iloc[0])
        diag["iid"] = diag["lb_p"] > 0.05
    except Exception:
        diag["lb_p"], diag["iid"] = None, None
    try:
        _, adf_p, *_ = adfuller(returns, autolag="AIC")
        diag["adf_p"] = float(adf_p)
        diag["stationary"] = adf_p < 0.05
    except Exception:
        diag["adf_p"], diag["stationary"] = None, None
    return diag


# ============================================================
# CHART
# ============================================================

def build_chart(trend_df: pd.DataFrame, future_df: pd.DataFrame):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={"height_ratios": [3, 1]})

    ax1.plot(trend_df.index, trend_df["Close"], color="black", linewidth=1.3, label="قیمت واقعی")
    ax1.plot(trend_df.index, trend_df["Trend"], color="#0055aa", linewidth=2, label="روند بلندمدت")
    ax1.plot(future_df.index, future_df["Trend"], color="#0055aa", linewidth=2, linestyle="--", label="روند آینده")

    x_all = list(trend_df.index) + list(future_df.index)
    for k, alpha in [(3, 0.06), (2, 0.10), (1, 0.16)]:
        upper = list(trend_df[f"+{k}sig"]) + list(future_df[f"+{k}sig"])
        lower = list(trend_df[f"-{k}sig"]) + list(future_df[f"-{k}sig"])
        ax1.fill_between(x_all, lower, upper, color="#1e64c8", alpha=alpha, label=f"±{k}σ")

    ax1.set_yscale("log")
    ax1.set_title("USD/IRR — روند بلندمدت و باندهای انحراف معیار", fontsize=14)
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(alpha=0.25)

    ax2.plot(trend_df.index, trend_df["ZScore"], color="#7c6baf", linewidth=1.3)
    ax2.axhline(0, color="black", linewidth=1)
    for lvl, c in [(1, "orange"), (-1, "orange"), (2, "red"), (-2, "red")]:
        ax2.axhline(lvl, color=c, linestyle=":", linewidth=1)
    ax2.set_title("Z-Score نسبت به روند بلندمدت", fontsize=11)
    ax2.grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(CHART_PATH, dpi=140, facecolor="white")
    plt.close()
    return CHART_PATH


# ============================================================
# REPORT BUILDING
# ============================================================

def fmt_toman(x):
    return f"{x:,.0f}"


def fmt_pct(x):
    if x is None:
        return "—"
    return f"{'+' if x >= 0 else ''}{x:.2f}%"


def build_caption(trend_stats):
    z = trend_stats["current_z"]
    label, emoji = classify_z(z)
    return (
        "💵 <b>دیدگاه جامع روزانه دلار (USD/IRR)</b>\n"
        f"قیمت فعلی: <b>{fmt_toman(trend_stats['last_close'])} تومان</b>\n"
        f"{emoji} وضعیت نسبت به روند بلندمدت: <b>{label}</b> (Z={z:+.2f}σ)\n"
        "📊 گزارش کامل آماری/احتمالاتی در پیام بعدی ⬇️"
    )


def build_full_report(daily, weekly, trend_df, future_df, trend_stats,
                       gradient, accel, garch_ann_vol,
                       mc_results, markov_pred, analog_results, n_analogs,
                       ma_zones, diagnostics):
    today_str = datetime.now(TEHRAN).strftime("%Y-%m-%d %H:%M")
    price = trend_stats["last_close"]

    lines = []
    lines.append("💵 <b>گزارش جامع روزانه دلار (USD/IRR) | SAINVEST_</b>")
    lines.append(f"🕙 {today_str} تهران | منبع داده: TGJU (algotik_tse)")
    lines.append("")

    # 1) Long-term trend
    z = trend_stats["current_z"]
    label, emoji = classify_z(z)
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append("1️⃣ <b>روند بلندمدت و ارزش‌گذاری (Regression Z-Score)</b>")
    lines.append(f"روند فعلی (خط مرکزی): {fmt_toman(trend_stats['trend_now'])} تومان")
    lines.append(f"رشد سالانه ضمنی روند: {trend_stats['annual_growth_pct']:.1f}% | R²={trend_stats['r2']:.3f}")
    lines.append(f"{emoji} وضعیت: <b>{label}</b> (Z-score = {z:+.2f}σ)")
    lines.append(f"هدف روند (۶ ماه آینده): {fmt_toman(trend_stats['target_trend'])} تومان")
    lines.append(f"باند ±۱σ (۶ ماه آینده): {fmt_toman(trend_stats['target_minus1'])} تا {fmt_toman(trend_stats['target_plus1'])}")
    lines.append(f"باند ±۲σ (۶ ماه آینده): {fmt_toman(trend_stats['target_minus2'])} تا {fmt_toman(trend_stats['target_plus2'])}")

    # 2) Momentum
    lines.append("")
    lines.append("2️⃣ <b>مومنتوم کوتاه‌مدت (گرادیان)</b>")
    grad_info = interpret_gradient(gradient, accel, price)
    if grad_info is not None:
        lines.append(
            f"<i>گرادیان چیست:</i> شیب لگاریتمی قیمت در {GRADIENT_WINDOW_WEEKS} هفته‌ی اخیر — "
            "یعنی با چه سرعتی و در چه جهتی قیمت اخیراً حرکت کرده (شاخصی کوتاه‌مدت و رولینگ، "
            "برخلاف خط روند بلندمدت بخش ۱ که کل تاریخچه را خلاصه می‌کند)."
        )
        lines.append(
            f"{grad_info['emoji']} جهت: <b>{grad_info['direction']}</b> | "
            f"شدت مومنتوم: <b>{grad_info['strength']}</b>"
        )
        lines.append(
            f"نرخ ضمنی: هفتگی {fmt_pct(grad_info['weekly_pct'])} | "
            f"ماهانه {fmt_pct(grad_info['monthly_pct'])} | "
            f"سالانه‌شده {fmt_pct(grad_info['annual_pct'])}"
        )
        lines.append(
            f"رتبه صدکی این گرادیان نسبت به کل تاریخچه: {grad_info['percentile_rank']:.0f}٪ "
            "(یعنی سرعت فعلی تغییر قیمت از این درصد از کل دوره‌های تاریخی، کندتر بوده)"
        )
        lines.append(f"شتاب: {grad_info['accel_note']} (مقدار شتاب: {grad_info['acceleration']:+.5f})")
        lines.append("")
        lines.append("📈 <u>پیش‌بینی بر پایه تداوم فرضیِ همین گرادیان</u> (برون‌یابی ساده، نه مدل مستقل):")
        for label, proj in grad_info["projections"].items():
            lines.append(f"  • {label}: {fmt_toman(proj['price'])} تومان ({fmt_pct(proj['change_pct'])})")
        lines.append(
            "⚠️ این پیش‌بینی فرض می‌کند سرعت فعلی روند بدون تغییر رژیم ادامه یابد؛ "
            "با هر شوک سیاسی/تحریمی/ارزی می‌تواند سریع بی‌اعتبار شود — برای دید احتمالاتی‌تر "
            "به بخش‌های ۳ تا ۵ (مونت‌کارلو، مارکوف، بک‌تست آنالوگ) مراجعه کنید."
        )
    else:
        lines.append("داده کافی برای محاسبه گرادیان وجود ندارد.")

    if garch_ann_vol is not None:
        lines.append(f"نوسان شرطی سالانه‌شده (GARCH(1,1)): {garch_ann_vol:.1f}%")
    else:
        lines.append("نوسان GARCH: در دسترس نبود (پکیج arch یا داده کافی موجود نیست)")

    # 3) Monte Carlo
    lines.append("")
    lines.append("3️⃣ <b>شبیه‌سازی مونت‌کارلو</b>")
    for h, res in mc_results.items():
        change_pct = (res["mean"] - price) / price * 100
        lines.append(
            f"• افق {h} روزه: میانگین {fmt_toman(res['mean'])} ({fmt_pct(change_pct)}) | "
            f"بازه اطمینان ۹۵٪: {fmt_toman(res['ci_lower'])} تا {fmt_toman(res['ci_upper'])}"
        )

    # 4) Markov
    lines.append("")
    lines.append("4️⃣ <b>پیش‌بینی زنجیره مارکوف (۳۰ روز آینده)</b>")
    markov_30 = markov_pred[-1]
    lines.append(f"قیمت پیش‌بینی‌شده: {fmt_toman(markov_30)} تومان ({fmt_pct((markov_30 - price) / price * 100)})")

    # 5) Analog-day backtest
    lines.append("")
    lines.append(f"5️⃣ <b>بک‌تست تاریخی (Analog-Day، بر پایه {n_analogs} هفته مشابه از نظر Z-score)</b>")
    if n_analogs < MIN_ANALOG_SAMPLES:
        lines.append("⚠️ نمونه کافی برای بک‌تست معتبر وجود ندارد.")
    else:
        for h_label, res in analog_results.items():
            if res is None:
                lines.append(f"• {h_label}: داده کافی نیست")
                continue
            lines.append(
                f"• {h_label} (n={res['n']}): میانگین بازده {fmt_pct(res['mean'])} | "
                f"میانه {fmt_pct(res['median'])} | احتمال بازده مثبت {res['win_rate']:.0f}٪ | "
                f"بازه ۱۰-۹۰٪: [{fmt_pct(res['p10'])}, {fmt_pct(res['p90'])}]"
            )

    # 6) MA zones
    lines.append("")
    lines.append("6️⃣ <b>فاصله از میانگین‌های متحرک (صدک‌های تاریخی)</b>")
    for w, z_info in ma_zones.items():
        lines.append(f"• MA{w}: فاصله فعلی {fmt_pct(z_info['current_pct'])} | {z_info['zone']}")

    # 7) Diagnostics
    lines.append("")
    lines.append("7️⃣ <b>تشخیص‌های آماری بازده روزانه</b>")
    lines.append(f"نوسان سالانه‌شده (تاریخی): {diagnostics['ann_vol_pct']:.1f}%")
    lines.append(f"چولگی: {diagnostics['skew']:.2f} | کشیدگی: {diagnostics['kurtosis']:.2f}")
    if diagnostics.get("jb_p") is not None:
        lines.append(f"نرمالیته (Jarque-Bera p={diagnostics['jb_p']:.3f}): "
                      f"{'نرمال' if diagnostics['normal'] else 'غیرنرمال (دنباله‌های ضخیم/نوسان جهشی محتمل‌تر)'}")
    if diagnostics.get("lb_p") is not None:
        lines.append(f"استقلال بازده‌ها (Ljung-Box p={diagnostics['lb_p']:.3f}): "
                      f"{'مستقل (IID)' if diagnostics['iid'] else 'خودهمبسته (روند/مومنتوم در بازده‌ها وجود دارد)'}")
    if diagnostics.get("adf_p") is not None:
        lines.append(f"مانایی بازده‌ها (ADF p={diagnostics['adf_p']:.3f}): "
                      f"{'مانا' if diagnostics['stationary'] else '⚠️ مانا نیست'}")

    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append(
        "ℹ️ خط روند بلندمدت روی کل تاریخچه فیت شده (توصیفی است، نه یک مدل بدون-نگاه-به-جلو)؛ "
        "اما بازده‌های آینده در بک‌تست فقط از تاریخ هر آنالوگ به بعد محاسبه شده‌اند. "
        "شوک‌های برون‌زا (سیاسی/تحریمی/ارزی) می‌توانند این توزیع‌ها را به‌کلی تغییر دهند."
    )
    lines.append("⚠️ این گزارش صرفاً تحلیل آماری/احتمالاتی است و توصیه سرمایه‌گذاری قطعی محسوب نمی‌شود.")

    return "\n".join(lines)


# ============================================================
# TELEGRAM
# ============================================================

def send_photo(image_path, caption):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(image_path, "rb") as photo:
        r = requests.post(
            url,
            data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
            files={"photo": photo},
            timeout=30,
        )
    if r.status_code != 200:
        print("Telegram sendPhoto error:", r.text)
    r.raise_for_status()


def send_message_chunked(text):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    max_len = 4000
    remaining = text
    while remaining:
        if len(remaining) <= max_len:
            chunk, remaining = remaining, ""
        else:
            split_at = remaining.rfind("\n", 0, max_len)
            if split_at == -1:
                split_at = max_len
            chunk, remaining = remaining[:split_at], remaining[split_at:]
        r = requests.post(
            url,
            data={"chat_id": CHAT_ID, "text": chunk, "parse_mode": "HTML",
                  "disable_web_page_preview": True},
            timeout=30,
        )
        if r.status_code != 200:
            print("Telegram sendMessage error:", r.text)
        r.raise_for_status()


# ============================================================
# MAIN
# ============================================================

def main():
    daily = fetch_dollar_history()
    weekly = to_weekly(daily)

    print("Computing long-term trend model...")
    trend_df, future_df, trend_stats = long_term_trend_model(weekly, FORECAST_HORIZON_DAYS)

    print("Computing gradient/acceleration...")
    gradient, accel = gradient_and_acceleration(weekly)

    print("Fitting GARCH(1,1) volatility (best-effort)...")
    weekly_returns = weekly["LogClose"].diff()
    garch_ann_vol, _ = garch_volatility(weekly_returns)

    print("Running Monte Carlo simulation...")
    mc_results = monte_carlo_simulation(daily["Close"])

    print("Running Markov chain prediction...")
    markov_pred = markov_chain_prediction(daily["Close"])

    print("Running analog-day historical backtest...")
    analog_results, n_analogs = analog_day_backtest(trend_df, trend_stats["current_z"])

    print("Computing moving-average zones...")
    ma_zones = moving_average_zones(daily["Close"])

    print("Computing distribution diagnostics...")
    diagnostics = distribution_diagnostics(daily["Close"])

    print("Building chart...")
    chart_path = build_chart(trend_df, future_df)

    caption = build_caption(trend_stats)
    full_report = build_full_report(
        daily, weekly, trend_df, future_df, trend_stats,
        gradient, accel, garch_ann_vol,
        mc_results, markov_pred, analog_results, n_analogs,
        ma_zones, diagnostics,
    )

    print(full_report)

    send_photo(chart_path, caption)
    send_message_chunked(full_report)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
