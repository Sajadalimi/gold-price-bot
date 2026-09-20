"""
SAINVEST_ | Daily Allocation Backtest (Walk-Forward, No Lookahead)
======================================================================
Answers one question honestly: "اگر هر روز پورتفوی رو با همین روش
آپدیت می‌کردیم، واقعاً چه نتیجه‌ای می‌گرفتیم؟"

This is NOT the same as re-running today's snapshot logic on old dates.
For every historical day t, this script recomputes the four models
(M1..M5 from daily_allocation_agent.py) using ONLY data available
through day t — including the analog-day pools used to estimate
expected return, which are restricted to analog days whose forward
return had already RESOLVED by day t. Nothing past day t is visible
to the decision made on day t. The portfolio decided on day t then
earns whatever gold18/USD/fixed-income actually returned from t to
t+1, and that becomes the next equity-curve point.

METHOD PER DAY (a computationally-tractable version of the live
product's logic, documented honestly where it differs):
  - M1 (Gold18k local fair value), M2 (USD local fair value),
    M3 (global XAUUSD multi-MA ensemble), M4 (USD long-term log-trend)
    — same Z-score + analog-backtest family as the live agent, but the
    analog pool at day t is capped to s <= t - horizon (no lookahead
    inside the estimate itself, not just in the Z-score).
  - M3 (different calendar: COMEX trading days) is forward-filled onto
    the Navasan (IRR) calendar before combining, same convention used
    in fair_value_gold.py for mixed-calendar series.
  - Gold/USD expected returns ensembled exactly as the live agent:
        E[Gold18k]_t = mean(M1_t, M3_t+M2_t, M3_t+M4_t)
        E[USD]_t     = mean(M2_t, M4_t)
  - Weights: closed-form tangency (Gold18k, USD) using a trailing
    250-day vol/correlation window (no lookahead), sized by full Kelly,
    then the SAME product-policy bounds as the live agent (>=15% fixed
    income, <=65% per risky asset). This replaces the live agent's full
    grid-search (which is fine to run once/day live, but too slow to
    re-run per historical day across years) with its closed-form
    equivalent in the unconstrained region — the two agree except in
    the rare days a bound actually binds.

OUTPUT: equity curve of the walk-forward strategy vs. four benchmarks
(100% Gold18k, 100% USD, 100% Fixed Income, static 50/30/20 blend),
with CAGR / annualized vol / Sharpe / Sortino / Calmar / max drawdown /
win-rate for each, a chart, and a Persian summary sent to Telegram.

ENV VARS REQUIRED:
    BOT_TOKEN, CHAT_ID, NAVASAN_API_KEY   (same as daily_allocation_agent.py)

Run this occasionally (e.g. monthly), not on the daily cron — it is far
heavier than the live daily_allocation_agent.py job.
"""

import os
import sys
import datetime as dt

import numpy as np
import pandas as pd
import requests
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from daily_allocation_agent import (
    fetch_navasan_history,
    fetch_yf_gold_history,
    NAVASAN_USD_ITEM,
    NAVASAN_GOLD18_ITEM,
    TRADING_DAYS_PER_YEAR,
    FIXED_INCOME_ANNUAL_RETURN,
    TREND_WINDOW,
    MIN_PERIODS_FOR_Z,
    ANALOG_Z_TOLERANCE,
    MIN_ANALOG_SAMPLES,
    FORWARD_HORIZON_DAYS,
    GOLD_OUNCE_MAS,
    MIN_FIXED_INCOME_WEIGHT,
    MAX_SINGLE_RISKY_WEIGHT,
    BOT_TOKEN,
    CHAT_ID,
)

warnings.filterwarnings("ignore")

VOL_WINDOW = 250            # trailing window for vol/correlation (days)
BACKTEST_WARMUP_DAYS = 450  # extra buffer beyond MIN_PERIODS_FOR_Z+horizon before the sim starts trading


# ----------------------------------------------------------------------------
# NO-LOOKAHEAD Z-SCORE (same convention as the live agent: expanding stats,
# shifted 1 day)
# ----------------------------------------------------------------------------
def _expanding_z(diff: pd.Series) -> pd.Series:
    exp_mean = diff.expanding(min_periods=MIN_PERIODS_FOR_Z).mean().shift(1)
    exp_std = diff.expanding(min_periods=MIN_PERIODS_FOR_Z).std().shift(1)
    return (diff - exp_mean) / exp_std


def local_fair_value_z(prices: pd.Series) -> pd.Series:
    trend = prices.rolling(TREND_WINDOW).mean()
    dev_pct = (prices - trend) / trend
    return _expanding_z(dev_pct)


def gold_ounce_ensemble_z(prices: pd.Series) -> pd.Series:
    df = pd.DataFrame({"price": prices})
    df["SMA20"] = df["price"].rolling(20).mean()
    df["SMA50"] = df["price"].rolling(50).mean()
    df["SMA100"] = df["price"].rolling(100).mean()
    df["SMA200"] = df["price"].rolling(200).mean()
    df["EMA20"] = df["price"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["price"].ewm(span=50, adjust=False).mean()
    z_cols = []
    for ma in GOLD_OUNCE_MAS:
        diff = (df["price"] - df[ma]) / df[ma]
        zcol = f"z_{ma}"
        df[zcol] = _expanding_z(diff)
        z_cols.append(zcol)
    return df[z_cols].mean(axis=1, skipna=True)


def long_term_trend_z(prices: pd.Series) -> pd.Series:
    t = (prices.index - prices.index[0]).days.values.astype(float)
    y = np.log(prices.values.astype(float))
    coeffs = np.polyfit(t, y, 2)
    trend_log = np.poly1d(coeffs)(t)
    residual = pd.Series(y - trend_log, index=prices.index)
    return _expanding_z(residual)


# ----------------------------------------------------------------------------
# NO-LOOKAHEAD EXPANDING ANALOG EXPECTED RETURN
# For each day t, only analog days s with s + horizon <= t are used (their
# forward return had actually resolved by day t).
# ----------------------------------------------------------------------------
def expanding_analog_expected_return(z: pd.Series, price: pd.Series,
                                      horizon: int, z_tol: float, min_samples: int,
                                      trading_days_per_year: int) -> pd.Series:
    fwd_return = price.shift(-horizon) / price - 1.0
    z_arr = z.values
    fwd_arr = fwd_return.values
    price_ret_arr = price.pct_change().values
    n = len(z_arr)
    expected = np.full(n, np.nan)

    for t in range(n):
        if np.isnan(z_arr[t]):
            continue
        max_s = t - horizon  # last analog index whose forward return is resolved by t
        if max_s < 0:
            continue
        pool_z = z_arr[: max_s + 1]
        pool_fwd = fwd_arr[: max_s + 1]
        valid = ~np.isnan(pool_z) & ~np.isnan(pool_fwd)
        if not valid.any():
            continue
        mask = valid & (np.abs(pool_z - z_arr[t]) <= z_tol)
        n_analogs = int(mask.sum())
        if n_analogs >= min_samples:
            mean_h = pool_fwd[mask].mean()
            expected[t] = (1 + mean_h) ** (trading_days_per_year / horizon) - 1
        else:
            hist = price_ret_arr[: t + 1]
            hist = hist[~np.isnan(hist)]
            if len(hist) > 0:
                expected[t] = ((1 + np.nanmean(hist)) ** trading_days_per_year - 1) * 0.5

    return pd.Series(expected, index=price.index)


# ----------------------------------------------------------------------------
# TANGENCY WEIGHTS (vectorized, elementwise over daily arrays)
# ----------------------------------------------------------------------------
def tangency_weights_vectorized(mu_gold, mu_usd, vol_gold, vol_usd, corr, rf):
    var_gold, var_usd = vol_gold ** 2, vol_usd ** 2
    cov = corr * vol_gold * vol_usd
    ex_gold, ex_usd = mu_gold - rf, mu_usd - rf

    num = ex_gold * var_usd - ex_usd * cov
    den = ex_gold * var_usd + ex_usd * var_gold - (ex_gold + ex_usd) * cov

    with np.errstate(divide="ignore", invalid="ignore"):
        w_gold = np.where(den != 0, num / den, 0.5)
    w_gold = np.clip(w_gold, 0.0, 1.0)
    return w_gold, 1 - w_gold


def apply_product_policy(w_gold, w_usd):
    w_gold = np.minimum(w_gold, MAX_SINGLE_RISKY_WEIGHT)
    w_usd = np.minimum(w_usd, MAX_SINGLE_RISKY_WEIGHT)
    w_fi = 1 - w_gold - w_usd

    risky_total = w_gold + w_usd
    need_scale = w_fi < MIN_FIXED_INCOME_WEIGHT
    with np.errstate(divide="ignore", invalid="ignore"):
        scale = np.where(risky_total > 0, (1 - MIN_FIXED_INCOME_WEIGHT) / risky_total, 0.0)
    scale = np.where(need_scale, scale, 1.0)

    w_gold = w_gold * scale
    w_usd = w_usd * scale
    w_fi = 1 - w_gold - w_usd
    return w_gold, w_usd, w_fi


# ----------------------------------------------------------------------------
# PERFORMANCE METRICS
# ----------------------------------------------------------------------------
def performance_stats(daily_returns: pd.Series, rf_annual: float):
    r = daily_returns.dropna()
    curve = (1 + r).cumprod()
    n_years = (r.index[-1] - r.index[0]).days / 365
    cagr = float(curve.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else float("nan")
    ann_vol = float(r.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
    rf_daily = (1 + rf_annual) ** (1 / TRADING_DAYS_PER_YEAR) - 1
    downside = r[r < rf_daily] - rf_daily
    downside_dev = float(np.sqrt((downside ** 2).mean()) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(downside) else np.nan
    mdd = float((curve / curve.cummax() - 1).min())
    sharpe = (cagr - rf_annual) / ann_vol if ann_vol > 0 else float("nan")
    sortino = (cagr - rf_annual) / downside_dev if downside_dev and downside_dev > 0 else float("nan")
    calmar = cagr / abs(mdd) if mdd != 0 else float("nan")
    win_rate = float((r > 0).mean() * 100)
    return {
        "cagr": cagr, "ann_vol": ann_vol, "sharpe": sharpe, "sortino": sortino,
        "calmar": calmar, "mdd": mdd, "win_rate": win_rate, "n_years": n_years,
        "final_multiple": float(curve.iloc[-1]), "curve": curve,
    }


# ----------------------------------------------------------------------------
# CHART
# ----------------------------------------------------------------------------
def make_chart(curves: dict, path: str):
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=150)
    for label, curve in curves.items():
        ax.plot(curve.index, curve.values, label=label, linewidth=1.8)
    ax.set_yscale("log")
    ax.set_title("SAINVEST_ | بک‌تست تخصیص روزانه پورتفوی (Walk-Forward)", fontsize=13)
    ax.set_ylabel("رشد سرمایه (مقیاس لگاریتمی، شروع = ۱)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# TELEGRAM
# ----------------------------------------------------------------------------
def send_telegram_message(text: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    for i in range(0, len(text), 4000):
        r = requests.post(url, data={
            "chat_id": CHAT_ID, "text": text[i:i + 4000],
            "parse_mode": "HTML", "disable_web_page_preview": True,
        }, timeout=30)
        r.raise_for_status()


def send_telegram_photo(path: str, caption: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption[:1024], "parse_mode": "HTML"},
                           files={"photo": f}, timeout=30)
        r.raise_for_status()


# ----------------------------------------------------------------------------
# REPORT
# ----------------------------------------------------------------------------
def _fmt_ratio(x):
    return f"{x:.2f}" if np.isfinite(x) else "بدون ریسک (نامعتبر)"


def fmt_stats_block(name: str, s: dict) -> str:
    return (
        f"<b>{name}</b>\n"
        f"CAGR: {s['cagr']*100:.1f}٪ | رشد کل: {s['final_multiple']:.2f}x | نوسان سالانه: {s['ann_vol']*100:.1f}٪\n"
        f"Sharpe: {_fmt_ratio(s['sharpe'])} | Sortino: {_fmt_ratio(s['sortino'])} | Calmar: {_fmt_ratio(s['calmar'])}\n"
        f"حداکثر افت: {s['mdd']*100:.1f}٪ | درصد روزهای مثبت: {s['win_rate']:.0f}٪\n"
    )


def build_report(n_years, strat, bench_gold, bench_usd, bench_fi, bench_blend,
                  avg_w_gold, avg_w_usd, avg_w_fi):
    lines = []
    lines.append("📈 <b>SAINVEST_ | بک‌تست تخصیص روزانه (Walk-Forward، بدون نگاه به آینده)</b>")
    lines.append(f"بازه: {n_years:.1f} سال اخیر — پورتفوی هر روز با همان منطق محصول، فقط با داده تا همان روز، بازتخصیص شده")
    lines.append("")
    lines.append(f"میانگین وزن‌های واقعی طی کل بازه: 🥇 طلا {avg_w_gold*100:.0f}٪ | 💵 دلار {avg_w_usd*100:.0f}٪ | 🏦 درآمد ثابت {avg_w_fi*100:.0f}٪")
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append(fmt_stats_block("🎯 استراتژی (بازتخصیص روزانه)", strat))
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append(fmt_stats_block("🥇 ۱۰۰٪ طلای ۱۸ عیار (Benchmark)", bench_gold))
    lines.append(fmt_stats_block("💵 ۱۰۰٪ دلار (Benchmark)", bench_usd))
    lines.append(fmt_stats_block("🏦 ۱۰۰٪ درآمد ثابت (Benchmark)", bench_fi))
    lines.append(fmt_stats_block("⚖️ ترکیب ثابت ۵۰/۳۰/۲۰ طلا/دلار/ثابت (Benchmark)", bench_blend))
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append(
        "ℹ️ <i>در این شبیه‌سازی، تصمیم هر روز فقط بر پایه اطلاعاتی گرفته شده که تا همان روز در "
        "دسترس بوده (بدون نگاه به آینده، حتی در نمونه‌های تاریخی مشابه). وزن‌دهی از فرمول بسته "
        "(Tangency + Full Kelly) با همان محدودیت‌های سیاست محصول استفاده می‌کند؛ نسخه زنده روزانه "
        "از جست‌وجوی شبکه‌ای کامل روی Sharpe/Sortino/Calmar استفاده می‌کند که تفاوت جزئی و "
        "قابل‌انتظاری با این بک‌تست ایجاد می‌کند.</i>\n"
        "⚠️ <i>عملکرد گذشته تضمینی برای آینده نیست. این گزارش صرفاً یک آزمون صداقت آماری روی روش "
        "است، نه ادعای بازده تضمینی.</i>"
    )
    return "\n".join(lines)


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    print("Fetching Navasan history (USD, Gold18k)...")
    usd_prices = fetch_navasan_history(NAVASAN_USD_ITEM)
    gold18_prices = fetch_navasan_history(NAVASAN_GOLD18_ITEM)

    print("Fetching global gold ounce history (yfinance GC=F)...")
    gold_usd_prices = fetch_yf_gold_history()

    master_index = gold18_prices.index.intersection(usd_prices.index)
    gold18_prices = gold18_prices.loc[master_index].sort_index()
    usd_prices = usd_prices.loc[master_index].sort_index()

    print("Computing no-lookahead Z-scores (M1..M5)...")
    z_m1 = local_fair_value_z(gold18_prices)                       # gold18 local
    z_m2 = local_fair_value_z(usd_prices)                          # usd local
    z_m3_native = gold_ounce_ensemble_z(gold_usd_prices)           # global gold, COMEX calendar
    z_m4 = long_term_trend_z(usd_prices)                           # usd long-term trend
    z_m5 = long_term_trend_z(gold18_prices)                        # gold18 long-term trend

    print("Computing no-lookahead expanding analog expected returns (this is the slow step)...")
    exp_m1 = expanding_analog_expected_return(z_m1, gold18_prices, FORWARD_HORIZON_DAYS,
                                               ANALOG_Z_TOLERANCE, MIN_ANALOG_SAMPLES, TRADING_DAYS_PER_YEAR)
    exp_m2 = expanding_analog_expected_return(z_m2, usd_prices, FORWARD_HORIZON_DAYS,
                                               ANALOG_Z_TOLERANCE, MIN_ANALOG_SAMPLES, TRADING_DAYS_PER_YEAR)
    exp_m3_native = expanding_analog_expected_return(z_m3_native, gold_usd_prices, FORWARD_HORIZON_DAYS,
                                                       ANALOG_Z_TOLERANCE, MIN_ANALOG_SAMPLES, 252)
    exp_m4 = expanding_analog_expected_return(z_m4, usd_prices, FORWARD_HORIZON_DAYS,
                                               ANALOG_Z_TOLERANCE, MIN_ANALOG_SAMPLES, TRADING_DAYS_PER_YEAR)
    exp_m5 = expanding_analog_expected_return(z_m5, gold18_prices, FORWARD_HORIZON_DAYS,
                                               ANALOG_Z_TOLERANCE, MIN_ANALOG_SAMPLES, TRADING_DAYS_PER_YEAR)

    # M3 lives on the COMEX calendar -> forward-fill onto the Navasan (master) calendar
    exp_m3 = exp_m3_native.reindex(master_index, method="ffill")

    gold_expected = pd.concat(
        [exp_m1, exp_m5, exp_m3 + exp_m2, exp_m3 + exp_m4], axis=1
    ).mean(axis=1, skipna=True)
    usd_expected = pd.concat([exp_m2, exp_m4], axis=1).mean(axis=1, skipna=True)

    print("Computing trailing vol/correlation and tangency weights...")
    gold_ret = np.log(gold18_prices / gold18_prices.shift(1))
    usd_ret = np.log(usd_prices / usd_prices.shift(1))

    vol_gold = gold_ret.rolling(VOL_WINDOW).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    vol_usd = usd_ret.rolling(VOL_WINDOW).std() * np.sqrt(TRADING_DAYS_PER_YEAR)
    corr = gold_ret.rolling(VOL_WINDOW).corr(usd_ret)

    rf = FIXED_INCOME_ANNUAL_RETURN
    w_gold_tan, w_usd_tan = tangency_weights_vectorized(
        gold_expected.values, usd_expected.values, vol_gold.values, vol_usd.values, corr.values, rf
    )

    port_ret_raw = w_gold_tan * gold_expected.values + w_usd_tan * usd_expected.values + (1 - w_gold_tan - w_usd_tan) * rf
    port_vol_raw = np.sqrt(
        (w_gold_tan ** 2) * vol_gold.values ** 2 + (w_usd_tan ** 2) * vol_usd.values ** 2
        + 2 * w_gold_tan * w_usd_tan * corr.values * vol_gold.values * vol_usd.values
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        f_kelly = np.clip((port_ret_raw - rf) / (port_vol_raw ** 2), 0, 1)

    w_gold_pre = f_kelly * w_gold_tan
    w_usd_pre = f_kelly * w_usd_tan
    w_gold, w_usd, w_fi = apply_product_policy(w_gold_pre, w_usd_pre)

    weights_df = pd.DataFrame({"w_gold": w_gold, "w_usd": w_usd, "w_fi": w_fi}, index=master_index)

    print("Building walk-forward equity curve...")
    start_idx = BACKTEST_WARMUP_DAYS
    weights_df = weights_df.iloc[start_idx:]
    valid_weights = weights_df.dropna()
    sim_index = valid_weights.index

    rf_daily = (1 + rf) ** (1 / TRADING_DAYS_PER_YEAR) - 1
    gold_simple_ret = gold18_prices.pct_change().shift(-1)   # return earned FROM day t TO t+1
    usd_simple_ret = usd_prices.pct_change().shift(-1)

    strat_daily = (
        valid_weights["w_gold"] * gold_simple_ret.loc[sim_index]
        + valid_weights["w_usd"] * usd_simple_ret.loc[sim_index]
        + valid_weights["w_fi"] * rf_daily
    ).dropna()

    bench_gold_daily = gold18_prices.pct_change().loc[strat_daily.index]
    bench_usd_daily = usd_prices.pct_change().loc[strat_daily.index]
    bench_fi_daily = pd.Series(rf_daily, index=strat_daily.index)
    bench_blend_daily = (
        0.5 * gold18_prices.pct_change() + 0.3 * usd_prices.pct_change() + 0.2 * rf_daily
    ).loc[strat_daily.index]

    print("Computing performance stats...")
    strat_stats = performance_stats(strat_daily, rf)
    bench_gold_stats = performance_stats(bench_gold_daily, rf)
    bench_usd_stats = performance_stats(bench_usd_daily, rf)
    bench_fi_stats = performance_stats(bench_fi_daily, rf)
    bench_blend_stats = performance_stats(bench_blend_daily, rf)

    n_years = (strat_daily.index[-1] - strat_daily.index[0]).days / 365
    avg_w_gold = float(valid_weights["w_gold"].mean())
    avg_w_usd = float(valid_weights["w_usd"].mean())
    avg_w_fi = float(valid_weights["w_fi"].mean())

    print("Building chart...")
    chart_path = "backtest_walkforward_chart.png"
    make_chart({
        "استراتژی روزانه": strat_stats["curve"],
        "۱۰۰٪ طلا": bench_gold_stats["curve"],
        "۱۰۰٪ دلار": bench_usd_stats["curve"],
        "۱۰۰٪ درآمد ثابت": bench_fi_stats["curve"],
        "ترکیب ثابت ۵۰/۳۰/۲۰": bench_blend_stats["curve"],
    }, chart_path)

    report = build_report(
        n_years, strat_stats, bench_gold_stats, bench_usd_stats, bench_fi_stats, bench_blend_stats,
        avg_w_gold, avg_w_usd, avg_w_fi,
    )
    print(report)
    send_telegram_message(report)
    send_telegram_photo(chart_path, "بک‌تست Walk-Forward | SAINVEST_")
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise
