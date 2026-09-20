"""
SAINVEST_ | Daily Allocation Product (Multi-Model Ensemble)
===============================================================
ONE daily portfolio recommendation across three instruments:
    1) طلای ۱۸ عیار (Gold 18k, IRR)   — Navasan API, item="18ayar"
    2) دلار آزاد (USD/IRR)            — Navasan API, item="usd_sell"
    3) صندوق درآمد ثابت (Fixed Income) — deterministic ~40%/yr (risk-free)

MODELS COMBINED (this is the point of this version — every signal we
already build elsewhere in SAINVEST_ feeds into the final number, not
just one MA-deviation check):

  [M1] Gold18k local fair-value mean-reversion (IRR)
       — price vs 200d MA, expanding Z-score (no lookahead), analog-day
         backtest forward return. Same family of method as
         gold18_statistical_analysis.py.

  [M2] USD local fair-value mean-reversion (IRR)
       — identical method applied to usd_sell. Same family as
         usd_statistical_analysis_v2.py.

  [M3] Global gold ounce (XAUUSD, GC=F) multi-MA ensemble
       — composite Z-score across SMA20/50/100/200 + EMA20/50, expanding
         stats shifted 1 day (exact convention of
         xauusd_statistical_analysis.py), analog-day backtest. This gives
         an expected return for gold in USD terms; it is converted to IRR
         terms by adding the USD models' expected currency return
         (gold_IRR_return ≈ gold_USD_return + USD/IRR_return).

  [M4] USD long-term log-trend regression
       — degree-2 polynomial fit in log-price vs time (same shape as
         usd_trend_weekly_analysis.py), expanding-Z analog backtest. A
         second, structurally different opinion on USD to cross-check M2.

  Final expected returns:
      E[Gold18k] = mean( M1, M3+M2, M3+M4 )
      E[USD]     = mean( M2, M4 )
  reported together with how many of the underlying models agree on
  direction (consensus), so "expected return" never hides disagreement
  behind a single confident-looking number.

PORTFOLIO SELECTION — "best by risk ratios":
  Historical mean/vol/covariance alone tell you nothing forward-looking;
  a single Kelly point-estimate hides how sensitive the answer is to
  assumptions. So instead: grid-search every feasible (w_gold, w_usd,
  w_fixed_income) combination, and for each candidate compute, using
  the ENSEMBLE forward expected returns above for the numerator and
  REALIZED historical risk for the denominator:
      Sharpe  = (E[port] - rf) / annualized_vol(port)
      Sortino = (E[port] - rf) / annualized_downside_deviation(port)
      Calmar  = E[port] / |historical_max_drawdown(port)|
  Score = equal-weight average of the three, each min-max normalized
  across the grid. The highest-scoring feasible combination is the
  single recommendation.

  Two explicit PRODUCT POLICY bounds (not derived from the math, stated
  openly so nothing is hidden): at least 15% always in fixed income
  (capital floor), and no single risky asset above 65% (forced
  diversification). These exist because this is sold to clients, not
  run for one sophisticated operator's own book.

  Short-term expected return of the FINAL chosen portfolio is reported
  at 30 and 90 days, as a range (not a point number), using the
  portfolio's expected annual return + annualized vol scaled to the
  horizon (parametric normal approximation).

ENV VARS REQUIRED:
    BOT_TOKEN, CHAT_ID       -> Telegram
    NAVASAN_API_KEY          -> Navasan (gold18_statistical_analysis.py /
                                 usd_statistical_analysis_v2.py convention)

DISCLAIMER (kept explicit in the client-facing report — do not remove):
    This is a statistical ensemble, not a guarantee. Iranian FX/gold
    markets carry exogenous political/sanctions risk no historical model
    captures.
"""

import os
import sys
import itertools
import datetime as dt

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import warnings

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]
NAVASAN_API_KEY = os.environ["NAVASAN_API_KEY"]

NAVASAN_USD_ITEM = "usd_sell"
NAVASAN_GOLD18_ITEM = "18ayar"
YF_GOLD_TICKER = "GC=F"

YEARS_OF_HISTORY = 6
YF_YEARS_OF_HISTORY = 8
TRADING_DAYS_PER_YEAR = 365          # Iranian FX/gold market: every calendar day
FIXED_INCOME_ANNUAL_RETURN = 0.40    # صندوق درآمد ثابت -> risk-free proxy

TREND_WINDOW = 200                   # local MA "fair value" window (days)
MIN_PERIODS_FOR_Z = 90
ANALOG_Z_TOLERANCE = 0.30
MIN_ANALOG_SAMPLES = 20
FORWARD_HORIZON_DAYS = 30            # analog backtest horizon
SHORT_TERM_HORIZONS = [30, 90]

GOLD_OUNCE_MAS = ["SMA20", "SMA50", "SMA100", "SMA200", "EMA20", "EMA50"]

# Product policy bounds (explicit, not math-derived)
MIN_FIXED_INCOME_WEIGHT = 0.15
MAX_SINGLE_RISKY_WEIGHT = 0.65
GRID_STEP = 0.05

TODAY = dt.date.today()
START_DATE = TODAY - dt.timedelta(days=365 * YEARS_OF_HISTORY)
NAVASAN_HISTORY_URL = "http://api.navasan.tech/ohlcSearch/"


# ----------------------------------------------------------------------------
# DATA FETCH
# ----------------------------------------------------------------------------
def fetch_navasan_history(item: str) -> pd.Series:
    params = {
        "api_key": NAVASAN_API_KEY,
        "item": item,
        "start": int(dt.datetime.combine(START_DATE, dt.time()).timestamp()),
        "end": int(dt.datetime.utcnow().timestamp()),
    }
    r = requests.get(NAVASAN_HISTORY_URL, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    records = list(data.values()) if isinstance(data, dict) else data
    if not records:
        raise RuntimeError(f"داده‌ای برای {item} از Navasan دریافت نشد")

    df = pd.DataFrame(records)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["close", "timestamp"])
    df["date"] = pd.to_datetime(df["timestamp"], unit="s").dt.normalize()
    df = df.sort_values("date").drop_duplicates(subset="date", keep="last").reset_index(drop=True)
    if len(df) < MIN_PERIODS_FOR_Z + FORWARD_HORIZON_DAYS + 30:
        raise RuntimeError(f"تاریخچه کافی برای {item} وجود ندارد (فقط {len(df)} روز)")
    return df.set_index("date")["close"]


def fetch_yf_gold_history(years=YF_YEARS_OF_HISTORY) -> pd.Series:
    end = dt.datetime.utcnow()
    start = end - dt.timedelta(days=365 * years)
    df = yf.download(YF_GOLD_TICKER, start=start, end=end, interval="1d",
                      auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df["Close"].dropna()
    if len(s) < 300:
        raise RuntimeError("داده کافی از yfinance برای GC=F دریافت نشد")
    s.index = pd.to_datetime(s.index).normalize()
    return s


# ----------------------------------------------------------------------------
# [M1 / M2] LOCAL FAIR-VALUE MEAN REVERSION (Navasan, IRR-denominated)
# ----------------------------------------------------------------------------
def fair_value_analysis(prices: pd.Series, label: str,
                         trend_window=TREND_WINDOW,
                         horizon=FORWARD_HORIZON_DAYS,
                         z_tol=ANALOG_Z_TOLERANCE,
                         min_samples=MIN_ANALOG_SAMPLES) -> dict:
    df = pd.DataFrame({"price": prices})
    df["trend"] = df["price"].rolling(trend_window).mean()
    df["dev_pct"] = (df["price"] - df["trend"]) / df["trend"]

    exp_mean = df["dev_pct"].expanding(min_periods=MIN_PERIODS_FOR_Z).mean().shift(1)
    exp_std = df["dev_pct"].expanding(min_periods=MIN_PERIODS_FOR_Z).std().shift(1)
    df["z"] = (df["dev_pct"] - exp_mean) / exp_std
    df["fwd_return"] = df["price"].shift(-horizon) / df["price"] - 1.0

    return _analog_backtest_result(df, label, prices.iloc[-1], horizon, z_tol, min_samples,
                                    extra={"current_trend": float(df["trend"].iloc[-1]),
                                           "current_dev_pct": float(df["dev_pct"].iloc[-1])})


# ----------------------------------------------------------------------------
# [M3] GLOBAL GOLD OUNCE (XAUUSD) MULTI-MA ENSEMBLE
# ----------------------------------------------------------------------------
def gold_ounce_ensemble_signal(gold_usd: pd.Series, horizon=FORWARD_HORIZON_DAYS,
                                z_tol=ANALOG_Z_TOLERANCE, min_samples=MIN_ANALOG_SAMPLES) -> dict:
    df = pd.DataFrame({"price": gold_usd})
    df["SMA20"] = df["price"].rolling(20).mean()
    df["SMA50"] = df["price"].rolling(50).mean()
    df["SMA100"] = df["price"].rolling(100).mean()
    df["SMA200"] = df["price"].rolling(200).mean()
    df["EMA20"] = df["price"].ewm(span=20, adjust=False).mean()
    df["EMA50"] = df["price"].ewm(span=50, adjust=False).mean()

    z_cols = []
    for ma in GOLD_OUNCE_MAS:
        diff = (df["price"] - df[ma]) / df[ma]
        exp_mean = diff.expanding(min_periods=MIN_PERIODS_FOR_Z).mean().shift(1)
        exp_std = diff.expanding(min_periods=MIN_PERIODS_FOR_Z).std().shift(1)
        zcol = f"z_{ma}"
        df[zcol] = (diff - exp_mean) / exp_std
        z_cols.append(zcol)

    df["z"] = df[z_cols].mean(axis=1, skipna=True)
    df["fwd_return"] = df["price"].shift(-horizon) / df["price"] - 1.0

    return _analog_backtest_result(df, "طلای جهانی (XAUUSD, انس)", float(gold_usd.iloc[-1]),
                                    horizon, z_tol, min_samples, extra={})


# ----------------------------------------------------------------------------
# [M4 / M5] LONG-TERM LOG-TREND REGRESSION (generic — used for both USD and
# Gold18k). Unlike M1/M2's flat rolling MA, this fits a rising/falling curve
# through the whole price history, so a persistent structural trend (e.g.
# years of currency depreciation) is NOT mistaken for "overpriced, due for
# reversion" the way a level-MA comparison would.
# ----------------------------------------------------------------------------
def long_term_trend_signal(prices: pd.Series, label: str, horizon=FORWARD_HORIZON_DAYS,
                            z_tol=ANALOG_Z_TOLERANCE, min_samples=MIN_ANALOG_SAMPLES) -> dict:
    df = pd.DataFrame({"price": prices})
    t = (df.index - df.index[0]).days.values.astype(float)
    y = np.log(df["price"].values.astype(float))
    coeffs = np.polyfit(t, y, 2)
    trend_log = np.poly1d(coeffs)(t)
    df["residual"] = y - trend_log

    exp_mean = df["residual"].expanding(min_periods=MIN_PERIODS_FOR_Z).mean().shift(1)
    exp_std = df["residual"].expanding(min_periods=MIN_PERIODS_FOR_Z).std().shift(1)
    df["z"] = (df["residual"] - exp_mean) / exp_std
    df["fwd_return"] = df["price"].shift(-horizon) / df["price"] - 1.0

    return _analog_backtest_result(df, label, float(prices.iloc[-1]),
                                    horizon, z_tol, min_samples, extra={})


# ----------------------------------------------------------------------------
# SHARED ANALOG-BACKTEST HELPER
# ----------------------------------------------------------------------------
def _analog_backtest_result(df, label, current_price, horizon, z_tol, min_samples, extra):
    valid = df.dropna(subset=["z"])
    current_z = float(valid["z"].iloc[-1])
    pct_rank = float((valid["z"] < current_z).mean() * 100)

    analog_pool = valid.iloc[:-horizon] if len(valid) > horizon else valid.iloc[0:0]
    analogs = analog_pool[(analog_pool["z"] - current_z).abs() <= z_tol]
    fwd = analogs["fwd_return"].dropna()

    if len(fwd) >= min_samples:
        mean_h_return = float(fwd.mean())
        win_rate = float((fwd > 0).mean() * 100)
        n = int(len(fwd))
        expected_annual_return = (1 + mean_h_return) ** (TRADING_DAYS_PER_YEAR / horizon) - 1
        confidence = "کافی"
    else:
        hist_daily_ret = df["price"].pct_change().dropna()
        expected_annual_return = float((1 + hist_daily_ret.mean()) ** TRADING_DAYS_PER_YEAR - 1) * 0.5
        mean_h_return = None
        win_rate = None
        n = int(len(fwd))
        confidence = "کم (نمونه تاریخی مشابه ناکافی)"

    result = {
        "label": label,
        "current_price": current_price,
        "current_z": current_z,
        "pct_rank": pct_rank,
        "n_analogs": n,
        "win_rate": win_rate,
        "mean_horizon_return": mean_h_return,
        "expected_annual_return": expected_annual_return,
        "confidence": confidence,
    }
    result.update(extra)
    return result


# ----------------------------------------------------------------------------
# RISK (historical, IRR-denominated)
# ----------------------------------------------------------------------------
def annualized_vol(prices: pd.Series) -> float:
    r = np.log(prices / prices.shift(1)).dropna()
    return float(r.std() * np.sqrt(TRADING_DAYS_PER_YEAR))


def correlation(prices_a: pd.Series, prices_b: pd.Series) -> float:
    ra = np.log(prices_a / prices_a.shift(1)).dropna()
    rb = np.log(prices_b / prices_b.shift(1)).dropna()
    aligned = pd.concat({"a": ra, "b": rb}, axis=1).dropna()
    return float(aligned["a"].corr(aligned["b"]))


# ----------------------------------------------------------------------------
# GRID SEARCH: BEST PORTFOLIO BY RISK RATIOS
# (forward ensemble expected return as numerator, REALIZED historical daily
#  series of that exact weight combo as the risk denominator)
# ----------------------------------------------------------------------------
def grid_search_best_portfolio(gold_daily_ret: pd.Series, usd_daily_ret: pd.Series,
                                gold_expected: float, usd_expected: float, rf: float):
    aligned = pd.concat({"gold": gold_daily_ret, "usd": usd_daily_ret}, axis=1).dropna()
    rf_daily = (1 + rf) ** (1 / TRADING_DAYS_PER_YEAR) - 1

    weights_range = np.round(np.arange(0.0, 1.0 + 1e-9, GRID_STEP), 2)
    candidates = []

    for w_gold, w_usd in itertools.product(weights_range, weights_range):
        w_fi = round(1 - w_gold - w_usd, 2)
        if w_fi < MIN_FIXED_INCOME_WEIGHT - 1e-9:
            continue
        if w_gold > MAX_SINGLE_RISKY_WEIGHT + 1e-9 or w_usd > MAX_SINGLE_RISKY_WEIGHT + 1e-9:
            continue
        if w_fi < 0:
            continue

        port_ret_fwd = w_gold * gold_expected + w_usd * usd_expected + w_fi * rf
        daily_series = aligned["gold"] * w_gold + aligned["usd"] * w_usd + rf_daily * w_fi

        ann_vol = float(daily_series.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
        downside = daily_series[daily_series < rf_daily] - rf_daily
        downside_dev = float(np.sqrt((downside ** 2).mean()) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(downside) else np.nan
        curve = (1 + daily_series).cumprod()
        mdd = float((curve / curve.cummax() - 1).min())

        sharpe = (port_ret_fwd - rf) / ann_vol if ann_vol > 0 else np.nan
        sortino = (port_ret_fwd - rf) / downside_dev if downside_dev and downside_dev > 0 else np.nan
        calmar = port_ret_fwd / abs(mdd) if mdd != 0 else np.nan

        candidates.append({
            "w_gold": w_gold, "w_usd": w_usd, "w_fi": w_fi,
            "expected_return": port_ret_fwd, "ann_vol": ann_vol,
            "sharpe": sharpe, "sortino": sortino, "calmar": calmar, "mdd": mdd,
        })

    cand_df = pd.DataFrame(candidates).dropna(subset=["sharpe", "sortino", "calmar"])
    if cand_df.empty:
        raise RuntimeError("هیچ ترکیب وزنی معتبری در محدودیت‌های تعریف‌شده پیدا نشد")

    for col in ["sharpe", "sortino", "calmar"]:
        lo, hi = cand_df[col].min(), cand_df[col].max()
        cand_df[f"{col}_norm"] = (cand_df[col] - lo) / (hi - lo) if hi > lo else 0.5

    cand_df["score"] = cand_df[["sharpe_norm", "sortino_norm", "calmar_norm"]].mean(axis=1)
    best = cand_df.sort_values("score", ascending=False).iloc[0]
    return best, cand_df


# ----------------------------------------------------------------------------
# SHORT-TERM EXPECTED RETURN OF FINAL PORTFOLIO
# ----------------------------------------------------------------------------
def short_term_expected_return(annual_return: float, annual_vol: float, horizon_days: int):
    h_return = (1 + annual_return) ** (horizon_days / TRADING_DAYS_PER_YEAR) - 1
    h_vol = annual_vol * np.sqrt(horizon_days / TRADING_DAYS_PER_YEAR)
    lo80, hi80 = h_return - 1.28 * h_vol, h_return + 1.28 * h_vol
    return {"horizon_days": horizon_days, "expected": h_return, "lo80": lo80, "hi80": hi80}


# ----------------------------------------------------------------------------
# REPORT
# ----------------------------------------------------------------------------
def fmt_pct(x):
    return f"{x*100:+.1f}%" if x is not None else "نامشخص"


def confidence_line(fv):
    if fv["confidence"] == "کافی":
        return f"مبتنی بر {fv['n_analogs']} روز تاریخی مشابه، win-rate {fv['win_rate']:.0f}٪"
    return "⚠️ نمونه تاریخی مشابه کم — اطمینان پایین‌تر"


def build_report(gold18_fv, usd_fv, gold_ounce, usd_trend, gold18_trend,
                  gold_expected, usd_expected, gold_consensus, usd_consensus,
                  vol_gold, vol_usd, corr_gu, best, short_term):
    today_str = TODAY.strftime("%Y-%m-%d")
    w_gold, w_usd, w_fi = best["w_gold"], best["w_usd"], best["w_fi"]

    lines = []
    lines.append("💼 <b>SAINVEST_ | پیشنهاد تخصیص پرتفوی روزانه (چند-مدلی)</b>")
    lines.append(f"🗓 {today_str}")
    lines.append("")
    lines.append("<b>🎯 پیشنهاد نهایی:</b>")
    lines.append(f"🥇 طلای ۱۸ عیار: <b>{w_gold*100:.0f}٪</b>")
    lines.append(f"💵 دلار: <b>{w_usd*100:.0f}٪</b>")
    lines.append(f"🏦 صندوق درآمد ثابت (۴۰٪ سالانه): <b>{w_fi*100:.0f}٪</b>")
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append("<b>📊 مدل‌های ورودی</b>")
    lines.append("")
    lines.append(f"[M1] 🥇 طلای ۱۸ عیار — فاصله از میانگین {TREND_WINDOW}روزه (تومانی)")
    lines.append(f"Z-score: {gold18_fv['current_z']:+.2f} | رتبه صدکی: {gold18_fv['pct_rank']:.0f}٪ | بازده انتظاری سالانه: {fmt_pct(gold18_fv['expected_annual_return'])}")
    lines.append(confidence_line(gold18_fv))
    lines.append("")
    lines.append(f"[M2] 💵 دلار — فاصله از میانگین {TREND_WINDOW}روزه (تومانی)")
    lines.append(f"Z-score: {usd_fv['current_z']:+.2f} | رتبه صدکی: {usd_fv['pct_rank']:.0f}٪ | بازده انتظاری سالانه: {fmt_pct(usd_fv['expected_annual_return'])}")
    lines.append(confidence_line(usd_fv))
    lines.append("")
    lines.append(f"[M3] 🌍 طلای جهانی (XAUUSD) — ترکیب Z-score شش میانگین متحرک (SMA20/50/100/200, EMA20/50)")
    lines.append(f"Z-score ترکیبی: {gold_ounce['current_z']:+.2f} | رتبه صدکی: {gold_ounce['pct_rank']:.0f}٪ | بازده انتظاری سالانه (دلاری): {fmt_pct(gold_ounce['expected_annual_return'])}")
    lines.append(confidence_line(gold_ounce))
    lines.append("")
    lines.append(f"[M4] 💵 دلار — رگرسیون روند بلندمدت لگاریتمی (درجه ۲)")
    lines.append(f"Z-score: {usd_trend['current_z']:+.2f} | رتبه صدکی: {usd_trend['pct_rank']:.0f}٪ | بازده انتظاری سالانه: {fmt_pct(usd_trend['expected_annual_return'])}")
    lines.append(confidence_line(usd_trend))
    lines.append("")
    lines.append(f"[M5] 🥇 طلای ۱۸ عیار — رگرسیون روند بلندمدت لگاریتمی (درجه ۲)")
    lines.append(f"Z-score: {gold18_trend['current_z']:+.2f} | رتبه صدکی: {gold18_trend['pct_rank']:.0f}٪ | بازده انتظاری سالانه: {fmt_pct(gold18_trend['expected_annual_return'])}")
    lines.append(confidence_line(gold18_trend))
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append("<b>🧮 بازده انتظاری ترکیبی (Ensemble)</b>")
    lines.append(f"🥇 طلای ۱۸ عیار: {fmt_pct(gold_expected)}  (میانگین M1، M5، M3+M2، M3+M4)")
    lines.append(f"   توافق مدل‌ها: {gold_consensus}")
    lines.append(f"💵 دلار: {fmt_pct(usd_expected)}  (میانگین M2، M4)")
    lines.append(f"   توافق مدل‌ها: {usd_consensus}")
    lines.append(f"🔗 همبستگی طلا-دلار (تومانی): {corr_gu:+.2f}")
    lines.append(f"📈 نوسان سالانه تاریخی — طلا: {vol_gold*100:.1f}٪ | دلار: {vol_usd*100:.1f}٪")
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append("<b>⚖️ انتخاب پرتفوی (بهترین امتیاز ترکیبی Sharpe/Sortino/Calmar)</b>")
    lines.append(f"Sharpe: {best['sharpe']:.2f} | Sortino: {best['sortino']:.2f} | Calmar: {best['calmar']:.2f}")
    lines.append(f"نوسان سالانه پرتفوی: {best['ann_vol']*100:.1f}٪ | حداکثر افت تاریخی این ترکیب: {best['mdd']*100:.1f}٪")
    lines.append(f"(محدودیت‌های سیاست محصول: حداقل {MIN_FIXED_INCOME_WEIGHT*100:.0f}٪ همیشه در صندوق ثابت، حداکثر {MAX_SINGLE_RISKY_WEIGHT*100:.0f}٪ در هر دارایی ریسکی)")
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append("<b>⏱ بازده انتظاری کوتاه‌مدت پرتفوی پیشنهادی</b>")
    for st in short_term:
        lines.append(
            f"افق {st['horizon_days']} روزه: انتظار {fmt_pct(st['expected'])} "
            f"(بازه ۸۰٪ اطمینان: {fmt_pct(st['lo80'])} تا {fmt_pct(st['hi80'])})"
        )
    lines.append("")
    lines.append(
        "⚠️ <i>این پیشنهاد ترکیب چند مدل آماری/احتمالاتی است، نه تضمین بازده. بازارهای دلار و طلای "
        "ایران در معرض شوک‌های برون‌زای سیاسی/تحریمی هستند که هیچ مدل تاریخی آن‌ها را پیش‌بینی "
        "نمی‌کند. سرمایه‌گذاری بر اساس این گزارش با مسئولیت خود شخص است.</i>"
    )
    return "\n".join(lines)


def consensus_string(components: list, names: list) -> str:
    bulls = sum(1 for c in components if c > 0)
    bears = sum(1 for c in components if c < 0)
    n = len(components)
    return f"{bulls}/{n} مدل مثبت، {bears}/{n} مدل منفی ({', '.join(names)})"


# ----------------------------------------------------------------------------
# TELEGRAM
# ----------------------------------------------------------------------------
def send_telegram_message(text: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    for i in range(0, len(text), 4000):
        r = requests.post(url, data={
            "chat_id": CHAT_ID,
            "text": text[i:i + 4000],
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }, timeout=30)
        if r.status_code != 200:
            print("Telegram API error:", r.text)
        r.raise_for_status()


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    print("Fetching Navasan history (USD, Gold18k)...")
    usd_prices = fetch_navasan_history(NAVASAN_USD_ITEM)
    gold18_prices = fetch_navasan_history(NAVASAN_GOLD18_ITEM)

    print("Fetching global gold ounce history (yfinance GC=F)...")
    gold_usd_prices = fetch_yf_gold_history()

    print("Running [M1] Gold18k local fair-value model...")
    gold18_fv = fair_value_analysis(gold18_prices, "طلای ۱۸ عیار (محلی)")

    print("Running [M2] USD local fair-value model...")
    usd_fv = fair_value_analysis(usd_prices, "دلار (محلی)")

    print("Running [M3] Global gold ounce multi-MA ensemble...")
    gold_ounce = gold_ounce_ensemble_signal(gold_usd_prices)

    print("Running [M4] USD long-term log-trend regression...")
    usd_trend = long_term_trend_signal(usd_prices, "روند بلندمدت دلار (رگرسیون لگاریتمی)")

    print("Running [M5] Gold18k long-term log-trend regression...")
    gold18_trend = long_term_trend_signal(gold18_prices, "روند بلندمدت طلای ۱۸ عیار (رگرسیون لگاریتمی)")

    gold_candidates = [
        gold18_fv["expected_annual_return"],
        gold18_trend["expected_annual_return"],
        gold_ounce["expected_annual_return"] + usd_fv["expected_annual_return"],
        gold_ounce["expected_annual_return"] + usd_trend["expected_annual_return"],
    ]
    usd_candidates = [usd_fv["expected_annual_return"], usd_trend["expected_annual_return"]]

    gold_expected = float(np.mean(gold_candidates))
    usd_expected = float(np.mean(usd_candidates))

    gold_consensus = consensus_string(gold_candidates, ["M1", "M5", "M3+M2", "M3+M4"])
    usd_consensus = consensus_string(usd_candidates, ["M2", "M4"])

    vol_gold = annualized_vol(gold18_prices)
    vol_usd = annualized_vol(usd_prices)
    corr_gu = correlation(gold18_prices, usd_prices)

    gold18_daily_ret = np.log(gold18_prices / gold18_prices.shift(1)).dropna()
    usd_daily_ret = np.log(usd_prices / usd_prices.shift(1)).dropna()

    print("Running grid search for best risk-ratio portfolio...")
    rf = FIXED_INCOME_ANNUAL_RETURN
    best, _all_candidates = grid_search_best_portfolio(
        gold18_daily_ret, usd_daily_ret, gold_expected, usd_expected, rf
    )

    port_expected_return = float(best["expected_return"])
    port_ann_vol = float(best["ann_vol"])
    short_term = [short_term_expected_return(port_expected_return, port_ann_vol, h)
                  for h in SHORT_TERM_HORIZONS]

    report = build_report(
        gold18_fv, usd_fv, gold_ounce, usd_trend, gold18_trend,
        gold_expected, usd_expected, gold_consensus, usd_consensus,
        vol_gold, vol_usd, corr_gu, best, short_term,
    )
    print(report)
    send_telegram_message(report)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise
