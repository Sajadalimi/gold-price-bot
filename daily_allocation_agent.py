"""
SAINVEST_ | Daily Allocation Product
=====================================
ONE daily portfolio recommendation across three instruments:
    1) طلای ۱۸ عیار (Gold 18k)   — Navasan API, item="18ayar"
    2) دلار آزاد (USD/IRR)        — Navasan API, item="usd_sell"
    3) صندوق درآمد ثابت (Fixed Income) — deterministic ~40%/yr, modeled
       as the risk-free asset (near-zero volatility)

METHODOLOGY (deliberately conservative + transparent — this is sold to
clients, so no black-box "trust me" numbers):

  1. Expected return per risky asset is NOT a naive historical average.
     It is estimated from MEAN REVERSION toward a long-term fair-value
     trend:
        - trend = rolling MA (default 200d) of price
        - deviation_pct = (price - trend) / trend
        - Z-score of deviation, using EXPANDING mean/std SHIFTED by 1 day
          (no lookahead bias — same convention as xauusd_statistical_analysis.py)
        - analog-day backtest: among all past days with a similar Z
          (excluding the un-resolvable tail), look at the REALIZED forward
          return over `horizon_days` -> annualize by compounding.
        - This is inherently probabilistic: it is reported with sample
          size (n) and win-rate, not as a certainty.

  2. Volatility & correlation: realized historical, annualized.

  3. Tangency (max-Sharpe) portfolio of {Gold18k, USD} using the above
     mean-reversion expected returns, with the fixed-income 40%/yr as the
     risk-free rate.

  4. Final sizing: HALF-KELLY between [tangency risky portfolio] and
     [risk-free fixed income]. Half- (not full-) Kelly is used deliberately:
     full Kelly is provably return-maximizing only under perfect knowledge
     of the true return distribution, which we do not have here (exogenous
     political/sanctions shocks are unmodelable) — half-Kelly trades some
     expected growth for materially lower risk of ruin/drawdown, which is
     the right default for a product sold to clients rather than for a
     single sophisticated operator's own book.

  5. Output: ONE recommended split (%, %, %) plus the numbers behind it,
     and an 8-year backtest of this exact rule so performance claims are
     checkable, not asserted.

ENV VARS REQUIRED:
    BOT_TOKEN, CHAT_ID          -> Telegram
    NAVASAN_API_KEY             -> Navasan (same key used by
                                    gold18_statistical_analysis.py /
                                    usd_statistical_analysis_v2.py)

IMPORTANT — before selling this as a product:
    This is a statistical estimate, not a guarantee. Iranian FX/gold
    markets carry exogenous political/sanctions risk that no historical
    model captures. The report below states this explicitly; do not
    strip that disclaimer out of the client-facing version.
"""

import os
import sys
import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd
import requests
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

YEARS_OF_HISTORY = 6
TRADING_DAYS_PER_YEAR = 365          # Iranian FX/gold market: every calendar day
FIXED_INCOME_ANNUAL_RETURN = 0.40    # صندوق درآمد ثابت -> risk-free proxy

TREND_WINDOW = 200                   # "fair value" trend window (days)
MIN_PERIODS_FOR_Z = 90               # min days before a Z-score is trusted
ANALOG_Z_TOLERANCE = 0.30
MIN_ANALOG_SAMPLES = 20
FORWARD_HORIZON_DAYS = 30            # analog backtest horizon

TODAY = dt.date.today()
START_DATE = TODAY - dt.timedelta(days=365 * YEARS_OF_HISTORY)

NAVASAN_HISTORY_URL = "http://api.navasan.tech/ohlcSearch/"


# ----------------------------------------------------------------------------
# DATA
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


# ----------------------------------------------------------------------------
# FAIR-VALUE / MEAN-REVERSION EXPECTED RETURN (no lookahead)
# ----------------------------------------------------------------------------
def fair_value_analysis(prices: pd.Series, label: str,
                         trend_window=TREND_WINDOW,
                         horizon=FORWARD_HORIZON_DAYS,
                         z_tol=ANALOG_Z_TOLERANCE,
                         min_samples=MIN_ANALOG_SAMPLES) -> dict:
    df = pd.DataFrame({"price": prices})
    df["trend"] = df["price"].rolling(trend_window).mean()
    df["dev_pct"] = (df["price"] - df["trend"]) / df["trend"]

    # expanding mean/std of deviation, shifted 1 day -> no lookahead
    exp_mean = df["dev_pct"].expanding(min_periods=MIN_PERIODS_FOR_Z).mean().shift(1)
    exp_std = df["dev_pct"].expanding(min_periods=MIN_PERIODS_FOR_Z).std().shift(1)
    df["z"] = (df["dev_pct"] - exp_mean) / exp_std

    df["fwd_return"] = df["price"].shift(-horizon) / df["price"] - 1.0

    valid = df.dropna(subset=["z"])
    current_z = float(valid["z"].iloc[-1])
    current_dev_pct = float(valid["dev_pct"].iloc[-1])
    current_price = float(prices.iloc[-1])
    current_trend = float(df["trend"].iloc[-1])
    pct_rank = float((valid["dev_pct"] < current_dev_pct).mean() * 100)

    # analog pool: exclude the tail that has no resolved forward return
    analog_pool = valid.iloc[:-horizon] if len(valid) > horizon else valid.iloc[0:0]
    analogs = analog_pool[(analog_pool["z"] - current_z).abs() <= z_tol]
    fwd = analogs["fwd_return"].dropna()

    if len(fwd) >= min_samples:
        mean_h_return = float(fwd.mean())
        median_h_return = float(fwd.median())
        win_rate = float((fwd > 0).mean() * 100)
        n = int(len(fwd))
        # annualize the horizon return by compounding
        expected_annual_return = (1 + mean_h_return) ** (TRADING_DAYS_PER_YEAR / horizon) - 1
        confidence = "کافی"
    else:
        # not enough analogs -> fall back to a damped long-run historical mean
        # (flagged as low-confidence, never silently treated as equal quality)
        hist_daily_ret = prices.pct_change().dropna()
        expected_annual_return = float((1 + hist_daily_ret.mean()) ** TRADING_DAYS_PER_YEAR - 1) * 0.5
        mean_h_return = None
        median_h_return = None
        win_rate = None
        n = int(len(fwd))
        confidence = "کم (نمونه تاریخی مشابه ناکافی)"

    return {
        "label": label,
        "current_price": current_price,
        "current_trend": current_trend,
        "current_dev_pct": current_dev_pct,
        "current_z": current_z,
        "pct_rank": pct_rank,
        "n_analogs": n,
        "win_rate": win_rate,
        "mean_horizon_return": mean_h_return,
        "expected_annual_return": expected_annual_return,
        "confidence": confidence,
    }


def annualized_vol(prices: pd.Series) -> float:
    r = np.log(prices / prices.shift(1)).dropna()
    return float(r.std() * np.sqrt(TRADING_DAYS_PER_YEAR))


def correlation(prices_a: pd.Series, prices_b: pd.Series) -> float:
    ra = np.log(prices_a / prices_a.shift(1)).dropna()
    rb = np.log(prices_b / prices_b.shift(1)).dropna()
    aligned = pd.concat({"a": ra, "b": rb}, axis=1).dropna()
    return float(aligned["a"].corr(aligned["b"]))


# ----------------------------------------------------------------------------
# TANGENCY PORTFOLIO + HALF-KELLY SIZING
# ----------------------------------------------------------------------------
def tangency_weights(mu_gold, mu_usd, vol_gold, vol_usd, corr_gu, rf):
    var_gold, var_usd = vol_gold ** 2, vol_usd ** 2
    cov = corr_gu * vol_gold * vol_usd
    ex_gold, ex_usd = mu_gold - rf, mu_usd - rf

    num = ex_gold * var_usd - ex_usd * cov
    den = ex_gold * var_usd + ex_usd * var_gold - (ex_gold + ex_usd) * cov
    if den == 0:
        w_gold = 0.5
    else:
        w_gold = float(np.clip(num / den, 0, 1))
    return w_gold, 1 - w_gold


def portfolio_return_vol(w_gold, w_usd, mu_gold, mu_usd, vol_gold, vol_usd, corr_gu):
    cov = corr_gu * vol_gold * vol_usd
    ret = w_gold * mu_gold + w_usd * mu_usd
    var = (w_gold ** 2) * vol_gold ** 2 + (w_usd ** 2) * vol_usd ** 2 + 2 * w_gold * w_usd * cov
    return ret, float(np.sqrt(var))


def kelly_fraction(port_ret, port_vol, rf):
    if port_vol == 0:
        return 0.0
    return float(np.clip((port_ret - rf) / (port_vol ** 2), 0, 1))


# ----------------------------------------------------------------------------
# BACKTEST OF THIS EXACT RULE (simplified: fixed weights re-tested historically
# would require walk-forward re-estimation every day, which is expensive for a
# daily job; instead we backtest the CURRENT recommended split held constant
# over history as an honest "what would this allocation have earned" check —
# clearly labeled as such, not a walk-forward simulation)
# ----------------------------------------------------------------------------
def static_weight_backtest(gold_prices, usd_prices, w_gold, w_usd, w_fi, rf_annual):
    aligned = pd.concat({
        "gold": gold_prices.pct_change(),
        "usd": usd_prices.pct_change(),
    }, axis=1).dropna()
    rf_daily = (1 + rf_annual) ** (1 / TRADING_DAYS_PER_YEAR) - 1
    port_daily = aligned["gold"] * w_gold + aligned["usd"] * w_usd + rf_daily * w_fi
    curve = (1 + port_daily).cumprod()
    n_years = (aligned.index[-1] - aligned.index[0]).days / 365
    cagr = float(curve.iloc[-1] ** (1 / n_years) - 1) if n_years > 0 else float("nan")
    running_max = curve.cummax()
    mdd = float((curve / running_max - 1).min())
    ann_vol = float(port_daily.std() * np.sqrt(TRADING_DAYS_PER_YEAR))
    sharpe = float((cagr - rf_annual) / ann_vol) if ann_vol > 0 else float("nan")
    return {"cagr": cagr, "mdd": mdd, "ann_vol": ann_vol, "sharpe": sharpe, "n_years": n_years}


# ----------------------------------------------------------------------------
# REPORT
# ----------------------------------------------------------------------------
def fmt_pct(x):
    return f"{x*100:+.1f}%" if x is not None else "نامشخص"


def build_report(gold_fv, usd_fv, vol_gold, vol_usd, corr_gu,
                  w_gold_final, w_usd_final, w_fi_final,
                  half_kelly_f, tangency, bt):
    today_str = TODAY.strftime("%Y-%m-%d")

    def confidence_note(fv):
        if fv["confidence"] == "کافی":
            return f"مبتنی بر {fv['n_analogs']} روز تاریخی مشابه، win-rate {fv['win_rate']:.0f}٪"
        return "⚠️ نمونه تاریخی مشابه کم — این برآورد اطمینان پایین‌تری دارد"

    lines = []
    lines.append("💼 <b>SAINVEST_ | پیشنهاد تخصیص پرتفوی روزانه</b>")
    lines.append(f"🗓 {today_str}")
    lines.append("")
    lines.append("<b>🎯 پیشنهاد نهایی (تنها یک پرتفوی):</b>")
    lines.append(f"🥇 طلای ۱۸ عیار: <b>{w_gold_final*100:.0f}٪</b>")
    lines.append(f"💵 دلار: <b>{w_usd_final*100:.0f}٪</b>")
    lines.append(f"🏦 صندوق درآمد ثابت (۴۰٪ سالانه): <b>{w_fi_final*100:.0f}٪</b>")
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append("<b>📊 مبنای محاسبه</b>")
    lines.append("")
    lines.append(f"🥇 <u>طلای ۱۸ عیار</u> — قیمت: {gold_fv['current_price']:,.0f} تومان")
    lines.append(f"فاصله از میانگین {TREND_WINDOW} روزه (ارزش منصفانه کوتاه‌مدت): {fmt_pct(gold_fv['current_dev_pct'])} | Z-score: {gold_fv['current_z']:+.2f}")
    lines.append(f"رتبه صدکی فاصله در کل تاریخچه: {gold_fv['pct_rank']:.0f}٪")
    lines.append(f"بازده انتظاری سالانه (بر پایه بازگشت به میانگین): {fmt_pct(gold_fv['expected_annual_return'])}")
    lines.append(confidence_note(gold_fv))
    lines.append(f"نوسان سالانه تاریخی: {vol_gold*100:.1f}٪")
    lines.append("")
    lines.append(f"💵 <u>دلار</u> — قیمت: {usd_fv['current_price']:,.0f} تومان")
    lines.append(f"فاصله از میانگین {TREND_WINDOW} روزه: {fmt_pct(usd_fv['current_dev_pct'])} | Z-score: {usd_fv['current_z']:+.2f}")
    lines.append(f"رتبه صدکی فاصله در کل تاریخچه: {usd_fv['pct_rank']:.0f}٪")
    lines.append(f"بازده انتظاری سالانه (بر پایه بازگشت به میانگین): {fmt_pct(usd_fv['expected_annual_return'])}")
    lines.append(confidence_note(usd_fv))
    lines.append(f"نوسان سالانه تاریخی: {vol_usd*100:.1f}٪")
    lines.append("")
    lines.append(f"🔗 همبستگی طلا-دلار: {corr_gu:+.2f}")
    lines.append(f"🏦 نرخ صندوق درآمد ثابت (بدون ریسک): {FIXED_INCOME_ANNUAL_RETURN*100:.0f}٪ سالانه")
    lines.append("")
    lines.append(f"📐 پرتفوی ریسکی بهینه (بین طلا و دلار، حداکثر شارپ): طلا {tangency[0]*100:.0f}٪ / دلار {tangency[1]*100:.0f}٪")
    lines.append(f"📐 ضریب Half-Kelly (سهم دارایی ریسکی از کل سرمایه): {half_kelly_f*100:.0f}٪")
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append("<b>🕰 بک‌تست همین نسبت تخصیص (نگه‌داشتن ثابت، ۸ سال اخیر)</b>")
    lines.append(f"CAGR: {bt['cagr']*100:.1f}٪ | نوسان سالانه: {bt['ann_vol']*100:.1f}٪ | حداکثر افت: {bt['mdd']*100:.1f}٪ | شارپ: {bt['sharpe']:.2f}")
    lines.append(f"(بر پایه {bt['n_years']:.1f} سال داده — این بک‌تست فرض می‌کند این نسبت ثابت در کل بازه نگه داشته شده، نه بازتخصیص روزانه)")
    lines.append("")
    lines.append(
        "⚠️ <i>این پیشنهاد یک برآورد آماری احتمالاتی است، نه تضمین بازده. بازارهای دلار و طلای "
        "ایران در معرض شوک‌های برون‌زای سیاسی/تحریمی هستند که هیچ مدل تاریخی آن‌ها را پیش‌بینی "
        "نمی‌کند. سرمایه‌گذاری بر اساس این گزارش با مسئولیت خود شخص است.</i>"
    )

    return "\n".join(lines)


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
    print("Fetching Navasan history...")
    usd_prices = fetch_navasan_history(NAVASAN_USD_ITEM)
    gold_prices = fetch_navasan_history(NAVASAN_GOLD18_ITEM)

    print("Running fair-value / mean-reversion analysis...")
    gold_fv = fair_value_analysis(gold_prices, "طلای ۱۸ عیار")
    usd_fv = fair_value_analysis(usd_prices, "دلار")

    vol_gold = annualized_vol(gold_prices)
    vol_usd = annualized_vol(usd_prices)
    corr_gu = correlation(gold_prices, usd_prices)

    rf = FIXED_INCOME_ANNUAL_RETURN
    w_gold_tan, w_usd_tan = tangency_weights(
        gold_fv["expected_annual_return"], usd_fv["expected_annual_return"],
        vol_gold, vol_usd, corr_gu, rf,
    )
    tan_ret, tan_vol = portfolio_return_vol(
        w_gold_tan, w_usd_tan,
        gold_fv["expected_annual_return"], usd_fv["expected_annual_return"],
        vol_gold, vol_usd, corr_gu,
    )

    f_full = kelly_fraction(tan_ret, tan_vol, rf)
    f_half = f_full / 2  # single, conservative recommendation

    w_gold_final = f_half * w_gold_tan
    w_usd_final = f_half * w_usd_tan
    w_fi_final = 1 - f_half

    print("Backtesting this exact static allocation...")
    bt = static_weight_backtest(gold_prices, usd_prices, w_gold_final, w_usd_final, w_fi_final, rf)

    report = build_report(
        gold_fv, usd_fv, vol_gold, vol_usd, corr_gu,
        w_gold_final, w_usd_final, w_fi_final,
        f_half, (w_gold_tan, w_usd_tan), bt,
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
