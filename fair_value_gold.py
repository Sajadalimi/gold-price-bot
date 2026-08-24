"""
SAINVEST_ | Gold Fair Value & Statistical Valuation Agent (yfinance edition)
==============================================================================
Daily multivariate fair-value model for gold (COMEX futures, GC=F), using a
comprehensive set of the major macro/market drivers institutional gold
fair-value dashboards (Reuters/Refinitiv-style) typically use, with
probabilistic (analog-day) forward-return analysis and a Persian HTML report
delivered via Telegram.

Data source
-----------
100% yfinance — no API key required, full multi-year history in one call
(this removes the need to accumulate our own price-history CSV day by day,
unlike the earlier Navasan-based version).

Predictor variables (the "major" gold drivers)
------------------------------------------------
1. nominal_yield   -> ^TNX   (US 10Y Treasury nominal yield)
2. short_yield     -> ^IRX   (US 13-week T-bill, Fed policy stance proxy)
3. real_yield_proxy-> TIP    (iShares TIPS Bond ETF price; inversely tracks
                               real yields -> higher TIP price = lower real
                               yield = typically bullish gold)
4. breakeven_proxy -> TIP/IEF ratio (proxy for market inflation expectations:
                               TIPS vs nominal Treasuries relative pricing)
5. dxy             -> DX-Y.NYB (US Dollar Index, fallback DX=F)
6. vix             -> ^VIX   (risk aversion / safe-haven demand)
7. sp500           -> ^GSPC  (opportunity cost / risk appetite)
8. oil             -> CL=F   (WTI crude, inflation & macro-risk proxy)
9. silver          -> SI=F   (correlated precious metal, cross-asset signal)
10. copper          -> HG=F   ("Dr. Copper" growth/inflation gauge)
11. btc             -> BTC-USD (modern alternative store-of-value / competing
                               flow for speculative "hard asset" demand)

Target: gold -> GC=F (COMEX gold futures, continuous front month; fallback
XAUUSD=X spot if futures data is unavailable).

Model
-----
Rolling out-of-sample multivariate OLS (252-trading-day / ~1y window,
refit daily, no lookahead) exactly as before, just with the expanded
predictor set above. Because 11 correlated macro/market variables invite
multicollinearity, the FINAL day's fit additionally reports:
  - Variance Inflation Factors (VIF) per variable
  - A Ridge-regression cross-check (regularized fit) of fair value, so any
    material gap between the OLS and Ridge fair-value estimates flags
    coefficient instability from collinearity.
  - Standardized coefficients (z-scored predictors) to rank driver
    importance on a comparable scale.

Everything else (ADF stationarity test on residuals, OU half-life of mean
reversion, no-lookahead analog-day probabilistic backtest) is unchanged in
methodology from the previous version.
"""

import os
import sys
import math
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

LOOKBACK_YEARS = 8          # yfinance gives full history in one call now,
                             # so we can pull a long, statistically rich series
ROLLING_WINDOW = 252        # ~1 trading year, daily model refit
FORWARD_HORIZONS = [5, 10, 20, 60]

TZ_TEHRAN = timezone(timedelta(hours=3, minutes=30))  # no DST since 1401

TICKERS_WITH_FALLBACK = {
    "gold": ["GC=F", "XAUUSD=X"],
    "dxy": ["DX-Y.NYB", "DX=F"],
    "us10y": ["^TNX"],
    "us13w": ["^IRX"],
    "tip": ["TIP"],
    "ief": ["IEF"],
    "vix": ["^VIX"],
    "sp500": ["^GSPC"],
    "oil": ["CL=F"],
    "silver": ["SI=F"],
    "copper": ["HG=F"],
    "btc": ["BTC-USD"],
}

PREDICTOR_LABELS_FA = {
    "nominal_yield": "بازده اسمی ۱۰ساله آمریکا",
    "short_yield": "بازده ۳ماهه (سیاست پولی فدرال‌رزرو)",
    "real_yield_proxy": "بازده واقعی (پروکسی TIP)",
    "breakeven_proxy": "انتظارات تورمی (پروکسی TIP/IEF)",
    "dxy": "شاخص دلار (DXY)",
    "vix": "شاخص ترس بازار (VIX)",
    "sp500": "شاخص S&P 500 (هزینه فرصت)",
    "oil": "نفت خام WTI",
    "silver": "نقره",
    "copper": "مس",
    "btc": "بیت‌کوین",
}


# --------------------------------------------------------------------------
# Data fetch
# --------------------------------------------------------------------------
def _fetch_close_with_fallback(name: str, candidates: list, start: str, end: str) -> pd.Series:
    for ticker in candidates:
        try:
            data = yf.download(ticker, start=start, end=end, interval="1d",
                                auto_adjust=True, progress=False)
            if data is None or data.empty:
                continue
            # yfinance can return MultiIndex columns even for a single ticker
            if isinstance(data.columns, pd.MultiIndex):
                data.columns = data.columns.get_level_values(0)
            close = data["Close"].dropna()
            if len(close) > 50:
                close.name = name
                print(f"  {name}: using {ticker} ({len(close)} rows)")
                return close
        except Exception as e:
            print(f"  {name}: {ticker} failed ({e})")
            continue
    raise RuntimeError(f"Could not fetch data for '{name}' from any candidate ticker: {candidates}")


def fetch_all_data() -> pd.DataFrame:
    end = datetime.utcnow()
    start = end - timedelta(days=int(365.25 * LOOKBACK_YEARS))
    start_str, end_str = start.strftime("%Y-%m-%d"), end.strftime("%Y-%m-%d")

    print("Fetching data from yfinance...")
    series = {}
    for name, candidates in TICKERS_WITH_FALLBACK.items():
        series[name] = _fetch_close_with_fallback(name, candidates, start_str, end_str)

    df = pd.DataFrame(series)
    df = df.sort_index()

    # Master calendar = gold's own trading days (COMEX trades ~every weekday).
    # Forward-fill other series (bond/FX/crypto calendars differ slightly)
    # onto that calendar, then drop any remaining leading NaNs (e.g. before
    # an ETF's inception date).
    df = df.ffill()
    df = df.loc[df["gold"].notna()]
    df = df.dropna()
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    feat = pd.DataFrame(index=df.index)
    feat["gold"] = df["gold"]
    feat["nominal_yield"] = df["us10y"] / 10.0   # ^TNX is quoted x10
    feat["short_yield"] = df["us13w"] / 10.0     # ^IRX is quoted x10
    feat["real_yield_proxy"] = df["tip"]
    feat["breakeven_proxy"] = df["tip"] / df["ief"]
    feat["dxy"] = df["dxy"]
    feat["vix"] = df["vix"]
    feat["sp500"] = df["sp500"]
    feat["oil"] = df["oil"]
    feat["silver"] = df["silver"]
    feat["copper"] = df["copper"]
    feat["btc"] = df["btc"]
    return feat.dropna()


PREDICTORS = ["nominal_yield", "short_yield", "real_yield_proxy", "breakeven_proxy",
              "dxy", "vix", "sp500", "oil", "silver", "copper", "btc"]


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def rolling_fair_value(df: pd.DataFrame, window: int):
    """Daily-refit, fully out-of-sample rolling OLS. Same no-lookahead logic
    as before, just with the expanded predictor set."""
    n = len(df)
    fair_values = pd.Series(index=df.index, dtype=float)
    residuals = pd.Series(index=df.index, dtype=float)
    z_scores = pd.Series(index=df.index, dtype=float)
    final_model = None

    for t in range(window, n):
        train = df.iloc[t - window:t]
        X_train = sm.add_constant(train[PREDICTORS])
        y_train = train["gold"]
        model = sm.OLS(y_train, X_train).fit(cov_type="HAC", cov_kwds={"maxlags": 5})

        x_today = df.iloc[[t]][PREDICTORS]
        X_today = sm.add_constant(x_today, has_constant="add")
        pred = model.predict(X_today).iloc[0]

        actual = df["gold"].iloc[t]
        resid = actual - pred
        train_resid = model.resid
        z = (resid - train_resid.mean()) / train_resid.std(ddof=1)

        idx = df.index[t]
        fair_values[idx] = pred
        residuals[idx] = resid
        z_scores[idx] = z

        if t == n - 1:
            final_model = model

    result = pd.DataFrame({
        "fair_value": fair_values, "residual": residuals, "z_score": z_scores,
    }).dropna()
    return result, final_model


def standardized_driver_ranking(train_window: pd.DataFrame):
    """Standardized-coefficient regression on the final training window,
    purely for interpretable driver ranking (does not affect fair-value
    predictions above, which use raw units)."""
    X = train_window[PREDICTORS]
    y = train_window["gold"]
    Xz = (X - X.mean()) / X.std(ddof=1)
    yz = (y - y.mean()) / y.std(ddof=1)
    model = sm.OLS(yz, sm.add_constant(Xz)).fit()
    coefs = model.params.drop("const").abs().sort_values(ascending=False)
    return coefs


def compute_vif(train_window: pd.DataFrame) -> pd.Series:
    X = sm.add_constant(train_window[PREDICTORS])
    vifs = {}
    for i, col in enumerate(X.columns):
        if col == "const":
            continue
        vifs[col] = variance_inflation_factor(X.values, i)
    return pd.Series(vifs).sort_values(ascending=False)


def ridge_cross_check(train_window: pd.DataFrame, x_today: pd.DataFrame) -> float:
    scaler_X = StandardScaler().fit(train_window[PREDICTORS])
    scaler_y = StandardScaler().fit(train_window[["gold"]])
    Xs = scaler_X.transform(train_window[PREDICTORS])
    ys = scaler_y.transform(train_window[["gold"]]).ravel()
    ridge = RidgeCV(alphas=np.logspace(-2, 3, 30)).fit(Xs, ys)
    x_today_s = scaler_X.transform(x_today[PREDICTORS])
    pred_s = ridge.predict(x_today_s)
    pred = scaler_y.inverse_transform(pred_s.reshape(-1, 1)).ravel()[0]
    return pred, ridge.alpha_


def classify_valuation(z: float) -> str:
    az = abs(z)
    if az < 0.5:
        return "منصفانه (Fair Value)"
    elif az < 1.0:
        return "کمی" + (" گران" if z > 0 else " ارزان")
    elif az < 2.0:
        return "به‌طور محسوس" + (" گران" if z > 0 else " ارزان")
    else:
        return "به‌شدت (سطح آماری نادر)" + (" گران" if z > 0 else " ارزان")


def half_life_mean_reversion(residual_series: pd.Series) -> float:
    r = residual_series.dropna()
    r_lag = r.shift(1).dropna()
    r_now = r.loc[r_lag.index]
    model = sm.OLS(r_now, sm.add_constant(r_lag)).fit()
    b = model.params.iloc[1]
    if b <= 0 or b >= 1:
        return float("nan")
    return -math.log(2) / math.log(b)


def adf_stationarity_test(residual_series: pd.Series) -> dict:
    stat, pvalue, *_ = adfuller(residual_series.dropna(), autolag="AIC")
    return {"stat": stat, "pvalue": pvalue, "stationary": pvalue < 0.05}


def analog_day_forward_returns(gold: pd.Series, z_scores: pd.Series,
                                current_z: float, horizons: list):
    def bucket(z):
        az = abs(z)
        sign = np.sign(z)
        if az < 0.5:
            return 0
        elif az < 1.0:
            return sign * 1
        elif az < 2.0:
            return sign * 2
        else:
            return sign * 3

    target_bucket = bucket(current_z)
    analog_dates = z_scores[z_scores.apply(bucket) == target_bucket].index

    out = {}
    for h in horizons:
        fwd_rets = []
        for d in analog_dates:
            pos = gold.index.get_loc(d)
            if pos + h < len(gold):
                r = gold.iloc[pos + h] / gold.iloc[pos] - 1.0
                fwd_rets.append(r)
        if len(fwd_rets) >= 8:
            arr = np.array(fwd_rets)
            out[h] = {
                "n": len(arr), "mean": float(arr.mean()), "median": float(np.median(arr)),
                "p25": float(np.percentile(arr, 25)), "p75": float(np.percentile(arr, 75)),
                "win_rate_up": float((arr > 0).mean()),
            }
        else:
            out[h] = {"n": len(fwd_rets)}
    return out, len(analog_dates)


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def fmt_pct(x):
    return f"{x*100:+.2f}%"


def build_report(today_row, final_model, adf_result, half_life, analog_results,
                  n_analogs, current_price, r_squared, driver_ranking, vif_series,
                  ridge_fv, ridge_alpha, n_history):
    z = today_row["z_score"]
    fv = today_row["fair_value"]
    resid = today_row["residual"]
    dev_pct = resid / fv
    band = classify_valuation(z)
    arrow = "🔴" if z > 0.5 else ("🟢" if z < -0.5 else "⚪️")

    top3 = driver_ranking.head(3)
    top3_lines = [f"  {i+1}. {PREDICTOR_LABELS_FA.get(v, v)}" for i, v in enumerate(top3.index)]

    high_vif = vif_series[vif_series > 10]
    vif_line = (
        f"⚠️ هم‌خطی بالا (VIF>10) در: {', '.join(PREDICTOR_LABELS_FA.get(v, v) for v in high_vif.index)}"
        if len(high_vif) > 0
        else "بدون هم‌خطی مسئله‌ساز بین متغیرها (همه VIF < 10)"
    )

    ridge_gap_pct = (ridge_fv - fv) / fv
    ridge_line = (
        f"Fair Value با رگرسیون Ridge (کنترل هم‌خطی، α={ridge_alpha:.2f}): "
        f"${ridge_fv:,.2f} (اختلاف با OLS: {fmt_pct(ridge_gap_pct)})"
    )

    stationarity_line = (
        "بازگشت به میانگین از نظر آماری معتبر است"
        if adf_result["stationary"]
        else "⚠️ Residual در حال حاضر ایستا نیست — احتمال تغییر رژیم قیمتی"
    )
    hl_line = f"{half_life:.0f} روز کاری" if not math.isnan(half_life) else "قابل تخمین نیست"

    date_str = datetime.now(TZ_TEHRAN).strftime("%Y-%m-%d")

    lines = []
    lines.append("<b>📊 گزارش Fair Value طلا | مدل چندمتغیره | SAINVEST_</b>")
    lines.append(f"تاریخ: {date_str}  |  عمق تاریخی مدل: {n_history} روز معاملاتی")
    lines.append("")
    lines.append(f"قیمت فعلی (GC=F): <b>${current_price:,.2f}</b>")
    lines.append(f"Fair Value (OLS، ۱۱ متغیر کلان): <b>${fv:,.2f}</b>")
    lines.append(ridge_line)
    lines.append(f"انحراف از Fair Value: <b>${resid:,.2f}</b> ({fmt_pct(dev_pct)})")
    lines.append("")
    lines.append(f"{arrow} <b>وضعیت: {band}</b>")
    lines.append(f"Z-Score انحراف: <b>{z:+.2f}σ</b>")
    lines.append("")
    lines.append("<b>کیفیت و ساختار مدل</b>")
    lines.append(f"R² (توضیح‌دهندگی ۱۱ متغیر کلان): {r_squared*100:.1f}%")
    lines.append("۳ عامل غالب فعلی (ضرایب استانداردشده):")
    lines.extend(top3_lines)
    lines.append(vif_line)
    lines.append(f"{stationarity_line} (ADF p-value: {adf_result['pvalue']:.3f})")
    lines.append(f"نیمه‌عمر بازگشت به میانگین: {hl_line}")
    lines.append("")
    lines.append("<b>🎲 تحلیل احتمالاتی (Analog-Day Backtest، بدون Lookahead Bias)</b>")
    lines.append(f"تعداد نمونه‌های تاریخی مشابه: {n_analogs}")
    for h in FORWARD_HORIZONS:
        r = analog_results[h]
        if r.get("n", 0) >= 8:
            lines.append(
                f"• افق {h} روزه (n={r['n']}): میانگین {fmt_pct(r['mean'])} | "
                f"میانه {fmt_pct(r['median'])} | احتمال بازده مثبت {r['win_rate_up']*100:.0f}% | "
                f"بازه ۲۵–۷۵٪: [{fmt_pct(r['p25'])}, {fmt_pct(r['p75'])}]"
            )
        else:
            lines.append(f"• افق {h} روزه: نمونه کافی نیست (n={r.get('n',0)})")
    lines.append("")
    lines.append(
        "⚠️ این گزارش تحلیل آماری بر پایه مدل رگرسیون چندمتغیره روی ۱۱ متغیر کلان است "
        "و توصیه سرمایه‌گذاری قطعی محسوب نمی‌شود."
    )

    # --- Simple plain-language summary ---
    over_under = "گران‌تر" if resid > 0 else "ارزان‌تر"
    prob_line_parts = []
    for h in FORWARD_HORIZONS:
        r = analog_results[h]
        if r.get("n", 0) >= 8:
            prob_line_parts.append(f"{h} روزه {r['win_rate_up']*100:.0f}%")
    prob_line = " | ".join(prob_line_parts) if prob_line_parts else "داده کافی نیست"

    lines.append("")
    lines.append("<b>📌 خلاصه ساده</b>")
    lines.append(
        f"طلا در حال حاضر <b>{abs(dev_pct)*100:.1f}%</b> (<b>${abs(resid):,.0f}</b>) "
        f"از ارزش منصفانه {over_under} است."
    )
    lines.append(f"احتمال رشد قیمت (بر اساس نمونه‌های تاریخی مشابه): {prob_line}")

    return "\n".join(lines)


def send_telegram_message(text: str):
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError("BOT_TOKEN / CHAT_ID environment variables are not set.")
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {"chat_id": CHAT_ID, "text": text, "parse_mode": "HTML",
               "disable_web_page_preview": True}
    resp = requests.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    return resp.json()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    raw = fetch_all_data()
    df = build_features(raw)
    print(f"Aligned dataset: {len(df)} trading days, {df.index.min().date()} to {df.index.max().date()}")

    window = min(ROLLING_WINDOW, max(60, len(df) - 50))
    if len(df) < window + 60:
        print("ERROR: not enough aligned history across all 11 tickers to run the model.")
        sys.exit(1)

    result, final_model = rolling_fair_value(df, window)
    if result.empty:
        print("Not enough data yet to compute an out-of-sample fair value. Exiting.")
        sys.exit(0)

    today_row = result.iloc[-1]
    current_price = df["gold"].iloc[-1]
    r_squared = final_model.rsquared

    final_train_window = df.iloc[-window:]
    x_today = df.iloc[[-1]][PREDICTORS]

    driver_ranking = standardized_driver_ranking(final_train_window)
    vif_series = compute_vif(final_train_window)
    ridge_fv, ridge_alpha = ridge_cross_check(final_train_window, x_today)

    adf_result = adf_stationarity_test(result["residual"])
    hl = half_life_mean_reversion(result["residual"])
    analog_results, n_analogs = analog_day_forward_returns(
        df["gold"], result["z_score"], today_row["z_score"], FORWARD_HORIZONS
    )

    report = build_report(
        today_row, final_model, adf_result, hl, analog_results, n_analogs,
        current_price, r_squared, driver_ranking, vif_series, ridge_fv, ridge_alpha,
        len(df),
    )
    print(report)
    send_telegram_message(report)
    print("Report sent to Telegram successfully.")


if __name__ == "__main__":
    main()
