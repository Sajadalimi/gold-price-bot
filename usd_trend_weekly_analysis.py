"""
USD/IRR Long-Term Trend & Probabilistic Scenario Agent (Weekly)
------------------------------------------------------------------
- Data source: Navasan ohlcSearch API (item = usd_sell), same pattern
  used in the Tehran/Herat spread agent.
- Model: degree-2 polynomial regression in LOG space vs time -> long-term
  trend line + residual standard deviation -> +-1/2/3 sigma bands
  (mirrors the "روند و باندهای انحراف معیار" chart style).
- Current state: how many std devs (Z) the price sits from the trend today.
- Historical backtest: finds past days with a similar Z (analogs, using
  ONLY data available up to that day for the trend fit, since the trend
  itself is fit once on the full series - see note below) and measures
  forward returns at 1/3/6 months using calendar-date matching (robust to
  gaps/holidays, unlike simple row-shifting).
- Probabilistic scenarios: turns the empirical forward-return distribution
  of analogous historical episodes into price-range scenarios (P10/P25/
  median/P75/P90) for each horizon, instead of a single-point forecast.
- Output: text-only HTML message to Telegram (no charts/images).

NOTE on lookahead: the long-term trend curve is fit once on the full
history (as in the reference chart, which is descriptive, not a live
no-lookahead model). Backtest analogs and forward returns still only use
information available *after* each analog date, so the forward-return
statistics themselves are not lookahead-biased even though the trend
curve used to classify Z was fit on the whole sample.
"""

import os
import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta
import warnings

warnings.filterwarnings("ignore")

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]
NAVASAN_API_KEY = os.environ["NAVASAN_API_KEY"]

ITEM = "usd_sell"            # نرخ فروش نقدی دلار تهران (همان آیتم اسکریپت اسپرد)
YEARS_OF_HISTORY = 8         # هرچه بیشتر بهتر؛ اگر API کمتر داشته باشد همان موجود استفاده می‌شود
POLY_DEGREE = 2              # درجه رگرسیون در فضای لگاریتمی (مطابق روند نمودار مرجع)
Z_TOLERANCE = 0.3            # تشابه Z برای یافتن آنالوگ‌های تاریخی
MIN_ANALOG_SAMPLES = 8

FORWARD_HORIZONS_DAYS = {"۱ ماه": 30, "۳ ماه": 90, "۶ ماه": 180}
DATE_MATCH_TOLERANCE_DAYS = 6  # برای یافتن نزدیک‌ترین روز معاملاتی به تاریخ هدف افق


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
def fetch_usd_history():
    end_ts = int(datetime.utcnow().timestamp())
    start_ts = int((datetime.utcnow() - timedelta(days=365 * YEARS_OF_HISTORY)).timestamp())

    print(f"Fetching history for item={ITEM} ...")
    url = "http://api.navasan.tech/ohlcSearch/"
    params = {"api_key": NAVASAN_API_KEY, "item": ITEM, "start": start_ts, "end": end_ts}
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()

    records = list(data.values()) if isinstance(data, dict) else data
    if not records:
        raise RuntimeError("داده‌ای از Navasan دریافت نشد")

    df = pd.DataFrame(records)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["close", "timestamp"])
    df["date"] = pd.to_datetime(df["timestamp"], unit="s").dt.normalize()
    df = df.sort_values("date").drop_duplicates(subset="date", keep="last").reset_index(drop=True)

    if len(df) < 90:
        raise RuntimeError("داده تاریخی کافی برای مدل‌سازی روند وجود ندارد (حداقل ۹۰ روز لازم است)")

    print(f"Fetched {len(df)} daily points from {df['date'].min().date()} to {df['date'].max().date()}")
    return df[["date", "close"]]


# --------------------------------------------------------------------------
# 2. Long-term log trend + sigma bands
# --------------------------------------------------------------------------
def fit_log_trend(df):
    t = (df["date"] - df["date"].iloc[0]).dt.days.values.astype(float)
    y = np.log(df["close"].values.astype(float))

    coeffs = np.polyfit(t, y, POLY_DEGREE)
    poly = np.poly1d(coeffs)
    y_trend = poly(t)

    out = df.copy()
    out["log_price"] = y
    out["log_trend"] = y_trend
    out["trend"] = np.exp(y_trend)
    out["residual"] = out["log_price"] - out["log_trend"]

    resid_std = out["residual"].std()
    out["z"] = out["residual"] / resid_std if resid_std > 0 else 0.0

    return out, resid_std


def classify_z(z):
    if z >= 2:
        return "خیلی بالاتر از روند بلندمدت", "🔴🔴"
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
    return "خیلی پایین‌تر از روند بلندمدت", "🟢🟢🟢"


# --------------------------------------------------------------------------
# 3. Backtest: calendar-date based forward returns (robust to gaps/holidays)
# --------------------------------------------------------------------------
def find_forward_return(df, idx, horizon_days):
    target_date = df["date"].iloc[idx] + timedelta(days=horizon_days)
    later = df[df["date"] >= target_date]
    if later.empty:
        return None
    candidate = later.iloc[0]
    if (candidate["date"] - target_date).days > DATE_MATCH_TOLERANCE_DAYS:
        return None
    base_price = df["close"].iloc[idx]
    return (candidate["close"] - base_price) / base_price * 100


def backtest_current_state(df):
    current_z = df["z"].iloc[-1]
    current_price = df["close"].iloc[-1]
    current_trend = df["trend"].iloc[-1]
    current_date = df["date"].iloc[-1]

    max_h = max(FORWARD_HORIZONS_DAYS.values())
    cutoff_date = current_date - timedelta(days=max_h + DATE_MATCH_TOLERANCE_DAYS)
    eligible = df[df["date"] <= cutoff_date]

    analog_idx = eligible.index[(eligible["z"] - current_z).abs() <= Z_TOLERANCE].tolist()

    horizon_results = {}
    for label, h in FORWARD_HORIZONS_DAYS.items():
        returns = []
        for idx in analog_idx:
            ret = find_forward_return(df, idx, h)
            if ret is not None:
                returns.append(ret)
        returns = np.array(returns)
        if len(returns) >= MIN_ANALOG_SAMPLES:
            horizon_results[label] = {
                "n": len(returns),
                "mean": returns.mean(),
                "median": float(np.median(returns)),
                "win_rate": float((returns > 0).mean() * 100),
                "std": returns.std(),
                "p10": float(np.percentile(returns, 10)),
                "p25": float(np.percentile(returns, 25)),
                "p75": float(np.percentile(returns, 75)),
                "p90": float(np.percentile(returns, 90)),
            }
        else:
            horizon_results[label] = None

    pct_rank = float((df["residual"] < df["residual"].iloc[-1]).mean() * 100)

    # مومنتوم کوتاه‌مدت: مقایسه میانگین Z در ۱۰ روز اخیر با ۱۰ روز قبل از آن
    if len(df) >= 20:
        recent = df["z"].iloc[-10:].mean()
        prior = df["z"].iloc[-20:-10].mean()
        if recent > prior + 0.15:
            momentum = "🔺 فاصله از روند در حال افزایش است (شتاب صعودی نسبت به روند)"
        elif recent < prior - 0.15:
            momentum = "🔻 فاصله از روند در حال کاهش است (شتاب نزولی نسبت به روند)"
        else:
            momentum = "➖ فاصله از روند نسبتاً پایدار است"
    else:
        momentum = "➖ داده کافی برای مومنتوم کوتاه‌مدت وجود ندارد"

    return {
        "current_z": current_z,
        "current_price": current_price,
        "current_trend": current_trend,
        "pct_rank": pct_rank,
        "n_analogs": len(analog_idx),
        "horizon_results": horizon_results,
        "momentum": momentum,
    }


# --------------------------------------------------------------------------
# 4. Report building (Persian, HTML)
# --------------------------------------------------------------------------
def fmt_toman(x):
    return f"{x:,.0f}"


def fmt_pct(x):
    sign = "+" if x >= 0 else ""
    return f"{sign}{x:.2f}%"


def build_message(df, resid_std, state):
    today_g = datetime.now().strftime("%Y-%m-%d")
    z = state["current_z"]
    label, emoji = classify_z(z)
    price = state["current_price"]
    trend_val = state["current_trend"]

    # باندهای سیگما حول روند فعلی (روی مقیاس اصلی، نه لگاریتمی)
    bands = {}
    for k in [1, 2, 3]:
        lower = trend_val * np.exp(-k * resid_std)
        upper = trend_val * np.exp(k * resid_std)
        bands[k] = (lower, upper)

    lines = []
    lines.append("💵 <b>گزارش هفتگی روند بلندمدت دلار (تهران)</b>")
    lines.append(f"تاریخ گزارش: {today_g}")
    lines.append(f"داده از {df['date'].iloc[0].date()} تا {df['date'].iloc[-1].date()} ({len(df)} روز)")
    lines.append("")
    lines.append(f"نرخ فعلی: <b>{fmt_toman(price)} تومان</b>")
    lines.append(f"مقدار خط روند بلندمدت در امروز: {fmt_toman(trend_val)} تومان")
    lines.append(f"فاصله از روند: {fmt_pct((price - trend_val) / trend_val * 100)}  |  Z-score: {z:+.2f}")
    lines.append(f"{emoji} <b>وضعیت: {label}</b>")
    lines.append(f"رتبه صدکی فاصله از روند نسبت به کل تاریخچه: {state['pct_rank']:.1f}٪")
    lines.append(state["momentum"])
    lines.append("")
    lines.append("📐 <u>باندهای انحراف معیار حول روند امروز:</u>")
    lines.append(f"   ±۱σ: {fmt_toman(bands[1][0])} تا {fmt_toman(bands[1][1])} تومان")
    lines.append(f"   ±۲σ: {fmt_toman(bands[2][0])} تا {fmt_toman(bands[2][1])} تومان")
    lines.append(f"   ±۳σ: {fmt_toman(bands[3][0])} تا {fmt_toman(bands[3][1])} تومان")
    lines.append("━━━━━━━━━━━━━━━━━━━━")

    lines.append(f"\n📊 <b>بک‌تست تاریخی</b> — بر اساس {state['n_analogs']} روز مشابه از نظر Z-score "
                  f"(±{Z_TOLERANCE}) در {YEARS_OF_HISTORY} سال اخیر:")

    if state["n_analogs"] < MIN_ANALOG_SAMPLES:
        lines.append("⚠️ نمونه تاریخی کافی برای بک‌تست معتبر وجود ندارد.")
    else:
        for h_label, res in state["horizon_results"].items():
            lines.append(f"\n<b>افق {h_label}:</b>")
            if res is None:
                lines.append("  داده کافی نیست.")
                continue
            lines.append(f"  میانگین بازده: {fmt_pct(res['mean'])} | میانه: {fmt_pct(res['median'])} "
                          f"| احتمال بازده مثبت: {res['win_rate']:.0f}٪ (n={res['n']})")
            lines.append("  🎯 سناریوهای قیمتی (بر پایه توزیع بازده تاریخی موارد مشابه):")
            for p_label, p_key in [("بدبینانه (صدک ۱۰)", "p10"),
                                    ("محتاطانه (صدک ۲۵)", "p25"),
                                    ("محتمل‌ترین (میانه)", "median"),
                                    ("خوش‌بینانه (صدک ۷۵)", "p75"),
                                    ("جهش قوی (صدک ۹۰)", "p90")]:
                ret_pct = res[p_key]
                target_price = price * (1 + ret_pct / 100)
                lines.append(f"    • {p_label}: {fmt_toman(target_price)} تومان ({fmt_pct(ret_pct)})")

    lines.append("\n━━━━━━━━━━━━━━━━━━━━")
    lines.append("ℹ️ سناریوها بر پایه فراوانی رفتار تاریخی نرخ در دوره‌های مشابه از نظر فاصله از روند "
                  "بلندمدت ساخته شده‌اند، نه پیش‌بینی قطعی. شوک‌های برون‌زا (سیاسی/تحریمی) می‌توانند "
                  "این توزیع را به‌کلی تغییر دهند.")
    lines.append("⚠️ این گزارش صرفاً تحلیل آماری/احتمالاتی است و توصیه سرمایه‌گذاری محسوب نمی‌شود.")
    lines.append("\n📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>")

    return "\n".join(lines)


# --------------------------------------------------------------------------
# 5. Telegram send (chunked, text-only)
# --------------------------------------------------------------------------
def send_message_to_telegram(text):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    max_len = 4000
    chunks = []
    while text:
        if len(text) <= max_len:
            chunks.append(text)
            break
        split_at = text.rfind("\n", 0, max_len)
        if split_at == -1:
            split_at = max_len
        chunks.append(text[:split_at])
        text = text[split_at:]

    for chunk in chunks:
        r = requests.post(url, data={
            "chat_id": CHAT_ID,
            "text": chunk,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        })
        if r.status_code != 200:
            print("Telegram API error response:", r.text)
        r.raise_for_status()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    print("🚀 Starting weekly USD long-term trend & scenario analysis...")
    raw = fetch_usd_history()
    df, resid_std = fit_log_trend(raw)
    state = backtest_current_state(df)
    message = build_message(df, resid_std, state)
    print(message)
    send_message_to_telegram(message)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
