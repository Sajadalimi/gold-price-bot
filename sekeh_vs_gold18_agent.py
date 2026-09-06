"""
SAINVEST_ | سکه امامی در برابر طلای ۱۸ عیار
==============================================
هر روز یک‌بار اجرا می‌شود. نسبت قیمت سکه امامی به طلای ۱۸ عیار را نسبت به
تاریخچه خودش می‌سنجد (z-score, percentile)، سپس با بک‌تست تاریخی
(روزهای مشابه از نظر این نسبت در گذشته) بررسی می‌کند که طی افق‌های
مختلف، کدام‌یک (سکه یا طلای ۱۸ عیار) عملکرد نسبی بهتری داشته و ریسک
هرکدام (حداکثر افت تاریخی) چقدر بوده، و در نهایت یک تصمیم وزن‌دهی‌شده
می‌دهد: سکه بهتر است یا طلای ۱۸ عیار.

توجه روش‌شناسی:
سکه به‌صورت یک قطعه کامل و طلای ۱۸ عیار به‌صورت هر گرم قیمت‌گذاری
می‌شود، پس مقدار مطلق نسبت معنای مستقیم ندارد؛ آنچه معنادار است
جایگاه این نسبت نسبت به بازه تاریخی خودش است (که همان «حباب سکه» نسبت
به ارزش ذاتی طلا را نشان می‌دهد). اگر نسبت بالاتر از محدوده معمول
تاریخی باشد یعنی سکه نسبت به طلای ۱۸ عیار گران‌تر از حد معمول شده و
برعکس.
"""

import os
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import algotik_tse as att

TEHRAN = ZoneInfo("Asia/Tehran")

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "2500"))
HORIZONS = [10, 20, 30, 60]

# وزن‌های موتور تصمیم
WEIGHT_RELATIVE_PERFORMANCE = 0.40   # عملکرد نسبی تاریخی در شرایط مشابه
WEIGHT_MEAN_REVERSION = 0.35         # سیگنال بازگشت به میانگین بر اساس percentile فعلی
WEIGHT_RISK = 0.25                   # ریسک نسبی (حداکثر افت تاریخی)


# ============================================================
# DATA
# ============================================================

def get_series(name):
    df = att.get_currency(
        name=name,
        limit=LOOKBACK_DAYS,
        date_format="gregorian",
        ascending=True,
        progress=False,
    ).copy()

    if df is None or df.empty:
        raise ValueError(f"No data returned for {name}")

    df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    df = df[["Close"]].dropna()
    return df


def load_market_data():
    sekeh = get_series("sekeh")
    gold18 = get_series("gold_18")

    data = pd.concat(
        [
            sekeh["Close"].rename("sekeh"),
            gold18["Close"].rename("gold18"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    data["ratio"] = data["sekeh"] / data["gold18"]
    return data


# ============================================================
# STATISTICS
# ============================================================

def statistical_analysis(series, current):
    series = series.dropna()

    mean = series.mean()
    median = series.median()
    std = series.std()
    zscore = (current - mean) / std if std > 0 else 0
    percentile = (series <= current).mean() * 100

    return {
        "current": current,
        "mean": mean,
        "median": median,
        "std": std,
        "zscore": zscore,
        "percentile": percentile,
        "q10": series.quantile(0.10),
        "q25": series.quantile(0.25),
        "q75": series.quantile(0.75),
        "q90": series.quantile(0.90),
    }


def regime_label(percentile):
    if percentile <= 10:
        return "نسبت سکه/طلا در محدوده بسیار پایین تاریخی است (سکه نسبتاً ارزان)"
    elif percentile <= 25:
        return "نسبت سکه/طلا پایین‌تر از معمول است"
    elif percentile >= 90:
        return "نسبت سکه/طلا در محدوده بسیار بالای تاریخی است (سکه نسبتاً گران / حباب بالا)"
    elif percentile >= 75:
        return "نسبت سکه/طلا بالاتر از معمول است"
    else:
        return "نسبت سکه/طلا در محدوده میانی تاریخی است"


# ============================================================
# RELATIVE PERFORMANCE BACKTEST
# ============================================================

def relative_performance_analysis(data):
    ratio = data["ratio"]
    current_ratio = ratio.iloc[-1]
    stats = statistical_analysis(ratio, current_ratio)

    results = {}

    for h in HORIZONS:
        sekeh_return = data["sekeh"].shift(-h) / data["sekeh"] - 1
        gold18_return = data["gold18"].shift(-h) / data["gold18"] - 1
        relative_return = (1 + sekeh_return) / (1 + gold18_return) - 1

        tmp = pd.DataFrame({
            "ratio": ratio,
            "sekeh_return": sekeh_return,
            "gold18_return": gold18_return,
            "relative_return": relative_return,
        }).dropna()

        # فقط روزهایی که نسبت در همان محدوده فعلی بوده
        distance = abs(tmp["ratio"] - current_ratio)
        threshold = distance.quantile(0.10)
        sample = tmp.loc[distance <= threshold]

        if len(sample) < 20:
            results[h] = None
            continue

        sekeh_outperformance = (sample["relative_return"] > 0).mean()

        results[h] = {
            "n": len(sample),
            "sekeh_probability": sekeh_outperformance,
            "gold18_probability": 1 - sekeh_outperformance,
            "mean_relative_return": sample["relative_return"].mean(),
            "median_relative_return": sample["relative_return"].median(),
        }

    return {"stats": stats, "regime": regime_label(stats["percentile"]), "forward": results}


# ============================================================
# RISK
# ============================================================

def max_drawdown(series):
    series = series.dropna()
    cumulative = series / series.iloc[0]
    running_max = cumulative.cummax()
    drawdown = cumulative / running_max - 1
    return drawdown.min()


def risk_analysis(data):
    return {
        "sekeh_max_drawdown": max_drawdown(data["sekeh"]),
        "gold18_max_drawdown": max_drawdown(data["gold18"]),
    }


# ============================================================
# DECISION ENGINE
# ============================================================

def decision_engine(relative, risk):
    # --- عملکرد نسبی تاریخی (افق ۲۰ روزه به‌عنوان افق مرجع) ---
    rel20 = relative["forward"].get(20)
    if rel20:
        sekeh_perf_score = rel20["sekeh_probability"] * 100
        gold18_perf_score = rel20["gold18_probability"] * 100
    else:
        sekeh_perf_score = 50
        gold18_perf_score = 50

    # --- بازگشت به میانگین بر اساس percentile فعلی نسبت ---
    percentile = relative["stats"]["percentile"]
    if percentile <= 10:
        sekeh_mr, gold18_mr = 80, 20
    elif percentile <= 25:
        sekeh_mr, gold18_mr = 65, 35
    elif percentile >= 90:
        sekeh_mr, gold18_mr = 20, 80
    elif percentile >= 75:
        sekeh_mr, gold18_mr = 35, 65
    else:
        sekeh_mr, gold18_mr = 50, 50

    # --- ریسک نسبی (حداکثر افت تاریخی) ---
    sekeh_risk = abs(risk["sekeh_max_drawdown"])
    gold18_risk = abs(risk["gold18_max_drawdown"])
    total_risk = sekeh_risk + gold18_risk

    if total_risk > 0:
        sekeh_risk_score = 100 - sekeh_risk / total_risk * 100
        gold18_risk_score = 100 - gold18_risk / total_risk * 100
    else:
        sekeh_risk_score = gold18_risk_score = 50

    sekeh_final = (
        sekeh_perf_score * WEIGHT_RELATIVE_PERFORMANCE
        + sekeh_mr * WEIGHT_MEAN_REVERSION
        + sekeh_risk_score * WEIGHT_RISK
    )
    gold18_final = (
        gold18_perf_score * WEIGHT_RELATIVE_PERFORMANCE
        + gold18_mr * WEIGHT_MEAN_REVERSION
        + gold18_risk_score * WEIGHT_RISK
    )

    difference = sekeh_final - gold18_final

    if difference >= 10:
        decision = "🥇 سکه امامی برای خرید جذاب‌تر است"
    elif difference <= -10:
        decision = "✨ طلای ۱۸ عیار برای خرید جذاب‌تر است"
    else:
        decision = "⚪ اختلاف معناداری بین دو گزینه وجود ندارد"

    return {
        "sekeh_score": sekeh_final,
        "gold18_score": gold18_final,
        "difference": difference,
        "decision": decision,
    }


# ============================================================
# REPORT
# ============================================================

def pct(x):
    return "—" if x is None else f"{x * 100:.1f}%"


def build_report():
    data = load_market_data()
    relative = relative_performance_analysis(data)
    risk = risk_analysis(data)
    decision = decision_engine(relative, risk)

    now = datetime.now(TEHRAN)
    stats = relative["stats"]

    lines = []
    lines.append("🥇⚖️ <b>سکه امامی یا طلای ۱۸ عیار؟</b>")
    lines.append(f"🕙 {now.strftime('%Y-%m-%d %H:%M')} تهران")
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append(f"💰 قیمت سکه امامی: {data['sekeh'].iloc[-1]:,.0f} تومان")
    lines.append(f"💰 قیمت طلای ۱۸ عیار (هر گرم): {data['gold18'].iloc[-1]:,.0f} تومان")
    lines.append(f"📐 نسبت سکه/طلا: {data['ratio'].iloc[-1]:.2f}")
    lines.append("")
    lines.append(f"📊 Percentile تاریخی نسبت: {stats['percentile']:.1f}%")
    lines.append(f"📊 Z-Score: {stats['zscore']:+.2f}")
    lines.append(f"📊 میانگین تاریخی نسبت: {stats['mean']:.2f} | میانه: {stats['median']:.2f}")
    lines.append("")
    lines.append(f"📌 وضعیت: {relative['regime']}")
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append("🎲 <b>بک‌تست تاریخی (عملکرد نسبی در شرایط مشابه)</b>")
    lines.append("")
    for h, result in relative["forward"].items():
        if result:
            lines.append(
                f"• افق {h} روزه (n={result['n']}): احتمال عملکرد بهتر سکه: "
                f"{pct(result['sekeh_probability'])} | بازده نسبی میانگین: "
                f"{pct(result['mean_relative_return'])}"
            )
        else:
            lines.append(f"• افق {h} روزه: نمونه تاریخی کافی نیست")

    lines.append("")
    lines.append("⚠️ <b>ریسک تاریخی (حداکثر افت):</b>")
    lines.append(f"   سکه امامی: {pct(risk['sekeh_max_drawdown'])}")
    lines.append(f"   طلای ۱۸ عیار: {pct(risk['gold18_max_drawdown'])}")

    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append("🏆 <b>نتیجه نهایی</b>")
    lines.append("")
    lines.append(f"• امتیاز سکه امامی: {decision['sekeh_score']:.1f}/100")
    lines.append(f"• امتیاز طلای ۱۸ عیار: {decision['gold18_score']:.1f}/100")
    lines.append("")
    lines.append(f"🎯 <b>{decision['decision']}</b>")
    lines.append("")
    lines.append(
        "این نتیجه بر اساس Percentile/Z-Score نسبت سکه به طلا، "
        "بک‌تست عملکرد نسبی تاریخی در شرایط مشابه، و ریسک تاریخی "
        "(حداکثر افت) هر دارایی محاسبه شده است."
    )
    lines.append("")
    lines.append("⚠️ این گزارش صرفاً تحلیل آماری/احتمالاتی است و توصیه سرمایه‌گذاری قطعی محسوب نمی‌شود.")
    lines.append("📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>")

    return "\n".join(lines)


# ============================================================
# TELEGRAM
# ============================================================

def send_telegram(message):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    r = requests.post(
        url,
        data={
            "chat_id": CHAT_ID,
            "text": message,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=30,
    )
    if r.status_code != 200:
        print("Telegram API error response:", r.text)
    r.raise_for_status()


# ============================================================
# MAIN
# ============================================================

def main():
    print("🚀 Starting daily Sekeh vs Gold18 ratio analysis...")
    report = build_report()
    print(report)
    send_telegram(report)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
