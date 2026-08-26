import os
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import algotik_tse as att


# ============================================================
# CONFIG
# ============================================================

TEHRAN = ZoneInfo("Asia/Tehran")

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "2500"))
MIN_OBS = int(os.getenv("MIN_OBS", "250"))

HORIZONS = [10, 20, 30, 60]

# وزن‌ها در تصمیم سکه/ربع سکه
WEIGHT_RELATIVE_RETURN = 0.45
WEIGHT_PROBABILITY = 0.30
WEIGHT_RISK = 0.15
WEIGHT_MEAN_REVERSION = 0.10


# ============================================================
# DATA
# ============================================================

def get_data(name):

    df = att.get_currency(
        name=name,
        limit=LOOKBACK_DAYS,
        date_format="gregorian",
        ascending=True,
        progress=False
    ).copy()

    if df.empty:
        raise ValueError(f"No data returned for {name}")

    df["Close"] = pd.to_numeric(
        df["Close"],
        errors="coerce"
    )

    df = df[["Close"]].dropna()

    return df


def load_market_data():

    dollar = get_data("dollar")
    derham = get_data("derham")

    sekeh = get_data("sekeh")
    rob = get_data("rob_sekeh")

    data = pd.concat(
        [
            dollar["Close"].rename("dollar"),
            derham["Close"].rename("derham"),
            sekeh["Close"].rename("sekeh"),
            rob["Close"].rename("rob"),
        ],
        axis=1,
        join="inner"
    )

    data = data.dropna()

    data["aed_usd"] = (
        data["derham"] /
        data["dollar"]
    )

    data["rob_sekeh_ratio"] = (
        data["rob"] /
        data["sekeh"]
    )

    return data


# ============================================================
# STATISTICS
# ============================================================

def statistical_analysis(series, current):

    series = series.dropna()

    mean = series.mean()
    median = series.median()
    std = series.std()

    zscore = (
        (current - mean) / std
        if std > 0 else 0
    )

    percentile = (
        series <= current
    ).mean() * 100

    q10 = series.quantile(0.10)
    q25 = series.quantile(0.25)
    q75 = series.quantile(0.75)
    q90 = series.quantile(0.90)

    return {

        "current": current,

        "mean": mean,

        "median": median,

        "std": std,

        "zscore": zscore,

        "percentile": percentile,

        "q10": q10,

        "q25": q25,

        "q75": q75,

        "q90": q90,

    }


# ============================================================
# DOLLAR ANALYSIS
# ============================================================

def dollar_analysis(data):

    ratio = data["aed_usd"]

    current = ratio.iloc[-1]

    stats = statistical_analysis(
        ratio,
        current
    )

    # درهم به دلار تقریباً میخکوب است
    theoretical_ratio = 1 / 3.6725

    deviation = (
        current /
        theoretical_ratio
        - 1
    )

    # --------------------------------------------------------
    # Historical percentile
    # --------------------------------------------------------

    percentile = stats["percentile"]

    if percentile <= 10:

        valuation = "دلار گران"

    elif percentile <= 25:

        valuation = "دلار نسبتاً گران"

    elif percentile >= 90:

        valuation = "دلار ارزان"

    elif percentile >= 75:

        valuation = "دلار نسبتاً ارزان"

    else:

        valuation = "دلار در محدوده تعادلی"

    # --------------------------------------------------------
    # Forward dollar return probabilities
    # --------------------------------------------------------

    probabilities = {}

    for h in HORIZONS:

        future_return = (
            data["dollar"].shift(-h) /
            data["dollar"]
            - 1
        )

        tmp = pd.DataFrame({

            "ratio": ratio,

            "future_return": future_return

        }).dropna()

        # مشابه شرایط فعلی
        percentile_distance = abs(
            tmp["ratio"] - current
        )

        threshold = percentile_distance.quantile(
            0.10
        )

        sample = tmp.loc[
            percentile_distance <= threshold,
            "future_return"
        ]

        if len(sample) >= 20:

            probabilities[h] = {

                "n": len(sample),

                "positive_probability":
                    (sample > 0).mean(),

                "mean_return":
                    sample.mean(),

                "median_return":
                    sample.median(),

            }

        else:

            probabilities[h] = None

    return {

        "stats": stats,

        "theoretical_ratio":
            theoretical_ratio,

        "deviation":
            deviation,

        "valuation":
            valuation,

        "probabilities":
            probabilities,

    }


# ============================================================
# COIN VS QUARTER COIN
# ============================================================

def relative_performance_analysis(data):

    ratio = data["rob_sekeh_ratio"]

    current_ratio = ratio.iloc[-1]

    stats = statistical_analysis(
        ratio,
        current_ratio
    )

    results = {}

    # --------------------------------------------------------
    # Historical regime
    # --------------------------------------------------------

    percentile = stats["percentile"]

    if percentile <= 10:

        regime = (
            "نسبت ربع‌سکه به تمام‌سکه "
            "در محدوده بسیار پایین تاریخی است"
        )

    elif percentile <= 25:

        regime = (
            "نسبت ربع‌سکه به تمام‌سکه "
            "پایین‌تر از معمول است"
        )

    elif percentile >= 90:

        regime = (
            "نسبت ربع‌سکه به تمام‌سکه "
            "در محدوده بسیار بالای تاریخی است"
        )

    elif percentile >= 75:

        regime = (
            "نسبت ربع‌سکه به تمام‌سکه "
            "بالاتر از معمول است"
        )

    else:

        regime = (
            "نسبت ربع‌سکه به تمام‌سکه "
            "در محدوده میانی تاریخی است"
        )

    # --------------------------------------------------------
    # Forward relative performance
    # --------------------------------------------------------

    for horizon in HORIZONS:

        quarter_return = (
            data["rob"].shift(-horizon) /
            data["rob"]
            - 1
        )

        full_return = (
            data["sekeh"].shift(-horizon) /
            data["sekeh"]
            - 1
        )

        relative_return = (
            (1 + quarter_return) /
            (1 + full_return)
            - 1
        )

        tmp = pd.DataFrame({

            "ratio": ratio,

            "quarter_return":
                quarter_return,

            "full_return":
                full_return,

            "relative_return":
                relative_return

        }).dropna()

        # ----------------------------------------------------
        # مهم:
        # فقط روزهایی را بررسی می‌کنیم که نسبت در همان
        # محدوده تاریخی فعلی بوده است.
        # ----------------------------------------------------

        distance = abs(
            tmp["ratio"] -
            current_ratio
        )

        threshold = distance.quantile(
            0.10
        )

        sample = tmp.loc[
            distance <= threshold
        ]

        if len(sample) < 20:

            results[horizon] = None

            continue

        quarter_outperformance = (
            sample["relative_return"] > 0
        ).mean()

        mean_relative_return = (
            sample["relative_return"].mean()
        )

        median_relative_return = (
            sample["relative_return"].median()
        )

        results[horizon] = {

            "n":
                len(sample),

            "quarter_probability":
                quarter_outperformance,

            "full_probability":
                1 - quarter_outperformance,

            "mean_relative_return":
                mean_relative_return,

            "median_relative_return":
                median_relative_return,

        }

    return {

        "stats":
            stats,

        "regime":
            regime,

        "forward":
            results,

    }


# ============================================================
# RISK ANALYSIS
# ============================================================

def max_drawdown(series):

    series = series.dropna()

    cumulative = (
        series /
        series.iloc[0]
    )

    running_max = cumulative.cummax()

    drawdown = (
        cumulative /
        running_max
        - 1
    )

    return drawdown.min()


def risk_analysis(data):

    quarter_dd = max_drawdown(
        data["rob"]
    )

    full_dd = max_drawdown(
        data["sekeh"]
    )

    return {

        "quarter_max_drawdown":
            quarter_dd,

        "full_max_drawdown":
            full_dd,

    }


# ============================================================
# DECISION ENGINE
# ============================================================

def coin_decision(
    relative,
    risk
):

    scores = []

    # --------------------------------------------------------
    # Relative performance
    # --------------------------------------------------------

    rel20 = relative["forward"].get(20)

    if rel20:

        quarter_score = (
            rel20["quarter_probability"]
            * 100
        )

        full_score = (
            rel20["full_probability"]
            * 100
        )

    else:

        quarter_score = 50
        full_score = 50

    # --------------------------------------------------------
    # Mean reversion
    # --------------------------------------------------------

    percentile = (
        relative["stats"]["percentile"]
    )

    # اگر نسبت خیلی پایین باشد
    # احتمال mean reversion به نفع ربع‌سکه است

    if percentile <= 10:

        quarter_mr = 80
        full_mr = 20

    elif percentile <= 25:

        quarter_mr = 65
        full_mr = 35

    elif percentile >= 90:

        quarter_mr = 20
        full_mr = 80

    elif percentile >= 75:

        quarter_mr = 35
        full_mr = 65

    else:

        quarter_mr = 50
        full_mr = 50

    # --------------------------------------------------------
    # Risk
    # --------------------------------------------------------

    quarter_risk = abs(
        risk["quarter_max_drawdown"]
    )

    full_risk = abs(
        risk["full_max_drawdown"]
    )

    total_risk = (
        quarter_risk +
        full_risk
    )

    if total_risk > 0:

        quarter_risk_score = (
            100 -
            quarter_risk /
            total_risk *
            100
        )

        full_risk_score = (
            100 -
            full_risk /
            total_risk *
            100
        )

    else:

        quarter_risk_score = 50
        full_risk_score = 50

    # --------------------------------------------------------
    # Final score
    # --------------------------------------------------------

    quarter_final = (

        quarter_score *
        WEIGHT_RELATIVE_RETURN

        +

        quarter_score *
        WEIGHT_PROBABILITY

        +

        quarter_risk_score *
        WEIGHT_RISK

        +

        quarter_mr *
        WEIGHT_MEAN_REVERSION

    )

    full_final = (

        full_score *
        WEIGHT_RELATIVE_RETURN

        +

        full_score *
        WEIGHT_PROBABILITY

        +

        full_risk_score *
        WEIGHT_RISK

        +

        full_mr *
        WEIGHT_MEAN_REVERSION

    )

    difference = (
        quarter_final -
        full_final
    )

    if difference >= 10:

        decision = "ربع‌سکه جذاب‌تر است"

    elif difference <= -10:

        decision = "تمام‌سکه جذاب‌تر است"

    else:

        decision = (
            "اختلاف معناداری بین دو گزینه وجود ندارد"
        )

    return {

        "quarter_score":
            quarter_final,

        "full_score":
            full_final,

        "difference":
            difference,

        "decision":
            decision,

    }


# ============================================================
# TELEGRAM REPORT
# ============================================================

def pct(x):

    if x is None:
        return "—"

    return f"{x * 100:.1f}%"


def build_report():

    data = load_market_data()

    dollar = dollar_analysis(data)

    relative = relative_performance_analysis(data)

    risk = risk_analysis(data)

    decision = coin_decision(
        relative,
        risk
    )

    now = datetime.now(TEHRAN)

    d_stats = dollar["stats"]

    c_stats = relative["stats"]

    lines = []

    lines.append(
        "📊 گزارش روزانه ارزش‌گذاری دلار و انتخاب سکه"
    )

    lines.append(
        f"🕙 {now.strftime('%Y-%m-%d %H:%M')} تهران"
    )

    lines.append("")

    # ========================================================
    # DOLLAR
    # ========================================================

    lines.append(
        "━━━━━━━━━━━━━━━━━━━━"
    )

    lines.append(
        "1️⃣ ارزش‌گذاری دلار"
    )

    lines.append("")

    lines.append(
        f"• نسبت فعلی درهم/دلار: "
        f"{data['aed_usd'].iloc[-1]:.6f}"
    )

    lines.append(
        f"• نسبت نظری: "
        f"{dollar['theoretical_ratio']:.6f}"
    )

    lines.append(
        f"• انحراف از نسبت نظری: "
        f"{dollar['deviation'] * 100:.2f}%"
    )

    lines.append(
        f"• Percentile تاریخی: "
        f"{d_stats['percentile']:.1f}%"
    )

    lines.append(
        f"• Z-Score: "
        f"{d_stats['zscore']:.2f}"
    )

    lines.append(
        f"• میانگین: "
        f"{d_stats['mean']:.6f}"
    )

    lines.append(
        f"• میانه: "
        f"{d_stats['median']:.6f}"
    )

    lines.append("")

    lines.append(
        f"🎯 نتیجه: "
        f"{dollar['valuation']}"
    )

    lines.append("")

    lines.append(
        "احتمال تاریخی رشد دلار در شرایط مشابه:"
    )

    for h, result in dollar["probabilities"].items():

        if result:

            lines.append(
                f"• {h} روزه: "
                f"{pct(result['positive_probability'])}"
                f" | بازده میانگین: "
                f"{pct(result['mean_return'])}"
            )

    # ========================================================
    # COIN VS QUARTER
    # ========================================================

    lines.append("")

    lines.append(
        "━━━━━━━━━━━━━━━━━━━━"
    )

    lines.append(
        "2️⃣ سکه یا ربع‌سکه؟"
    )

    lines.append("")

    lines.append(
        f"• قیمت تمام‌سکه: "
        f"{data['sekeh'].iloc[-1]:,.0f}"
    )

    lines.append(
        f"• قیمت ربع‌سکه: "
        f"{data['rob'].iloc[-1]:,.0f}"
    )

    lines.append(
        f"• نسبت ربع/تمام: "
        f"{data['rob_sekeh_ratio'].iloc[-1]:.4f}"
    )

    lines.append(
        f"• Percentile تاریخی نسبت: "
        f"{c_stats['percentile']:.1f}%"
    )

    lines.append(
        f"• Z-Score: "
        f"{c_stats['zscore']:.2f}"
    )

    lines.append(
        f"• میانگین نسبت: "
        f"{c_stats['mean']:.4f}"
    )

    lines.append(
        f"• میانه نسبت: "
        f"{c_stats['median']:.4f}"
    )

    lines.append("")

    lines.append(
        f"📌 وضعیت: "
        f"{relative['regime']}"
    )

    lines.append("")

    lines.append(
        "عملکرد تاریخی در شرایط مشابه:"
    )

    for h, result in relative["forward"].items():

        if result:

            lines.append(
                f"• {h} روزه → "
                f"احتمال عملکرد بهتر ربع‌سکه: "
                f"{pct(result['quarter_probability'])}"
                f" | بازده نسبی میانگین: "
                f"{pct(result['mean_relative_return'])}"
            )

    # ========================================================
    # RISK
    # ========================================================

    lines.append("")

    lines.append(
        "ریسک تاریخی:"
    )

    lines.append(
        f"• حداکثر افت تمام‌سکه: "
        f"{pct(risk['full_max_drawdown'])}"
    )

    lines.append(
        f"• حداکثر افت ربع‌سکه: "
        f"{pct(risk['quarter_max_drawdown'])}"
    )

    # ========================================================
    # FINAL
    # ========================================================

    lines.append("")

    lines.append(
        "━━━━━━━━━━━━━━━━━━━━"
    )

    lines.append(
        "🏆 نتیجه نهایی"
    )

    lines.append("")

    lines.append(
        f"• امتیاز ربع‌سکه: "
        f"{decision['quarter_score']:.1f}/100"
    )

    lines.append(
        f"• امتیاز تمام‌سکه: "
        f"{decision['full_score']:.1f}/100"
    )

    lines.append("")

    lines.append(
        f"🎯 {decision['decision']}"
    )

    lines.append("")

    lines.append(
        "این نتیجه بر اساس مقایسه تاریخی "
        "نسبت ربع/تمام، عملکرد نسبی، احتمال "
        "Outperformance و ریسک تاریخی محاسبه شده است."
    )

    return "\n".join(lines)


# ============================================================
# TELEGRAM
# ============================================================

def send_telegram(message):

    url = (
        f"https://api.telegram.org/"
        f"bot{BOT_TOKEN}/sendMessage"
    )

    response = requests.post(
        url,
        json={
            "chat_id": CHAT_ID,
            "text": message
        },
        timeout=30
    )

    response.raise_for_status()


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO
    )

    report = build_report()

    print(report)

    send_telegram(report)
