#!/usr/bin/env python3
"""
Moon Phase <-> Gold (XAU/USD) Correlation Agent
=================================================
Part of the SAINVEST_ automated financial intelligence system.

Purpose:
    Weekly (Sunday) statistical check of whether historical gold price
    behavior shows any meaningful relationship with lunar phase, and
    what the current phase implies (directionally) based on that history.

Methodology (kept honest — this is a statistical curiosity, not a
causal signal):
    1. Pull ~8 years of daily gold futures data (GC=F) via yfinance.
    2. Compute the moon phase (illumination %, age in days, and a
       named phase bucket) for every trading day using `ephem`.
    3. Compute forward N-day returns (default 5 trading days) from
       each date.
    4. Group forward returns by phase bucket (8 buckets) and by the
       simpler waxing/waning split (the basis of the classic "buy new
       moon, sell full moon" retail claim).
    5. Run a one-way ANOVA across the 8 buckets and a t-test between
       New Moon vs Full Moon buckets specifically.
    6. Determine current phase bucket -> look up its historical mean
       forward return and p-value -> produce a plain verdict:
       "احتمال بیشتر اصلاح" / "احتمال بیشتر ادامه صعود" / "بدون سیگنال معنادار"
    7. Send a concise, professional Persian summary to Telegram.

Environment variables required (same convention as other SAINVEST_ agents):
    TELEGRAM_BOT_TOKEN
    TELEGRAM_CHAT_ID

Schedule:
    Designed to run weekly via GitHub Actions cron, Sunday morning
    (Iran time). See accompanying workflow YAML.
"""

import os
import sys
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import ephem
from scipy import stats

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [moon-gold] %(levelname)s: %(message)s",
)
log = logging.getLogger("moon_gold_agent")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TICKER = "GC=F"          # COMEX Gold futures (fallback-friendly, liquid, long history)
LOOKBACK_YEARS = 8
FORWARD_DAYS = 5          # forward return window in trading days
MIN_SAMPLES_PER_BUCKET = 15
ALPHA = 0.10              # significance threshold we're willing to flag (soft, not strict 0.05)

TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

PHASE_BUCKETS = [
    "New Moon", "Waxing Crescent", "First Quarter", "Waxing Gibbous",
    "Full Moon", "Waning Gibbous", "Last Quarter", "Waning Crescent",
]
PHASE_FA = {
    "New Moon": "ماه نو",
    "Waxing Crescent": "هلال رو به رشد",
    "First Quarter": "تربیع اول",
    "Waxing Gibbous": "محدب رو به رشد",
    "Full Moon": "ماه کامل",
    "Waning Gibbous": "محدب رو به کاهش",
    "Last Quarter": "تربیع آخر",
    "Waning Crescent": "هلال رو به کاهش",
}
PHASE_EMOJI = {
    "New Moon": "🌑", "Waxing Crescent": "🌒", "First Quarter": "🌓",
    "Waxing Gibbous": "🌔", "Full Moon": "🌕", "Waning Gibbous": "🌖",
    "Last Quarter": "🌗", "Waning Crescent": "🌘",
}


# ---------------------------------------------------------------------------
# Moon phase math
# ---------------------------------------------------------------------------
def moon_bucket_for_date(dt: datetime) -> tuple[str, float, float]:
    """Return (bucket_name, illumination_fraction, age_in_days) for a given date."""
    obs_date = ephem.Date(dt)
    moon = ephem.Moon(obs_date)
    illum = moon.phase / 100.0  # 0..1

    prev_new = ephem.previous_new_moon(obs_date)
    age_days = obs_date - prev_new  # days since last new moon (0..~29.53)

    # 8 equal buckets across the ~29.53 day synodic cycle
    synodic = 29.530588
    idx = int((age_days / synodic) * 8) % 8
    bucket = PHASE_BUCKETS[idx]
    return bucket, illum, age_days


def waxing_or_waning(age_days: float) -> str:
    synodic = 29.530588
    return "Waxing" if age_days < synodic / 2 else "Waning"


# ---------------------------------------------------------------------------
# Data + analysis
# ---------------------------------------------------------------------------
def fetch_gold_history() -> pd.DataFrame:
    start = (datetime.utcnow() - timedelta(days=365 * LOOKBACK_YEARS)).strftime("%Y-%m-%d")
    df = yf.download(TICKER, start=start, progress=False, auto_adjust=True)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    if df.empty:
        raise RuntimeError(f"No data returned for {TICKER}")

    df = df[["Close"]].dropna().copy()
    df["fwd_return"] = df["Close"].shift(-FORWARD_DAYS) / df["Close"] - 1.0
    return df.dropna()


def annotate_moon_phases(df: pd.DataFrame) -> pd.DataFrame:
    buckets, illums, ages, regimes = [], [], [], []
    for dt in df.index:
        bucket, illum, age = moon_bucket_for_date(dt.to_pydatetime())
        buckets.append(bucket)
        illums.append(illum)
        ages.append(age)
        regimes.append(waxing_or_waning(age))
    df = df.copy()
    df["phase_bucket"] = buckets
    df["illum"] = illums
    df["moon_age"] = ages
    df["regime"] = regimes
    return df


def run_statistics(df: pd.DataFrame) -> dict:
    results = {}

    # Per-bucket stats
    bucket_stats = {}
    groups_for_anova = []
    for b in PHASE_BUCKETS:
        sub = df.loc[df["phase_bucket"] == b, "fwd_return"].dropna()
        if len(sub) >= MIN_SAMPLES_PER_BUCKET:
            bucket_stats[b] = {
                "n": len(sub),
                "mean": float(sub.mean()),
                "std": float(sub.std()),
            }
            groups_for_anova.append(sub.values)
    results["bucket_stats"] = bucket_stats

    # ANOVA across all buckets with enough samples
    if len(groups_for_anova) >= 2:
        f_stat, p_anova = stats.f_oneway(*groups_for_anova)
        results["anova_p"] = float(p_anova)
    else:
        results["anova_p"] = None

    # New Moon vs Full Moon t-test (the classic retail claim)
    new_ret = df.loc[df["phase_bucket"] == "New Moon", "fwd_return"].dropna()
    full_ret = df.loc[df["phase_bucket"] == "Full Moon", "fwd_return"].dropna()
    if len(new_ret) >= MIN_SAMPLES_PER_BUCKET and len(full_ret) >= MIN_SAMPLES_PER_BUCKET:
        t_stat, p_t = stats.ttest_ind(new_ret, full_ret, equal_var=False)
        results["new_vs_full_p"] = float(p_t)
        results["new_mean"] = float(new_ret.mean())
        results["full_mean"] = float(full_ret.mean())
    else:
        results["new_vs_full_p"] = None

    # Waxing vs Waning
    wax = df.loc[df["regime"] == "Waxing", "fwd_return"].dropna()
    wan = df.loc[df["regime"] == "Waning", "fwd_return"].dropna()
    t_stat2, p_t2 = stats.ttest_ind(wax, wan, equal_var=False)
    results["waxing_mean"] = float(wax.mean())
    results["waning_mean"] = float(wan.mean())
    results["waxing_waning_p"] = float(p_t2)

    return results


def build_verdict(current_bucket: str, stats_res: dict) -> tuple[str, str]:
    """Return (verdict_fa, confidence_note_fa)."""
    bstats = stats_res["bucket_stats"].get(current_bucket)
    anova_p = stats_res.get("anova_p")

    if not bstats:
        return "داده کافی برای این فاز وجود ندارد", "بدون سیگنال"

    mean_ret = bstats["mean"]
    significant = anova_p is not None and anova_p < ALPHA

    if mean_ret > 0.002:
        direction = "احتمال بیشتر ادامه یا آغاز روند صعودی"
    elif mean_ret < -0.002:
        direction = "احتمال بیشتر اصلاح یا فشار فروش"
    else:
        direction = "بدون تمایل جهت‌دار مشخص (نوسان بدون روند)"

    if significant:
        confidence = f"سطح معناداری آماری قابل قبول (ANOVA p={anova_p:.3f})"
    else:
        confidence = (
            f"سیگنال ضعیف / از نظر آماری معنادار نیست (ANOVA p="
            f"{anova_p:.3f})" if anova_p is not None else "داده ناکافی برای آزمون معناداری"
        )

    return direction, confidence


# ---------------------------------------------------------------------------
# Telegram
# ---------------------------------------------------------------------------
def send_telegram(message: str) -> None:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        log.error("Missing TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID env vars.")
        sys.exit(1)

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    resp = requests.post(url, json=payload, timeout=30)
    resp.raise_for_status()
    log.info("Telegram message sent successfully.")


# ---------------------------------------------------------------------------
# Message formatting
# ---------------------------------------------------------------------------
def format_message(current_bucket, illum, age, stats_res, direction, confidence, current_price) -> str:
    bucket_fa = PHASE_FA[current_bucket]
    emoji = PHASE_EMOJI[current_bucket]

    bstats = stats_res["bucket_stats"].get(current_bucket, {})
    n = bstats.get("n", 0)
    mean_pct = bstats.get("mean", 0) * 100

    nvf_p = stats_res.get("new_vs_full_p")
    nvf_line = f"مقایسه ماه‌نو/ماه‌کامل: p={nvf_p:.3f}" if nvf_p is not None else "مقایسه ماه‌نو/ماه‌کامل: داده ناکافی"

    ww_p = stats_res.get("waxing_waning_p")
    ww_line = (
        f"رو به رشد: {stats_res['waxing_mean']*100:+.2f}٪ | رو به کاهش: "
        f"{stats_res['waning_mean']*100:+.2f}٪ (p={ww_p:.3f})"
    )

    today_fa = datetime.utcnow().strftime("%Y-%m-%d")

    msg = (
        f"<b>🌙 گزارش هفتگی فاز ماه × طلا | SAINVEST_</b>\n"
        f"<i>{today_fa} (UTC)</i>\n\n"
        f"{emoji} <b>فاز فعلی:</b> {bucket_fa} ({illum*100:.0f}٪ روشنایی، سن {age:.1f} روز)\n"
        f"💰 <b>قیمت انس:</b> ${current_price:,.2f}\n\n"
        f"<b>📊 بازدهی تاریخی {FORWARD_DAYS} روزه در این فاز:</b>\n"
        f"میانگین: {mean_pct:+.2f}٪  |  نمونه: {n} مورد\n\n"
        f"<b>🔬 آزمون‌های آماری:</b>\n"
        f"{nvf_line}\n"
        f"{ww_line}\n\n"
        f"<b>🎯 نتیجه‌گیری:</b>\n"
        f"{direction}\n"
        f"<i>({confidence})</i>\n\n"
        f"⚠️ <i>این تحلیل صرفاً یک الگوی آماری تاریخی است و رابطه علّی اثبات‌شده‌ای "
        f"بین فاز ماه و قیمت طلا وجود ندارد. صرفاً به‌عنوان یک فیلتر کمکی در کنار "
        f"سایر تحلیل‌ها استفاده شود، نه سیگنال مستقل معاملاتی.</i>\n\n"
        f"#SAINVEST #Gold #MoonPhase"
    )
    return msg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    log.info("Fetching gold price history...")
    df = fetch_gold_history()

    log.info("Annotating moon phases for %d trading days...", len(df))
    df = annotate_moon_phases(df)

    log.info("Running statistical tests...")
    stats_res = run_statistics(df)

    now = datetime.utcnow()
    current_bucket, illum, age = moon_bucket_for_date(now)
    current_price = float(df["Close"].iloc[-1])

    direction, confidence = build_verdict(current_bucket, stats_res)

    message = format_message(
        current_bucket, illum, age, stats_res, direction, confidence, current_price
    )

    log.info("Sending report to Telegram...")
    send_telegram(message)
    log.info("Done.")


if __name__ == "__main__":
    main()
