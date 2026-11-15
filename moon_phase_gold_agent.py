#!/usr/bin/env python3
"""
Moon Phase <-> Gold (XAU/USD) Correlation Agent  (v2 - statistically hardened)
===============================================================================
Part of the SAINVEST_ automated financial intelligence system.

What changed vs v1 (and why the output is more accurate)
---------------------------------------------------------
1. Excess return, not raw return.
   v1 judged a phase by its raw mean 5-day return (> +0.2% => "bullish"), but
   gold has a positive drift of its own, so almost every phase looked bullish.
   v2 measures each phase against the unconditional (all-days) mean.

2. Phase buckets are now CENTERED on the real principal phases.
   v1 labelled days 0-3.7 after the new moon as "New Moon", i.e. the label
   was shifted by half a bucket. v2 centers "New Moon" on age 0, "First
   Quarter" on age ~7.4, "Full Moon" on ~14.8, etc.

3. Honest p-values for overlapping returns.
   5-day forward returns of consecutive days overlap heavily, so ANOVA /
   t-tests (which assume independence) hugely overstate significance.
   v2 uses a circular-shift permutation test: the return series is rotated
   against the lunar-phase series thousands of times, which keeps the
   autocorrelation/volatility clustering of gold intact and builds the null
   distribution from real data.

4. Multiple-comparison control.
   Looking at 8 phases and reporting the best one is p-hacking. The current
   phase is tested with a max-|z| permutation (family-wise error control).

5. Cluster bootstrap CI per lunar cycle (cycles are the independent unit),
   plus year-by-year stability and multi-horizon consistency.

6. Harmonic (cos/sin) regression: a more powerful 2-parameter test for a
   smooth monthly cycle than the 8-bucket ANOVA.

7. New verdict logic: a 4-point checklist. "Bullish/bearish tilt" is only
   stated when the evidence passes; otherwise the verdict is "no signal"
   (v1 said "probably continues up" even with ANOVA p=0.53).

8. Upcoming new / full moon dates added.

Environment variables (same as other SAINVEST_ agents):
    BOT_TOKEN, CHAT_ID
Dependencies: yfinance pandas numpy scipy ephem requests  (unchanged)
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

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [moon-gold] %(levelname)s: %(message)s",
)
log = logging.getLogger("moon_gold_agent")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
TICKER = "GC=F"
LOOKBACK_YEARS = 20            # more lunar cycles => more statistical power
FORWARD_DAYS = 5               # primary horizon (trading days)
ROBUST_HORIZONS = (1, 5, 10)   # sign-consistency check only (no p-hacking)
N_PERM = 3000                  # circular-shift permutations
N_BOOT = 3000                  # cycle-level bootstrap resamples
ALPHA = 0.10                   # soft significance threshold
MIN_YEARS_FOR_STABILITY = 8
STABILITY_THRESHOLD = 0.65     # share of years with the same sign as overall
SEED = 42

SYNODIC = 29.530588
CLOSE_HOUR_UTC = 18.5          # COMEX gold settlement ~ 13:30 ET

BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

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
# Moon math
# ---------------------------------------------------------------------------
def bucket_index(age_days: float) -> int:
    """8 buckets CENTERED on the principal phases (New=0, 1stQ=2, Full=4, LastQ=6)."""
    return int(np.floor(age_days / SYNODIC * 8 + 0.5)) % 8


def moon_state(dt_utc: datetime):
    """Return (age_days, illumination 0..1, cycle_id) for a naive UTC datetime."""
    d = ephem.Date(dt_utc)
    prev_new = ephem.previous_new_moon(d)
    age = float(d - prev_new)
    illum = ephem.Moon(d).phase / 100.0
    return age, illum, int(float(prev_new))


def next_events(now: datetime):
    d = ephem.Date(now)
    nn = ephem.next_new_moon(d).datetime()
    nf = ephem.next_full_moon(d).datetime()
    return nn, nf


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def fetch_gold_history() -> pd.DataFrame:
    start = (datetime.utcnow() - timedelta(days=int(365.25 * LOOKBACK_YEARS))).strftime("%Y-%m-%d")
    df = yf.download(TICKER, start=start, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if df.empty:
        raise RuntimeError(f"No data returned for {TICKER}")
    df = df[["Close"]].dropna().copy()
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    return df


def annotate(df: pd.DataFrame) -> pd.DataFrame:
    """Add moon phase columns and forward returns for all horizons."""
    df = df.copy()
    ages, illums, cycles, buckets = [], [], [], []
    for ts in df.index:
        dt = ts.to_pydatetime() + timedelta(hours=CLOSE_HOUR_UTC)
        age, illum, cyc = moon_state(dt)
        ages.append(age)
        illums.append(illum)
        cycles.append(cyc)
        buckets.append(bucket_index(age))
    df["age"] = ages
    df["illum"] = illums
    df["cycle"] = cycles
    df["bucket"] = buckets
    df["waxing"] = df["age"] < SYNODIC / 2
    df["theta"] = 2 * np.pi * df["age"] / SYNODIC
    df["year"] = df.index.year
    for h in sorted(set(ROBUST_HORIZONS) | {FORWARD_DAYS}):
        df[f"fwd_{h}"] = df["Close"].shift(-h) / df["Close"] - 1.0
    return df


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def _stats_for_series(r, b, counts, mu, sd, sst, A, X, wax, nm, fl):
    """All test statistics for one (possibly rotated) return vector."""
    sums = np.bincount(b, weights=r, minlength=8)
    means = sums / counts
    z = (means - mu) / (sd / np.sqrt(counts))
    eta2 = float((counts * (means - mu) ** 2).sum() / sst)

    beta = A @ r
    ssr = float(((r - X @ beta) ** 2).sum())
    r2 = 1.0 - ssr / sst

    ww = float(r[wax].mean() - r[~wax].mean())
    nf = float(means[nm] - means[fl])
    return means, z, eta2, r2, beta, ww, nf


def permutation_suite(d: pd.DataFrame, rng) -> dict:
    """Observed statistics + circular-shift permutation nulls."""
    r = d[f"fwd_{FORWARD_DAYS}"].values.astype(float)
    b = d["bucket"].values.astype(int)
    th = d["theta"].values
    wax = d["waxing"].values.astype(bool)
    n = len(r)

    counts = np.bincount(b, minlength=8).astype(float)
    counts[counts == 0] = np.nan

    mu = float(r.mean())
    sd = float(r.std(ddof=1))
    sst = float(((r - mu) ** 2).sum())

    X = np.column_stack([np.ones(n), np.cos(th), np.sin(th)])
    A = np.linalg.pinv(X)

    obs_means, obs_z, obs_eta2, obs_r2, obs_beta, obs_ww, obs_nf = _stats_for_series(
        r, b, counts, mu, sd, sst, A, X, wax, 0, 4
    )

    min_shift = max(60, n // 20)
    eta2_p = np.empty(N_PERM)
    r2_p = np.empty(N_PERM)
    maxz_p = np.empty(N_PERM)
    ww_p = np.empty(N_PERM)
    nf_p = np.empty(N_PERM)
    for i in range(N_PERM):
        k = int(rng.integers(min_shift, n - min_shift))
        rr = np.roll(r, k)
        _, z, e, r2, _, ww, nf = _stats_for_series(rr, b, counts, mu, sd, sst, A, X, wax, 0, 4)
        eta2_p[i] = e
        r2_p[i] = r2
        maxz_p[i] = np.nanmax(np.abs(z))
        ww_p[i] = abs(ww)
        nf_p[i] = abs(nf)

    def pv(obs, perm):
        return float((1 + np.sum(perm >= obs)) / (1 + len(perm)))

    # phase angle (in lunar-age days) where the fitted harmonic peaks
    peak_age = (np.arctan2(obs_beta[2], obs_beta[1]) / (2 * np.pi) * SYNODIC) % SYNODIC

    return {
        "mu": mu, "sd": sd, "n": n,
        "bucket_means": obs_means, "bucket_z": obs_z,
        "bucket_counts": counts,
        "eta2": obs_eta2, "p_eta2": pv(obs_eta2, eta2_p),
        "harm_r2": obs_r2, "p_harm": pv(obs_r2, r2_p),
        "harm_peak_age": float(peak_age),
        "p_adj_bucket": [pv(abs(obs_z[j]), maxz_p) if not np.isnan(obs_z[j]) else np.nan for j in range(8)],
        "wax_wan_diff": obs_ww, "p_wax_wan": pv(abs(obs_ww), ww_p),
        "new_full_diff": obs_nf, "p_new_full": pv(abs(obs_nf), nf_p),
    }


def cycle_bootstrap_ci(d: pd.DataFrame, bucket: int, mu: float, rng):
    """90% CI of the bucket's mean excess return, resampling lunar cycles."""
    sub = d[d["bucket"] == bucket]
    cyc_means = (sub.groupby("cycle")[f"fwd_{FORWARD_DAYS}"].mean() - mu).values
    c = len(cyc_means)
    if c < 5:
        return None, c
    idx = rng.integers(0, c, size=(N_BOOT, c))
    boots = cyc_means[idx].mean(axis=1)
    return (float(np.percentile(boots, 5)), float(np.percentile(boots, 95))), c


def yearly_stability(d: pd.DataFrame, bucket: int, mu: float):
    sub = d[d["bucket"] == bucket]
    by_year = sub.groupby("year")[f"fwd_{FORWARD_DAYS}"].agg(["mean", "count"])
    by_year = by_year[by_year["count"] >= 3]
    if len(by_year) == 0:
        return 0, 0
    excess = by_year["mean"] - mu
    overall_sign = np.sign(sub[f"fwd_{FORWARD_DAYS}"].mean() - mu)
    same = int((np.sign(excess) == overall_sign).sum())
    return same, int(len(by_year))


def horizon_consistency(df: pd.DataFrame, bucket: int) -> dict:
    out = {}
    for h in sorted(set(ROBUST_HORIZONS) | {FORWARD_DAYS}):
        col = df[f"fwd_{h}"].dropna()
        in_b = df.loc[col.index, "bucket"] == bucket
        if in_b.sum() >= 20:
            out[h] = float(col[in_b].mean() - col.mean())
    return out


def analyse(df: pd.DataFrame, current_bucket: int) -> dict:
    rng = np.random.default_rng(SEED)
    d = df.dropna(subset=[f"fwd_{FORWARD_DAYS}"]).copy()

    res = permutation_suite(d, rng)
    mu = res["mu"]

    sub = d[d["bucket"] == current_bucket][f"fwd_{FORWARD_DAYS}"]
    res["cur_n"] = int(len(sub))
    res["cur_cycles"] = int(d[d["bucket"] == current_bucket]["cycle"].nunique())
    res["cur_mean"] = float(sub.mean())
    res["cur_median"] = float(sub.median())
    res["cur_excess"] = float(sub.mean() - mu)
    res["cur_hit"] = float((sub > 0).mean())
    res["base_hit"] = float((d[f"fwd_{FORWARD_DAYS}"] > 0).mean())
    res["ci"], _ = cycle_bootstrap_ci(d, current_bucket, mu, rng)
    res["years_same"], res["years_total"] = yearly_stability(d, current_bucket, mu)
    res["horizons"] = horizon_consistency(df, current_bucket)
    res["p_adj_cur"] = float(res["p_adj_bucket"][current_bucket])
    return res


def build_verdict(res: dict):
    """4-point evidence checklist -> (score, checks, verdict_text, direction)."""
    c1 = res["p_eta2"] < ALPHA
    c2 = (not np.isnan(res["p_adj_cur"])) and res["p_adj_cur"] < ALPHA
    ci = res["ci"]
    c3 = ci is not None and (ci[0] > 0 or ci[1] < 0)
    yt, ys = res["years_total"], res["years_same"]
    c4 = yt >= MIN_YEARS_FOR_STABILITY and (ys / yt) >= STABILITY_THRESHOLD

    checks = [
        (c1, f"آزمون کلی هشت فاز (چرخه واقعاً اثری دارد؟) p={res['p_eta2']:.3f}"),
        (c2, f"فاز فعلی پس از تصحیح چندمقایسه‌ای p={res['p_adj_cur']:.3f}"),
        (c3, "بازه بوت‌استرپ ۹۰٪ بازده مازاد صفر را شامل نمی‌شود"),
        (c4, f"ثبات سالانه: {ys} از {yt} سال هم‌جهت (حداقل {int(STABILITY_THRESHOLD*100)}٪)"),
    ]
    score = sum(1 for ok, _ in checks if ok)

    up = res["cur_excess"] > 0
    if score == 4:
        txt = ("شواهد آماری قابل‌اعتنا: بازده ۵ روزه پس از این فاز "
               + ("بالاتر" if up else "پایین‌تر")
               + " از میانگین کل بوده است (همچنان فقط یک فیلتر کمکی).")
    elif score == 3:
        txt = ("سیگنال ضعیف: یک معیار رد شده؛ تمایل "
               + ("صعودی" if up else "نزولی")
               + " جزئی دیده می‌شود ولی برای تصمیم‌گیری کافی نیست.")
    else:
        txt = ("بدون سیگنال معنادار: رفتار طلا در این فاز از نوسان تصادفی قابل تفکیک نیست "
               "و از فاز ماه نباید جهت‌گیری استخراج شود.")
    return score, checks, txt


# ---------------------------------------------------------------------------
# Telegram
# ---------------------------------------------------------------------------
def send_telegram(message: str) -> None:
    if not BOT_TOKEN or not CHAT_ID:
        log.error("Missing BOT_TOKEN / CHAT_ID env vars.")
        sys.exit(1)
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    resp = requests.post(url, json=payload, timeout=30)
    if resp.status_code != 200:
        log.error("Telegram error: %s", resp.text)
    resp.raise_for_status()
    log.info("Telegram message sent successfully.")


# ---------------------------------------------------------------------------
# Message
# ---------------------------------------------------------------------------
def fp(x, nd=2):
    return f"{x * 100:+.{nd}f}٪"


def format_message(now, cur_bucket_idx, age, illum, price, last_date, res, score, checks, verdict):
    name = PHASE_BUCKETS[cur_bucket_idx]
    fa, emoji = PHASE_FA[name], PHASE_EMOJI[name]

    nn, nf = next_events(now)
    d_nn = (nn - now).total_seconds() / 86400
    d_nf = (nf - now).total_seconds() / 86400

    ci = res["ci"]
    ci_txt = f"[{fp(ci[0])} ، {fp(ci[1])}]" if ci else "نامشخص"

    hz = res["horizons"]
    hz_txt = " | ".join(f"{h} روزه {fp(v)}" for h, v in sorted(hz.items())) or "نامشخص"

    checks_txt = "\n".join(f"{'✅' if ok else '❌'} {t}" for ok, t in checks)

    harm_line = (
        f"• مدل هارمونیک (یک موج ماهانه): R²={res['harm_r2']*100:.2f}٪ ، p={res['p_harm']:.3f}"
    )
    if res["p_harm"] < ALPHA:
        harm_line += f" (اوج بازده نزدیک سن ماه ≈ {res['harm_peak_age']:.0f} روز)"

    low_n_note = ""
    if res["cur_cycles"] < 60:
        low_n_note = "\n⚠️ تعداد چرخه‌های این فاز کم است؛ نتایج را با احتیاط بخوانید."

    msg = (
        f"<b>🌙 گزارش هفتگی فاز ماه × طلا | SAINVEST_</b>\n"
        f"<i>{now.strftime('%Y-%m-%d')} (UTC) | آخرین داده قیمت: {last_date}</i>\n\n"
        f"{emoji} <b>فاز فعلی:</b> {fa} (روشنایی {illum*100:.0f}٪، سن ماه {age:.1f} روز)\n"
        f"💰 <b>قیمت انس (GC=F):</b> ${price:,.2f}\n"
        f"🔭 ماه نو بعدی: {nn.strftime('%Y-%m-%d')} ({d_nn:.0f} روز دیگر) | "
        f"ماه کامل بعدی: {nf.strftime('%Y-%m-%d')} ({d_nf:.0f} روز دیگر)\n\n"
        f"<b>📊 بازده {FORWARD_DAYS} روزه پس از این فاز ({LOOKBACK_YEARS} سال، {res['cur_cycles']} چرخه ماه)</b>\n"
        f"• میانگین این فاز: {fp(res['cur_mean'])} | میانگین همه روزها: {fp(res['mu'])}\n"
        f"• <b>بازده مازاد نسبت به میانگین کل: {fp(res['cur_excess'])}</b>\n"
        f"• بازه اطمینان ۹۰٪ (بوت‌استرپ روی چرخه‌ها): {ci_txt}\n"
        f"• درصد موارد مثبت: {res['cur_hit']*100:.0f}٪ (در کل روزها: {res['base_hit']*100:.0f}٪)\n"
        f"• بازده مازاد در افق‌های مختلف: {hz_txt}\n\n"
        f"<b>🔬 آزمون‌های آماری (جایگشت دایره‌ای؛ مناسب بازده‌های هم‌پوشان)</b>\n"
        f"{harm_line}\n"
        f"• ماه نو در برابر ماه کامل: اختلاف {fp(res['new_full_diff'])} ، p={res['p_new_full']:.3f}\n"
        f"• رو به رشد در برابر رو به کاهش: اختلاف {fp(res['wax_wan_diff'])} ، p={res['p_wax_wan']:.3f}\n\n"
        f"<b>🧾 چک‌لیست اعتبار سیگنال ({score}/4)</b>\n"
        f"{checks_txt}\n\n"
        f"<b>🎯 نتیجه‌گیری:</b>\n{verdict}{low_n_note}\n\n"
        f"⚠️ <i>این گزارش یک آزمون آماری تاریخی است و رابطه علّی اثبات‌شده‌ای بین فاز ماه و قیمت طلا "
        f"وجود ندارد. فقط به‌عنوان فیلتر کمکی در کنار سایر تحلیل‌ها استفاده شود.</i>\n\n"
        f"#SAINVEST #Gold #MoonPhase"
    )
    return msg


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    log.info("Fetching gold price history...")
    raw = fetch_gold_history()

    log.info("Annotating moon phases for %d trading days...", len(raw))
    df = annotate(raw)

    now = datetime.utcnow()
    age, illum, _ = moon_state(now)
    cur_bucket = bucket_index(age)

    log.info("Running permutation / bootstrap analysis (%d perms)...", N_PERM)
    res = analyse(df, cur_bucket)
    score, checks, verdict = build_verdict(res)

    price = float(df["Close"].iloc[-1])
    last_date = df.index[-1].strftime("%Y-%m-%d")

    message = format_message(now, cur_bucket, age, illum, price, last_date, res, score, checks, verdict)
    print(message)

    log.info("Sending report to Telegram...")
    send_telegram(message)
    log.info("Done.")


if __name__ == "__main__":
    main()
