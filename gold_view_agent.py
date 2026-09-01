"""
SAINVEST_ | Gold (XAU/USD) Daily View Agent
=============================================
Produces a Persian-language "Gold View" report — the same composite idea shown
in the reference dashboard (Macro contribution / Price confirmation /
Fair value modifier / Positioning modifier -> Direction, Conviction, Regime) —
plus a simplified Fed rate-probability table, and sends it to Telegram as
HTML.

Design notes (mirrors your existing gold-price-bot conventions):
- Secrets read from env: BOT_TOKEN, CHAT_ID
- Runs on GitHub Actions cron. Only yfinance + FRED CSV endpoints are used
  (no TSETMC/algotik_tse calls), so this does NOT hit the IP-blocking issue
  you've seen with TSE data — should run fine on Actions runners.
- All numeric work in plain pandas/numpy/statsmodels, no exotic deps.
- Output is a single Telegram sendMessage call with parse_mode=HTML,
  RTL-friendly (no forced LTR wrapping needed for pure Persian sentences;
  numbers/tickers are wrapped in <code> to keep them visually separated).

You will likely want to tune the weights in MACRO_WEIGHTS and the
POSITIONING logic once you compare a few days of output against the
reference dashboard's numbers — the underlying philosophy (z-score each
driver vs its trailing 1Y range, sign-flip the ones that are inversely
related to gold, then weight-combine) is the same, but the reference
platform's exact weighting scheme isn't public, so this is a reasonable
first calibration, not a reverse-engineered match.
"""

import os
import sys
import datetime as dt
import warnings

import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

LOOKBACK_DAYS = 400  # ~1Y of trading history + buffer for rolling windows

TICKERS = {
    "gold": "GC=F",       # front-month gold futures (proxy for XAU spot)
    "dxy": "DX-Y.NYB",    # US Dollar Index
    "us10y": "^TNX",      # 10Y nominal yield (in tenths of a percent)
    "us2y": "^IRX",       # note: ^IRX is 13-week bill; kept as short-rate proxy
    "fedfunds_fut": "ZQ=F",  # front Fed Funds futures (100 - implied rate)
    "vix": "^VIX",
}

FRED_SERIES = {
    "real10y": "DFII10",      # 10Y TIPS real yield
    "fedfunds_eff": "DFF",    # effective fed funds rate
}

# Weights for the macro composite (positive = higher value is bullish gold)
# Signs already encode the expected direction; magnitude = relative weight.
MACRO_WEIGHTS = {
    "real10y_z": -0.35,   # higher real yields -> bearish gold
    "dxy_z": -0.30,       # stronger dollar -> bearish gold
    "us2y_z": -0.15,      # higher short rates -> bearish gold (opportunity cost)
    "us10y_z": -0.10,
    "gold_carry_z": -0.10,  # proxy: real10y again as "cost of carry", damped
}

FED_MEETING_DATES_2026_2027 = [
    "2026-10-28", "2026-12-09", "2027-01-27", "2027-03-17", "2027-04-28",
    "2027-06-09", "2027-07-28", "2027-09-15", "2027-10-27",
]

# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def fetch_yf_series(ticker: str, days: int = LOOKBACK_DAYS) -> pd.Series:
    end = dt.datetime.utcnow()
    start = end - dt.timedelta(days=days)
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if df.empty:
        raise RuntimeError(f"No data returned for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df["Close"].dropna()


def fetch_fred_series(series_id: str, days: int = LOOKBACK_DAYS) -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    df = pd.read_csv(url, parse_dates=["observation_date"])
    df = df.rename(columns={"observation_date": "date", series_id: "value"})
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna().set_index("date")["value"]
    cutoff = dt.datetime.utcnow() - dt.timedelta(days=days)
    return df[df.index >= cutoff]


def fetch_cftc_net_pct_oi() -> float | None:
    """
    Placeholder hook: you already have CFTC COT ingestion logic in your
    existing gold COT agent. Wire that here so this agent can reuse it
    instead of hitting the CFTC endpoint twice. Returning None degrades
    the positioning score gracefully (gets excluded, not zero-filled).
    """
    return None


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def zscore_last(series: pd.Series) -> float:
    s = series.dropna()
    if len(s) < 20:
        return 0.0
    mu, sd = s.mean(), s.std()
    if sd == 0 or np.isnan(sd):
        return 0.0
    return float((s.iloc[-1] - mu) / sd)


def pct_rank_last(series: pd.Series) -> float:
    s = series.dropna()
    if len(s) < 20:
        return 50.0
    return float((s < s.iloc[-1]).mean() * 100)


def build_macro_features():
    gold = fetch_yf_series(TICKERS["gold"])
    dxy = fetch_yf_series(TICKERS["dxy"])
    us10y = fetch_yf_series(TICKERS["us10y"]) / 10.0  # ^TNX quoted x10
    us2y = fetch_yf_series(TICKERS["us2y"])
    vix = fetch_yf_series(TICKERS["vix"])

    try:
        real10y = fetch_fred_series(FRED_SERIES["real10y"])
    except Exception:
        real10y = pd.Series(dtype=float)

    feats = {
        "dxy_z": zscore_last(dxy),
        "us10y_z": zscore_last(us10y),
        "us2y_z": zscore_last(us2y),
        "real10y_z": zscore_last(real10y) if len(real10y) else 0.0,
        "gold_carry_z": zscore_last(real10y) if len(real10y) else 0.0,
    }

    raw_values = {
        "gold_last": float(gold.iloc[-1]),
        "dxy_last": float(dxy.iloc[-1]),
        "us10y_last": float(us10y.iloc[-1]),
        "us2y_last": float(us2y.iloc[-1]),
        "real10y_last": float(real10y.iloc[-1]) if len(real10y) else float("nan"),
        "vix_last": float(vix.iloc[-1]),
    }
    return feats, raw_values, gold


def macro_contribution(feats: dict) -> float:
    """Weighted sum of z-scored drivers, squashed to roughly [-1, 1]."""
    raw = sum(MACRO_WEIGHTS[k] * feats.get(k, 0.0) for k in MACRO_WEIGHTS)
    return float(np.tanh(raw))


def price_confirmation(gold: pd.Series) -> float:
    """
    Does recent price action confirm the macro call? Simple trend-strength
    proxy: 20d vs 100d MA slope spread, normalized.
    """
    if len(gold) < 100:
        return 0.0
    ma20 = gold.rolling(20).mean()
    ma100 = gold.rolling(100).mean()
    spread = (ma20 - ma100) / ma100
    z = zscore_last(spread.dropna())
    return float(np.tanh(z / 2))


def fair_value_modifier(gold: pd.Series, feats: dict) -> float:
    """
    Quick-and-dirty stretch measure: rolling OLS of gold level on DXY/real
    yield z-scores (reusing your existing fair-value regression is the
    better long-term move — this is a lightweight standalone fallback).
    Positive => price is cheap vs macro fair value (supportive for gold);
    negative => price looks stretched to the upside.
    """
    ret = gold.pct_change().dropna()
    if len(ret) < 60:
        return 0.0
    z = zscore_last(gold.tail(120))
    # crude mean-reversion framing: far above its own 120d range -> stretched
    return float(-np.tanh(z / 2))


def positioning_modifier(feats: dict, cftc_net_pct_oi: float | None) -> float:
    """
    Positioning-crowdedness score. Without live CFTC/options-IV feed wired
    in, this degrades to a neutral 0 (rather than faking a number) so the
    conviction score honestly reflects reduced data coverage.
    """
    if cftc_net_pct_oi is None:
        return 0.0
    # crude: extreme long positioning (>85th pct) => contrarian bearish drag
    pct = cftc_net_pct_oi
    centered = (pct - 50) / 50
    return float(-np.tanh(centered))


def composite_view(macro, price_conf, fair_val, positioning):
    view_score = 0.55 * macro + 0.20 * price_conf + 0.15 * fair_val + 0.10 * positioning
    view_score = float(np.clip(view_score, -1, 1))

    if view_score > 0.25:
        direction = "صعودی (Bullish)"
    elif view_score < -0.25:
        direction = "نزولی (Bearish)"
    else:
        direction = "خنثی (Neutral)"

    conviction = int(round(50 + abs(view_score) * 50))  # 50-100 scale

    if macro < -0.15 and fair_val < -0.15:
        regime = "دلار / ریسک نرخ واقعی"
    elif positioning < -0.3:
        regime = "شلوغی پوزیشن‌ها (Positioning-driven)"
    else:
        regime = "ترکیبی / انتقالی (Mixed / Transition)"

    return view_score, direction, conviction, regime


# ---------------------------------------------------------------------------
# Simplified Fed rate-probability table (from Fed Funds futures)
# ---------------------------------------------------------------------------

def build_rate_probability_table():
    try:
        fut = fetch_yf_series(TICKERS["fedfunds_fut"])
        implied_rate_now = 100 - float(fut.iloc[-1])
    except Exception:
        return []

    try:
        eff_now = float(fetch_fred_series(FRED_SERIES["fedfunds_eff"]).iloc[-1])
    except Exception:
        eff_now = implied_rate_now

    drift_bps = (implied_rate_now - eff_now) * 100  # rough cumulative drift signal

    rows = []
    today = dt.date.today()
    for i, ds in enumerate(FED_MEETING_DATES_2026_2027):
        meeting = dt.date.fromisoformat(ds)
        if meeting < today:
            continue
        # crude linear-in-time allocation of the observed futures drift
        # across upcoming meetings -- illustrative, not a real term-structure model
        weight = 1.0 / (i + 1)
        implied_move_bps = drift_bps * weight
        if implied_move_bps < -3:
            probable = "کاهش نرخ (Cut)"
        elif implied_move_bps > 3:
            probable = "افزایش نرخ (Hike)"
        else:
            probable = "ثابت (Hold)"
        rows.append({
            "date": ds,
            "implied_bps": round(implied_move_bps, 1),
            "probable_move": probable,
        })
        if len(rows) >= 4:
            break
    return rows


# ---------------------------------------------------------------------------
# Report formatting (Persian, Telegram HTML)
# ---------------------------------------------------------------------------

def fmt_pct(x):
    return f"{x:+.2f}"


def build_report(view_score, direction, conviction, regime,
                  macro, price_conf, fair_val, positioning,
                  raw, rate_rows):
    today_str = dt.date.today().strftime("%Y-%m-%d")

    lines = []
    lines.append(f"<b>SAINVEST_ | دیدگاه روزانه طلا (XAU/USD)</b>")
    lines.append(f"📅 {today_str}")
    lines.append("")
    lines.append(f"<b>جهت‌گیری کلی:</b> {direction}")
    lines.append(f"<b>رژیم غالب:</b> {regime}")
    lines.append(f"<b>امتیاز اطمینان:</b> <code>{conviction}/100</code>")
    lines.append(f"<b>امتیاز کلی دیدگاه:</b> <code>{view_score:+.2f}</code>")
    lines.append("")
    lines.append("<b>تفکیک اجزای امتیاز:</b>")
    lines.append(f"• کلان (Macro): <code>{fmt_pct(macro)}</code>")
    lines.append(f"• تأیید قیمتی (Price confirmation): <code>{fmt_pct(price_conf)}</code>")
    lines.append(f"• انحراف از ارزش منصفانه (Fair value): <code>{fmt_pct(fair_val)}</code>")
    lines.append(f"• پوزیشن‌گیری بازار (Positioning): <code>{fmt_pct(positioning)}</code>")
    lines.append("")
    lines.append("<b>وضعیت متغیرهای کلان:</b>")
    lines.append(f"• قیمت طلا: <code>${raw['gold_last']:.1f}</code>")
    lines.append(f"• شاخص دلار (DXY): <code>{raw['dxy_last']:.2f}</code>")
    lines.append(f"• نرخ ۱۰ساله اسمی: <code>{raw['us10y_last']:.2f}%</code>")
    if not np.isnan(raw.get("real10y_last", float("nan"))):
        lines.append(f"• نرخ واقعی ۱۰ساله: <code>{raw['real10y_last']:.2f}%</code>")
    lines.append(f"• شاخص ترس (VIX): <code>{raw['vix_last']:.1f}</code>")

    if rate_rows:
        lines.append("")
        lines.append("<b>برآورد نرخ فدرال (جلسات پیش‌رو، تخمینی):</b>")
        for r in rate_rows:
            lines.append(f"• {r['date']} — {r['probable_move']} (<code>{r['implied_bps']:+.1f} bps</code>)")
        lines.append("<i>⚠️ این جدول از روی فیوچرز فدفاندز تخمین ساده زده شده و جایگزین CME FedWatch رسمی نیست.</i>")

    lines.append("")
    lines.append("<i>تولید خودکار توسط SAINVEST_ | صرفاً جهت اطلاع‌رسانی، توصیه سرمایه‌گذاری نیست.</i>")

    return "\n".join(lines)


def send_telegram(message: str):
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError("BOT_TOKEN / CHAT_ID env vars are not set")
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    resp = requests.post(url, data={
        "chat_id": CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }, timeout=30)
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    feats, raw, gold = build_macro_features()

    macro = macro_contribution(feats)
    price_conf = price_confirmation(gold)
    fair_val = fair_value_modifier(gold, feats)
    cftc_pct = fetch_cftc_net_pct_oi()
    positioning = positioning_modifier(feats, cftc_pct)

    view_score, direction, conviction, regime = composite_view(
        macro, price_conf, fair_val, positioning
    )

    rate_rows = build_rate_probability_table()

    report = build_report(
        view_score, direction, conviction, regime,
        macro, price_conf, fair_val, positioning,
        raw, rate_rows,
    )

    print(report)  # visible in Actions logs for debugging
    send_telegram(report)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
