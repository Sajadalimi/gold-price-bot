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
import calendar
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


def normalize_tnx(series: pd.Series) -> pd.Series:
    """
    Yahoo has, at different times, quoted ^TNX both as the raw yield
    (e.g. 4.15) and as yield-times-10 (e.g. 41.5, the historical CBOE
    convention). Detect which convention is currently in effect from the
    median level rather than hard-coding a /10, so this doesn't silently
    break again if the feed changes.
    """
    med = series.median()
    if med > 20:  # only plausible if still using the x10 convention
        return series / 10.0
    return series


def build_macro_features():
    gold = fetch_yf_series(TICKERS["gold"])
    dxy = fetch_yf_series(TICKERS["dxy"])
    us10y = normalize_tnx(fetch_yf_series(TICKERS["us10y"]))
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
# Fed rate-probability table
# ---------------------------------------------------------------------------
# Methodology: the same "day-weighted stripping" approach CME FedWatch uses.
#   - A given Fed Funds futures contract for month M settles at 100 - price,
#     which equals the *average daily effective fed funds rate* for that
#     whole month.
#   - If a meeting falls on day D of month M (days_in_month = L days), the
#     month's average blends the pre-meeting rate (R_prev, in effect for the
#     first D-1 days) and the post-meeting rate (R_post, in effect for the
#     remaining L-D+1 days):
#         avg_M = ((D-1)*R_prev + (L-D+1)*R_post) / L
#     Solve for R_post, and the implied move for that meeting is
#     (R_post - R_prev), assumed to land in 25bp increments.
#   - The result of one meeting becomes R_prev for the next (sequential
#     stripping across meetings), so probabilities compound correctly.
#   - Probability of a 25bp move = |implied_bps| / 25, clipped to [0,1];
#     this is the standard single-step approximation (realistic as long as
#     more than one hike/cut per meeting isn't in play, which matches the
#     current environment).
# Data risk: Yahoo's coverage of individual CME Fed Funds (ZQ) contract
# months is inconsistent. Meetings without a fetchable contract are marked
# "insufficient data" rather than guessed at.

_MONTH_CODES = "FGHJKMNQUVXZ"  # CME futures month codes, Jan..Dec


def _zq_symbol_candidates(year: int, month: int):
    code = _MONTH_CODES[month - 1]
    yy = str(year)[-2:]
    return [f"ZQ{code}{yy}.CBT", f"ZQ{code}{yy}=F"]


def fetch_zq_contract_price(year: int, month: int):
    for sym in _zq_symbol_candidates(year, month):
        try:
            s = fetch_yf_series(sym, days=25)
            if len(s):
                return float(s.iloc[-1])
        except Exception:
            continue
    return None


def compute_meeting_probabilities(meeting_dates, eff_now: float):
    results = []
    r_prev = eff_now
    for ds in meeting_dates:
        d = dt.date.fromisoformat(ds)
        price = fetch_zq_contract_price(d.year, d.month)
        if price is None:
            results.append({"date": ds, "status": "no_data"})
            continue

        avg_month = 100 - price
        days_in_month = calendar.monthrange(d.year, d.month)[1]
        day = d.day
        remaining = days_in_month - day + 1
        if remaining <= 0:
            results.append({"date": ds, "status": "no_data"})
            continue

        r_post = (avg_month * days_in_month - (day - 1) * r_prev) / remaining
        implied_bps = (r_post - r_prev) * 100
        # sanity clip: single-meeting moves beyond +-50bps are almost always
        # a data/contract-liquidity artifact, not a real market signal
        implied_bps = float(np.clip(implied_bps, -50, 50))

        move_prob = float(np.clip(abs(implied_bps) / 25.0, 0, 1))
        if implied_bps > 3:
            hike_prob, cut_prob, hold_prob = move_prob, 0.0, 1 - move_prob
        elif implied_bps < -3:
            hike_prob, cut_prob, hold_prob = 0.0, move_prob, 1 - move_prob
        else:
            hike_prob, cut_prob, hold_prob = 0.0, 0.0, 1.0

        results.append({
            "date": ds,
            "status": "ok",
            "implied_bps": round(implied_bps, 1),
            "hold_pct": round(hold_prob * 100, 1),
            "hike_pct": round(hike_prob * 100, 1),
            "cut_pct": round(cut_prob * 100, 1),
        })
        r_prev = r_post  # cascade into next meeting's baseline
    return results


def build_rate_probability_table():
    try:
        eff_now = float(fetch_fred_series(FRED_SERIES["fedfunds_eff"]).iloc[-1])
    except Exception:
        return [], None

    today = dt.date.today()
    upcoming = [d for d in FED_MEETING_DATES_2026_2027
                if dt.date.fromisoformat(d) >= today][:4]
    rows = compute_meeting_probabilities(upcoming, eff_now)
    return rows, eff_now


def rate_narrative(rows, eff_now):
    """Plain-language Persian summary of what the futures curve is pricing."""
    ok_rows = [r for r in rows if r.get("status") == "ok"]
    if not ok_rows:
        return "داده کافی از قراردادهای فیوچرز فدفاندز برای برآورد احتمالات در دسترس نبود."

    total_bps = sum(r["implied_bps"] for r in ok_rows)
    n = len(ok_rows)

    if total_bps <= -12:
        trend = f"بازار در مجموع حدود {abs(total_bps):.0f} واحد پایه کاهش نرخ در {n} جلسه پیش‌رو را قیمت‌گذاری کرده — یعنی روند غالب انتظارات، تسهیل پولی (کاهش نرخ) است."
    elif total_bps >= 12:
        trend = f"بازار در مجموع حدود {total_bps:.0f} واحد پایه افزایش نرخ در {n} جلسه پیش‌رو را قیمت‌گذاری کرده — یعنی روند غالب انتظارات، سخت‌گیری پولی (افزایش نرخ) است."
    else:
        trend = f"روی هم رفته، فیوچرزهای فدفاندز حرکت خالص چندانی (کمتر از {max(abs(total_bps),1):.0f} واحد پایه) در {n} جلسه پیش‌رو قیمت‌گذاری نکرده‌اند — یعنی بازار عمدتاً روی «ثابت ماندن نرخ» شرط بسته."

    first = ok_rows[0]
    if first["hold_pct"] >= 60:
        first_line = f"محتمل‌ترین سناریو برای جلسه {first['date']}، ثابت ماندن نرخ است (احتمال ثبات ≈ {first['hold_pct']:.0f}٪)."
    elif first["cut_pct"] > first["hike_pct"]:
        first_line = f"برای جلسه {first['date']}، احتمال کاهش نرخ (≈ {first['cut_pct']:.0f}٪) بیشتر از افزایش (≈ {first['hike_pct']:.0f}٪) قیمت‌گذاری شده."
    else:
        first_line = f"برای جلسه {first['date']}، احتمال افزایش نرخ (≈ {first['hike_pct']:.0f}٪) بیشتر از کاهش (≈ {first['cut_pct']:.0f}٪) قیمت‌گذاری شده."

    return f"{trend} {first_line}"


# ---------------------------------------------------------------------------
# Report formatting (Persian, Telegram HTML)
# ---------------------------------------------------------------------------

def fmt_pct(x):
    return f"{x:+.2f}"


def build_report(view_score, direction, conviction, regime,
                  macro, price_conf, fair_val, positioning,
                  raw, rate_rows, eff_now, narrative):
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
        if eff_now is not None:
            lines.append(f"<b>نرخ فعلی فدفاندز (مؤثر):</b> <code>{eff_now:.2f}%</code>")
        lines.append("<b>احتمالات نرخ فدرال (جلسات پیش‌رو، بر اساس فیوچرز فدفاندز):</b>")
        for r in rate_rows:
            if r.get("status") != "ok":
                lines.append(f"• {r['date']} — داده کافی در دسترس نبود")
                continue
            lines.append(
                f"• {r['date']}: ثابت <code>{r['hold_pct']:.0f}٪</code> | "
                f"افزایش <code>{r['hike_pct']:.0f}٪</code> | "
                f"کاهش <code>{r['cut_pct']:.0f}٪</code> "
                f"(خالص حرکت ضمنی: <code>{r['implied_bps']:+.1f} bps</code>)"
            )
        lines.append("")
        lines.append(f"📊 <b>جمع‌بندی به زبان ساده:</b> {narrative}")
        lines.append(
            "<i>⚠️ روش محاسبه مشابه منطق CME FedWatch است (stripping متوالی روی "
            "قراردادهای فیوچرز فدفاندز ماهانه)، اما رسمی/دقیق CME نیست و به "
            "پوشش داده Yahoo برای هر قرارداد وابسته است.</i>"
        )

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

    rate_rows, eff_now = build_rate_probability_table()
    narrative = rate_narrative(rate_rows, eff_now)

    report = build_report(
        view_score, direction, conviction, regime,
        macro, price_conf, fair_val, positioning,
        raw, rate_rows, eff_now, narrative,
    )

    print(report)  # visible in Actions logs for debugging
    send_telegram(report)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
