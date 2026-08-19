"""
Weekly Copper Market Report Agent (No AI model — rule-based report writer)
===========================================================================
Fetches copper + related macro data, runs a technical/fundamental
analysis pass, then builds a written report using pure Python logic
(templated sentences driven by the computed numbers — no LLM call).

Designed to run on GitHub Actions (free tier) on a weekly cron.

ENV VARS REQUIRED:
  BOT_TOKEN     -> Telegram bot token
  CHAT_ID       -> Telegram channel/chat id
"""

import os
import json
import datetime as dt
import requests
import yfinance as yf
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------
# 1. CONFIG
# ---------------------------------------------------------------------

TICKERS = {
    "copper": "HG=F",       # COMEX Copper futures (USD/lb)
    "dxy": "DX-Y.NYB",      # US Dollar Index
    "us10y": "^TNX",        # US 10Y yield
    "sp500": "^GSPC",       # Risk sentiment proxy
    "gold": "GC=F",         # Cross-asset context
}

LOOKBACK_DAYS = 400  # enough for MA200 + YoY comparisons

BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")


# ---------------------------------------------------------------------
# 2. DATA FETCH
# ---------------------------------------------------------------------

def fetch_data() -> dict[str, pd.DataFrame]:
    """Download OHLCV history for every ticker."""
    end = dt.datetime.utcnow()
    start = end - dt.timedelta(days=LOOKBACK_DAYS)

    data = {}
    for name, symbol in TICKERS.items():
        df = yf.download(symbol, start=start, end=end, progress=False, auto_adjust=True)
        if df.empty:
            print(f"[WARN] no data returned for {name} ({symbol})")
            continue
        # Newer yfinance versions return MultiIndex columns (Price, Ticker)
        # even for a single symbol. Flatten so df["Close"] is a plain Series.
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.loc[:, ~df.columns.duplicated()]
        df = df.dropna()
        data[name] = df
    return data


# ---------------------------------------------------------------------
# 3. ANALYSIS
# ---------------------------------------------------------------------

def analyze_copper(df: pd.DataFrame) -> dict:
    close = df["Close"]

    last_price = float(close.iloc[-1])
    week_ago = float(close.iloc[-6]) if len(close) > 6 else float(close.iloc[0])
    month_ago = float(close.iloc[-22]) if len(close) > 22 else float(close.iloc[0])
    year_ago = float(close.iloc[-252]) if len(close) > 252 else float(close.iloc[0])

    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma50 = float(close.rolling(50).mean().iloc[-1])
    ma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) > 200 else None

    weekly_change_pct = (last_price / week_ago - 1) * 100
    monthly_change_pct = (last_price / month_ago - 1) * 100
    yoy_change_pct = (last_price / year_ago - 1) * 100

    daily_returns = close.pct_change().dropna()
    realized_vol_annualized = float(daily_returns.tail(20).std() * np.sqrt(252) * 100)

    # 52-week range
    lookback = close.tail(252) if len(close) > 252 else close
    week52_high = float(lookback.max())
    week52_low = float(lookback.min())
    pct_off_high = (last_price / week52_high - 1) * 100

    if last_price > ma50 and ma50 > (ma200 or 0):
        trend = "bullish"
    elif last_price < ma50 and ma50 < (ma200 or 1e9):
        trend = "bearish"
    else:
        trend = "mixed"

    return {
        "last_price": round(last_price, 4),
        "weekly_change_pct": round(weekly_change_pct, 2),
        "monthly_change_pct": round(monthly_change_pct, 2),
        "yoy_change_pct": round(yoy_change_pct, 2),
        "ma20": round(ma20, 4),
        "ma50": round(ma50, 4),
        "ma200": round(ma200, 4) if ma200 else None,
        "realized_vol_annualized_pct": round(realized_vol_annualized, 2),
        "week52_high": round(week52_high, 4),
        "week52_low": round(week52_low, 4),
        "pct_off_high": round(pct_off_high, 2),
        "trend": trend,
    }


def analyze_cross_asset(df: pd.DataFrame) -> dict:
    close = df["Close"]
    last = float(close.iloc[-1])
    week_ago = float(close.iloc[-6]) if len(close) > 6 else float(close.iloc[0])
    return {
        "last": round(last, 3),
        "weekly_change_pct": round((last / week_ago - 1) * 100, 2),
    }


def build_context(data: dict[str, pd.DataFrame]) -> dict:
    context = {}
    if "copper" in data:
        context["copper"] = analyze_copper(data["copper"])
    for name in ("dxy", "us10y", "sp500", "gold"):
        if name in data:
            context[name] = analyze_cross_asset(data[name])
    context["report_date"] = dt.datetime.utcnow().strftime("%Y-%m-%d")
    return context


# ---------------------------------------------------------------------
# 4. RULE-BASED REPORT WRITER (no AI model calls)
# ---------------------------------------------------------------------

def _direction_word(pct: float) -> str:
    if pct > 0.05:
        return "up"
    if pct < -0.05:
        return "down"
    return "flat"


def _trend_sentence(trend: str) -> str:
    return {
        "bullish": "Price is trading above both its 50-day and 200-day moving averages, a technically bullish structure.",
        "bearish": "Price is trading below both its 50-day and 200-day moving averages, a technically bearish structure.",
        "mixed": "Price is positioned inconsistently relative to its moving averages, pointing to a mixed/consolidating trend.",
    }[trend]


def _macro_read(context: dict) -> str:
    lines = []
    if "dxy" in context:
        d = context["dxy"]["weekly_change_pct"]
        lines.append(
            f"The US Dollar Index moved {_direction_word(d)} {abs(d):.2f}% this week, "
            f"{'a headwind' if d > 0 else 'a tailwind' if d < 0 else 'a neutral factor'} for dollar-denominated metals."
        )
    if "us10y" in context:
        y = context["us10y"]["weekly_change_pct"]
        lines.append(
            f"US 10-year yields were {_direction_word(y)} {abs(y):.2f}% on the week, "
            f"consistent with {'tightening' if y > 0 else 'easing' if y < 0 else 'stable'} financial conditions."
        )
    if "sp500" in context:
        s = context["sp500"]["weekly_change_pct"]
        lines.append(
            f"Broader risk sentiment (S&P 500) was {_direction_word(s)} {abs(s):.2f}%, "
            f"{'supportive of' if s > 0 else 'a drag on' if s < 0 else 'neutral for'} industrial-metal demand expectations."
        )
    if "gold" in context:
        g = context["gold"]["weekly_change_pct"]
        lines.append(
            f"Gold moved {_direction_word(g)} {abs(g):.2f}%, useful context for whether metals moves are broad-based or copper-specific."
        )
    return " ".join(lines)


def generate_report(context: dict) -> str:
    c = context.get("copper")
    if not c:
        return "No copper data available this week."

    headline = (
        f"Copper Weekly — {context['report_date']}: "
        f"{'Copper extends gains' if c['weekly_change_pct'] > 0 else 'Copper pulls back' if c['weekly_change_pct'] < 0 else 'Copper trades flat'} "
        f"({c['weekly_change_pct']:+.2f}% w/w) to ${c['last_price']:.3f}/lb."
    )

    bullets = [
        f"- Weekly: {c['weekly_change_pct']:+.2f}% | Monthly: {c['monthly_change_pct']:+.2f}% | YoY: {c['yoy_change_pct']:+.2f}%",
        f"- 52-week range: ${c['week52_low']:.3f} - ${c['week52_high']:.3f} (currently {c['pct_off_high']:+.2f}% off the high)",
        f"- MA20: ${c['ma20']:.3f} | MA50: ${c['ma50']:.3f}"
        + (f" | MA200: ${c['ma200']:.3f}" if c["ma200"] else ""),
        f"- 20-day annualized realized volatility: {c['realized_vol_annualized_pct']:.2f}%",
    ]

    trend_line = _trend_sentence(c["trend"])
    macro_line = _macro_read(context)

    stance = {
        "bullish": "Bias: constructive. Trend and momentum both favor buyers; pullbacks toward the moving averages would be the areas to watch for entries.",
        "bearish": "Bias: cautious. Trend and momentum both favor sellers; rallies into the moving averages would be the areas to watch for resistance.",
        "mixed": "Bias: neutral. No clear trend edge this week; range-bound conditions favor waiting for a decisive break of recent highs/lows.",
    }[c["trend"]]

    report = "\n\n".join([
        headline,
        "\n".join(bullets),
        trend_line + (" " + macro_line if macro_line else ""),
        stance,
    ])
    return report


# ---------------------------------------------------------------------
# 5. DELIVERY
# ---------------------------------------------------------------------

def send_to_telegram(text: str) -> None:
    if not (BOT_TOKEN and CHAT_ID):
        print("[INFO] Telegram not configured, skipping send.")
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    r = requests.post(
        url,
        json={
            "chat_id": CHAT_ID,
            "text": text,
            "disable_web_page_preview": True,
        },
        timeout=30,
    )
    if not r.ok:
        print(f"[WARN] Telegram send failed: {r.status_code} {r.text}")


def save_local_copy(text: str, context: dict) -> str:
    os.makedirs("reports", exist_ok=True)
    fname = f"reports/copper_report_{context['report_date']}.md"
    with open(fname, "w", encoding="utf-8") as f:
        f.write(f"# Weekly Copper Report — {context['report_date']}\n\n{text}\n")
    return fname


# ---------------------------------------------------------------------
# 6. MAIN
# ---------------------------------------------------------------------

def main():
    print("[1/4] Fetching market data...")
    data = fetch_data()

    print("[2/4] Running analysis...")
    context = build_context(data)
    print(json.dumps(context, indent=2))

    print("[3/4] Generating report (rule-based, no AI model)...")
    report_text = generate_report(context)
    print("\n--- REPORT ---\n")
    print(report_text)

    print("[4/4] Delivering report...")
    save_local_copy(report_text, context)
    send_to_telegram(report_text)


if __name__ == "__main__":
    main()
