"""
Weekly Copper Market Report Agent
==================================
Fetches copper + related macro data, runs a technical/fundamental
analysis pass, then asks Claude to write a professional written report
(e.g. for LinkedIn / Telegram / SAINVEST_ distribution).

Designed to run on GitHub Actions (free tier) on a weekly cron,
matching the pattern of Saji's existing gold/silver/WTI/BTC pipeline.

ENV VARS REQUIRED:
  ANTHROPIC_API_KEY      -> Anthropic API key
  TELEGRAM_BOT_TOKEN     -> Telegram bot token (optional, for delivery)
  TELEGRAM_CHAT_ID       -> Telegram channel/chat id (optional)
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

ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.environ.get("TELEGRAM_CHAT_ID")

ANTHROPIC_MODEL = "claude-sonnet-4-6"  # keep in sync with latest available model


# ---------------------------------------------------------------------
# 2. DATA FETCH
# ---------------------------------------------------------------------

def fetch_data() -> dict[str, pd.DataFrame]:
    """Download OHLCV history for every ticker."""
    end = dt.datetime.utcnow()
    start = end - dt.timedelta(days=LOOKBACK_DAYS)

    data = {}
    for name, symbol in TICKERS.items():
        df = yf.download(symbol, start=start, end=end, progress=False)
        if df.empty:
            print(f"[WARN] no data returned for {name} ({symbol})")
            continue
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

    trend = "bullish" if last_price > ma50 > (ma200 or 0) else (
        "bearish" if last_price < ma50 < (ma200 or 1e9) else "mixed"
    )

    return {
        "last_price": round(last_price, 4),
        "weekly_change_pct": round(weekly_change_pct, 2),
        "monthly_change_pct": round(monthly_change_pct, 2),
        "yoy_change_pct": round(yoy_change_pct, 2),
        "ma20": round(ma20, 4),
        "ma50": round(ma50, 4),
        "ma200": round(ma200, 4) if ma200 else None,
        "realized_vol_annualized_pct": round(realized_vol_annualized, 2),
        "trend": trend,
    }


def build_context(data: dict[str, pd.DataFrame]) -> dict:
    context = {}
    if "copper" in data:
        context["copper"] = analyze_copper(data["copper"])
    for name in ("dxy", "us10y", "sp500", "gold"):
        if name in data:
            df = data[name]
            close = df["Close"]
            last = float(close.iloc[-1])
            week_ago = float(close.iloc[-6]) if len(close) > 6 else float(close.iloc[0])
            context[name] = {
                "last": round(last, 3),
                "weekly_change_pct": round((last / week_ago - 1) * 100, 2),
            }
    context["report_date"] = dt.datetime.utcnow().strftime("%Y-%m-%d")
    return context


# ---------------------------------------------------------------------
# 4. REPORT GENERATION (Claude)
# ---------------------------------------------------------------------

REPORT_SYSTEM_PROMPT = """You are a senior commodities analyst writing a concise,
professional weekly copper market report in the style of a bank CIO note
(e.g. UBS CIO GWM). Use precise numbers from the data provided, avoid
hedging filler language, and structure the report as:

1. One-line headline takeaway
2. 3-4 bullet points with key data-driven observations
3. A short paragraph on supply/demand or macro context implied by the
   moves in copper, the dollar index, yields, and gold
4. A one-line forward-looking stance (bullish/bearish/neutral) with reasoning

Keep it under 220 words. Do not invent facts not implied by the data.
Write in professional English suitable for LinkedIn or a Telegram
research channel."""


def generate_report(context: dict) -> str:
    if not ANTHROPIC_API_KEY:
        raise RuntimeError("ANTHROPIC_API_KEY not set")

    user_prompt = (
        "Here is this week's copper and cross-asset data (JSON). "
        "Write the weekly report.\n\n" + json.dumps(context, indent=2)
    )

    resp = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": ANTHROPIC_API_KEY,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": ANTHROPIC_MODEL,
            "max_tokens": 700,
            "system": REPORT_SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": user_prompt}],
        },
        timeout=60,
    )
    resp.raise_for_status()
    data = resp.json()
    text_parts = [b["text"] for b in data.get("content", []) if b.get("type") == "text"]
    return "\n".join(text_parts).strip()


# ---------------------------------------------------------------------
# 5. DELIVERY
# ---------------------------------------------------------------------

def send_to_telegram(text: str) -> None:
    if not (TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID):
        print("[INFO] Telegram not configured, skipping send.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    r = requests.post(
        url,
        json={
            "chat_id": TELEGRAM_CHAT_ID,
            "text": text,
            "parse_mode": "Markdown",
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

    print("[3/4] Generating report with Claude...")
    report_text = generate_report(context)
    print("\n--- REPORT ---\n")
    print(report_text)

    print("[4/4] Delivering report...")
    save_local_copy(report_text, context)
    send_to_telegram(report_text)


if __name__ == "__main__":
    main()
