"""
XAUUSD Statistical Deviation & Backtest Agent
------------------------------------------------
- No image output. Sends a formatted HTML text report to Telegram.
- For each moving average (SMA20/50/100/200, EMA20/50, WVMA20):
    * % distance from price
    * Z-score of that distance (using EXPANDING stats, shifted by 1 day,
      so there is no lookahead bias in the historical backtest)
    * Classification: very cheap / cheap / normal / expensive / very expensive
- Historical backtest: finds past days with a similar Z-score ("analogs")
  and reports forward returns at 1 week / 1 month / 3 months.
- Probabilistic summary: win-rate, mean/median forward return, percentile
  rank of the current deviation within its own history.
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
import requests

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

TICKER = "GC=F"
HISTORY_PERIOD = "10y"          # more history -> more reliable backtest sample
MIN_PERIODS_FOR_Z = 60          # minimum days before a Z-score is trusted
ANALOG_Z_TOLERANCE = 0.25       # how "similar" a historical Z must be to count as an analog
MIN_ANALOG_SAMPLES = 15         # below this, we flag low confidence

FORWARD_HORIZONS = {"۱ هفته": 5, "۱ ماه": 21, "۳ ماه": 63}  # trading days

MA_DEFINITIONS = [
    ("SMA_20", "میانگین ساده ۲۰ روزه"),
    ("SMA_50", "میانگین ساده ۵۰ روزه"),
    ("SMA_100", "میانگین ساده ۱۰۰ روزه"),
    ("SMA_200", "میانگین ساده ۲۰۰ روزه"),
    ("EMA_20", "میانگین نمایی ۲۰ روزه"),
    ("EMA_50", "میانگین نمایی ۵۰ روزه"),
    ("WVMA_20", "میانگین وزنی-حجمی ۲۰ روزه"),
]


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
def fetch_data():
    print(f"Downloading {HISTORY_PERIOD} of data for {TICKER}...")
    try:
        df = yf.download(TICKER, period=HISTORY_PERIOD, interval="1d", multi_level_index=False)
    except TypeError:
        df = yf.download(TICKER, period=HISTORY_PERIOD, interval="1d")
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
    df.dropna(subset=["Close"], inplace=True)
    return df


# --------------------------------------------------------------------------
# 2. Indicators + no-lookahead Z-scores
# --------------------------------------------------------------------------
def compute_indicators(df):
    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["SMA_100"] = df["Close"].rolling(100).mean()
    df["SMA_200"] = df["Close"].rolling(200).mean()
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()

    if "Volume" in df.columns and df["Volume"].fillna(0).sum() > 0:
        pv = df["Close"] * df["Volume"]
        df["WVMA_20"] = pv.rolling(20).sum() / df["Volume"].rolling(20).sum()
    else:
        df["WVMA_20"] = np.nan  # futures volume sometimes unreliable/missing

    for ma_col, _ in MA_DEFINITIONS:
        diff_col = f"Diff_{ma_col}"
        z_col = f"Z_{ma_col}"
        df[diff_col] = (df["Close"] - df[ma_col]) / df[ma_col] * 100

        # Expanding mean/std of the diff, SHIFTED by 1 day => at row t we only
        # use info available through t-1. Prevents lookahead bias in the backtest.
        exp_mean = df[diff_col].expanding(min_periods=MIN_PERIODS_FOR_Z).mean().shift(1)
        exp_std = df[diff_col].expanding(min_periods=MIN_PERIODS_FOR_Z).std().shift(1)
        df[z_col] = (df[diff_col] - exp_mean) / exp_std

    # Forward returns for backtesting (uses future data on purpose, only for analog lookup)
    for label, h in FORWARD_HORIZONS.items():
        df[f"Fwd_{h}d"] = (df["Close"].shift(-h) - df["Close"]) / df["Close"] * 100

    return df


def classify_z(z):
    if pd.isna(z):
        return "نامشخص", "⚪"
    if z >= 2:
        return "خیلی گران", "🔴🔴"
    if z >= 1:
        return "گران", "🔴"
    if z >= 0.5:
        return "کمی گران", "🟠"
    if z > -0.5:
        return "نرمال", "⚪"
    if z > -1:
        return "کمی ارزان", "🟢"
    if z > -2:
        return "ارزان", "🟢🟢"
    return "خیلی ارزان", "🟢🟢🟢"


# --------------------------------------------------------------------------
# 3. Backtest / probabilistic analysis for one MA
# --------------------------------------------------------------------------
def backtest_ma(df, ma_col):
    diff_col = f"Diff_{ma_col}"
    z_col = f"Z_{ma_col}"

    valid = df.dropna(subset=[z_col])
    if valid.empty:
        return None

    current_z = valid[z_col].iloc[-1]
    current_diff = valid[diff_col].iloc[-1]
    current_price = df["Close"].iloc[-1]
    current_ma_val = df[ma_col].iloc[-1]

    # percentile rank of current deviation within its own full history
    pct_rank = (valid[diff_col] < current_diff).mean() * 100

    # analog days: similar Z-score, excluding the most recent tail with no forward data
    max_h = max(FORWARD_HORIZONS.values())
    analog_pool = valid.iloc[:-max_h] if len(valid) > max_h else valid.iloc[0:0]
    analogs = analog_pool[(analog_pool[z_col] - current_z).abs() <= ANALOG_Z_TOLERANCE]

    horizon_stats = {}
    for label, h in FORWARD_HORIZONS.items():
        fwd = analogs[f"Fwd_{h}d"].dropna()
        if len(fwd) >= 5:
            horizon_stats[label] = {
                "n": len(fwd),
                "mean": fwd.mean(),
                "median": fwd.median(),
                "win_rate": (fwd > 0).mean() * 100,
                "std": fwd.std(),
            }
        else:
            horizon_stats[label] = None

    return {
        "ma_col": ma_col,
        "current_price": current_price,
        "current_ma_val": current_ma_val,
        "current_diff": current_diff,
        "current_z": current_z,
        "pct_rank": pct_rank,
        "n_analogs": len(analogs),
        "horizon_stats": horizon_stats,
    }


# --------------------------------------------------------------------------
# 4. Report building (Persian, HTML for Telegram)
# --------------------------------------------------------------------------
def fmt_pct(x):
    sign = "+" if x >= 0 else ""
    return f"{sign}{x:.2f}%"


def build_report(df):
    results = []
    for ma_col, _label in MA_DEFINITIONS:
        res = backtest_ma(df, ma_col)
        if res is not None:
            results.append(res)

    # composite verdict across all MAs (simple mean of available Z-scores)
    zs = [r["current_z"] for r in results if not pd.isna(r["current_z"])]
    composite_z = float(np.mean(zs)) if zs else float("nan")
    composite_label, composite_emoji = classify_z(composite_z)

    last_date = df.index[-1].strftime("%Y-%m-%d")
    price = df["Close"].iloc[-1]

    lines = []
    lines.append("🥇 <b>تحلیل آماری قیمت انس طلا (XAUUSD)</b>")
    lines.append(f"📅 آخرین داده: {last_date} | قیمت: <b>{price:,.2f}$</b>")
    lines.append("")
    lines.append(f"{composite_emoji} <b>وضعیت کلی:</b> {composite_label} "
                  f"(میانگین Z ترکیبی: {composite_z:.2f})")
    lines.append("<i>بر اساس فاصله درصدی همزمان از تمام میانگین‌های متحرک</i>")
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")

    ma_name_map = dict(MA_DEFINITIONS)

    for r in results:
        label, emoji = classify_z(r["current_z"])
        name = ma_name_map[r["ma_col"]]
        lines.append(f"\n{emoji} <b>{name}</b> ({r['ma_col']})")
        lines.append(f"مقدار میانگین: {r['current_ma_val']:,.2f}$")
        lines.append(f"فاصله فعلی: {fmt_pct(r['current_diff'])}  |  Z-score: {r['current_z']:.2f}")
        lines.append(f"وضعیت: <b>{label}</b>")
        lines.append(f"رتبه صدکی تاریخی فاصله: {r['pct_rank']:.1f}٪ "
                      f"(یعنی در {r['pct_rank']:.0f}٪ از کل تاریخ، فاصله کمتر از امروز بوده)")

        if r["n_analogs"] < MIN_ANALOG_SAMPLES:
            lines.append(f"⚠️ نمونه تاریخی مشابه کم است (n={r['n_analogs']}) — نتایج بک‌تست کم‌اعتبار.")
        else:
            lines.append(f"📊 بک‌تست بر اساس {r['n_analogs']} مورد مشابه تاریخی (Z مشابه ±{ANALOG_Z_TOLERANCE}):")
            for h_label, stats in r["horizon_stats"].items():
                if stats is None:
                    lines.append(f"  • {h_label}: داده کافی نیست")
                else:
                    lines.append(
                        f"  • {h_label}: میانگین بازده {fmt_pct(stats['mean'])} "
                        f"(میانه {fmt_pct(stats['median'])}) | "
                        f"احتمال بازده مثبت: {stats['win_rate']:.0f}٪ "
                        f"(n={stats['n']}, انحراف معیار {stats['std']:.2f}٪)"
                    )
        lines.append("──────────")

    lines.append("\n📌 <i>این گزارش صرفاً تحلیل آماری/احتمالاتی بر پایه داده تاریخی است "
                  "و توصیه سرمایه‌گذاری محسوب نمی‌شود.</i>")
    lines.append("📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>")

    return "\n".join(lines)


# --------------------------------------------------------------------------
# 5. Telegram send (text, chunked to respect 4096-char limit)
# --------------------------------------------------------------------------
def send_telegram_message(text):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    max_len = 4000  # leave margin below Telegram's 4096 hard limit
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
        r.raise_for_status()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
if __name__ == "__main__":
    data = fetch_data()
    data = compute_indicators(data)
    report_text = build_report(data)
    print(report_text)
    send_telegram_message(report_text)
    print("Report sent to Telegram successfully.")
