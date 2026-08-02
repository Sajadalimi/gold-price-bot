import os
import numpy as np
import pandas as pd
import yfinance as yf
import requests
from datetime import datetime

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

# فرضیات برای تخمین هزینه استخراج (چون داده دقیق و رایگان real-time وجود نداره)
ASSUMED_MINER_EFFICIENCY_J_PER_TH = 25.0   # میانگین راندمان ماینرهای امروزی (J/TH)
ASSUMED_ELECTRICITY_PRICE_USD_PER_KWH = 0.05  # میانگین جهانی برق صنعتی
CURRENT_BLOCK_REWARD_BTC = 3.125  # پاداش هر بلاک بعد از هالوینگ ۲۰۲۴
BLOCKS_PER_DAY = 144


def fetch_price_history():
    print("Fetching BTC-USD price history...")
    df = yf.download("BTC-USD", period="2y", interval="1d", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.dropna(inplace=True)
    return df


def compute_moving_averages(df):
    df = df.copy()
    df["MA9"] = df["Close"].rolling(9).mean()
    df["MA25"] = df["Close"].rolling(25).mean()
    df["MA365"] = df["Close"].rolling(365).mean()
    return df


def detect_cross_signal(df):
    today_ma9, today_ma25 = df["MA9"].iloc[-1], df["MA25"].iloc[-1]
    yest_ma9, yest_ma25 = df["MA9"].iloc[-2], df["MA25"].iloc[-2]

    currently_above = today_ma9 > today_ma25
    was_above = yest_ma9 > yest_ma25

    if currently_above and not was_above:
        return "🟢 کراس تازه صعودی (Golden Cross) — MA9 به‌تازگی از بالای MA25 رد شده"
    elif not currently_above and was_above:
        return "🔴 کراس تازه نزولی (Death Cross) — MA9 به‌تازگی از پایین MA25 رد شده"
    elif currently_above:
        return "🟢 MA9 بالای MA25 (روند کوتاه‌مدت صعودی)"
    else:
        return "🔴 MA9 پایین MA25 (روند کوتاه‌مدت نزولی)"


def fetch_realized_price():
    """
    قیمت realized از CoinMetrics Community API (رایگان، بدون نیاز به کلید)
    """
    print("Fetching realized price from CoinMetrics...")
    url = (
        "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
        "?assets=btc&metrics=CapRealUSD,SplyCur&frequency=1d&page_size=5"
    )
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    data = r.json()["data"]
    latest = data[-1]
    cap_real = float(latest["CapRealUSD"])
    supply = float(latest["SplyCur"])
    realized_price = cap_real / supply
    return realized_price


def monte_carlo_simulation(prices, n_simulations=3000, n_days=7):
    returns = np.log(prices / prices.shift(1)).dropna()
    daily_vol = float(returns.std())
    daily_drift = float(returns.mean())
    drift = daily_drift - (0.5 * daily_vol ** 2)
    last_price = float(prices.iloc[-1])

    sim = np.zeros((n_days, n_simulations))
    sim[0] = last_price
    for t in range(1, n_days):
        shock = np.random.standard_normal(n_simulations)
        sim[t] = sim[t - 1] * np.exp(drift + daily_vol * shock)

    mean_path = np.mean(sim, axis=1)
    ci_lower = np.percentile(sim, 2.5, axis=1)
    ci_upper = np.percentile(sim, 97.5, axis=1)
    return mean_path[-1], ci_lower[-1], ci_upper[-1]


def fetch_mining_cost_estimate():
    """
    تخمین تقریبی هزینه استخراج بر اساس هش‌ریت شبکه + فرضیات راندمان و قیمت برق
    (این یک تخمین کلی است، نه رقم دقیق و رسمی)
    """
    print("Fetching network hash rate from blockchain.info...")
    url = "https://api.blockchain.info/charts/hash-rate?timespan=5days&format=json"
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    data = r.json()["values"]
    latest_hashrate_ghs = data[-1]["y"]  # بر حسب GH/s

    hashrate_ths = latest_hashrate_ghs / 1000.0  # GH/s -> TH/s
    power_watts = hashrate_ths * ASSUMED_MINER_EFFICIENCY_J_PER_TH
    daily_energy_kwh = power_watts * 24 / 1000.0
    daily_cost_usd = daily_energy_kwh * ASSUMED_ELECTRICITY_PRICE_USD_PER_KWH

    daily_btc_issuance = BLOCKS_PER_DAY * CURRENT_BLOCK_REWARD_BTC
    cost_per_btc = daily_cost_usd / daily_btc_issuance

    return cost_per_btc


def build_message(df, realized_price, mc_mean, mc_lower, mc_upper, mining_cost):
    current_price = float(df["Close"].iloc[-1])
    ma365 = float(df["MA365"].iloc[-1])
    distance_pct = (current_price - ma365) / ma365 * 100
    cross_signal = detect_cross_signal(df)

    mc_change_pct = (mc_mean - current_price) / current_price * 100
    mc_arrow = "🔺" if mc_change_pct > 0 else ("🔻" if mc_change_pct < 0 else "➖")

    if -50 <= distance_pct <= -35:
        floor_note = "⚠️ در محدوده تاریخی کف قیمتی (۳۵- تا ۵۰-٪ فاصله از MA365)"
    elif distance_pct < -50:
        floor_note = "⚠️ فاصله از میانگین حتی بیشتر از محدوده کف تاریخی است"
    else:
        floor_note = "خارج از محدوده کف قیمتی تاریخی"

    today_g = datetime.now().strftime("%Y-%m-%d")

    lines = [
        "🟠 <b>گزارش هفتگی بیت‌کوین</b>",
        f"تاریخ: {today_g}\n",
        f"💰 قیمت فعلی: ${current_price:,.0f}",
        f"📏 میانگین ۳۶۵ روزه: ${ma365:,.0f}",
        f"📐 فاصله از MA365: {distance_pct:+.2f}%",
        f"   {floor_note}\n",
        f"📊 سیگنال کراس MA9/MA25:\n   {cross_signal}\n",
    ]

    if realized_price is not None:
        realized_diff_pct = (current_price - realized_price) / realized_price * 100
        lines.append(
            f"🏷️ قیمت Realized: ${realized_price:,.0f}\n"
            f"   فاصله قیمت فعلی از Realized: {realized_diff_pct:+.2f}%\n"
        )
    else:
        lines.append("🏷️ قیمت Realized: در دسترس نبود\n")

    lines.append(
        "🎲 شبیه‌سازی مونت‌کارلو (۷ روز آینده):\n"
        f"   میانگین پیش‌بینی: ${mc_mean:,.0f} {mc_arrow} ({mc_change_pct:+.2f}%)\n"
        f"   بازه اطمینان ۹۵٪: ${mc_lower:,.0f} تا ${mc_upper:,.0f}\n"
    )

    if mining_cost is not None:
        margin_pct = (current_price - mining_cost) / mining_cost * 100
        lines.append(
            f"⛏️ هزینه تقریبی استخراج هر بیت‌کوین: ${mining_cost:,.0f}\n"
            f"   حاشیه سود نسبت به قیمت فعلی: {margin_pct:+.1f}%\n"
            "   (تخمین کلی بر پایه هش‌ریت شبکه؛ فرض راندمان ماینر و قیمت برق میانگین جهانی — رقم دقیق ماینر به ماینر متفاوت است)\n"
        )
    else:
        lines.append("⛏️ هزینه استخراج: در دسترس نبود\n")

    lines.append("📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>")

    return "\n".join(lines)


def send_message_to_telegram(text):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }
    r = requests.post(url, data=payload)
    if r.status_code != 200:
        print("Telegram API error response:", r.text)
    r.raise_for_status()


def main():
    print("🚀 Starting weekly Bitcoin analysis...")
    df = fetch_price_history()
    df = compute_moving_averages(df)

    try:
        realized_price = fetch_realized_price()
    except Exception as e:
        print(f"Warning: could not fetch realized price: {e}")
        realized_price = None

    mc_mean, mc_lower, mc_upper = monte_carlo_simulation(df["Close"])

    try:
        mining_cost = fetch_mining_cost_estimate()
    except Exception as e:
        print(f"Warning: could not fetch mining cost estimate: {e}")
        mining_cost = None

    message = build_message(df, realized_price, mc_mean, mc_lower, mc_upper, mining_cost)
    send_message_to_telegram(message)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
