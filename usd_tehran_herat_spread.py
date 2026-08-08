import os
import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]
NAVASAN_API_KEY = os.environ["NAVASAN_API_KEY"]

YEARS_OF_HISTORY = 2

ITEMS = {
    "tehran_sell": "usd_sell",
    "tehran_buy": "usd_buy",
    "herat_sell": "harat_naghdi_sell",
}


def fetch_item_history(item):
    end_ts = int(datetime.utcnow().timestamp())
    start_ts = int((datetime.utcnow() - timedelta(days=365 * YEARS_OF_HISTORY)).timestamp())

    print(f"Fetching history for item={item} ...")
    url = "http://api.navasan.tech/ohlcSearch/"
    params = {
        "api_key": NAVASAN_API_KEY,
        "item": item,
        "start": start_ts,
        "end": end_ts,
    }
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()

    records = list(data.values()) if isinstance(data, dict) else data
    if not records:
        raise RuntimeError(f"داده‌ای برای {item} دریافت نشد")

    df = pd.DataFrame(records)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["close", "timestamp"])
    df["date"] = pd.to_datetime(df["timestamp"], unit="s").dt.date
    df = df.sort_values("timestamp").drop_duplicates(subset="date", keep="last")
    return df[["date", "close"]].rename(columns={"close": item})


def build_merged_dataset():
    dfs = []
    for key, item in ITEMS.items():
        df = fetch_item_history(item)
        dfs.append(df)

    merged = dfs[0]
    for df in dfs[1:]:
        merged = pd.merge(merged, df, on="date", how="inner")

    merged = merged.sort_values("date").reset_index(drop=True)
    if len(merged) < 30:
        raise RuntimeError("داده مشترک کافی بین سه سری قیمتی وجود ندارد")

    print(f"Merged dataset shape: {merged.shape}")
    return merged


def compute_spread_stats(spread_series, label):
    """
    z-score و رتبه صدکی اسپرد فعلی نسبت به کل تاریخچه، برای تشخیص
    اینکه اسپرد فعلی نسبت به میانگین تاریخی خودش بالاتر یا پایین‌تر است
    """
    current = spread_series.iloc[-1]
    mean = spread_series.mean()
    std = spread_series.std()
    z_score = (current - mean) / std if std > 0 else 0.0
    percentile_rank = float((spread_series <= current).mean() * 100)

    if z_score >= 2:
        interpretation = "🔴 بسیار بالاتر از میانگین تاریخی (نزدیک سقف اسپرد)"
    elif z_score >= 1:
        interpretation = "🟠 بالاتر از میانگین تاریخی"
    elif z_score <= -2:
        interpretation = "🟢 بسیار پایین‌تر از میانگین تاریخی (نزدیک کف اسپرد)"
    elif z_score <= -1:
        interpretation = "🟡 پایین‌تر از میانگین تاریخی"
    else:
        interpretation = "⚪ نزدیک به میانگین تاریخی (محدوده عادی)"

    return {
        "label": label,
        "current": current,
        "mean": mean,
        "std": std,
        "z_score": z_score,
        "percentile_rank": percentile_rank,
        "interpretation": interpretation,
    }


def format_spread_section(stats_dict, unit="%"):
    return (
        f"<b>{stats_dict['label']}</b>\n"
        f"مقدار فعلی: {stats_dict['current']:+.2f}{unit}\n"
        f"میانگین تاریخی: {stats_dict['mean']:+.2f}{unit} | انحراف معیار: {stats_dict['std']:.2f}{unit}\n"
        f"z-score: {stats_dict['z_score']:+.2f} | رتبه صدکی: {stats_dict['percentile_rank']:.1f}٪\n"
        f"وضعیت: {stats_dict['interpretation']}\n"
    )


def build_message(merged):
    latest = merged.iloc[-1]
    today_g = datetime.now().strftime("%Y-%m-%d")

    tehran_sell = merged["usd_sell"]
    tehran_buy = merged["usd_buy"]
    herat_sell = merged["harat_naghdi_sell"]

    # اسپرد تهران-هرات (به درصد نسبت به نرخ هرات)
    tehran_herat_spread_pct = (tehran_sell - herat_sell) / herat_sell * 100
    th_stats = compute_spread_stats(tehran_herat_spread_pct, "🌍 اختلاف دلار تهران و هرات")

    # اسپرد خرید-فروش تهران (به درصد نسبت به نرخ خرید)
    buy_sell_spread_pct = (tehran_sell - tehran_buy) / tehran_buy * 100
    bs_stats = compute_spread_stats(buy_sell_spread_pct, "🏦 اختلاف خرید و فروش دلار تهران")

    current_tehran_sell = float(latest["usd_sell"])
    current_tehran_buy = float(latest["usd_buy"])
    current_herat = float(latest["harat_naghdi_sell"])

    message = (
        "💵 <b>گزارش روزانه اسپرد دلار (تهران / هرات)</b>\n"
        f"تاریخ گزارش: {today_g}\n\n"
        f"💰 دلار فروش تهران: {current_tehran_sell:,.0f} تومان\n"
        f"💰 دلار خرید تهران: {current_tehran_buy:,.0f} تومان\n"
        f"💰 دلار هرات: {current_herat:,.0f} تومان\n\n"
        f"{format_spread_section(th_stats)}\n"
        f"{format_spread_section(bs_stats)}\n"
        "ℹ️ این تحلیل بر پایه z-score و رتبه صدکی نسبت به کل تاریخچه موجود (تا ۲ سال) محاسبه می‌شود؛ "
        "اسپرد بسیار بالاتر از حد معمول معمولاً نشانه تنش/عدم‌قطعیت بازار و اسپرد بسیار پایین‌تر نشانه آرامش نسبی بازار است.\n\n"
        "⚠️ این گزارش صرفاً تحلیل آماری بر پایه داده تاریخی است و توصیه سرمایه‌گذاری محسوب نمی‌شود.\n\n"
        "📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>"
    )
    return message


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
    print("🚀 Starting daily Tehran/Herat USD spread analysis...")
    merged = build_merged_dataset()
    message = build_message(merged)
    send_message_to_telegram(message)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
