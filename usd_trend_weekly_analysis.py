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
    تحلیل آماری کامل‌تر اسپرد:
    - z-score و رتبه صدکی نسبت به کل تاریخچه
    - بازه‌های عددی دقیق کف/سقف بر پایه صدک‌های ۵، ۱۰، ۹۰، ۹۵ تاریخچه
    - مومنتوم کوتاه‌مدت (مقایسه با میانگین ۳۰ روز اخیر خود اسپرد)
    """
    current = spread_series.iloc[-1]
    mean = spread_series.mean()
    std = spread_series.std()
    z_score = (current - mean) / std if std > 0 else 0.0
    percentile_rank = float((spread_series <= current).mean() * 100)

    # بازه‌های عددی دقیق بر پایه صدک‌های تاریخی
    p05 = float(np.percentile(spread_series, 5))
    p10 = float(np.percentile(spread_series, 10))
    p25 = float(np.percentile(spread_series, 25))
    p75 = float(np.percentile(spread_series, 75))
    p90 = float(np.percentile(spread_series, 90))
    p95 = float(np.percentile(spread_series, 95))

    if current >= p95:
        zone = f"🔴 سقف افراطی (بالای صدک ۹۵ = {p95:+.2f}%)"
    elif current >= p90:
        zone = f"🟠 نزدیک سقف (بین صدک ۹۰ و ۹۵ = {p90:+.2f}% تا {p95:+.2f}%)"
    elif current <= p05:
        zone = f"🟢 کف افراطی (زیر صدک ۵ = {p05:+.2f}%)"
    elif current <= p10:
        zone = f"🟢 نزدیک کف (بین صدک ۵ و ۱۰ = {p05:+.2f}% تا {p10:+.2f}%)"
    elif p25 <= current <= p75:
        zone = f"⚪ محدوده مرکزی/عادی (بین صدک ۲۵ و ۷۵ = {p25:+.2f}% تا {p75:+.2f}%)"
    elif current > p75:
        zone = f"🟡 بالاتر از میانه، ولی هنوز به سقف نرسیده (بین صدک ۷۵ و ۹۰ = {p75:+.2f}% تا {p90:+.2f}%)"
    else:
        zone = f"🟡 پایین‌تر از میانه، ولی هنوز به کف نرسیده (بین صدک ۱۰ و ۲۵ = {p10:+.2f}% تا {p25:+.2f}%)"

    # مومنتوم کوتاه‌مدت: مقایسه اسپرد فعلی با میانگین ۳۰ روز اخیر خودش
    recent_window = min(30, len(spread_series))
    recent_mean = spread_series.tail(recent_window).mean()
    if current > recent_mean * 1.02:
        momentum = "🔺 در حال گسترش نسبت به میانگین ۳۰ روز اخیر"
    elif current < recent_mean * 0.98:
        momentum = "🔻 در حال کاهش نسبت به میانگین ۳۰ روز اخیر"
    else:
        momentum = "➖ نسبتاً پایدار نسبت به میانگین ۳۰ روز اخیر"

    return {
        "label": label,
        "current": current,
        "mean": mean,
        "std": std,
        "z_score": z_score,
        "percentile_rank": percentile_rank,
        "p05": p05, "p10": p10, "p25": p25, "p75": p75, "p90": p90, "p95": p95,
        "zone": zone,
        "momentum": momentum,
    }


def format_spread_section(stats_dict, unit="%"):
    return (
        f"<b>{stats_dict['label']}</b>\n"
        f"مقدار فعلی: {stats_dict['current']:+.2f}{unit}\n"
        f"میانگین تاریخی: {stats_dict['mean']:+.2f}{unit} | انحراف معیار: {stats_dict['std']:.2f}{unit}\n"
        f"z-score: {stats_dict['z_score']:+.2f} | رتبه صدکی: {stats_dict['percentile_rank']:.1f}٪\n\n"
        f"📐 <u>بازه‌های دقیق کف و سقف (بر پایه صدک‌های تاریخی):</u>\n"
        f"   کف افراطی (صدک ۵): زیر {stats_dict['p05']:+.2f}{unit}\n"
        f"   نزدیک کف (صدک ۵ تا ۱۰): {stats_dict['p05']:+.2f}{unit} تا {stats_dict['p10']:+.2f}{unit}\n"
        f"   محدوده عادی (صدک ۲۵ تا ۷۵): {stats_dict['p25']:+.2f}{unit} تا {stats_dict['p75']:+.2f}{unit}\n"
        f"   نزدیک سقف (صدک ۹۰ تا ۹۵): {stats_dict['p90']:+.2f}{unit} تا {stats_dict['p95']:+.2f}{unit}\n"
        f"   سقف افراطی (صدک ۹۵): بالای {stats_dict['p95']:+.2f}{unit}\n\n"
        f"📍 وضعیت فعلی: {stats_dict['zone']}\n"
        f"📈 مومنتوم کوتاه‌مدت: {stats_dict['momentum']}\n"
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
