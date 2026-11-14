import os
import re
import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

YEARS_OF_HISTORY = 2

# منبع داده: TGJU (نمادهای صفحات پروفایل tgju.org/profile/<slug>)
TGJU_SLUGS = {
    "tehran": "price_dollar_rl",   # دلار بازار آزاد تهران
    "herat": "afghan_usd",         # دلار هرات
}
# قیمت‌های TGJU به ریال هستند؛ برای نمایش به تومان تقسیم بر ۱۰
RIAL_TO_TOMAN = 10

TGJU_URL = "https://api.tgju.org/v1/market/indicator/summary-table-data/{slug}"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.tgju.org/",
}


def _to_number(cell):
    """تبدیل سلول متنی TGJU (ممکن است HTML و کاما داشته باشد) به عدد"""
    text = re.sub(r"<[^>]+>", "", str(cell)).replace(",", "").strip()
    try:
        return float(text)
    except ValueError:
        return np.nan


def _to_date(row):
    """تاریخ میلادی ردیف (yyyy/mm/dd با سال > 1900) را پیدا می‌کند"""
    for cell in row:
        text = re.sub(r"<[^>]+>", "", str(cell)).strip()
        m = re.fullmatch(r"(\d{4})[/-](\d{2})[/-](\d{2})", text)
        if m and int(m.group(1)) > 1900:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).date()
    return None


def fetch_item_history(name, slug):
    print(f"Fetching TGJU history for {name} ({slug}) ...")
    r = requests.get(TGJU_URL.format(slug=slug), headers=HEADERS, timeout=30)
    r.raise_for_status()
    payload = r.json()
    rows = payload.get("data") if isinstance(payload, dict) else payload
    if not rows:
        raise RuntimeError(f"داده‌ای از TGJU برای {slug} دریافت نشد")

    # ستون‌ها: [open, low, high, close, change, change%, date(میلادی), date(شمسی)]
    records = []
    for row in rows:
        d = _to_date(row)
        close = _to_number(row[3])
        if d is not None and not np.isnan(close) and close > 0:
            records.append({"date": d, name: close / RIAL_TO_TOMAN})

    if not records:
        raise RuntimeError(f"فرمت پاسخ TGJU برای {slug} قابل پردازش نبود")

    df = pd.DataFrame(records).sort_values("date").drop_duplicates("date", keep="last")
    cutoff = (datetime.utcnow() - timedelta(days=365 * YEARS_OF_HISTORY)).date()
    return df[df["date"] >= cutoff].reset_index(drop=True)


def build_merged_dataset():
    dfs = [fetch_item_history(name, slug) for name, slug in TGJU_SLUGS.items()]
    merged = dfs[0]
    for df in dfs[1:]:
        merged = pd.merge(merged, df, on="date", how="inner")

    merged = merged.sort_values("date").reset_index(drop=True)
    if len(merged) < 30:
        raise RuntimeError("داده مشترک کافی بین دو سری قیمتی وجود ندارد")

    print(f"Merged dataset shape: {merged.shape}")
    return merged


def compute_spread_stats(spread_series, label):
    """
    تحلیل آماری اسپرد:
    - z-score و رتبه صدکی نسبت به کل تاریخچه
    - بازه‌های عددی دقیق کف/سقف بر پایه صدک‌های ۵، ۱۰، ۹۰، ۹۵ تاریخچه
    - مومنتوم کوتاه‌مدت (مقایسه با میانگین ۳۰ روز اخیر خود اسپرد)
    """
    current = spread_series.iloc[-1]
    mean = spread_series.mean()
    std = spread_series.std()
    z_score = (current - mean) / std if std > 0 else 0.0
    percentile_rank = float((spread_series <= current).mean() * 100)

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

    tehran = merged["tehran"]
    herat = merged["herat"]

    # اسپرد تهران-هرات (به درصد نسبت به نرخ هرات)
    spread_pct = (tehran - herat) / herat * 100
    th_stats = compute_spread_stats(spread_pct, "🌍 اختلاف دلار تهران و هرات")

    message = (
        "💵 <b>گزارش اسپرد دلار (تهران / هرات)</b>\n"
        f"منبع: TGJU | تاریخ گزارش: {today_g}\n\n"
        f"💰 دلار تهران: {float(latest['tehran']):,.0f} تومان\n"
        f"💰 دلار هرات: {float(latest['herat']):,.0f} تومان\n\n"
        f"{format_spread_section(th_stats)}\n"
        "ℹ️ این تحلیل بر پایه z-score و رتبه صدکی نسبت به کل تاریخچه موجود (تا ۲ سال) محاسبه می‌شود؛ "
        "اسپرد بسیار بالاتر از حد معمول معمولاً نشانه تنش/عدم‌قطعیت بازار و اسپرد بسیار پایین‌تر نشانه آرامش نسبی بازار است.\n\n"
        "⚠️ این گزارش صرفاً تحلیل آماری بر پایه داده تاریخی است و توصیه سرمایه‌گذاری محسوب نمی‌شود."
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
    print("🚀 Starting Tehran/Herat USD spread analysis (TGJU)...")
    merged = build_merged_dataset()
    message = build_message(merged)
    send_message_to_telegram(message)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()

