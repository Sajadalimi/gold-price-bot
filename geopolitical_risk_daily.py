import os
import pandas as pd
import requests
from datetime import datetime

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

# منبع رسمی و رایگان: AI-GPR Index توسط Matteo Iacoviello (فدرال رزرو) و Jonathan Tong
DATA_URL = "https://www.matteoiacoviello.com/ai_gpr_files/ai_gpr_data_daily.csv"


def fetch_gpr_data():
    print("Fetching AI-GPR daily data...")
    df = pd.read_csv(DATA_URL)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    return df


def level_label(value):
    """
    شاخص حول میانگین ۱۰۰ (بازه ۱۹۸۵-۲۰۱۹) نرمال شده
    """
    if value >= 200:
        return "🔴 بسیار بالا"
    elif value >= 150:
        return "🟠 بالا"
    elif value >= 100:
        return "🟡 کمی بالاتر از میانگین بلندمدت"
    else:
        return "🟢 پایین‌تر از میانگین بلندمدت"


def build_message(df):
    latest = df.iloc[-1]
    latest_date = latest["Date"]

    # مقایسه با روز قبل و یک هفته قبل (در صورت وجود)
    prev_day = df.iloc[-2] if len(df) >= 2 else None
    week_ago_rows = df[df["Date"] <= latest_date - pd.Timedelta(days=7)]
    week_ago = week_ago_rows.iloc[-1] if not week_ago_rows.empty else None

    def pct_change(current, old):
        if old is None or old == 0:
            return None
        return (current - old) / abs(old) * 100

    gpr_ai = latest["GPR_AI"]
    gpr_original = latest["GPR_AER"]
    gpr_oil = latest["GPR_OIL"]
    gpr_threats = latest["THREATS_GPR_AI"]
    gpr_acts = latest["ACTS_GPR_AI"]

    day_change = pct_change(gpr_ai, prev_day["GPR_AI"]) if prev_day is not None else None
    week_change = pct_change(gpr_ai, week_ago["GPR_AI"]) if week_ago is not None else None

    def fmt_change(val):
        if val is None:
            return "نامشخص"
        arrow = "🔺" if val > 0 else ("🔻" if val < 0 else "➖")
        return f"{arrow} {val:+.1f}%"

    today_g = datetime.now().strftime("%Y-%m-%d")
    data_date = latest_date.strftime("%Y-%m-%d")

    message = (
        "🌍 <b>شاخص ریسک ژئوپلیتیک (AI-GPR)</b>\n"
        f"منبع: Caldara &amp; Iacoviello / Federal Reserve\n"
        f"تاریخ داده: {data_date} | ارسال: {today_g}\n\n"
        f"📊 شاخص کلی: <b>{gpr_ai:.1f}</b> ({level_label(gpr_ai)})\n"
        f"   تغییر نسبت به دیروز: {fmt_change(day_change)}\n"
        f"   تغییر نسبت به هفته قبل: {fmt_change(week_change)}\n\n"
        f"📰 شاخص کلیدواژه‌ای اصلی (GPR سنتی): {gpr_original:.1f}\n"
        f"🛢️ شاخص ریسک ژئوپلیتیک نفت: {gpr_oil:.1f}\n"
        f"⚔️ زیرشاخص تهدیدها: {gpr_threats:.1f}\n"
        f"💥 زیرشاخص اقدامات (جنگ/تروریسم رخ‌داده): {gpr_acts:.1f}\n\n"
        "ℹ️ شاخص حول میانگین ۱۰۰ (بازه ۱۹۸۵-۲۰۱۹) نرمال شده؛ اعداد بالاتر یعنی پوشش خبری بیشتر از تنش‌های ژئوپلیتیک.\n\n"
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
    print("🚀 Starting daily Geopolitical Risk Index report...")
    df = fetch_gpr_data()
    message = build_message(df)
    send_message_to_telegram(message)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
