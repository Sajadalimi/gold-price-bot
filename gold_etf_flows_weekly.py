import os
import pandas as pd
import requests
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

# منبع رسمی و رایگان: State Street / SPDR Gold Shares (GLD) - بزرگ‌ترین ETF طلای دنیا
GLD_CSV_URL = "https://www.spdrgoldshares.com/assets/dynamic/GLD/GLD_US_archive_EN.csv"


def fetch_gld_holdings():
    print("Fetching GLD holdings history from SPDR (State Street)...")
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/csv,text/plain,*/*",
    }
    r = requests.get(GLD_CSV_URL, headers=headers, timeout=30)
    print(f"Response status: {r.status_code}, content-type: {r.headers.get('content-type')}")
    r.raise_for_status()

    from io import StringIO
    raw_text = r.text
    lines = raw_text.splitlines()

    print(f"Total lines received: {len(lines)}")
    print("First 10 lines of response:")
    for line in lines[:10]:
        print(repr(line))

    header_idx = None
    for i, line in enumerate(lines):
        if line.strip().lower().startswith("date,"):
            header_idx = i
            break

    if header_idx is None:
        raise RuntimeError(
            "خط هدر CSV (Date,...) پیدا نشد. احتمالاً پاسخ سرور HTML یا خطا بوده، نه فایل CSV واقعی. "
            f"چند خط اول پاسخ: {lines[:5]}"
        )

    csv_text = "\n".join(lines[header_idx:])

    df = pd.read_csv(StringIO(csv_text), on_bad_lines="skip")
    df.columns = [c.strip() for c in df.columns]

    date_col = next(c for c in df.columns if c.strip().lower() == "date")
    tonnes_col = next(c for c in df.columns if "tonnes" in c.lower())
    ounces_col = next(c for c in df.columns if "ounces" in c.lower())
    price_col = next(c for c in df.columns if "close" in c.lower())

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce", format="%d-%b-%Y")
    if df[date_col].isna().all():
        df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    df[tonnes_col] = pd.to_numeric(df[tonnes_col], errors="coerce")
    df[ounces_col] = pd.to_numeric(df[ounces_col], errors="coerce")
    df[price_col] = pd.to_numeric(df[price_col], errors="coerce")

    df = df.dropna(subset=[date_col, tonnes_col]).sort_values(date_col).reset_index(drop=True)

    print(f"GLD holdings data shape: {df.shape}")
    return df, date_col, tonnes_col, ounces_col, price_col


def build_message(df, date_col, tonnes_col, ounces_col, price_col):
    latest = df.iloc[-1]
    latest_date = latest[date_col]

    # نزدیک‌ترین رکورد به ۷ روز قبل و ۳۰ روز قبل
    week_ago_target = latest_date - pd.Timedelta(days=7)
    month_ago_target = latest_date - pd.Timedelta(days=30)

    week_ago_rows = df[df[date_col] <= week_ago_target]
    month_ago_rows = df[df[date_col] <= month_ago_target]

    week_ago = week_ago_rows.iloc[-1] if not week_ago_rows.empty else None
    month_ago = month_ago_rows.iloc[-1] if not month_ago_rows.empty else None

    current_tonnes = float(latest[tonnes_col])
    current_price = float(latest[price_col])

    def format_change(current, past_row, label):
        if past_row is None:
            return f"{label}: داده کافی موجود نیست"
        past_tonnes = float(past_row[tonnes_col])
        change_tonnes = current_tonnes - past_tonnes
        change_pct = (change_tonnes / past_tonnes * 100) if past_tonnes else 0
        arrow = "🟢 ورود سرمایه (Inflow)" if change_tonnes > 0 else \
                ("🔴 خروج سرمایه (Outflow)" if change_tonnes < 0 else "➖ بدون تغییر")
        return (
            f"{label}: {change_tonnes:+,.2f} تن ({change_pct:+.2f}%)\n"
            f"   {arrow}"
        )

    today_g = datetime.now().strftime("%Y-%m-%d")

    message = (
        "🥇 <b>گزارش هفتگی جریان صندوق طلا (GLD)</b>\n"
        f"بزرگ‌ترین ETF طلای دنیا | منبع: State Street / SPDR\n"
        f"داده تا تاریخ: {latest_date.strftime('%Y-%m-%d')} | ارسال: {today_g}\n\n"
        f"🏦 کل طلای نگهداری‌شده: {current_tonnes:,.2f} تن ({float(latest[ounces_col]):,.0f} اونس)\n"
        f"💰 قیمت GLD: ${current_price:,.2f}\n\n"
        f"📊 <b>{format_change(current_tonnes, week_ago, 'تغییر هفتگی')}</b>\n\n"
        f"📊 <b>{format_change(current_tonnes, month_ago, 'تغییر ماهانه (۳۰ روز اخیر)')}</b>\n\n"
        "ℹ️ افزایش دارایی صندوق (Inflow) معمولاً نشانه افزایش تقاضای نهادی/سرمایه‌گذاری برای طلاست؛ "
        "کاهش آن (Outflow) نشانه کاهش اقبال سرمایه‌گذاران به این دارایی است. GLD به‌تنهایی حدود یک‌سوم "
        "کل بازار جهانی ETFهای طلا را تشکیل می‌دهد و به‌عنوان شاخص پیشرو (leading indicator) بازار در نظر گرفته می‌شود.\n\n"
        "⚠️ این گزارش صرفاً تحلیل آماری بر پایه داده رسمی است و توصیه سرمایه‌گذاری محسوب نمی‌شود.\n\n"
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
    print("🚀 Starting weekly Gold ETF (GLD) flows report...")
    df, date_col, tonnes_col, ounces_col, price_col = fetch_gld_holdings()
    message = build_message(df, date_col, tonnes_col, ounces_col, price_col)
    send_message_to_telegram(message)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
