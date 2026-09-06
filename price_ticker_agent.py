import os
from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import algotik_tse as att

TEHRAN = ZoneInfo("Asia/Tehran")

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

# ============================================================
# لیست کامل ارز و طلا/سکه‌های پشتیبانی‌شده توسط algotik_tse
# (طبق مستندات رسمی: https://github.com/mohsenalipour/algotik_tse)
# ============================================================

CURRENCIES = [
    ("dollar", "💵 دلار آمریکا"),
    ("euro", "💶 یورو"),
    ("derham", "🇦🇪 درهم امارات"),
    ("lira", "🇹🇷 لیر ترکیه"),
    ("pond", "💷 پوند انگلیس"),
    ("yuan", "🇨🇳 یوان چین"),
]

GOLD_AND_COINS = [
    ("sekeh", "🥇 سکه امامی"),
    ("nim_sekeh", "🥈 نیم سکه"),
    ("rob_sekeh", "🥉 ربع سکه"),
    ("sekeh_gerami", "🔸 سکه گرمی"),
    ("ons", "🌍 انس جهانی طلا"),
    ("mesghal", "⚖️ مثقال طلا"),
    ("gold_18", "✨ طلای ۱۸ عیار"),
    ("gold_24", "💠 طلای ۲۴ عیار"),
]

ALL_ITEMS = CURRENCIES + GOLD_AND_COINS


# ============================================================
# DATA
# ============================================================

def fetch_item(name):
    """
    آخرین دو رکورد قیمتی یک آیتم رو می‌گیره تا تغییر روزانه هم محاسبه بشه.
    در صورت بروز خطا None برمی‌گردونه تا کل گزارش به‌خاطر یک آیتم خراب نشه.
    """
    try:
        df = att.get_currency(
            name=name,
            limit=2,
            date_format="gregorian",
            ascending=True,
            progress=False,
        )
        if df is None or df.empty:
            return None

        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df = df.dropna(subset=["Close"])
        if df.empty:
            return None

        current = float(df["Close"].iloc[-1])
        previous = float(df["Close"].iloc[-2]) if len(df) >= 2 else None
        change_pct = ((current - previous) / previous * 100) if previous else None

        return {"current": current, "change_pct": change_pct}

    except Exception as e:
        print(f"⚠️ Warning: could not fetch '{name}': {e}")
        return None


# ============================================================
# REPORT
# ============================================================

def format_row(label, result):
    if result is None:
        return f"{label}: داده در دسترس نبود"

    price = result["current"]
    change = result["change_pct"]

    if change is None:
        arrow = ""
        change_str = ""
    elif change > 0.01:
        arrow = "🔺"
        change_str = f" ({change:+.2f}%)"
    elif change < -0.01:
        arrow = "🔻"
        change_str = f" ({change:+.2f}%)"
    else:
        arrow = "➖"
        change_str = f" ({change:+.2f}%)"

    return f"{label}: <b>{price:,.0f}</b> تومان {arrow}{change_str}"


def build_report():
    now = datetime.now(TEHRAN)

    lines = []
    lines.append("💹 <b>گزارش لحظه‌ای قیمت ارز و طلا</b>")
    lines.append(f"🕙 {now.strftime('%Y-%m-%d %H:%M')} تهران")
    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append("💱 <b>ارزها</b>")
    lines.append("")
    for name, label in CURRENCIES:
        result = fetch_item(name)
        lines.append(format_row(label, result))

    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append("🥇 <b>طلا و سکه</b>")
    lines.append("")
    for name, label in GOLD_AND_COINS:
        result = fetch_item(name)
        lines.append(format_row(label, result))

    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append("ℹ️ منبع: TGJU (از طریق algotik_tse) | هر ۲ ساعت یک‌بار (۱۰ صبح تا ۸ شب)")
    lines.append("📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>")

    return "\n".join(lines)


# ============================================================
# TELEGRAM
# ============================================================

def send_telegram(message):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    r = requests.post(
        url,
        data={
            "chat_id": CHAT_ID,
            "text": message,
            "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=30,
    )
    if r.status_code != 200:
        print("Telegram API error response:", r.text)
    r.raise_for_status()


# ============================================================
# MAIN
# ============================================================

def main():
    print("🚀 Fetching all currency/gold prices...")
    report = build_report()
    print(report)
    send_telegram(report)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
