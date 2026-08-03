import os
import re
import requests
import feedparser
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

SEARCH_QUERY = "Kitco News Weekly Gold Survey"
LOOKBACK_DAYS = 8  # هفته گذشته را پوشش می‌دهد


def search_news(query):
    url = f"https://news.google.com/rss/search?q={quote(query)}&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(url)
    return feed.entries


def is_recent(entry, cutoff):
    if not hasattr(entry, "published_parsed") or entry.published_parsed is None:
        return False
    published = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
    return published >= cutoff


def find_latest_survey_article():
    cutoff = datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)
    entries = search_news(SEARCH_QUERY)

    # فقط مقالاتی که واقعاً از kitco.com هستن و اخیراً منتشر شدن
    candidates = []
    for entry in entries:
        link = entry.get("link", "")
        source = entry.get("source", {}).get("title", "") if hasattr(entry, "source") else ""
        if "kitco" not in link.lower() and "kitco" not in source.lower():
            continue
        if not is_recent(entry, cutoff):
            continue
        candidates.append(entry)

    if not candidates:
        return None

    # جدیدترین را انتخاب کن
    candidates.sort(key=lambda e: e.published_parsed, reverse=True)
    return candidates[0]


def strip_html(text):
    """حذف هر تگ HTML (مثل <font>, <a> که گوگل نیوز اضافه می‌کند و تلگرام پشتیبانی نمی‌کند)"""
    if not text:
        return ""
    clean = re.sub(r"<[^>]+>", "", text)
    clean = clean.replace("&nbsp;", " ").replace("&amp;", "&").replace("&#39;", "'").replace("&quot;", '"')
    return clean.strip()


def build_message(entry):
    title = strip_html(entry.get("title", "بدون عنوان"))
    link = entry.get("link", "")
    summary = strip_html(entry.get("summary", ""))
    published = entry.get("published", "")

    message = (
        "🥇 <b>نظرسنجی هفتگی طلای Kitco News</b>\n\n"
        f"📰 {title}\n\n"
    )

    if summary:
        message += f"{summary}\n\n"

    message += (
        f"🔗 <a href='{link}'>مطالعه گزارش کامل</a>\n"
        f"🕐 {published}\n\n"
        "📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>"
    )
    return message


def send_message_to_telegram(text):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": False
    }
    r = requests.post(url, data=payload)
    if r.status_code != 200:
        print("Telegram API error response:", r.text)
    r.raise_for_status()


def main():
    print("🔎 Searching for the latest Kitco Weekly Gold Survey article...")
    entry = find_latest_survey_article()

    if entry is None:
        print("No recent Kitco Weekly Gold Survey article found. Nothing sent.")
        return

    message = build_message(entry)
    send_message_to_telegram(message)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
