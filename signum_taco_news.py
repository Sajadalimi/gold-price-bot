import os
import requests
import feedparser
from datetime import datetime, timedelta, timezone
from urllib.parse import quote

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

# چند عبارت جستجوی مختلف برای پوشش بهتر
SEARCH_QUERIES = [
    "Signum Global Advisors Hormuz TACO Index",
    "Andrew Bishop TACO Index Iran",
    "Hormuz TACO Index Trump",
]

# فقط خبرهایی که در این بازه اخیر منتشر شدن رو در نظر بگیر
LOOKBACK_DAYS = 3


def search_news(query):
    url = f"https://news.google.com/rss/search?q={quote(query)}&hl=en-US&gl=US&ceid=US:en"
    feed = feedparser.parse(url)
    return feed.entries


def is_recent(entry, cutoff):
    if not hasattr(entry, "published_parsed") or entry.published_parsed is None:
        return False
    published = datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
    return published >= cutoff


def collect_recent_articles():
    cutoff = datetime.now(timezone.utc) - timedelta(days=LOOKBACK_DAYS)
    seen_links = set()
    articles = []

    for query in SEARCH_QUERIES:
        print(f"Searching: {query}")
        entries = search_news(query)
        for entry in entries:
            if not is_recent(entry, cutoff):
                continue
            link = entry.get("link", "")
            if link in seen_links:
                continue
            seen_links.add(link)
            articles.append({
                "title": entry.get("title", "بدون عنوان"),
                "link": link,
                "source": entry.get("source", {}).get("title", "") if hasattr(entry, "source") else "",
                "published": entry.get("published", ""),
            })

    return articles


def build_message(articles):
    lines = ["📰 <b>اخبار جدید درباره شاخص Hormuz TACO (مؤسسه Signum)</b>\n"]
    for a in articles[:8]:  # حداکثر ۸ خبر برای جلوگیری از پیام خیلی طولانی
        source_part = f" — {a['source']}" if a["source"] else ""
        lines.append(f"🔹 {a['title']}{source_part}\n{a['link']}\n")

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
    print("🔎 Checking for new Signum Hormuz TACO Index coverage...")
    articles = collect_recent_articles()

    if not articles:
        print("No recent news found. Nothing sent.")
        return

    print(f"Found {len(articles)} recent article(s). Sending to Telegram...")
    message = build_message(articles)
    send_message_to_telegram(message)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
