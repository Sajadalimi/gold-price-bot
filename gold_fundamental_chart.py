import os
import json
import requests
from datetime import datetime

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

BASE = "https://monetary-metals.s3.amazonaws.com/temporary/4/Monetary-Metals_{metal}_{kind}_{period}_large.jpg"

# هر چارت: (کلید، عنوان فارسی، لیست آدرس‌های کاندید به ترتیب اولویت)
# اگر آدرسی در دسترس نباشد (404 / غیرتصویر) رد می‌شود و بقیه ارسال می‌شوند.
CHARTS = [
    ("gold_fundamental", "🥇 قیمت فاندامنتال انس طلا (۳ ماهه)",
     [BASE.format(metal="gold", kind="fundamental", period="3m")]),
    ("silver_fundamental", "🥈 قیمت فاندامنتال انس نقره (۳ ماهه)",
     [BASE.format(metal="silver", kind="fundamental", period="3m")]),
    ("gold_fundamental_1y", "🥇 قیمت فاندامنتال انس طلا (۱ ساله)",
     [BASE.format(metal="gold", kind="fundamental", period="1y")]),
    ("silver_fundamental_1y", "🥈 قیمت فاندامنتال انس نقره (۱ ساله)",
     [BASE.format(metal="silver", kind="fundamental", period="1y")]),
    ("gold_basis", "🥇 بیس و کوبیس طلا",
     [BASE.format(metal="gold", kind=k, period="3m") for k in ("basis_cobasis", "basis", "cobasis")]),
    ("silver_basis", "🥈 بیس و کوبیس نقره",
     [BASE.format(metal="silver", kind=k, period="3m") for k in ("basis_cobasis", "basis", "cobasis")]),
]

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                         "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"}


def download_chart(key, urls):
    for url in urls:
        try:
            r = requests.get(url, headers=HEADERS, timeout=20)
            ctype = r.headers.get("content-type", "")
            if r.status_code == 200 and ctype.startswith("image") and len(r.content) > 5000:
                print(f"OK  {key}: {url} ({len(r.content)} bytes)")
                return r.content
            print(f"SKIP {key}: {url} -> {r.status_code} {ctype}")
        except Exception as e:
            print(f"SKIP {key}: {url} -> {e}")
    return None


def send_media_group(items, footer):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMediaGroup"
    media, files = [], {}
    for i, (key, caption, content) in enumerate(items):
        name = f"photo{i}"
        files[name] = (f"{key}.jpg", content, "image/jpeg")
        cap = caption if i < len(items) - 1 else f"{caption}\n\n{footer}"
        media.append({"type": "photo", "media": f"attach://{name}",
                      "caption": cap, "parse_mode": "HTML"})
    r = requests.post(url, data={"chat_id": CHAT_ID, "media": json.dumps(media)},
                      files=files, timeout=60)
    if r.status_code != 200:
        print("Telegram API error response:", r.text)
    r.raise_for_status()


def send_photo(key, caption, content):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                      files={"photo": (f"{key}.jpg", content, "image/jpeg")}, timeout=60)
    if r.status_code != 200:
        print("Telegram API error response:", r.text)
    r.raise_for_status()


def main():
    items = []
    for key, caption, urls in CHARTS:
        content = download_chart(key, urls)
        if content:
            items.append((key, caption, content))

    if not items:
        raise RuntimeError("هیچ چارتی دانلود نشد")

    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    footer = (f"منبع: Monetary Metals\n🕐 {now}\n\n"
              "📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>")

    # حداکثر ۱۰ عکس در هر آلبوم تلگرام
    for start in range(0, len(items), 10):
        batch = items[start:start + 10]
        if len(batch) == 1:
            key, caption, content = batch[0]
            send_photo(key, f"{caption}\n\n{footer}", content)
        else:
            send_media_group(batch, footer)

    print(f"Sent {len(items)} chart(s) to Telegram successfully.")


if __name__ == "__main__":
    main()
