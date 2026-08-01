import os
import requests
from datetime import datetime

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

# آدرس ثابت نمودار قیمت فاندامنتال طلا (هر روز صبح به‌وقت شرق آمریکا خودکار آپدیت می‌شه)
CHART_URL = "https://monetary-metals.s3.amazonaws.com/temporary/4/Monetary-Metals_gold_fundamental_3m_large.jpg"
IMAGE_PATH = "gold_fundamental_price.jpg"


def download_chart():
    print(f"Downloading chart from {CHART_URL} ...")
    r = requests.get(CHART_URL, timeout=20)
    r.raise_for_status()
    with open(IMAGE_PATH, "wb") as f:
        f.write(r.content)
    print(f"Chart saved as {IMAGE_PATH} ({len(r.content)} bytes)")


def send_photo_to_telegram(image_path, caption):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(image_path, "rb") as photo:
        files = {"photo": photo}
        data = {
            "chat_id": CHAT_ID,
            "caption": caption,
            "parse_mode": "HTML"
        }
        r = requests.post(url, data=data, files=files)
        if r.status_code != 200:
            print("Telegram API error response:", r.text)
        r.raise_for_status()


def main():
    download_chart()

    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    caption = (
        "🥇 <b>قیمت فاندامنتال انس طلا</b>\n"
        "منبع: Monetary Metals (بازه ۳ ماهه)\n\n"
        f"🕐 {now}\n\n"
        "📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>"
    )
    send_photo_to_telegram(IMAGE_PATH, caption)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
