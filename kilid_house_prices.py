import os
import requests
from datetime import datetime, timezone, timedelta
from playwright.sync_api import sync_playwright

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

PAGE_URL = (
    "https://kilid.com/house-prices/tehran"
    "?center=51.170692445580926,35.64456108415699"
    "&zoom=9.310951781391076&city=272905&mLevel=municipal&mMetric=price"
)
IMAGE_PATH = "kilid_house_prices.png"
IRAN_TZ = timezone(timedelta(hours=3, minutes=30))


def take_screenshot():
    print(f"Opening {PAGE_URL} ...")
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])
        context = browser.new_context(
            viewport={"width": 1600, "height": 1000},
            device_scale_factor=1.5,
            locale="fa-IR",
            timezone_id="Asia/Tehran",
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
        )
        page = context.new_page()
        page.goto(PAGE_URL, wait_until="domcontentloaded", timeout=90000)
        try:
            page.wait_for_load_state("networkidle", timeout=60000)
        except Exception:
            print("networkidle timeout, continuing...")
        # زمان اضافه برای رندر کامل نقشه و لایه قیمت‌ها
        page.wait_for_timeout(15000)
        page.screenshot(path=IMAGE_PATH, full_page=False)
        browser.close()
    print(f"Screenshot saved: {IMAGE_PATH}")


def send_photo_to_telegram(image_path, caption):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(image_path, "rb") as photo:
        r = requests.post(
            url,
            data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
            files={"photo": photo},
            timeout=60,
        )
    if r.status_code != 200:
        print("Telegram API error response:", r.text)
    r.raise_for_status()


def main():
    take_screenshot()
    now = datetime.now(IRAN_TZ).strftime("%Y-%m-%d %H:%M")
    caption = (
        "🏠 <b>نقشه قیمت مسکن تهران (قیمت هر متر)</b>\n"
        "منبع: کلید\n\n"
        f"🕐 {now} تهران\n\n"
        "📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>"
    )
    send_photo_to_telegram(IMAGE_PATH, caption)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
