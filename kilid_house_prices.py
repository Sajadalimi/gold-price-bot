import os
import json
import requests
from datetime import datetime, timezone, timedelta
from playwright.sync_api import sync_playwright

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

IRAN_TZ = timezone(timedelta(hours=3, minutes=30))
MAX_HEIGHT = 5000  # محدودیت ابعاد تلگرام برای عکس

PAGES = [
    {
        "key": "tehran",
        "caption": "🏠 نقشه قیمت مسکن تهران (قیمت هر متر) | منبع: کلید",
        "url": (
            "https://kilid.com/house-prices/tehran"
            "?center=51.170692445580926,35.64456108415699"
            "&zoom=9.310951781391076&city=272905&mLevel=municipal&mMetric=price"
        ),
        "wait_ms": 15000,
        "full_page": False,
    },
    {
        "key": "mashhad",
        "caption": "🏠 نقشه قیمت مسکن مشهد (قیمت هر متر) | منبع: کلید",
        "url": (
            "https://kilid.com/house-prices/mashhad"
            "?center=59.48268993335191,36.29803547564866"
            "&zoom=10.148939492812785&city=272895&mLevel=municipal&mMetric=price"
        ),
        "wait_ms": 15000,
        "full_page": False,
    },
    {
        "key": "abnous",
        "caption": "🏢 دیتاهاب بازار مسکن تهران | منبع: آبنوس",
        "url": "https://abnouspmc.com/datahub/tehran-realestate/",
        "wait_ms": 10000,
        "full_page": True,
    },
]


def take_screenshots():
    results = []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--no-sandbox"])
        context = browser.new_context(
            viewport={"width": 1600, "height": 1000},
            locale="fa-IR",
            timezone_id="Asia/Tehran",
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
            ),
        )
        for item in PAGES:
            path = f"{item['key']}.png"
            try:
                print(f"Opening {item['url']} ...")
                page = context.new_page()
                page.goto(item["url"], wait_until="domcontentloaded", timeout=90000)
                try:
                    page.wait_for_load_state("networkidle", timeout=60000)
                except Exception:
                    print("networkidle timeout, continuing...")
                page.wait_for_timeout(item["wait_ms"])

                if item["full_page"]:
                    height = page.evaluate("document.documentElement.scrollHeight")
                    page.screenshot(
                        path=path,
                        full_page=True,
                        clip={"x": 0, "y": 0, "width": 1600, "height": min(height, MAX_HEIGHT)},
                    )
                else:
                    page.screenshot(path=path)
                page.close()
                results.append((item["caption"], path))
                print(f"Saved {path}")
            except Exception as e:
                print(f"FAILED {item['key']}: {e}")
        browser.close()
    return results


def send_media_group(items):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMediaGroup"
    now = datetime.now(IRAN_TZ).strftime("%Y-%m-%d %H:%M")
    media, files, handles = [], {}, []
    for i, (caption, path) in enumerate(items):
        name = f"photo{i}"
        f = open(path, "rb")
        handles.append(f)
        files[name] = f
        cap = caption if i < len(items) - 1 else f"{caption}\n🕐 {now} تهران"
        media.append({"type": "photo", "media": f"attach://{name}", "caption": cap})
    try:
        r = requests.post(url, data={"chat_id": CHAT_ID, "media": json.dumps(media)},
                          files=files, timeout=90)
    finally:
        for f in handles:
            f.close()
    if r.status_code != 200:
        print("Telegram API error response:", r.text)
    r.raise_for_status()


def main():
    items = take_screenshots()
    if not items:
        raise RuntimeError("هیچ اسکرین‌شاتی گرفته نشد")
    send_media_group(items)
    print(f"Sent {len(items)} screenshot(s) to Telegram successfully.")


if __name__ == "__main__":
    main()
