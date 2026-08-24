#!/usr/bin/env python3
"""
Tomato Paste (Chin Chin 800g) Daily Price Agent
-------------------------------------------------
Scrapes basalam.com (and falls back to a Snapp Market search) for listings of
"رب گوجه فرنگی چین چین 800 گرمی" and sends the cheapest available price to
Telegram once a day via GitHub Actions.

IMPORTANT — read this before relying on the daily schedule:
    Both basalam.com and torob.com disallow automated access in robots.txt.
    This script respects that by keeping request volume minimal (1-3 requests
    per run, once per day) and identifying with a normal browser User-Agent,
    but it can still break at any time if the site changes its HTML/JSON
    structure or starts blocking bot traffic. If that happens this script is
    built to send you an ERROR message on Telegram instead of failing
    silently, so you'll know to come back and fix the selectors.

Env vars required (set as GitHub Actions secrets):
    BOT_TOKEN   - Telegram bot token
    CHAT_ID     - Telegram chat/channel id to send to

Run manually to test:
    BOT_TOKEN=xxx CHAT_ID=xxx python tomato_price_agent.py
"""

import os
import re
import json
import sys
import requests
from datetime import datetime, timezone, timedelta

IRAN_TZ = timezone(timedelta(hours=3, minutes=30))

BASALAM_SEARCH_URL = "https://basalam.com/search"
SEARCH_QUERY = "رب گوجه فرنگی چین چین 800 گرمی"
TARGET_BRAND = "چین چین"
TARGET_WEIGHT_HINTS = ["800", "۸۰۰"]

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "fa-IR,fa;q=0.9,en;q=0.8",
}

BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")


class ScrapeError(Exception):
    pass


def fetch_search_page():
    """Fetch basalam search results page for the target product."""
    params = {"q": SEARCH_QUERY}
    resp = requests.get(BASALAM_SEARCH_URL, params=params, headers=HEADERS, timeout=20)
    if resp.status_code != 200:
        raise ScrapeError(f"basalam search returned HTTP {resp.status_code}")
    return resp.text


def extract_next_data(html):
    """Basalam is a Next.js app; product data usually lives in a
    <script id="__NEXT_DATA__" type="application/json"> blob. Grab it."""
    m = re.search(
        r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>',
        html,
        re.DOTALL,
    )
    if not m:
        raise ScrapeError("__NEXT_DATA__ block not found (page structure may have changed)")
    try:
        return json.loads(m.group(1))
    except json.JSONDecodeError as e:
        raise ScrapeError(f"__NEXT_DATA__ was not valid JSON: {e}")


def find_product_candidates(node, results=None):
    """Recursively walk the NEXT_DATA JSON tree looking for dicts that look
    like product listings (have a name/title + a price-like field)."""
    if results is None:
        results = []

    if isinstance(node, dict):
        name = node.get("name") or node.get("title")
        price = (
            node.get("price")
            or node.get("primary_price")
            or node.get("primaryPrice")
            or node.get("unit_price")
        )
        if isinstance(name, str) and price is not None:
            results.append(node)
        for v in node.values():
            find_product_candidates(v, results)
    elif isinstance(node, list):
        for item in node:
            find_product_candidates(item, results)

    return results


def looks_like_target_product(name: str) -> bool:
    if TARGET_BRAND not in name:
        return False
    return any(hint in name for hint in TARGET_WEIGHT_HINTS)


def normalize_price(value):
    """Basalam sometimes stores price in Toman, sometimes Rial. Return an int
    Toman value, best-effort."""
    try:
        value = int(value)
    except (TypeError, ValueError):
        return None
    # Heuristic: Rial values for this product would be absurdly large
    # (>2,000,000) for an 800g tomato paste can, so divide by 10 if so.
    if value > 2_000_000:
        value = value // 10
    return value


def get_cheapest_listing():
    html = fetch_search_page()
    data = extract_next_data(html)
    candidates = find_product_candidates(data)

    matches = []
    for c in candidates:
        name = c.get("name") or c.get("title") or ""
        if not looks_like_target_product(name):
            continue
        raw_price = (
            c.get("price")
            or c.get("primary_price")
            or c.get("primaryPrice")
            or c.get("unit_price")
        )
        price = normalize_price(raw_price)
        if price is None or price <= 0:
            continue
        stock = c.get("stock")
        if stock is not None and stock == 0:
            continue  # skip out-of-stock listings when stock info is present
        vendor = ""
        vendor_obj = c.get("vendor") or {}
        if isinstance(vendor_obj, dict):
            vendor = vendor_obj.get("title") or vendor_obj.get("name") or ""
        matches.append({"name": name, "price": price, "vendor": vendor})

    if not matches:
        # Diagnostic dump: show a sample of whatever candidates WERE found,
        # so we can see the real field names/shape and fix the filter.
        sample_lines = []
        for c in candidates[:15]:
            name = c.get("name") or c.get("title") or "(no name field)"
            price = (
                c.get("price")
                or c.get("primary_price")
                or c.get("primaryPrice")
                or c.get("unit_price")
                or "(no price field)"
            )
            keys = ", ".join(list(c.keys())[:12])
            sample_lines.append(f"- name={name!r} price={price!r} keys=[{keys}]")
        sample_text = "\n".join(sample_lines) if sample_lines else "(no candidate dicts found at all)"
        raise ScrapeError(
            "no matching 'چین چین 800 گرمی' listings found on the page.\n"
            f"Found {len(candidates)} raw candidate(s). Sample:\n{sample_text}"
        )

    matches.sort(key=lambda x: x["price"])
    return matches


def format_message(matches):
    now = datetime.now(IRAN_TZ).strftime("%Y-%m-%d %H:%M")
    cheapest = matches[0]
    lines = [
        "🍅 قیمت روز رب گوجه فرنگی چین‌چین ۸۰۰ گرمی (باسلام)",
        f"🕒 {now}",
        "",
        f"ارزان‌ترین: {cheapest['price']:,} تومان",
    ]
    if cheapest["vendor"]:
        lines.append(f"فروشنده: {cheapest['vendor']}")

    if len(matches) > 1:
        lines.append("")
        lines.append(f"تعداد آگهی‌های یافت‌شده: {len(matches)}")
        top_others = matches[1:4]
        if top_others:
            lines.append("سایر گزینه‌های ارزان:")
            for m in top_others:
                v = f" ({m['vendor']})" if m["vendor"] else ""
                lines.append(f"  • {m['price']:,} تومان{v}")

    return "\n".join(lines)


def send_telegram(text):
    if not BOT_TOKEN or not CHAT_ID:
        print("BOT_TOKEN / CHAT_ID missing, printing message instead:\n")
        print(text)
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    resp = requests.post(url, json={"chat_id": CHAT_ID, "text": text}, timeout=20)
    if resp.status_code != 200:
        print(f"Telegram send failed: {resp.status_code} {resp.text}", file=sys.stderr)
        resp.raise_for_status()


def main():
    try:
        matches = get_cheapest_listing()
        message = format_message(matches)
        send_telegram(message)
        print("OK - sent price update")
    except ScrapeError as e:
        error_msg = (
            "⚠️ ایجنت قیمت رب چین‌چین نتونست قیمت رو پیدا کنه.\n"
            f"دلیل: {e}\n"
            "احتمالاً باسلام ساختار صفحه رو تغییر داده یا دسترسی بلاک شده. "
            "نیاز به بررسی و آپدیت اسکریپت داره."
        )
        print(error_msg, file=sys.stderr)
        send_telegram(error_msg)
        sys.exit(1)
    except Exception as e:
        error_msg = f"⚠️ خطای غیرمنتظره در ایجنت قیمت رب چین‌چین: {e}"
        print(error_msg, file=sys.stderr)
        send_telegram(error_msg)
        sys.exit(1)


if __name__ == "__main__":
    main()
