import os
import re
import json
import time
import hashlib
from pathlib import Path
from urllib.parse import urljoin, urlparse, parse_qs, urlencode, urlunparse

import requests
from bs4 import BeautifulSoup
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


BASE_URL = "https://amlak.razavi.ir"
LIST_URL = f"{BASE_URL}/panel/auctions?page=1"
STATE_FILE = Path("auction_state.json")
MAX_PAGES = 20

BOT_TOKEN = os.getenv("BOT_TOKEN", "").strip()
CHAT_ID = os.getenv("CHAT_ID", "").strip()

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "fa-IR,fa;q=0.9,en;q=0.5",
}


def make_session():
    session = requests.Session()
    session.headers.update(HEADERS)

    retry = Retry(
        total=3,
        connect=3,
        read=3,
        backoff_factor=1.5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


SESSION = make_session()


def normalize_text(value):
    value = value.replace("\u200c", " ")
    value = re.sub(r"\s+", " ", value)
    return value.strip()


def send_telegram(message):
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError(
            "Missing BOT_TOKEN or CHAT_ID GitHub secret."
        )

    api_url = (
        f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    )

    # Telegram message limit is 4096 characters.
    chunks = []
    while len(message) > 3900:
        cut = message.rfind("\n", 0, 3900)
        if cut < 1000:
            cut = 3900
        chunks.append(message[:cut])
        message = message[cut:].lstrip()

    if message:
        chunks.append(message)

    for chunk in chunks:
        response = SESSION.post(
            api_url,
            json={
                "chat_id": CHAT_ID,
                "text": chunk,
                "disable_web_page_preview": True,
            },
            timeout=25,
        )
        response.raise_for_status()

        data = response.json()
        if not data.get("ok"):
            raise RuntimeError(
                f"Telegram API error: {data}"
            )


def fetch_page(url):
    response = SESSION.get(url, timeout=35)

    if response.status_code in (401, 403):
        raise RuntimeError(
            f"Site denied access: HTTP {response.status_code}. "
            "The site may require browser-based access."
        )

    response.raise_for_status()

    if not response.text.strip():
        raise RuntimeError("The website returned an empty page.")

    return response.text


def canonical_url(url):
    parsed = urlparse(url)
    query = parse_qs(parsed.query, keep_blank_values=True)

    # Remove tracking parameters but retain identifiers and pagination.
    query = {
        key: value
        for key, value in query.items()
        if not key.lower().startswith("utm_")
        and key.lower() not in {"fbclid", "gclid"}
    }

    normalized_query = urlencode(query, doseq=True)
    return urlunparse((
        parsed.scheme.lower(),
        parsed.netloc.lower(),
        parsed.path.rstrip("/") or "/",
        "",
        normalized_query,
        "",
    ))


def is_listing_url(url):
    parsed = urlparse(url)
    path = parsed.path.rstrip("/").lower()
    query = parse_qs(parsed.query)

    if path in {"/panel/auctions", "/panel/auctions/index"}:
        # This is the listing page, not a single auction.
        return True

    # Some sites put the detail ID in a query parameter.
    if path == "/panel/auctions":
        return not any(
            key.lower() in {"id", "auctionid", "auction_id"}
            for key in query
        )

    return False


def get_candidate_links(soup, page_url):
    candidates = {}

    for anchor in soup.find_all("a", href=True):
        href = urljoin(page_url, anchor["href"].strip())
        parsed = urlparse(href)

        if parsed.scheme not in ("http", "https"):
            continue

        if parsed.netloc.lower() != urlparse(BASE_URL).netloc.lower():
            continue

        path = parsed.path.lower()
        query = parse_qs(parsed.query)

        # Only consider links that look like auction records.
        looks_like_auction = (
            "auction" in path
            or "auctions" in path
            or "مزایده" in anchor.get_text(" ", strip=True)
            or any(
                key.lower() in {"auctionid", "auction_id"}
                for key in query
            )
        )

        if not looks_like_auction:
            continue

        if is_listing_url(href):
            continue

        title = normalize_text(
            anchor.get_text(" ", strip=True)
        )

        if len(title) < 3:
            title = normalize_text(
                anchor.get("title", "")
            )

        if len(title) < 3:
            title = "مشاهده جزئیات مزایده"

        normalized = canonical_url(href)
        candidates[normalized] = {
            "url": normalized,
            "link_title": title[:250],
        }

    return candidates


def discover_auctions():
    auctions = {}
    pages_checked = 0
    successful_pages = 0

    for page_number in range(1, MAX_PAGES + 1):
        page_url = (
            f"{BASE_URL}/panel/auctions?"
            f"page={page_number}"
        )

        html = fetch_page(page_url)
        pages_checked += 1
        soup = BeautifulSoup(html, "html.parser")

        # Do not mistake an access-denied page for an empty listing.
        page_text = normalize_text(soup.get_text(" ", strip=True))
        if len(page_text) < 80:
            raise RuntimeError(
                f"Page {page_number} has too little text; "
                "the listing may require JavaScript."
            )

        successful_pages += 1
        found = get_candidate_links(soup, page_url)

        for url, item in found.items():
            auctions[url] = item

        # Stop after two consecutive pages with no records,
        # but still check page 1 even when it is empty.
        if page_number >= 2 and not found:
            break

        time.sleep(1)

    if successful_pages == 0:
        raise RuntimeError("No listing pages could be read.")

    if not auctions:
        raise RuntimeError(
            "No auction-detail links were detected. "
            "The site's HTML selectors or routing may have changed. "
            "No empty result will be saved as a successful scan."
        )

    return auctions, pages_checked


def extract_details(auction):
    html = fetch_page(auction["url"])
    soup = BeautifulSoup(html, "html.parser")

    # Remove non-content elements.
    for element in soup(
        ["script", "style", "noscript", "svg", "nav", "footer"]
    ):
        element.decompose()

    text = normalize_text(soup.get_text(" ", strip=True))

    title = ""
    for selector in (
        "h1",
        ".auction-title",
        ".page-title",
        "h2",
    ):
        element = soup.select_one(selector)
        if element:
            candidate = normalize_text(
                element.get_text(" ", strip=True)
            )
            if len(candidate) >= 4:
                title = candidate
                break

    if not title:
        title = auction["link_title"]

    # Capture common fields if labels are visible in the page text.
    labels = {
        "شماره مزایده": r"(?:شماره\s*مزایده|کد\s*مزایده)",
        "قیمت پایه": r"(?:قیمت\s*پایه|مبلغ\s*پایه)",
        "مساحت": r"(?:مساحت|متراژ)",
        "مهلت شرکت": r"(?:مهلت\s*(?:شرکت|ارائه|ارسال)|آخرین\s*مهلت)",
        "موقعیت": r"(?:موقعیت\s*ملک|آدرس\s*ملک|محل\s*ملک)",
    }

    details = {}
    for label, pattern in labels.items():
        match = re.search(
            pattern + r"\s*[:：\-]?\s*(.{1,100}?)"
            r"(?=(?:شماره\s*مزایده|کد\s*مزایده|قیمت\s*پایه|"
            r"مبلغ\s*پایه|مساحت|متراژ|مهلت\s*شرکت|"
            r"آخرین\s*مهلت|موقعیت\s*ملک|آدرس\s*ملک|"
            r"محل\s*ملک)\s*[:：\-]?|$)",
            text,
            re.IGNORECASE,
        )
        if match:
            value = normalize_text(match.group(1)).strip(" :-،")
            if value:
                details[label] = value[:180]

    # Hash the visible detail text to detect later changes.
    fingerprint = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

    return {
        "url": auction["url"],
        "title": title[:250],
        "details": details,
        "fingerprint": fingerprint,
    }


def load_state():
    if not STATE_FILE.exists():
        return None

    try:
        with STATE_FILE.open("r", encoding="utf-8") as file:
            state = json.load(file)
        if not isinstance(state, dict):
            raise ValueError("State must be a JSON object.")
        return state
    except (json.JSONDecodeError, OSError, ValueError) as exc:
        raise RuntimeError(
            f"Cannot read saved auction state: {exc}"
        ) from exc


def save_state(records):
    temporary = STATE_FILE.with_suffix(".tmp")

    with temporary.open("w", encoding="utf-8") as file:
        json.dump(
            {"auctions": records},
            file,
            ensure_ascii=False,
            indent=2,
        )

    temporary.replace(STATE_FILE)


def format_auction(auction):
    lines = [
        "📢 مزایده جدید شناسایی شد",
        "",
        f"🏷 عنوان: {auction['title']}",
    ]

    for label, value in auction.get("details", {}).items():
        lines.append(f"• {label}: {value}")

    lines.extend([
        "",
        f"🔗 لینک جزئیات: {auction['url']}",
    ])

    return "\n".join(lines)


def main():
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError(
            "Configure BOT_TOKEN and CHAT_ID in GitHub Secrets."
        )

    print("Starting auction scan...")

    listing, pages_checked = discover_auctions()
    print(
        f"Found {len(listing)} auction detail links "
        f"across {pages_checked} listing pages."
    )

    current = {}

    for url, item in listing.items():
        try:
            details = extract_details(item)
            current[url] = details
        except Exception as exc:
            # Do not silently forget a record we couldn't inspect.
            print(f"Could not inspect {url}: {exc}")
            current[url] = {
                "url": url,
                "title": item["link_title"],
                "details": {},
                "fingerprint": "DETAIL_FETCH_FAILED",
            }

        time.sleep(0.5)

    previous_state = load_state()

    # First successful run establishes a baseline. It does not send
    # every old listing as if it had just been published.
    if previous_state is None:
        save_state(current)
        send_telegram(
            "✅ ربات رصد مزایده فعال شد.\n"
            f"تعداد لینک‌های شناسایی‌شده: {len(current)}\n"
            "این اجرا فقط فهرست اولیه را ذخیره کرد؛ "
            "از بررسی بعدی، موارد جدید اطلاع‌رسانی می‌شوند.\n\n"
            f"🔗 {LIST_URL}"
        )
        print("Initial baseline saved.")
        return

    previous = previous_state.get("auctions", {})
    if not isinstance(previous, dict):
        raise RuntimeError("Saved auction list is invalid.")

    new_urls = sorted(set(current) - set(previous))

    # Never overwrite state when detail extraction failed for every
    # record, because doing so could erase the last known good state.
    if current and all(
        item.get("fingerprint") == "DETAIL_FETCH_FAILED"
        for item in current.values()
    ):
        raise RuntimeError(
            "Every detail page failed. Previous state preserved."
        )

    # Notify first, then persist state so Telegram failures can retry
    # on the next run without silently losing new records.
    for url in new_urls:
        send_telegram(format_auction(current[url]))
        time.sleep(1)

    # Detect material changes to existing auction pages too.
    changed_urls = [
        url for url in sorted(set(current) & set(previous))
        if current[url].get("fingerprint")
        and current[url].get("fingerprint") != "DETAIL_FETCH_FAILED"
        and previous[url].get("fingerprint")
        and current[url]["fingerprint"] != previous[url]["fingerprint"]
    ]

    for url in changed_urls:
        send_telegram(
            "✏️ اطلاعات یک مزایده موجود تغییر کرده است.\n\n"
            f"🏷 عنوان: {current[url]['title']}\n"
            f"🔗 {url}"
        )
        time.sleep(1)

    save_state(current)

    if not new_urls and not changed_urls:
        send_telegram(
            "🔎 بررسی هفتگی مزایده‌ها انجام شد.\n"
            "مزایده جدید یا تغییر قابل تشخیصی پیدا نشد.\n"
            f"تعداد لینک‌های بررسی‌شده: {len(current)}\n"
            f"🔗 {LIST_URL}"
        )

    print(
        f"Done. New: {len(new_urls)}, "
        f"changed: {len(changed_urls)}"
    )


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"FATAL: {type(exc).__name__}: {exc}")

        # Best-effort error alert. Do not mask the original failure.
        try:
            if BOT_TOKEN and CHAT_ID:
                send_telegram(
                    "⚠️ خطا در ربات رصد مزایده‌ها\n\n"
                    f"{type(exc).__name__}: {str(exc)[:1500]}\n\n"
                    "لطفاً بخش Actions در GitHub را بررسی کن."
                )
        except Exception as notify_exc:
            print(f"Could not send Telegram error: {notify_exc}")

        raise
