"""
تست اتصال از GitHub Actions به منابع داده بورس کالا و TSETMC
------------------------------------------------------------
هدف: ببینیم IP رنج گیت‌هاب به این منابع دسترسی داره یا نه.
هیچ توکن یا کلیدی لازم نیست. نتیجه فقط در لاگ Actions چاپ می‌شه.
"""

import importlib
import time
import traceback

import requests

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "fa-IR,fa;q=0.9,en;q=0.8",
}

# (نام، آدرس)
TARGETS = [
    ("IME - صفحه اصلی", "https://www.ime.co.ir/"),
    ("IME - CDN (تابلوی بازار)", "https://cdn.ime.co.ir/"),
    ("TSETMC - صفحه اصلی", "https://www.tsetmc.com/"),
    ("TSETMC - CDN", "https://cdn.tsetmc.com/"),
    ("TGJU", "https://www.tgju.org/"),
]

results = []


def record(name, ok, detail):
    icon = "✅" if ok else "❌"
    results.append((icon, name, detail))
    print(f"{icon} {name}: {detail}", flush=True)


def test_http():
    print("\n=== 1) تست دسترسی HTTP مستقیم ===")
    for name, url in TARGETS:
        t0 = time.time()
        try:
            r = requests.get(url, headers=HEADERS, timeout=25)
            dt = time.time() - t0
            ok = r.status_code == 200 and len(r.content) > 500
            record(name, ok, f"HTTP {r.status_code}, {len(r.content):,} bytes, {dt:.1f}s")
        except Exception as e:
            dt = time.time() - t0
            record(name, False, f"{type(e).__name__}: {str(e)[:120]} ({dt:.1f}s)")


def test_oxtapus():
    print("\n=== 2) تست Oxtapus (TSETMC) ===")
    try:
        import oxtapus as ox
    except Exception as e:
        record("import oxtapus", False, f"{type(e).__name__}: {e}")
        return
    record("import oxtapus", True, getattr(ox, "__version__", "ok"))

    try:
        df = ox.daily_prices(
            symbols=["فولاد"],
            start="2026-10-01",
            end="2026-11-20",
            progress=False,
        )
        record("oxtapus.daily_prices(فولاد)", len(df) > 0, f"{len(df)} ردیف")
        print(df.head())
    except Exception as e:
        record("oxtapus.daily_prices(فولاد)", False, f"{type(e).__name__}: {str(e)[:150]}")

    try:
        snap = ox.market_watch(["equity", "etf"])
        record("oxtapus.market_watch(equity, etf)", True, f"type={type(snap).__name__}")
    except Exception as e:
        record("oxtapus.market_watch", False, f"{type(e).__name__}: {str(e)[:150]}")


def test_ime_mcp():
    print("\n=== 3) تست ime-mcp (بورس کالا) ===")
    try:
        mod = importlib.import_module("ime_mcp")
    except Exception as e:
        record("import ime_mcp", False, f"{type(e).__name__}: {e}")
        return
    record("import ime_mcp", True, "ok")

    # نام توابع داخلی از روی مستندات معلوم نیست، پس ساختار پکیج رو چاپ می‌کنیم
    # تا برای نسخه بعدی تست، تابع درست رو صدا بزنیم.
    for sub in ("ime", "securities"):
        try:
            m = importlib.import_module(f"ime_mcp.{sub}")
            funcs = [n for n in dir(m) if n.startswith("ime_") or "certificate" in n or "option" in n]
            print(f"ime_mcp.{sub} -> {funcs}")
        except Exception as e:
            print(f"ime_mcp.{sub}: {type(e).__name__}: {e}")


def main():
    test_http()
    test_oxtapus()
    try:
        test_ime_mcp()
    except Exception:
        traceback.print_exc()

    print("\n=== خلاصه ===")
    for icon, name, detail in results:
        print(f"{icon} {name}: {detail}")


if __name__ == "__main__":
    main()
