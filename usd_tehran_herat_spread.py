import os
import re
import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

YEARS_OF_HISTORY = 2

# منبع داده: TGJU (نمادهای صفحات پروفایل tgju.org/profile/<slug>)
TGJU_SLUGS = {
    "tehran": "price_dollar_rl",   # دلار بازار آزاد تهران
    "herat": "afghan_usd",         # دلار هرات
}
# قیمت‌های TGJU به ریال هستند؛ برای نمایش به تومان تقسیم بر ۱۰
RIAL_TO_TOMAN = 10

TGJU_URL = "https://api.tgju.org/v1/market/indicator/summary-table-data/{slug}"
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://www.tgju.org/",
}


def _to_number(cell):
    """تبدیل سلول متنی TGJU (ممکن است HTML و کاما داشته باشد) به عدد"""
    text = re.sub(r"<[^>]+>", "", str(cell)).replace(",", "").strip()
    try:
        return float(text)
    except ValueError:
        return np.nan


def _to_date(row):
    """تاریخ میلادی ردیف (yyyy/mm/dd با سال > 1900) را پیدا می‌کند"""
    for cell in row:
        text = re.sub(r"<[^>]+>", "", str(cell)).strip()
        m = re.fullmatch(r"(\d{4})[/-](\d{2})[/-](\d{2})", text)
        if m and int(m.group(1)) > 1900:
            return datetime(int(m.group(1)), int(m.group(2)), int(m.group(3))).date()
    return None


def fetch_item_history(name, slug):
    print(f"Fetching TGJU history for {name} ({slug}) ...")
    r = requests.get(TGJU_URL.format(slug=slug), headers=HEADERS, timeout=30)
    r.raise_for_status()
    payload = r.json()
    rows = payload.get("data") if isinstance(payload, dict) else payload
    if not rows:
        raise RuntimeError(f"داده‌ای از TGJU برای {slug} دریافت نشد")

    # ستون‌ها: [open, low, high, close, change, change%, date(میلادی), date(شمسی)]
    records = []
    for row in rows:
        d = _to_date(row)
        close = _to_number(row[3])
        if d is not None and not np.isnan(close) and close > 0:
            records.append({"date": d, name: close / RIAL_TO_TOMAN})

    if not records:
        raise RuntimeError(f"فرمت پاسخ TGJU برای {slug} قابل پردازش نبود")

    df = pd.DataFrame(records).sort_values("date").drop_duplicates("date", keep="last")
    cutoff = (datetime.utcnow() - timedelta(days=365 * YEARS_OF_HISTORY)).date()
    return df[df["date"] >= cutoff].reset_index(drop=True)


def build_merged_dataset():
    dfs = [fetch_item_history(name, slug) for name, slug in TGJU_SLUGS.items()]
    merged = dfs[0]
    for df in dfs[1:]:
        merged = pd.merge(merged, df, on="date", how="inner")

    merged = merged.sort_values("date").reset_index(drop=True)
    if len(merged) < 30:
        raise RuntimeError("داده مشترک کافی بین دو سری قیمتی وجود ندارد")

    print(f"Merged dataset shape: {merged.shape}")
    return merged


def pct_change(series, days):
    if len(series) <= days:
        return None
    return (series.iloc[-1] / series.iloc[-1 - days] - 1) * 100


def fmt_chg(v):
    if v is None:
        return "—"
    arrow = "🔺" if v > 0 else ("🔻" if v < 0 else "➖")
    return f"{arrow} {v:+.2f}%"


def half_life(series):
    """نیم‌عمر بازگشت به میانگین اسپرد (روز) با مدل AR(1)؛ None اگر معنادار نبود"""
    x = series.values[:-1] - series.mean()
    y = series.values[1:] - series.mean()
    denom = float(np.sum(x * x))
    if denom == 0:
        return None
    phi = float(np.sum(x * y) / denom)
    if 0 < phi < 1:
        return float(-np.log(2) / np.log(phi))
    return None


def historical_analog(spread, horizon=7, band=10.0, min_samples=15):
    """در تاریخچه، وقتی رتبه صدکی اسپرد نزدیک وضعیت فعلی بوده، ۷ روز بعد چه شده؟"""
    ranks = spread.rank(pct=True) * 100
    cur_rank = ranks.iloc[-1]
    fwd = spread.shift(-horizon) - spread
    mask = (ranks - cur_rank).abs() <= band
    sample = fwd[mask].dropna()
    if len(sample) < min_samples:
        return None
    return {
        "n": int(len(sample)),
        "avg_change": float(sample.mean()),
        "down_pct": float((sample < 0).mean() * 100),
        "horizon": horizon,
    }


def analyze_spread(merged):
    tehran, herat = merged["tehran"], merged["herat"]
    spread = (tehran - herat) / herat * 100
    spread_abs = tehran - herat

    cur = float(spread.iloc[-1])
    mean, std = float(spread.mean()), float(spread.std())
    z = (cur - mean) / std if std > 0 else 0.0
    pct_rank = float((spread <= cur).mean() * 100)
    p10, p25, p75, p90 = [float(np.percentile(spread, q)) for q in (10, 25, 75, 90)]

    ma7 = float(spread.tail(7).mean())
    ma30 = float(spread.tail(30).mean())

    if z >= 1.5 or cur >= p90:
        status, note = "🔴 اسپرد بالا", "فاصله تهران از هرات بیش از حد معمول است؛ نشانه فشار تقاضا یا تنش در بازار تهران."
    elif z <= -1.5 or cur <= p10:
        status, note = "🟢 اسپرد فشرده", "فاصله تهران از هرات کمتر از حد معمول است؛ نشانه آرامش نسبی بازار."
    elif z >= 0.5:
        status, note = "🟡 کمی بالاتر از نرمال", "اسپرد بالاتر از میانگین است ولی هنوز در بازه عادی قرار دارد."
    elif z <= -0.5:
        status, note = "🟡 کمی پایین‌تر از نرمال", "اسپرد پایین‌تر از میانگین است ولی هنوز در بازه عادی قرار دارد."
    else:
        status, note = "⚪ نرمال", "اسپرد نزدیک میانگین تاریخی و در بازه عادی است."

    if cur > ma7 * 1.05 and cur > ma30 * 1.05:
        trend = "🔺 در حال گسترش"
    elif cur < ma7 * 0.95 and cur < ma30 * 0.95:
        trend = "🔻 در حال انقباض"
    else:
        trend = "➖ پایدار"

    return {
        "cur": cur, "cur_abs": float(spread_abs.iloc[-1]),
        "mean": mean, "std": std, "z": z, "rank": pct_rank,
        "p10": p10, "p25": p25, "p75": p75, "p90": p90,
        "ma7": ma7, "ma30": ma30, "trend": trend,
        "status": status, "note": note,
        "half_life": half_life(spread),
        "analog": historical_analog(spread),
        "min": float(spread.min()), "max": float(spread.max()),
        "chg1": float(spread.iloc[-1] - spread.iloc[-2]),
        "chg7": float(spread.iloc[-1] - spread.iloc[-8]) if len(spread) > 8 else None,
    }


def build_message(merged):
    a = analyze_spread(merged)
    tehran, herat = merged["tehran"], merged["herat"]
    today_g = datetime.now().strftime("%Y-%m-%d")

    lines = [
        "💵 <b>گزارش روزانه اسپرد دلار تهران / هرات</b>",
        f"📅 {today_g}  |  منبع: TGJU",
        "",
        "━━━━━━━━━━━━━━",
        "<b>قیمت‌ها</b>",
        f"تهران: <b>{tehran.iloc[-1]:,.0f}</b> تومان  (روزانه {fmt_chg(pct_change(tehran, 1))} | هفتگی {fmt_chg(pct_change(tehran, 7))} | ماهانه {fmt_chg(pct_change(tehran, 30))})",
        f"هرات: <b>{herat.iloc[-1]:,.0f}</b> تومان  (روزانه {fmt_chg(pct_change(herat, 1))} | هفتگی {fmt_chg(pct_change(herat, 7))} | ماهانه {fmt_chg(pct_change(herat, 30))})",
        "",
        "━━━━━━━━━━━━━━",
        "<b>اسپرد تهران − هرات</b>",
        f"مقدار فعلی: <b>{a['cur']:+.2f}%</b>  ({a['cur_abs']:+,.0f} تومان)",
        f"تغییر نسبت به دیروز: {a['chg1']:+.2f} واحد درصد" + (f" | نسبت به ۷ روز قبل: {a['chg7']:+.2f}" if a['chg7'] is not None else ""),
        f"وضعیت: {a['status']}",
        f"روند: {a['trend']}  (میانگین ۷ روزه {a['ma7']:+.2f}% | ۳۰ روزه {a['ma30']:+.2f}%)",
        "",
        "━━━━━━━━━━━━━━",
        "<b>موقعیت در تاریخچه (تا ۲ سال)</b>",
        f"میانگین: {a['mean']:+.2f}%  |  انحراف معیار: {a['std']:.2f}%",
        f"z-score: <b>{a['z']:+.2f}</b>  |  رتبه صدکی: <b>{a['rank']:.0f}٪</b>",
        f"بازه عادی (صدک ۲۵–۷۵): {a['p25']:+.2f}% تا {a['p75']:+.2f}%",
        f"کف/سقف افراطی (صدک ۱۰ / ۹۰): {a['p10']:+.2f}% / {a['p90']:+.2f}%",
        f"حداقل و حداکثر ثبت‌شده: {a['min']:+.2f}% / {a['max']:+.2f}%",
        "",
        "━━━━━━━━━━━━━━",
        "<b>تحلیل آماری</b>",
    ]

    if a["half_life"] is not None:
        hl = a["half_life"]
        hl_txt = "کمتر از ۱ روز" if hl < 1 else ("بیش از ۹۰ روز" if hl > 90 else f"حدود {hl:.0f} روز")
        lines.append(f"⏱ سرعت بازگشت به میانگین: نیم‌عمر {hl_txt}")
    else:
        lines.append("⏱ سرعت بازگشت به میانگین: الگوی پایدار و معناداری در داده دیده نمی‌شود")

    an = a["analog"]
    if an:
        direction = "کاهش" if an["avg_change"] < 0 else "افزایش"
        lines.append(
            f"📚 در {an['n']} موقعیت مشابه تاریخی، اسپرد طی {an['horizon']} روز بعد به‌طور میانگین "
            f"{abs(an['avg_change']):.2f} واحد درصد {direction} داشته (در {an['down_pct']:.0f}٪ موارد کاهشی)"
        )
    lines += [
        "",
        f"🧭 <b>جمع‌بندی:</b> {a['note']}",
        "",
        "⚠️ تحلیل آماری بر پایه داده تاریخی است و توصیه سرمایه‌گذاری نیست.",
    ]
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
    print("🚀 Starting Tehran/Herat USD spread analysis (TGJU)...")
    merged = build_merged_dataset()
    message = build_message(merged)
    send_message_to_telegram(message)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
