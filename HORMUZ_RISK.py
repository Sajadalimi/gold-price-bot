
import os
import yfinance as yf
import numpy as np
import requests
from datetime import datetime

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

# تیکرها و وزن هرکدوم در شاخص ترکیبی
COMPONENTS = {
    "BZ=F":     {"name": "نفت برنت",   "weight": 0.35},
    "^VIX":     {"name": "VIX",         "weight": 0.25},
    "GC=F":     {"name": "طلا",        "weight": 0.20},
    "DX-Y.NYB": {"name": "دلار (DXY)", "weight": 0.20},
}

LOOKBACK_DAYS = 30  # پنجره محاسبه میانگین/انحراف معیار برای z-score

def get_zscore(ticker):
    data = yf.Ticker(ticker).history(period=f"{LOOKBACK_DAYS + 5}d")
    if data.empty or len(data) < 10:
        raise Exception(f"داده کافی برای {ticker} نیست")
    returns = data["Close"].pct_change().dropna()
    recent = returns.tail(LOOKBACK_DAYS)
    z = (returns.iloc[-1] - recent.mean()) / recent.std()
    last_price = data["Close"].iloc[-1]
    return z, last_price, returns.iloc[-1] * 100  # z-score, قیمت, تغییر روزانه %

def compute_index():
    details = []
    composite = 0.0
    for ticker, info in COMPONENTS.items():
        z, price, pct_change = get_zscore(ticker)
        # برای VIX و نفت و دلار، افزایش = ریسک بیشتر. برای طلا هم افزایش شدید = ریسک‌گریزی (سیگنال مثبت ریسک)
        contribution = z * info["weight"]
        composite += contribution
        details.append({
            "name": info["name"],
            "price": price,
            "pct_change": pct_change,
            "z": z
        })
    return composite, details

def risk_label(z):
    if z < 0.5:
        return "🟢 پایین", "Low"
    elif z < 1.5:
        return "🟡 متوسط", "Medium"
    elif z < 2.5:
        return "🟠 بالا", "High"
    else:
        return "🔴 بحرانی", "Critical"

def send_to_telegram(message):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }
    r = requests.post(url, data=payload)
    r.raise_for_status()

def main():
    composite, details = compute_index()
    label_fa, label_en = risk_label(composite)
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")

    lines_detail = ""
    for d in details:
        arrow = "▲" if d["pct_change"] >= 0 else "▼"
        lines_detail += f"• {d['name']}: {d['pct_change']:+.2f}% {arrow} (z={d['z']:+.2f})\n"

    message = (
        f"🌊 <b>شاخص ریسک ژئوپلیتیک تنگه هرمز</b>\n\n"
        f"📊 امتیاز ترکیبی: <b>{composite:+.2f}</b>\n"
        f"⚠️ سطح ریسک: <b>{label_fa}</b>\n\n"
        f"<b>مؤلفه‌ها:</b>\n{lines_detail}\n"
        f"🕐 {now}\n\n"
        f"📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>"
    )
    send_to_telegram(message)

if __name__ == "__main__":
    main()
