import os
import yfinance as yf
import requests
from datetime import datetime

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

def get_gold_price():
    gold = yf.Ticker("GC=F")  # Gold Futures - انس طلا به دلار
    data = gold.history(period="1d", interval="1m")
    if data.empty:
        raise Exception("داده‌ای دریافت نشد")
    last_price = data["Close"].iloc[-1]
    prev_close = gold.info.get("previousClose", last_price)
    change = last_price - prev_close
    change_pct = (change / prev_close) * 100
    return last_price, change, change_pct

def send_to_telegram(message):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": message,
        "parse_mode": "HTML"
    }
    r = requests.post(url, data=payload)
    r.raise_for_status()

def main():
    price, change, change_pct = get_gold_price()
    arrow = "🟢▲" if change >= 0 else "🔴▼"
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M UTC")
    
    message = (
        f"🥇 <b>قیمت انس طلا (XAU/USD)</b>\n\n"
        f"💰 قیمت: <b>${price:,.2f}</b>\n"
        f"{arrow} تغییر: {change:+.2f} ({change_pct:+.2f}%)\n\n"
        f"🕐 {now}"
    )
    send_to_telegram(message)

if __name__ == "__main__":
    main()
