import os
import pandas as pd
import cot_reports as cot
import requests
from datetime import datetime

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

# گزارش Disaggregated روی طلای کامکس (فیوچرز)
COT_REPORT_TYPE = "disaggregated_fut"
GOLD_MARKET_NAME_KEYWORD = "GOLD - COMMODITY EXCHANGE INC."


def fetch_gold_cot_data():
    """
    آخرین دو هفته داده COT مربوط به طلا رو برمی‌گردونه (هفته جاری و هفته قبل)
    """
    current_year = datetime.utcnow().year

    print(f"Fetching COT data for {current_year}...")
    df = cot.cot_year(year=current_year, cot_report_type=COT_REPORT_TYPE)

    # اگه اوایل سال باشیم و داده کافی نباشه، سال قبل رو هم اضافه کن
    gold_df = df[df["Market_and_Exchange_Names"].str.contains(GOLD_MARKET_NAME_KEYWORD, na=False)]
    if len(gold_df) < 2:
        print(f"Not enough rows in {current_year}, also fetching {current_year - 1}...")
        df_prev = cot.cot_year(year=current_year - 1, cot_report_type=COT_REPORT_TYPE)
        df = pd.concat([df_prev, df], ignore_index=True)
        gold_df = df[df["Market_and_Exchange_Names"].str.contains(GOLD_MARKET_NAME_KEYWORD, na=False)]

    if gold_df.empty:
        raise RuntimeError("داده‌ای برای طلا در گزارش COT پیدا نشد")

    # پیدا کردن ستون تاریخ گزارش (نام دقیق بسته به نسخه کتابخونه ممکنه فرق کنه)
    date_col = None
    for candidate in ["Report_Date_as_YYYY-MM-DD", "Report_Date_as_MM_DD_YYYY", "As_of_Date_In_Form_YYMMDD"]:
        if candidate in gold_df.columns:
            date_col = candidate
            break
    if date_col is None:
        raise RuntimeError("ستون تاریخ گزارش پیدا نشد؛ ساختار داده تغییر کرده")

    gold_df = gold_df.copy()
    gold_df[date_col] = pd.to_datetime(gold_df[date_col], errors="coerce")
    gold_df = gold_df.dropna(subset=[date_col]).sort_values(date_col)

    if len(gold_df) < 2:
        raise RuntimeError("حداقل به دو هفته داده نیاز داریم تا مقایسه انجام بشه")

    latest = gold_df.iloc[-1]
    previous = gold_df.iloc[-2]

    return latest, previous, date_col


def compute_net(row, long_col, short_col):
    return float(row[long_col]) - float(row[short_col])


def build_analysis(latest, previous, date_col):
    """
    برای هر دسته معامله‌گر، پوزیشن خالص فعلی و تغییرش نسبت به هفته قبل رو محاسبه می‌کنه
    """
    categories = [
        {
            "label": "🏭 تولیدکنندگان و مصرف‌کنندگان صنعتی",
            "long_col": "Prod_Merc_Positions_Long_ALL",
            "short_col": "Prod_Merc_Positions_Short_ALL",
        },
        {
            "label": "🏦 معامله‌گران سواپ (بانک‌ها)",
            "long_col": "Swap_Positions_Long_ALL",
            "short_col": "Swap__Positions_Short_ALL",
        },
        {
            "label": "💼 صندوق‌های مدیریت‌شده (سفته‌بازان بزرگ)",
            "long_col": "M_Money_Positions_Long_ALL",
            "short_col": "M_Money_Positions_Short_ALL",
        },
        {
            "label": "📊 سایر معامله‌گران بزرگ",
            "long_col": "Other_Rept_Positions_Long_ALL",
            "short_col": "Other_Rept_Positions_Short_ALL",
        },
    ]

    results = []
    for cat in categories:
        try:
            net_now = compute_net(latest, cat["long_col"], cat["short_col"])
            net_prev = compute_net(previous, cat["long_col"], cat["short_col"])
            change = net_now - net_prev
            results.append({
                "label": cat["label"],
                "net_now": net_now,
                "change": change,
            })
        except (KeyError, ValueError):
            continue

    managed_money_change = next((r["change"] for r in results if "صندوق" in r["label"]), 0)

    if managed_money_change > 0:
        outlook = "🟢 چشم‌انداز کوتاه‌مدت: نسبتاً مثبت (سفته‌بازان بزرگ پوزیشن خرید خودشون رو افزایش دادن)"
    elif managed_money_change < 0:
        outlook = "🔴 چشم‌انداز کوتاه‌مدت: نسبتاً منفی (سفته‌بازان بزرگ پوزیشن خرید خودشون رو کاهش دادن)"
    else:
        outlook = "🟡 چشم‌انداز کوتاه‌مدت: خنثی (تغییر محسوسی دیده نشد)"

    return results, outlook


def build_caption(results, outlook, latest_date, previous_date):
    lines = []
    for r in results:
        arrow = "🔺" if r["change"] > 0 else ("🔻" if r["change"] < 0 else "➖")
        lines.append(
            f"{r['label']}\n"
            f"   پوزیشن خالص: {r['net_now']:,.0f} قرارداد\n"
            f"   تغییر هفتگی: {arrow} {r['change']:+,.0f}"
        )

    body = "\n\n".join(lines)

    caption = (
        "🥇 <b>گزارش هفتگی COT طلا (CFTC)</b>\n"
        f"داده جدید: {latest_date.strftime('%Y-%m-%d')} | قبلی: {previous_date.strftime('%Y-%m-%d')}\n\n"
        f"{body}\n\n"
        f"{outlook}\n\n"
        "⚠️ این تحلیل صرفاً بر اساس داده‌های عمومی CFTC و یک قاعده ساده است و توصیه سرمایه‌گذاری محسوب نمی‌شود.\n\n"
        "📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>"
    )
    return caption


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
    print("🚀 Starting weekly Gold COT analysis...")
    latest, previous, date_col = fetch_gold_cot_data()

    results, outlook = build_analysis(latest, previous, date_col)
    caption = build_caption(results, outlook, latest[date_col], previous[date_col])

    send_message_to_telegram(caption)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
