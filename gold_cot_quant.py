import os
import numpy as np
import pandas as pd
import cot_reports as cot
import yfinance as yf
import requests
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

COT_REPORT_TYPE = "disaggregated_fut"
GOLD_MARKET_NAME_KEYWORD = "GOLD - COMMODITY EXCHANGE INC."
LOOKBACK_YEARS = 3  # برای محاسبه COT Index و z-score


def fetch_gold_cot_history():
    """
    تاریخچه چند ساله گزارش COT مربوط به طلا (برای محاسبه COT Index نیاز به بازه ۳ ساله داریم)
    """
    current_year = datetime.utcnow().year
    years_to_fetch = [current_year, current_year - 1, current_year - 2, current_year - 3]

    frames = []
    for year in years_to_fetch:
        try:
            print(f"Fetching COT data for {year}...")
            df_year = cot.cot_year(year=year, cot_report_type=COT_REPORT_TYPE)
            frames.append(df_year)
        except Exception as e:
            print(f"Could not fetch {year}: {e}")

    if not frames:
        raise RuntimeError("هیچ داده‌ای از COT دریافت نشد")

    df = pd.concat(frames, ignore_index=True)
    gold_df = df[df["Market_and_Exchange_Names"].str.contains(GOLD_MARKET_NAME_KEYWORD, na=False)].copy()

    if gold_df.empty:
        raise RuntimeError("داده‌ای برای طلا در گزارش COT پیدا نشد")

    # ممکن است چند نسخه از گزارش طلا وجود داشته باشد (مثلاً فقط-فیوچرز در کنار فیوچرز+آپشن ترکیبی)
    # که هر دو شامل عبارت جستجو هستند. برای جلوگیری از قاطی‌شدن هفته‌ها، فقط پرتکرارترین
    # نام دقیق را نگه می‌داریم تا در کل بازه زمانی از یک نسخه‌ی ثابت استفاده شود.
    name_counts = gold_df["Market_and_Exchange_Names"].value_counts()
    dominant_name = name_counts.idxmax()
    print(f"Market name variants found: {dict(name_counts)}")
    print(f"Using dominant variant: {dominant_name}")
    gold_df = gold_df[gold_df["Market_and_Exchange_Names"] == dominant_name].copy()

    date_col = None
    for candidate in ["Report_Date_as_YYYY-MM-DD", "Report_Date_as_MM_DD_YYYY", "As_of_Date_In_Form_YYMMDD"]:
        if candidate in gold_df.columns:
            date_col = candidate
            break
    if date_col is None:
        raise RuntimeError("ستون تاریخ گزارش پیدا نشد؛ ساختار داده تغییر کرده")

    gold_df[date_col] = pd.to_datetime(gold_df[date_col], errors="coerce")
    gold_df = gold_df.dropna(subset=[date_col]).sort_values(date_col).drop_duplicates(subset=date_col, keep="last")
    gold_df = gold_df.reset_index(drop=True)

    print(f"Gold COT rows found: {len(gold_df)}")
    print("Available columns in dataset:")
    print(list(gold_df.columns))

    return gold_df, date_col


def find_column(columns, must_include, must_exclude=None):
    """
    جستجوی هوشمند اسم ستون: به‌جای هاردکد کردن اسم دقیق، دنبال ستونی می‌گردد
    که همه کلیدواژه‌های must_include را (بدون حساسیت به حروف بزرگ/کوچک) داشته باشد
    """
    must_exclude = must_exclude or []
    for col in columns:
        col_lower = col.lower()
        if all(kw.lower() in col_lower for kw in must_include) and \
           not any(kw.lower() in col_lower for kw in must_exclude):
            return col
    return None


def resolve_category_columns(columns):
    """
    برای هر دسته، اسم واقعی ستون‌های Long/Short/Spread را در دیتافریم پیدا می‌کند
    """
    resolved = []
    definitions = [
        {"key": "prod_merc", "label": "🏭 تولیدکنندگان/مصرف‌کنندگان صنعتی",
         "long_kw": ["prod_merc", "positions_long"], "short_kw": ["prod_merc", "positions_short"], "spread_kw": None},
        {"key": "swap", "label": "🏦 معامله‌گران سواپ (بانک‌ها)",
         "long_kw": ["swap", "positions_long"], "short_kw": ["swap", "positions_short"],
         "spread_kw": ["swap", "positions_spread"]},
        {"key": "managed_money", "label": "💼 صندوق‌های مدیریت‌شده (سفته‌بازان بزرگ)",
         "long_kw": ["m_money", "positions_long"], "short_kw": ["m_money", "positions_short"],
         "spread_kw": ["m_money", "positions_spread"]},
        {"key": "other_rept", "label": "📊 سایر معامله‌گران بزرگ",
         "long_kw": ["other_rept", "positions_long"], "short_kw": ["other_rept", "positions_short"],
         "spread_kw": ["other_rept", "positions_spread"]},
        {"key": "nonrept", "label": "👤 معامله‌گران خرد (غیرگزارش‌دهنده)",
         "long_kw": ["nonrept", "positions_long"], "short_kw": ["nonrept", "positions_short"], "spread_kw": None},
    ]

    for d in definitions:
        long_col = find_column(columns, d["long_kw"])
        short_col = find_column(columns, d["short_kw"])
        spread_col = find_column(columns, d["spread_kw"]) if d["spread_kw"] else None

        resolved.append({
            "key": d["key"],
            "label": d["label"],
            "long": long_col,
            "short": short_col,
            "spread": spread_col,
        })
        print(f"Resolved {d['key']}: long={long_col}, short={short_col}, spread={spread_col}")

    return resolved


def resolve_open_interest_column(columns):
    return find_column(columns, ["open_interest", "all"]) or find_column(columns, ["open_interest"])


def safe_col(row, col):
    try:
        return float(row[col])
    except (KeyError, ValueError, TypeError):
        return None


def compute_net(row, long_col, short_col):
    if long_col is None or short_col is None:
        return None
    long_val = safe_col(row, long_col)
    short_val = safe_col(row, short_col)
    if long_val is None or short_val is None:
        return None
    return long_val - short_val


def build_category_table(gold_df, categories, oi_col):
    """
    برای هر دسته: پوزیشن خالص فعلی، درصد از Open Interest، تغییر ۱ هفته و ۴ هفته
    """
    latest = gold_df.iloc[-1]
    open_interest = safe_col(latest, oi_col) if oi_col else None

    results = []
    for cat in categories:
        net_now = compute_net(latest, cat["long"], cat["short"])
        if net_now is None:
            print(f"Skipping {cat['key']}: could not resolve columns or compute net position")
            continue

        net_1w_ago = None
        net_4w_ago = None
        if len(gold_df) >= 2:
            net_1w_ago = compute_net(gold_df.iloc[-2], cat["long"], cat["short"])
        if len(gold_df) >= 5:
            net_4w_ago = compute_net(gold_df.iloc[-5], cat["long"], cat["short"])

        change_1w = net_now - net_1w_ago if net_1w_ago is not None else None
        change_4w = net_now - net_4w_ago if net_4w_ago is not None else None
        pct_of_oi = (net_now / open_interest * 100) if open_interest else None

        results.append({
            "label": cat["label"],
            "net_now": net_now,
            "pct_of_oi": pct_of_oi,
            "change_1w": change_1w,
            "change_4w": change_4w,
        })

    return results, open_interest


def compute_cot_index_and_zscore(gold_df, long_col, short_col, lookback_weeks=156):
    """
    COT Index به روش Williams: نرمال‌سازی پوزیشن خالص فعلی نسبت به کمینه/بیشینه
    در بازه lookback (پیش‌فرض ۳ سال = ۱۵۶ هفته) روی مقیاس ۰ تا ۱۰۰
    همچنین z-score نسبت به همان بازه
    """
    net_series = gold_df.apply(lambda row: compute_net(row, long_col, short_col), axis=1).dropna()
    window = net_series.tail(lookback_weeks)

    if len(window) < 10:
        return None

    current = window.iloc[-1]
    min_val = window.min()
    max_val = window.max()
    mean_val = window.mean()
    std_val = window.std()

    cot_index = ((current - min_val) / (max_val - min_val) * 100) if max_val > min_val else 50.0
    z_score = (current - mean_val) / std_val if std_val > 0 else 0.0

    return {
        "cot_index": cot_index,
        "z_score": z_score,
        "current": current,
        "min": min_val,
        "max": max_val,
        "lookback_weeks": len(window),
    }


def interpret_cot_index(cot_index):
    if cot_index >= 80:
        return "🔴 پوزیشن‌گیری افراطی در سمت خرید (ریسک برگشت نزولی بالا)"
    elif cot_index >= 60:
        return "🟠 پوزیشن‌گیری بالاتر از حد معمول در سمت خرید"
    elif cot_index <= 20:
        return "🟢 پوزیشن‌گیری افراطی در سمت فروش (ریسک برگشت صعودی بالا)"
    elif cot_index <= 40:
        return "🟡 پوزیشن‌گیری پایین‌تر از حد معمول در سمت خرید"
    else:
        return "⚪ پوزیشن‌گیری در محدوده خنثی/عادی"


def fetch_gold_price_change():
    """
    تغییر قیمت طلا در هفته اخیر برای مقایسه با تغییرات پوزیشن‌ها
    """
    try:
        df = yf.download("GC=F", period="1mo", interval="1d", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.dropna()
        if len(df) < 6:
            return None
        current_price = float(df["Close"].iloc[-1])
        week_ago_price = float(df["Close"].iloc[-6])
        change_pct = (current_price - week_ago_price) / week_ago_price * 100
        return current_price, change_pct
    except Exception as e:
        print(f"Warning: could not fetch gold price: {e}")
        return None


def build_message(gold_df, date_col, categories, oi_col):
    latest = gold_df.iloc[-1]
    latest_date = latest[date_col]
    prev_date = gold_df.iloc[-2][date_col] if len(gold_df) >= 2 else None

    category_results, open_interest = build_category_table(gold_df, categories, oi_col)

    mm_cat = next((c for c in categories if c["key"] == "managed_money"), None)
    mm_analysis = None
    mm_long = mm_short = mm_ls_ratio = None
    if mm_cat and mm_cat["long"] and mm_cat["short"]:
        mm_analysis = compute_cot_index_and_zscore(gold_df, mm_cat["long"], mm_cat["short"])
        mm_long = safe_col(latest, mm_cat["long"])
        mm_short = safe_col(latest, mm_cat["short"])
        mm_ls_ratio = (mm_long / mm_short) if (mm_long and mm_short and mm_short > 0) else None

    conc_top4_long = safe_col(latest, "Conc_Gross_LE_4_TDR_Long_All")
    conc_top4_short = safe_col(latest, "Conc_Gross_LE_4_TDR_Short_All")
    conc_top8_long = safe_col(latest, "Conc_Gross_LE_8_TDR_Long_All")
    conc_top8_short = safe_col(latest, "Conc_Gross_LE_8_TDR_Short_All")

    oi_1w_ago = safe_col(gold_df.iloc[-2], oi_col) if (len(gold_df) >= 2 and oi_col) else None
    oi_change_pct = ((open_interest - oi_1w_ago) / oi_1w_ago * 100) if (open_interest and oi_1w_ago) else None

    price_info = fetch_gold_price_change()

    today_g = datetime.now().strftime("%Y-%m-%d")

    lines = [
        "🥇 <b>تحلیل Quant گزارش COT طلا (CFTC)</b>",
        f"داده جدید: {latest_date.strftime('%Y-%m-%d')}"
        + (f" | قبلی: {prev_date.strftime('%Y-%m-%d')}" if prev_date is not None else ""),
        f"ارسال: {today_g}\n",
    ]

    if price_info:
        price, price_change_pct = price_info
        arrow = "🔺" if price_change_pct > 0 else ("🔻" if price_change_pct < 0 else "➖")
        lines.append(f"💰 قیمت طلا: ${price:,.2f} | تغییر هفتگی: {arrow} {price_change_pct:+.2f}%\n")

    lines.append(f"📦 Open Interest کل: {open_interest:,.0f} قرارداد"
                 + (f" ({oi_change_pct:+.2f}% نسبت به هفته قبل)" if oi_change_pct is not None else "") + "\n")

    lines.append("<b>📋 جدول کامل پوزیشن خالص به تفکیک دسته:</b>")
    for r in category_results:
        oi_part = f" | {r['pct_of_oi']:+.1f}% از OI" if r["pct_of_oi"] is not None else ""
        w1 = f"{r['change_1w']:+,.0f}" if r["change_1w"] is not None else "نامشخص"
        w4 = f"{r['change_4w']:+,.0f}" if r["change_4w"] is not None else "نامشخص"
        lines.append(
            f"\n{r['label']}\n"
            f"   خالص: {r['net_now']:+,.0f} قرارداد{oi_part}\n"
            f"   تغییر ۱ هفته: {w1} | تغییر ۴ هفته: {w4}"
        )

    lines.append("\n\n<b>🎯 تحلیل عمقی صندوق‌های مدیریت‌شده (Managed Money):</b>")
    if mm_analysis:
        lines.append(
            f"COT Index (بازه {mm_analysis['lookback_weeks']} هفته‌ای ≈ ۳ سال): {mm_analysis['cot_index']:.1f} از ۱۰۰\n"
            f"   {interpret_cot_index(mm_analysis['cot_index'])}\n"
            f"z-score نسبت به همین بازه: {mm_analysis['z_score']:+.2f}\n"
            f"بازه تاریخی (۳ سال): از {mm_analysis['min']:+,.0f} تا {mm_analysis['max']:+,.0f} قرارداد"
        )
    else:
        lines.append("داده کافی برای محاسبه COT Index وجود ندارد")

    if mm_ls_ratio is not None:
        lines.append(f"نسبت Long/Short صندوق‌ها: {mm_ls_ratio:.2f}")

    lines.append("\n<b>🔍 تمرکز معامله‌گران بزرگ (Concentration):</b>")
    if conc_top4_long is not None:
        lines.append(
            f"سهم ۴ معامله‌گر برتر: {conc_top4_long:.1f}% خرید | {conc_top4_short:.1f}% فروش\n"
            f"سهم ۸ معامله‌گر برتر: {conc_top8_long:.1f}% خرید | {conc_top8_short:.1f}% فروش"
        )
    else:
        lines.append("داده تمرکز معامله‌گران در دسترس نبود")

    # جمع‌بندی نهایی
    lines.append("\n\n<b>🧭 جمع‌بندی و انتظار هفته آینده:</b>")
    if mm_analysis:
        ci = mm_analysis["cot_index"]
        mm_change_1w = next((r["change_1w"] for r in category_results if "صندوق" in r["label"]), None)
        momentum_note = ""
        if mm_change_1w is not None:
            momentum_note = " و پوزیشن‌ها در حال افزایش خرید هستند" if mm_change_1w > 0 else \
                             " و پوزیشن‌ها در حال کاهش خرید/افزایش فروش هستند" if mm_change_1w < 0 else ""

        if ci >= 80:
            outlook = f"ریسک اصلاح نزولی بالاست چون پوزیشن‌گیری در ناحیه افراطی خرید قرار دارد{momentum_note}."
        elif ci >= 60:
            outlook = f"پوزیشن‌گیری بالاتر از حد معمول در سمت خرید است؛ هنوز افراطی نیست ولی فضای رشد بیشتر محدودتر می‌شود{momentum_note}."
        elif ci <= 20:
            outlook = f"ریسک برگشت صعودی بالاست چون پوزیشن‌گیری در ناحیه افراطی فروش قرار دارد{momentum_note}."
        elif ci <= 40:
            outlook = f"پوزیشن‌گیری پایین‌تر از حد معمول در سمت خرید است؛ فضا برای افزایش پوزیشن خرید وجود دارد{momentum_note}."
        else:
            outlook = f"پوزیشن‌گیری در محدوده خنثی/عادی است و سیگنال قوی افراطی مشاهده نمی‌شود{momentum_note}."
        lines.append(outlook)
    else:
        lines.append("داده کافی برای جمع‌بندی کمی وجود ندارد.")

    lines.append(
        "\n⚠️ این تحلیل صرفاً بر پایه داده‌های عمومی CFTC و روش‌های آماری استاندارد (COT Index, z-score) است و توصیه سرمایه‌گذاری محسوب نمی‌شود."
    )
    lines.append("\n📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>")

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
    print("🚀 Starting weekly Gold COT Quant analysis...")
    gold_df, date_col = fetch_gold_cot_history()

    categories = resolve_category_columns(gold_df.columns)
    oi_col = resolve_open_interest_column(gold_df.columns)
    print(f"Resolved open interest column: {oi_col}")

    message = build_message(gold_df, date_col, categories, oi_col)
    send_message_to_telegram(message)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
