"""
SAINVEST_ | Weekly Seasonality Agent (Gold 18k / USD / Silver 999 gram)
=======================================================================
هفته‌ای یک‌بار الگوی فصلی (ماه‌های شمسی + ۴ فصل) سه دارایی را بررسی می‌کند:
    - طلای ۱۸ عیار (هر گرم)
    - دلار آزاد
    - نقره ۹۹۹ (هر گرم)

روش (ساده ولی دقیق):
    1) قیمت روزانه -> آخرین قیمت هر ماه شمسی -> بازده لگاریتمی ماهانه
    2) چون قیمت اسمی ایران روند تورمی دارد، «اضافه‌بازده» حساب می‌شود:
       بازده هر ماه منهای میانگین بازده ماهانه همان سال شمسی
       (یعنی ماه نسبت به یک ماه معمولیِ همان سال چقدر بهتر/بدتر بوده)
    3) برای هر ماه: میانگین، میانه، درصد سال‌های مثبت، تعداد سال، آزمون ویلکاکسون
    4) برای هر فصل: جمع اضافه‌بازده ۳ ماه همان فصل (فقط سال‌های کامل)
    5) قدرت کلی الگوی فصلی: آزمون Kruskal-Wallis بین ۱۲ ماه
    6) خروجی: یک تصویر (۳ دارایی × ماه/فصل) + کپشن کوتاه + پیام جزئیات

منبع داده: TGJU از طریق algotik_tse (fallback: Navasan اگر NAVASAN_API_KEY ست باشد)

ENV: BOT_TOKEN, CHAT_ID  (اختیاری: NAVASAN_API_KEY, LOOKBACK_DAYS)
"""

import os
import sys
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
import jdatetime
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy import stats

warnings.filterwarnings("ignore")

BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")
NAVASAN_API_KEY = os.environ.get("NAVASAN_API_KEY")

LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "5000"))
MIN_DAILY_ROWS = 700          # حداقل داده روزانه برای قابل‌اعتماد بودن
MIN_YEARS_PER_MONTH = 4       # حداقل تعداد سال برای گزارش آمار یک ماه
MIN_MONTHS_IN_YEAR = 10       # سال شمسی با کمتر از این تعداد ماه معتبر، در محاسبه اضافه‌بازده حذف می‌شود
P_STRONG, P_WEAK = 0.05, 0.10

IMAGE_PATH = "seasonality_report.png"

# نام‌های جایگزین برای هر دارایی (اولین نامی که داده معتبر بدهد استفاده می‌شود)
ASSETS = [
    {
        "key": "gold18", "fa": "طلای ۱۸ عیار", "en": "Gold 18k (per gram)", "emoji": "🥇",
        "tgju": ["geram18", "gold18", "gold-18", "18ayar"],
        "navasan": ["18ayar", "geram18"],
    },
    {
        "key": "usd", "fa": "دلار آزاد", "en": "USD (free market)", "emoji": "💵",
        "tgju": ["dollar", "usd"],
        "navasan": ["usd_sell"],
    },
    {
        "key": "silver999", "fa": "نقره ۹۹۹ (هر گرم)", "en": "Silver 999 (per gram)", "emoji": "🥈",
        "tgju": ["silver_999", "silver-999", "silver999", "silver", "geram-silver", "silver_gram"],
        "navasan": ["silver_999", "silver"],
    },
]

JMONTHS_FA = ["فروردین", "اردیبهشت", "خرداد", "تیر", "مرداد", "شهریور",
              "مهر", "آبان", "آذر", "دی", "بهمن", "اسفند"]
JMONTHS_EN = ["Far", "Ord", "Kho", "Tir", "Mor", "Sha", "Meh", "Aba", "Aza", "Dey", "Bah", "Esf"]
SEASONS_FA = ["بهار", "تابستان", "پاییز", "زمستان"]
SEASONS_EN = ["Spring", "Summer", "Autumn", "Winter"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _clean_series(df: pd.DataFrame) -> pd.Series | None:
    if df is None or df.empty:
        return None
    df = df.copy()
    if "Close" not in df.columns:
        cols = {c.lower(): c for c in df.columns}
        if "close" in cols:
            df = df.rename(columns={cols["close"]: "Close"})
        else:
            return None
    idx = pd.to_datetime(df.index, errors="coerce")
    if idx.isna().all():
        for c in df.columns:
            if str(c).lower() in ("date", "gdate", "g-date"):
                idx = pd.to_datetime(df[c], errors="coerce")
                break
    s = pd.Series(pd.to_numeric(df["Close"], errors="coerce").values, index=idx)
    s = s[~s.index.isna()].dropna()
    s = s[s > 0]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s if len(s) else None


def fetch_tgju(candidates):
    import algotik_tse as att
    for name in candidates:
        try:
            df = att.get_currency(name=name, limit=LOOKBACK_DAYS, date_format="gregorian",
                                  ascending=True, progress=False)
            s = _clean_series(df)
            if s is not None and len(s) >= MIN_DAILY_ROWS:
                print(f"  [TGJU] '{name}' OK: {len(s)} rows, {s.index.min().date()} -> {s.index.max().date()}")
                return s, f"TGJU:{name}"
            print(f"  [TGJU] '{name}' returned too little data ({0 if s is None else len(s)} rows)")
        except Exception as e:
            print(f"  [TGJU] '{name}' failed: {type(e).__name__}: {e}")
    return None, None


def fetch_navasan(candidates):
    if not NAVASAN_API_KEY:
        return None, None
    end = datetime.utcnow()
    start = end - timedelta(days=LOOKBACK_DAYS)
    for item in candidates:
        try:
            r = requests.get("http://api.navasan.tech/ohlcSearch/",
                             params={"api_key": NAVASAN_API_KEY, "item": item,
                                     "start": int(start.timestamp()), "end": int(end.timestamp())},
                             timeout=30)
            r.raise_for_status()
            data = r.json()
            records = list(data.values()) if isinstance(data, dict) else data
            if not records:
                continue
            d = pd.DataFrame(records)
            d["close"] = pd.to_numeric(d["close"], errors="coerce")
            d["ts"] = pd.to_numeric(d["timestamp"], errors="coerce")
            d = d.dropna(subset=["close", "ts"])
            idx = pd.to_datetime(d["ts"], unit="s").dt.normalize()
            s = pd.Series(d["close"].values, index=idx)
            s = s[s > 0]
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if len(s) >= MIN_DAILY_ROWS:
                print(f"  [Navasan] '{item}' OK: {len(s)} rows")
                return s, f"Navasan:{item}"
            print(f"  [Navasan] '{item}' too little data ({len(s)} rows)")
        except Exception as e:
            print(f"  [Navasan] '{item}' failed: {type(e).__name__}: {e}")
    return None, None


def load_asset(asset):
    print(f"Fetching {asset['key']} ...")
    s, src = fetch_tgju(asset["tgju"])
    if s is None:
        s, src = fetch_navasan(asset["navasan"])
    return s, src


# ---------------------------------------------------------------------------
# Seasonality math
# ---------------------------------------------------------------------------
def to_jalali_ym(dates: pd.DatetimeIndex):
    uniq = {}
    for d in dates.normalize().unique():
        jd = jdatetime.date.fromgregorian(date=d.date())
        uniq[d] = (jd.year, jd.month)
    ym = [uniq[d] for d in dates.normalize()]
    return [a for a, _ in ym], [b for _, b in ym]


def monthly_excess_returns(s: pd.Series, today_j: tuple) -> pd.DataFrame:
    """جدول ماهانه: jy, jm, ret (لگاریتمی), excess (نسبت به میانگین همان سال)."""
    jy, jm = to_jalali_ym(s.index)
    d = pd.DataFrame({"close": s.values, "jy": jy, "jm": jm}, index=s.index)
    m = d.groupby(["jy", "jm"])["close"].last().reset_index()
    # ماه جاری هنوز کامل نشده؛ حذف می‌شود
    m = m[~((m["jy"] == today_j[0]) & (m["jm"] == today_j[1]))].reset_index(drop=True)
    m["period"] = m["jy"] * 12 + (m["jm"] - 1)
    m["ret"] = np.log(m["close"]).diff()
    gap = m["period"].diff() != 1
    m.loc[gap, "ret"] = np.nan
    m = m.dropna(subset=["ret"]).copy()

    cnt = m.groupby("jy")["ret"].transform("count")
    yr_mean = m.groupby("jy")["ret"].transform("mean")
    m = m[cnt >= MIN_MONTHS_IN_YEAR].copy()
    m["excess"] = m["ret"] - yr_mean[m.index]
    return m


def _wilcoxon_p(x: np.ndarray):
    x = x[~np.isnan(x)]
    if len(x) < 6 or np.allclose(x, 0):
        return np.nan
    try:
        return float(stats.wilcoxon(x).pvalue)
    except Exception:
        return np.nan


def pct(x):  # log-return -> simple %
    return (np.exp(x) - 1.0) * 100.0


def month_stats(m: pd.DataFrame) -> dict:
    out = {}
    for k in range(1, 13):
        x = m.loc[m["jm"] == k, "excess"].values
        raw = m.loc[m["jm"] == k, "ret"].values
        if len(x) < MIN_YEARS_PER_MONTH:
            out[k] = None
            continue
        out[k] = {
            "n": len(x),
            "mean": pct(np.mean(x)),
            "median": pct(np.median(x)),
            "win": float((x > 0).mean() * 100),
            "raw_mean": pct(np.mean(raw)),
            "p": _wilcoxon_p(x),
        }
    return out


def season_stats(m: pd.DataFrame) -> dict:
    out = {}
    for si in range(4):
        months = [3 * si + 1, 3 * si + 2, 3 * si + 3]
        piv = m[m["jm"].isin(months)].pivot_table(index="jy", columns="jm", values="excess")
        piv = piv.dropna()
        piv = piv[[c for c in months if c in piv.columns]]
        if piv.shape[1] != 3 or len(piv) < MIN_YEARS_PER_MONTH:
            out[si] = None
            continue
        x = piv.sum(axis=1).values
        out[si] = {"n": len(x), "mean": pct(np.mean(x)), "median": pct(np.median(x)),
                   "win": float((x > 0).mean() * 100), "p": _wilcoxon_p(x)}
    return out


def overall_strength(m: pd.DataFrame):
    groups = [m.loc[m["jm"] == k, "excess"].values for k in range(1, 13)]
    groups = [g for g in groups if len(g) >= MIN_YEARS_PER_MONTH]
    if len(groups) < 6:
        return np.nan
    try:
        return float(stats.kruskal(*groups).pvalue)
    except Exception:
        return np.nan


def sig_mark(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "⚪"
    if p < P_STRONG:
        return "✅"
    if p < P_WEAK:
        return "🔸"
    return "⚪"


def analyze(s: pd.Series, today_j: tuple) -> dict:
    m = monthly_excess_returns(s, today_j)
    if len(m) < 36:
        raise RuntimeError("تاریخچه ماهانه کافی نیست")
    return {
        "months": month_stats(m),
        "seasons": season_stats(m),
        "kw_p": overall_strength(m),
        "n_years": int(m["jy"].nunique()),
        "first": f"{m['jy'].min()}",
        "last": f"{m['jy'].max()}",
    }


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------
def make_chart(results: list, cur_m: int, path: str):
    n = len(results)
    fig = plt.figure(figsize=(16, 4.6 * n + 1.0), dpi=120)
    gs = GridSpec(n, 2, width_ratios=[3.2, 1], hspace=0.42, wspace=0.12, figure=fig)
    cur_season = (cur_m - 1) // 3

    for i, r in enumerate(results):
        a, res = r["asset"], r["res"]
        ax = fig.add_subplot(gs[i, 0])
        vals, cols, alphas = [], [], []
        for k in range(1, 13):
            st = res["months"].get(k)
            v = st["mean"] if st else 0.0
            vals.append(v)
            cols.append("#2e9e5b" if v >= 0 else "#d1453b")
            sig = st is not None and st["p"] is not None and not np.isnan(st["p"]) and st["p"] < P_WEAK
            alphas.append(1.0 if sig else 0.4)
        bars = ax.bar(range(12), vals, color=cols, edgecolor="none")
        for j, b in enumerate(bars):
            b.set_alpha(alphas[j])
            if j + 1 == cur_m:
                b.set_edgecolor("black")
                b.set_linewidth(2.2)
            st = res["months"].get(j + 1)
            if st:
                off = 0.04 * (max(abs(np.array(vals))) or 1)
                y = b.get_height() + (off if b.get_height() >= 0 else -off)
                ax.text(b.get_x() + b.get_width() / 2, y, f"{st['win']:.0f}%",
                        ha="center", va="bottom" if b.get_height() >= 0 else "top", fontsize=8, color="#444")
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks(range(12))
        ax.set_xticklabels(JMONTHS_EN, fontsize=9)
        ax.set_ylabel("Avg excess return vs. yearly avg (%)", fontsize=9)
        kw = res["kw_p"]
        kw_txt = "n/a" if np.isnan(kw) else f"{kw:.3f}"
        ax.set_title(f"{a['en']}  |  {res['n_years']} Jalali years  |  Kruskal-Wallis p = {kw_txt}",
                     fontsize=12, fontweight="bold", loc="left")
        ax.grid(axis="y", alpha=0.25)
        ax.margins(y=0.18)

        ax2 = fig.add_subplot(gs[i, 1])
        sv, sc, sa = [], [], []
        for si in range(4):
            st = res["seasons"].get(si)
            v = st["mean"] if st else 0.0
            sv.append(v)
            sc.append("#2e9e5b" if v >= 0 else "#d1453b")
            sig = st is not None and st["p"] is not None and not np.isnan(st["p"]) and st["p"] < P_WEAK
            sa.append(1.0 if sig else 0.4)
        sb = ax2.bar(range(4), sv, color=sc)
        for j, b in enumerate(sb):
            b.set_alpha(sa[j])
            if j == cur_season:
                b.set_edgecolor("black")
                b.set_linewidth(2.2)
            st = res["seasons"].get(j)
            if st:
                off = 0.04 * (max(abs(np.array(sv))) or 1)
                y = b.get_height() + (off if b.get_height() >= 0 else -off)
                ax2.text(b.get_x() + b.get_width() / 2, y, f"{st['win']:.0f}%", ha="center",
                         va="bottom" if b.get_height() >= 0 else "top", fontsize=8, color="#444")
        ax2.axhline(0, color="black", lw=0.8)
        ax2.set_xticks(range(4))
        ax2.set_xticklabels(SEASONS_EN, fontsize=9)
        ax2.set_title("Seasons (3-month excess)", fontsize=11, loc="left")
        ax2.grid(axis="y", alpha=0.25)
        ax2.margins(y=0.18)

    fig.text(0.5, 0.005, "bar label = % of years positive  |  faded = not significant (Wilcoxon p>0.10)  |  black outline = current month/season",
             ha="center", fontsize=9, color="#555")
    fig.suptitle("SAINVEST_ | Weekly Seasonality (Jalali calendar)", fontsize=16, fontweight="bold", y=0.995)
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Report text
# ---------------------------------------------------------------------------
def fmt_signed(x):
    return f"{x:+.1f}٪"


def month_line(label, st):
    if not st:
        return f"• {label}: داده کافی نیست"
    return (f"• {label}: میانگین {fmt_signed(st['mean'])} | میانه {fmt_signed(st['median'])} | "
            f"مثبت در {st['win']:.0f}٪ سال‌ها (n={st['n']}) {sig_mark(st['p'])}"
            + (" ⚠️نمونه کم" if st['n'] < 8 else ""))


def build_caption(results, cur_m, nxt_m, today_str):
    lines = [f"📅 <b>گزارش هفتگی الگوی فصلی</b> | {today_str}",
             f"ماه جاری: {JMONTHS_FA[cur_m - 1]} | ماه بعد: {JMONTHS_FA[nxt_m - 1]}", ""]
    for r in results:
        a, res = r["asset"], r["res"]
        st = res["months"].get(nxt_m)
        if st:
            lines.append(f"{a['emoji']} {a['fa']}: {JMONTHS_FA[nxt_m - 1]} → {fmt_signed(st['mean'])} "
                         f"(مثبت {st['win']:.0f}٪) {sig_mark(st['p'])}")
        else:
            lines.append(f"{a['emoji']} {a['fa']}: داده کافی نیست")
    lines += ["", "✅ معنادار (p&lt;0.05) | 🔸 ضعیف (p&lt;0.10) | ⚪ بی‌معنا", "جزئیات در پیام بعدی 👇"]
    return "\n".join(lines)[:1000]


def build_details(results, cur_m, nxt_m, failed):
    cur_s = (cur_m - 1) // 3
    lines = ["📊 <b>جزئیات الگوی فصلی (تقویم شمسی)</b>",
             "<i>اضافه‌بازده = بازده ماه منهای میانگین ماهانه همان سال؛ اثر تورم/روند حذف می‌شود.</i>", ""]
    for r in results:
        a, res = r["asset"], r["res"]
        lines.append(f"{a['emoji']} <b>{a['fa']}</b> — {res['n_years']} سال شمسی ({res['first']}–{res['last']}) | منبع: {r['src']}")
        lines.append(month_line(f"ماه جاری ({JMONTHS_FA[cur_m - 1]})", res["months"].get(cur_m)))
        lines.append(month_line(f"ماه بعد ({JMONTHS_FA[nxt_m - 1]})", res["months"].get(nxt_m)))

        valid = {k: v for k, v in res["months"].items() if v}
        if valid:
            best = max(valid, key=lambda k: valid[k]["mean"])
            worst = min(valid, key=lambda k: valid[k]["mean"])
            lines.append(f"• قوی‌ترین ماه: {JMONTHS_FA[best - 1]} ({fmt_signed(valid[best]['mean'])}) | "
                         f"ضعیف‌ترین: {JMONTHS_FA[worst - 1]} ({fmt_signed(valid[worst]['mean'])})")

        ss = res["seasons"].get(cur_s)
        if ss:
            lines.append(f"• فصل جاری ({SEASONS_FA[cur_s]}): میانگین {fmt_signed(ss['mean'])} | "
                         f"مثبت در {ss['win']:.0f}٪ سال‌ها (n={ss['n']}) {sig_mark(ss['p'])}")

        kw = res["kw_p"]
        if np.isnan(kw):
            verdict = "نامشخص"
        elif kw < P_STRONG:
            verdict = "الگوی فصلی کلی از نظر آماری معنادار است"
        elif kw < P_WEAK:
            verdict = "الگوی فصلی ضعیف (مرزی)"
        else:
            verdict = "الگوی فصلی کلی معنادار نیست؛ تفاوت ماه‌ها احتمالاً تصادفی است"
        lines.append(f"• قدرت الگو (Kruskal p={'-' if np.isnan(kw) else f'{kw:.3f}'}): {verdict}")
        lines.append("")

    if failed:
        lines.append("⚠️ داده این دارایی‌ها دریافت نشد: " + "، ".join(failed))
        lines.append("")
    lines.append("⚠️ ماه جاری ناقص است و در آمار نیامده. نمونه‌ها کم‌اند (حدود ۱۰ سال برای هر ماه)، با ۱۲ ماه آزمون هم‌زمان ممکن است یک ماه صرفاً شانسی «معنادار» شود، و شوک‌های ارزی/سیاسی "
                 "الگو را به‌هم می‌زنند؛ این گزارش آماری است و توصیه سرمایه‌گذاری نیست.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Telegram
# ---------------------------------------------------------------------------
def send_photo(path, caption):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code == 400 and "parse entities" in r.text:
        print("HTML parse failed, retrying caption as plain text")
        with open(path, "rb") as f:
            r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption}, files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram photo error:", r.text)
    r.raise_for_status()


def send_text(text):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    while text:
        if len(text) <= 4000:
            chunk, text = text, ""
        else:
            cut = text.rfind("\n", 0, 4000)
            cut = cut if cut > 0 else 4000
            chunk, text = text[:cut], text[cut:]
        r = requests.post(url, data={"chat_id": CHAT_ID, "text": chunk, "parse_mode": "HTML",
                                     "disable_web_page_preview": True}, timeout=30)
        if r.status_code == 400 and "parse entities" in r.text:
            r = requests.post(url, data={"chat_id": CHAT_ID, "text": chunk,
                                         "disable_web_page_preview": True}, timeout=30)
        if r.status_code != 200:
            print("Telegram text error:", r.text)
        r.raise_for_status()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    today = datetime.now()
    jt = jdatetime.date.fromgregorian(date=today.date())
    cur_m = jt.month
    nxt_m = cur_m % 12 + 1
    today_j = (jt.year, jt.month)
    today_str = jt.strftime("%Y/%m/%d")

    results, failed = [], []
    for asset in ASSETS:
        s, src = load_asset(asset)
        if s is None:
            failed.append(asset["fa"])
            continue
        try:
            res = analyze(s, today_j)
            results.append({"asset": asset, "res": res, "src": src})
        except Exception as e:
            print(f"  analysis failed for {asset['key']}: {e}")
            failed.append(asset["fa"])

    if not results:
        raise RuntimeError("هیچ‌کدام از دارایی‌ها داده کافی نداشتند")

    make_chart(results, cur_m, IMAGE_PATH)
    caption = build_caption(results, cur_m, nxt_m, today_str)
    details = build_details(results, cur_m, nxt_m, failed)
    print(caption)
    print(details)

    if not BOT_TOKEN or not CHAT_ID:
        print("BOT_TOKEN/CHAT_ID not set; skipping Telegram.")
        return
    send_photo(IMAGE_PATH, caption)
    send_text(details)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
