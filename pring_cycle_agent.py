"""
SAINVEST_ | Pring 6-Stage Intermarket Cycle Agent
==================================================
Detects the current stage of Martin Pring's six-stage intermarket cycle
using three markets:

    Bonds        -> TLT  (fallback IEF)         price trend
    Stocks       -> ^GSPC (S&P 500)             price trend
    Commodities  -> ^SPGSCI (fallback DBC, GSG) price trend

Classic Pring ordering (U = uptrend, D = downtrend):

    Stage 1: Bonds U | Stocks D | Commodities D
    Stage 2: Bonds U | Stocks U | Commodities D
    Stage 3: Bonds U | Stocks U | Commodities U
    Stage 4: Bonds D | Stocks U | Commodities U
    Stage 5: Bonds D | Stocks D | Commodities U
    Stage 6: Bonds D | Stocks D | Commodities D

The two remaining combinations (Bonds U/Stocks D/Comm U and Bonds D/Stocks U/
Comm D) are not part of the classic sequence and are reported as
"unusual / transitional" (stage 0).

Trend definition (monthly data, no lookahead):
    uptrend  = month-end price above its 10-month simple moving average,
    with a 2-month confirmation filter to avoid whipsaw flips.

Extras:
    - months spent in the current stage vs. historical average duration
    - which market must flip next, and how far it is from its moving average
    - historical average (annualised) returns of Bonds / Stocks / Commodities /
      Gold in each stage, measured on the month AFTER the stage was observed
      (no lookahead)
    - share of historical transitions that followed the classic order

Output: one chart image + short Persian caption + detailed Persian message.

Env vars: BOT_TOKEN, CHAT_ID
"""

import os
import sys
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

TZ_TEHRAN = timezone(timedelta(hours=3, minutes=30))

START = "2000-01-01"
MA_MONTHS = 10          # Pring's classic ~10-month moving average
CONFIRM_MONTHS = 2      # months a new trend must persist before it is accepted
CHART_FILE = "pring_cycle.png"

CORE = ["bonds", "stocks", "commodities"]
ALL_ASSETS = CORE + ["gold"]

TICKERS = {
    "bonds": ["TLT", "IEF"],
    "stocks": ["^GSPC"],
    "commodities": ["^SPGSCI", "DBC", "GSG"],
    "gold": ["GC=F", "XAUUSD=X"],
}

LABEL_EN = {"bonds": "Bonds (TLT)", "stocks": "Stocks (S&P 500)",
            "commodities": "Commodities", "gold": "Gold"}
LABEL_FA = {"bonds": "اوراق قرضه", "stocks": "سهام", "commodities": "کالاها", "gold": "طلا"}

# (bonds, stocks, commodities) -> stage ; 1 = uptrend, 0 = downtrend
STAGE_MAP = {
    (1, 0, 0): 1,
    (1, 1, 0): 2,
    (1, 1, 1): 3,
    (0, 1, 1): 4,
    (0, 0, 1): 5,
    (0, 0, 0): 6,
}  # anything else -> 0 (unusual)

# The market whose flip moves the cycle from stage s to s+1, and the direction
NEXT_TRIGGER = {
    1: ("stocks", "up"),
    2: ("commodities", "up"),
    3: ("bonds", "down"),
    4: ("stocks", "down"),
    5: ("commodities", "down"),
    6: ("bonds", "up"),
}

STAGE_COLORS = {1: "#4FC3F7", 2: "#66BB6A", 3: "#D4E157", 4: "#FFB74D",
                5: "#EF5350", 6: "#8D6E63", 0: "#BDBDBD"}
STAGE_EMOJI = {1: "🔵", 2: "🟢", 3: "🟡", 4: "🟠", 5: "🔴", 6: "🟤", 0: "⚪"}

STAGE_FA = {
    1: ("مرحله ۱", "کف اوراق: اوراق صعودی، سهام و کالاها هنوز نزولی",
        "الگوی کلاسیک: هم‌زمان با رکود و کاهش نرخ بهره؛ اوراق قرضه پیشرو است."),
    2: ("مرحله ۲", "سهام هم صعودی شده؛ کالاها هنوز نزولی",
        "الگوی کلاسیک: سهام معمولاً پیش از بهبود اقتصاد بالا می‌رود؛ تورم هنوز پایین است."),
    3: ("مرحله ۳", "هر سه بازار صعودی‌اند",
        "الگوی کلاسیک: کالاها و دارایی‌های واقعی (از جمله طلا) جان می‌گیرند؛ تقاضا و تورم رو به افزایش است."),
    4: ("مرحله ۴", "اوج اوراق: اوراق نزولی شده؛ سهام و کالاها هنوز صعودی",
        "الگوی کلاسیک: افزایش تورم و نرخ بهره؛ کالاها و سهام منابع پیشرو هستند."),
    5: ("مرحله ۵", "سهام هم نزولی شده؛ فقط کالاها صعودی",
        "الگوی کلاسیک: تورم بالا و سهام ضعیف؛ دارایی‌های واقعی نسبتاً بهتر از اوراق و سهام."),
    6: ("مرحله ۶", "هر سه بازار نزولی‌اند",
        "الگوی کلاسیک: انتهای چرخه؛ رکود در راه یا جاری است و نقدینگی/اوراق کوتاه‌مدت مطلوب‌تر است."),
    0: ("ترکیب غیرمعمول", "ترتیب بازارها خارج از توالی کلاسیک پرینگ است",
        "چرخه در حالت انتقالی/مبهم است؛ اعتبار مدل در چنین دوره‌هایی کمتر است."),
}


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def _flatten(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


def fetch_asset(name, candidates):
    """Return (price, total_return_price, ticker_used) as daily series."""
    for ticker in candidates:
        try:
            df = yf.download(ticker, start=START, interval="1d",
                             auto_adjust=False, progress=False)
            if df is None or df.empty:
                continue
            df = _flatten(df)
            price = df["Close"].dropna()
            if len(price) < 500:
                continue
            total = df["Adj Close"].dropna() if "Adj Close" in df.columns else price
            if getattr(price.index, "tz", None) is not None:
                price.index = price.index.tz_localize(None)
            if getattr(total.index, "tz", None) is not None:
                total.index = total.index.tz_localize(None)
            print(f"  {name}: using {ticker} ({len(price)} daily rows, from {price.index[0].date()})")
            return price, total, ticker
        except Exception as e:
            print(f"  {name}: {ticker} failed ({e})")
    raise RuntimeError(f"No data for {name}: {candidates}")


def to_monthly(s):
    try:
        return s.resample("ME").last()
    except ValueError:  # older pandas
        return s.resample("M").last()


def load_data():
    print("Fetching data from yfinance...")
    price_m, total_m, used = {}, {}, {}
    for name in ALL_ASSETS:
        p, t, tk = fetch_asset(name, TICKERS[name])
        price_m[name] = to_monthly(p)
        total_m[name] = to_monthly(t)
        used[name] = tk
    return pd.DataFrame(price_m), pd.DataFrame(total_m), used


# --------------------------------------------------------------------------
# Trend & stage logic
# --------------------------------------------------------------------------
def trend_state(price_m, ma_months=MA_MONTHS, confirm=CONFIRM_MONTHS):
    """Confirmed trend series (1 up / 0 down) and the moving average."""
    ma = price_m.rolling(ma_months).mean()
    raw = (price_m > ma).astype(float).where(ma.notna())

    state = pd.Series(np.nan, index=price_m.index)
    cur, pending = None, 0
    for t, r in raw.items():
        if np.isnan(r):
            continue
        if cur is None:
            cur = r
        elif r != cur:
            pending += 1
            if pending >= confirm:
                cur, pending = r, 0
        else:
            pending = 0
        state[t] = cur
    return state, ma, raw


def classify(trends_row):
    key = (int(trends_row["bonds"]), int(trends_row["stocks"]), int(trends_row["commodities"]))
    return STAGE_MAP.get(key, 0)


def stage_runs(stage):
    items = list(stage.items())
    runs = []
    run_start, prev = items[0][0], items[0][1]
    last_t, length = run_start, 1
    for t, s in items[1:]:
        if s == prev:
            length += 1
        else:
            runs.append((prev, run_start, last_t, length))
            run_start, prev, length = t, s, 1
        last_t = t
    runs.append((prev, run_start, last_t, length))
    return runs


def stage_stats(total_m, stage, drop_partial_month):
    """Avg annualised return / hit-rate per asset in the month AFTER each stage."""
    tm = total_m.copy()
    if drop_partial_month:
        tm = tm.iloc[:-1]
    rets = tm.pct_change()
    fwd = rets.shift(-1)
    st = stage.reindex(fwd.index)

    out = {}
    for s in range(0, 7):
        mask = (st == s)
        sub = fwd[mask].dropna(how="all")
        n = int(len(sub))
        entry = {"n": n}
        for a in ALL_ASSETS:
            col = sub[a].dropna() if a in sub else pd.Series(dtype=float)
            if len(col) >= 3:
                entry[a] = {"ann": float(col.mean() * 12), "hit": float((col > 0).mean()), "n": int(len(col))}
            else:
                entry[a] = None
        out[s] = entry
    return out


def transition_order_share(runs):
    total, classic = 0, 0
    for (a, *_), (b, *__) in zip(runs[:-1], runs[1:]):
        if a in range(1, 7) and b in range(1, 7):
            total += 1
            if b == a % 6 + 1:
                classic += 1
    return (classic / total if total else None), total


def analyse(price_m, total_m):
    trends, mas, raws = {}, {}, {}
    for k in CORE:
        st, ma, raw = trend_state(price_m[k])
        trends[k], mas[k], raws[k] = st, ma, raw

    tdf = pd.DataFrame(trends).dropna()
    if len(tdf) < 24:
        raise RuntimeError("Not enough aligned history to classify stages")
    stage = tdf.apply(classify, axis=1).astype(int)

    runs = stage_runs(stage)
    cur_stage = int(stage.iloc[-1])
    cur_run = runs[-1]
    months_in_stage = cur_run[3]

    finished = {s: [r[3] for r in runs[:-1] if r[0] == s] for s in range(0, 7)}
    avg_dur = {s: (float(np.mean(v)) if v else None) for s, v in finished.items()}

    now = datetime.now(TZ_TEHRAN)
    last_idx = price_m.index[-1]
    days_in_month = (pd.Timestamp(now.year, now.month, 1) + pd.offsets.MonthEnd(0)).day
    partial = (last_idx.year, last_idx.month) == (now.year, now.month) and now.day < days_in_month
    stats = stage_stats(total_m, stage, drop_partial_month=partial)
    classic_share, n_trans = transition_order_share(runs)

    latest = {}
    for k in CORE:
        price = float(price_m[k].dropna().iloc[-1])
        ma = float(mas[k].dropna().iloc[-1])
        latest[k] = {
            "price": price,
            "ma": ma,
            "dist_pct": (price / ma - 1) * 100,
            "confirmed_up": bool(tdf[k].iloc[-1] == 1),
            "raw_up": bool(raws[k].dropna().iloc[-1] == 1),
        }

    raw_key = (int(latest["bonds"]["raw_up"]), int(latest["stocks"]["raw_up"]),
               int(latest["commodities"]["raw_up"]))
    raw_stage = STAGE_MAP.get(raw_key, 0)

    return {
        "tdf": tdf, "stage": stage, "runs": runs, "cur_stage": cur_stage,
        "raw_stage": raw_stage, "months_in_stage": months_in_stage,
        "avg_dur": avg_dur, "stats": stats, "classic_share": classic_share,
        "n_trans": n_trans, "latest": latest, "mas": mas,
        "history_start": stage.index[0], "partial": partial,
    }


# --------------------------------------------------------------------------
# Chart
# --------------------------------------------------------------------------
def make_chart(price_m, res, used, path=CHART_FILE):
    stage, runs, stats = res["stage"], res["runs"], res["stats"]
    cur = res["cur_stage"]

    fig = plt.figure(figsize=(16, 11), dpi=130)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1], hspace=0.32, wspace=0.18)

    # 1) S&P 500 with stage shading
    ax1 = fig.add_subplot(gs[0, :])
    spx = price_m["stocks"].reindex(stage.index)
    ax1.plot(spx.index, spx.values, color="black", linewidth=1.6)
    ax1.set_yscale("log")
    for s, start, end, _ in runs:
        ax1.axvspan(start - pd.Timedelta(days=15), end + pd.Timedelta(days=15),
                    color=STAGE_COLORS[s], alpha=0.35, linewidth=0)
    handles = [Patch(facecolor=STAGE_COLORS[s], alpha=0.5,
                     label=(f"Stage {s}" if s else "Unusual")) for s in [1, 2, 3, 4, 5, 6, 0]]
    ax1.legend(handles=handles, ncol=7, loc="upper left", fontsize=9, framealpha=0.9)
    ax1.set_title(f"Pring 6-Stage Intermarket Cycle  |  Current: "
                  f"{'Stage ' + str(cur) if cur else 'Unusual combination'}",
                  fontsize=15, fontweight="bold")
    ax1.set_ylabel("S&P 500 (log)")
    ax1.grid(alpha=0.25)

    # 2) distance from 10M MA, last 6 years
    ax2 = fig.add_subplot(gs[1, 0])
    colors = {"bonds": "#1f77b4", "stocks": "#2ca02c", "commodities": "#d62728"}
    for k in CORE:
        dist = (price_m[k] / res["mas"][k] - 1) * 100
        dist = dist.dropna().tail(72)
        ax2.plot(dist.index, dist.values, label=LABEL_EN[k], color=colors[k], linewidth=1.8)
    ax2.axhline(0, color="black", linewidth=1)
    ax2.set_title(f"Distance from {MA_MONTHS}-month MA (%)  [above 0 = uptrend]", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(alpha=0.25)

    # 3) average annualised return by stage
    ax3 = fig.add_subplot(gs[1, 1])
    stages = [1, 2, 3, 4, 5, 6]
    width = 0.2
    asset_colors = {"bonds": "#1f77b4", "stocks": "#2ca02c", "commodities": "#d62728", "gold": "#FFC107"}
    for i, a in enumerate(ALL_ASSETS):
        vals = [(stats[s][a]["ann"] * 100 if stats[s][a] else 0.0) for s in stages]
        ax3.bar(np.arange(len(stages)) + (i - 1.5) * width, vals, width,
                label=LABEL_EN[a], color=asset_colors[a])
    if cur in stages:
        ax3.axvspan(stages.index(cur) - 0.5, stages.index(cur) + 0.5, color="grey", alpha=0.18)
    ax3.axhline(0, color="black", linewidth=1)
    ax3.set_xticks(np.arange(len(stages)))
    ax3.set_xticklabels([f"S{s}\n(n={stats[s]['n']}m)" for s in stages])
    ax3.set_title("Avg annualised return in the month after each stage (%)", fontsize=12, fontweight="bold")
    ax3.legend(fontsize=9, ncol=2)
    ax3.grid(alpha=0.25, axis="y")

    fig.text(0.01, 0.005,
             f"SAINVEST_ | data: Yahoo Finance ({', '.join(used[k] for k in ALL_ASSETS)}) | "
             f"history from {res['history_start'].strftime('%Y-%m')} | monthly data, {MA_MONTHS}M MA, "
             f"{CONFIRM_MONTHS}-month confirmation",
             fontsize=8, color="#555555")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# Report (Persian, Telegram HTML)
# --------------------------------------------------------------------------
def trend_fa(up):
    return "صعودی 🟢" if up else "نزولی 🔴"


def fmt_pct(x, d=1):
    return f"{x:+.{d}f}%"


def next_step_lines(res):
    cur = res["cur_stage"]
    L = res["latest"]
    lines = []
    if cur in NEXT_TRIGGER:
        asset, direction = NEXT_TRIGGER[cur]
        nxt = cur % 6 + 1
        need = (L[asset]["ma"] / L[asset]["price"] - 1) * 100
        verb = "صعودی" if direction == "up" else "نزولی"
        lines.append(f"مرحله بعدی: <b>مرحله {nxt}</b> — با {verb} شدن <b>{LABEL_FA[asset]}</b> فعال می‌شود.")
        if direction == "up":
            if L[asset]["confirmed_up"]:
                lines.append("این بازار همین الان بالای میانگین است و منتظر تأیید است.")
            else:
                lines.append(f"{LABEL_FA[asset]} برای عبور به بالای میانگین {MA_MONTHS} ماهه باید حدود {need:+.1f}٪ حرکت کند.")
        else:
            if not L[asset]["confirmed_up"]:
                lines.append("این بازار همین الان زیر میانگین است و منتظر تأیید است.")
            else:
                lines.append(f"{LABEL_FA[asset]} برای شکست میانگین {MA_MONTHS} ماهه باید حدود {need:+.1f}٪ حرکت کند.")
    else:
        lines.append("چون ترکیب فعلی خارج از توالی کلاسیک است، مرحله بعدی مشخصی تعریف نمی‌شود.")
    return lines


def build_caption(res, now):
    cur = res["cur_stage"]
    L = res["latest"]
    name, short, _ = STAGE_FA[cur]
    asset_line = " | ".join(f"{LABEL_FA[k]}: {'↑' if L[k]['confirmed_up'] else '↓'}" for k in CORE)
    parts = [
        "🔄 <b>چرخه بین‌بازاری پرینگ</b>",
        f"{STAGE_EMOJI[cur]} <b>{name}</b> — {short}",
        asset_line,
    ]
    parts.extend(next_step_lines(res)[:1])
    parts.append(f"⏱ مدت حضور در این مرحله: {res['months_in_stage']} ماه")
    return "\n".join(parts)[:1000]


def build_details(res, used, now):
    cur = res["cur_stage"]
    L = res["latest"]
    stats = res["stats"]
    name, short, classic = STAGE_FA[cur]

    lines = [f"<b>🔄 جزئیات چرخه بین‌بازاری پرینگ</b>",
             f"تاریخ گزارش: {now.strftime('%Y-%m-%d')}",
             ""]
    lines.append(f"{STAGE_EMOJI[cur]} <b>وضعیت فعلی: {name}</b>")
    lines.append(short)
    lines.append(classic)
    if res["raw_stage"] != cur:
        rn = STAGE_FA[res["raw_stage"]][0]
        lines.append(f"⚠️ بدون فیلتر تأیید، قرائت لحظه‌ای ({rn}) متفاوت است؛ ممکن است تغییر مرحله در راه باشد.")
    avg = res["avg_dur"].get(cur)
    dur_line = f"مدت حضور در این مرحله: {res['months_in_stage']} ماه"
    if avg:
        dur_line += f" (میانگین تاریخی هر دوره این مرحله: {avg:.1f} ماه)"
    lines.append(dur_line)
    lines.append("")

    lines.append(f"<b>📊 روند هر بازار (قیمت نسبت به میانگین {MA_MONTHS} ماهه)</b>")
    for k in CORE:
        lines.append(f"• {LABEL_FA[k]} ({used[k]}): {trend_fa(L[k]['confirmed_up'])} | فاصله از میانگین: {fmt_pct(L[k]['dist_pct'])}")
    lines.append("")

    lines.append("<b>➡️ مرحله بعدی</b>")
    lines.extend(next_step_lines(res))
    lines.append("")

    st = stats.get(cur)
    if st and st["n"] >= 6:
        lines.append(f"<b>📈 عملکرد تاریخی در {name}</b> (ماه بعد از مشاهده مرحله، n={st['n']} ماه)")
        for a in ALL_ASSETS:
            e = st[a]
            if e:
                lines.append(f"• {LABEL_FA[a]}: میانگین سالانه‌شده {fmt_pct(e['ann'] * 100)} | ماه‌های مثبت {e['hit'] * 100:.0f}٪")
        lines.append("(نمونه‌ها کم و همپوشان‌اند؛ فقط برای شناخت الگو، نه پیش‌بینی.)")
    else:
        lines.append("📈 نمونه تاریخی کافی برای آمار بازده این مرحله وجود ندارد.")
    lines.append("")

    lines.append("<b>🧪 اعتبار الگو در داده‌های اخیر</b>")
    if res["classic_share"] is not None:
        lines.append(f"از {res['n_trans']} گذار بین مراحل از {res['history_start'].strftime('%Y-%m')} تاکنون، "
                     f"{res['classic_share'] * 100:.0f}٪ مطابق ترتیب کلاسیک پرینگ بوده است.")
    lines.append("پس از ۲۰۰۸ و با سیاست‌های پولی غیرمتعارف، توالی بازارها گاهی به‌هم ریخته است.")
    lines.append("")
    lines.append(f"روش: داده ماهانه، روند = قیمت بالای میانگین {MA_MONTHS} ماهه با فیلتر تأیید {CONFIRM_MONTHS} ماهه. "
                 f"بازارها: اوراق بلندمدت آمریکا، S&P 500 و شاخص کالا.")
    if res["partial"]:
        lines.append("ℹ️ ماه جاری ناقص است و با قیمت لحظه‌ای در محاسبه روند وارد شده؛ ممکن است تا پایان ماه تغییر کند.")
    lines.append("")
    lines.append("⚠️ این گزارش صرفاً تحلیل آماری/چرخه‌ای است و توصیه سرمایه‌گذاری محسوب نمی‌شود. "
                 "این مدل برای اقتصاد آمریکا طراحی شده و مستقیماً قابل تعمیم به بازار ایران نیست.")
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Telegram
# --------------------------------------------------------------------------
def send_photo(path, caption):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram API error response:", r.text)
    r.raise_for_status()


def send_text(text):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    max_len = 4000
    chunks = []
    while text:
        if len(text) <= max_len:
            chunks.append(text)
            break
        cut = text.rfind("\n", 0, max_len)
        if cut == -1:
            cut = max_len
        chunks.append(text[:cut])
        text = text[cut:]
    for chunk in chunks:
        r = requests.post(url, data={"chat_id": CHAT_ID, "text": chunk, "parse_mode": "HTML",
                                     "disable_web_page_preview": True}, timeout=30)
        if r.status_code != 200:
            print("Telegram API error response:", r.text)
        r.raise_for_status()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def main():
    price_m, total_m, used = load_data()
    price_m = price_m.dropna(subset=CORE, how="any")
    total_m = total_m.reindex(price_m.index)

    res = analyse(price_m, total_m)
    now = datetime.now(TZ_TEHRAN)

    make_chart(price_m, res, used)
    caption = build_caption(res, now)
    details = build_details(res, used, now)

    print(caption)
    print()
    print(details)

    if not BOT_TOKEN or not CHAT_ID:
        print("BOT_TOKEN / CHAT_ID not set; skipping Telegram send.")
        return
    send_photo(CHART_FILE, caption)
    send_text(details)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
