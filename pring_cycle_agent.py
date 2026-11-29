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
            "commodities": "Commodities", "gold": "Gold Ounce (XAU/USD)"}
LABEL_FA = {"bonds": "اوراق قرضه", "stocks": "سهام", "commodities": "کالاها", "gold": "انس طلا"}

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
    1: ("مرحله ۱", "اوراق صعودی | سهام و کالاها نزولی"),
    2: ("مرحله ۲", "اوراق و سهام صعودی | کالاها نزولی"),
    3: ("مرحله ۳", "هر سه بازار صعودی"),
    4: ("مرحله ۴", "اوراق نزولی | سهام و کالاها صعودی"),
    5: ("مرحله ۵", "اوراق و سهام نزولی | کالاها صعودی"),
    6: ("مرحله ۶", "هر سه بازار نزولی"),
    0: ("ترکیب غیرمعمول", "خارج از توالی کلاسیک پرینگ"),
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
    for k in ALL_ASSETS:
        st, ma, raw = trend_state(price_m[k].dropna())
        trends[k], mas[k], raws[k] = st, ma, raw

    tdf = pd.DataFrame({k: trends[k] for k in CORE}).dropna()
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
    for k in ALL_ASSETS:
        price = float(price_m[k].dropna().iloc[-1])
        ma = float(mas[k].dropna().iloc[-1])
        latest[k] = {
            "price": price,
            "ma": ma,
            "dist_pct": (price / ma - 1) * 100,
            "confirmed_up": bool(trends[k].dropna().iloc[-1] == 1),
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
    colors["gold"] = "#FFC107"
    for k in ALL_ASSETS:
        dist = (price_m[k] / res["mas"][k] - 1) * 100
        dist = dist.dropna().tail(72)
        ax2.plot(dist.index, dist.values, label=LABEL_EN[k], color=colors[k], linewidth=1.8,
                 linestyle="--" if k == "gold" else "-")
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
        ax3.axvspan(stages.index(cur) - 0.5, stages.index(cur) + 0.5, color="grey", alpha=0.22)
        nxt = cur % 6 + 1
        ax3.axvspan(stages.index(nxt) - 0.5, stages.index(nxt) + 0.5, color="#4FC3F7", alpha=0.2)
        ax3.text(stages.index(cur), ax3.get_ylim()[1] * 0.92, "NOW", ha="center", fontsize=9, fontweight="bold")
        ax3.text(stages.index(nxt), ax3.get_ylim()[1] * 0.92, "NEXT", ha="center", fontsize=9, fontweight="bold")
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


def perf_cell(stats, stage, asset):
    e = stats.get(stage, {}).get(asset) if stage in stats else None
    if not e or stats[stage]["n"] < 6:
        return None
    return e["ann"] * 100


def perf_str(v):
    if v is None:
        return "—"
    return f"{'🟢' if v >= 0 else '🔴'} {v:+.0f}٪"


def next_trigger_line(res):
    cur = res["cur_stage"]
    L = res["latest"]
    if cur not in NEXT_TRIGGER:
        return None
    asset, direction = NEXT_TRIGGER[cur]
    nxt = cur % 6 + 1
    need = (L[asset]["ma"] / L[asset]["price"] - 1) * 100
    verb = "صعودی" if direction == "up" else "نزولی"
    already = L[asset]["confirmed_up"] if direction == "up" else (not L[asset]["confirmed_up"])
    if already:
        tail = "(شرط فعلاً برقرار است و منتظر تأیید است)"
    else:
        tail = f"(فاصله تا میانگین: {need:+.1f}٪)"
    return nxt, f"با {verb} شدن {LABEL_FA[asset]} {tail}"


def best_worst(stats, stage):
    vals = {a: perf_cell(stats, stage, a) for a in ALL_ASSETS}
    vals = {a: v for a, v in vals.items() if v is not None}
    if len(vals) < 2:
        return None
    best = max(vals, key=vals.get)
    worst = min(vals, key=vals.get)
    return best, worst


def build_caption(res, now):
    cur = res["cur_stage"]
    L = res["latest"]
    name, short = STAGE_FA[cur]
    parts = [
        "🔄 <b>چرخه بین‌بازاری پرینگ</b>",
        f"{STAGE_EMOJI[cur]} <b>{name}</b> ({res['months_in_stage']} ماه) — {short}",
    ]
    nt = next_trigger_line(res)
    if nt:
        nxt, why = nt
        parts.append(f"➡️ مرحله بعد: <b>{nxt}</b> {why}")
        bw = best_worst(res["stats"], nxt)
        if bw:
            parts.append(f"تاریخی در مرحله {nxt}: بهترین {LABEL_FA[bw[0]]} | ضعیف‌ترین {LABEL_FA[bw[1]]}")
    return "\n".join(parts)[:1000]


def build_details(res, used, now):
    cur = res["cur_stage"]
    L = res["latest"]
    stats = res["stats"]
    name, short = STAGE_FA[cur]

    lines = [f"<b>🔄 چرخه بین‌بازاری پرینگ | {now.strftime('%Y-%m-%d')}</b>", ""]
    lines.append(f"{STAGE_EMOJI[cur]} <b>مرحله فعلی: {name}</b> — {res['months_in_stage']} ماه است")
    lines.append(short)
    if res["raw_stage"] != cur:
        lines.append(f"⚠️ قرائت لحظه‌ای ({STAGE_FA[res['raw_stage']][0]}) متفاوت است؛ تغییر مرحله ممکن است در راه باشد.")
    lines.append("")

    lines.append(f"<b>روند بازارها</b> (نسبت به میانگین {MA_MONTHS} ماهه)")
    for k in ALL_ASSETS:
        extra = " (فقط اطلاعاتی)" if k == "gold" else ""
        lines.append(f"• {LABEL_FA[k]}: {trend_fa(L[k]['confirmed_up'])} | {fmt_pct(L[k]['dist_pct'])}{extra}")
    lines.append("")

    nt = next_trigger_line(res)
    if nt:
        nxt, why = nt
        lines.append(f"<b>➡️ مرحله بعد: {STAGE_FA[nxt][0]}</b> — {STAGE_FA[nxt][1]}")
        lines.append(f"شروع: {why}")
        lines.append("")
        lines.append(f"<b>عملکرد تاریخی دارایی‌ها</b> (میانگین سالانه‌شده، ماه بعد از مشاهده مرحله)")
        lines.append(f"{'':<1}دارایی: مرحله فعلی ← مرحله بعد")
        for a in ALL_ASSETS:
            lines.append(f"• {LABEL_FA[a]}: {perf_str(perf_cell(stats, cur, a))} ← {perf_str(perf_cell(stats, nxt, a))}")
        bw = best_worst(stats, nxt)
        if bw:
            lines.append(f"در مرحله {nxt} تاریخاً بهترین: <b>{LABEL_FA[bw[0]]}</b> | ضعیف‌ترین: <b>{LABEL_FA[bw[1]]}</b>")
    else:
        lines.append("ترکیب فعلی خارج از توالی کلاسیک است؛ مرحله بعدی مشخصی تعریف نمی‌شود.")
    lines.append("")

    if res["classic_share"] is not None:
        lines.append(f"🧪 {res['classic_share'] * 100:.0f}٪ از {res['n_trans']} گذار تاریخی (از {res['history_start'].strftime('%Y-%m')}) مطابق ترتیب کلاسیک بوده است.")
    if res["partial"]:
        lines.append("ℹ️ ماه جاری ناقص است و ممکن است تا پایان ماه تغییر کند.")
    lines.append("⚠️ تحلیل آماری/چرخه‌ای است، نه توصیه سرمایه‌گذاری. مدل برای اقتصاد آمریکا طراحی شده است.")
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
