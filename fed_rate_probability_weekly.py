"""
SAINVEST_ | Fed Rate Probability Weekly Agent
=============================================
Every Monday: builds a dark "Rate Probability (Upcoming Meetings)" table image
(Meeting | Implied bps | Adj bps | Probable Move | Cut / Hold / Hike probability)
from CME Fed Funds futures (ZQ) via Yahoo Finance, and sends it to Telegram
as an image with a very short caption.

Method (same logic as CME FedWatch day-weighted stripping):
  - ZQ contract for month M settles at 100 - (average effective FF rate in M).
  - Meeting on day D of a month with L days:
        avg = ((D-1)*R_prev + (L-D+1)*R_post) / L   ->  solve R_post
    If the meeting is in the last week of the month, the next month's
    contract is used as R_post directly (day weighting becomes unstable).
  - Implied bps = (R_post - current effective rate) * 100   (cumulative)
  - Adj bps     = (R_post - R_prev) * 100                  (this meeting only)
  - Move probability = |Adj| / 25 (single 25bp step), clipped to [0, 100%].

Env: BOT_TOKEN, CHAT_ID  (optional: FFR_OVERRIDE to force the base rate in %)
"""

import os
import sys
import calendar
import datetime as dt
import warnings

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

warnings.filterwarnings("ignore")

BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

N_MEETINGS = 10
OUTPUT_PNG = "fed_rate_probability.png"

# Official FOMC meeting decision dates (second day of each meeting).
# Update this list when the Fed publishes new calendars.
FOMC_DATES = [
    "2026-12-09",
    "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09",
    "2027-07-28", "2027-09-15", "2027-10-27", "2027-12-08",
    "2028-01-26", "2028-03-15", "2028-04-26",
]

MONTH_CODES = "FGHJKMNQUVXZ"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def fetch_effective_rate() -> float:
    override = os.environ.get("FFR_OVERRIDE")
    if override:
        return float(override)
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF"
    df = pd.read_csv(url)
    df.columns = ["date", "value"]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    return float(df["value"].dropna().iloc[-1])


def fetch_zq_price(year: int, month: int):
    code = MONTH_CODES[month - 1]
    yy = str(year)[-2:]
    for sym in (f"ZQ{code}{yy}.CBT", f"ZQ{code}{yy}=F"):
        try:
            h = yf.Ticker(sym).history(period="10d")
            if h is not None and not h.empty:
                return float(h["Close"].dropna().iloc[-1])
        except Exception:
            continue
    return None


def next_month(year: int, month: int):
    return (year + 1, 1) if month == 12 else (year, month + 1)


# ----------------------------------------------------------------------------
# Probabilities
# ----------------------------------------------------------------------------
def compute_rows(eff_now: float, today: dt.date):
    upcoming = [d for d in FOMC_DATES if dt.date.fromisoformat(d) >= today][:N_MEETINGS]
    rows = []
    r_prev = eff_now
    for ds in upcoming:
        d = dt.date.fromisoformat(ds)
        L = calendar.monthrange(d.year, d.month)[1]
        remaining = L - d.day + 1

        if remaining <= 7:
            ny, nm = next_month(d.year, d.month)
            price = fetch_zq_price(ny, nm)
            if price is None:
                break
            r_post = 100 - price
        else:
            price = fetch_zq_price(d.year, d.month)
            if price is None:
                break
            avg_month = 100 - price
            r_post = (avg_month * L - (d.day - 1) * r_prev) / remaining

        implied = (r_post - eff_now) * 100
        adj = float(np.clip((r_post - r_prev) * 100, -50, 50))

        p = float(np.clip(abs(adj) / 25.0, 0, 1))
        if adj > 3:
            cut, hold, hike, move = 0.0, 1 - p, p, "Hike"
            if p >= 0.5:
                move = "Hike"
            else:
                move = "Hold"
        elif adj < -3:
            cut, hold, hike = p, 1 - p, 0.0
            move = "Cut" if p >= 0.5 else "Hold"
        else:
            cut, hold, hike, move = 0.0, 1.0, 0.0, "Hold"

        rows.append({
            "date": ds, "implied": implied, "adj": adj, "move": move,
            "cut": cut * 100, "hold": hold * 100, "hike": hike * 100,
        })
        r_prev = r_post
    return rows


# ----------------------------------------------------------------------------
# Rendering (pixel-space canvas, dark style)
# ----------------------------------------------------------------------------
BG = "#0b0b0c"
ROW_A = "#131314"
ROW_B = "#161617"
HEADER_BG = "#101011"
TRACK = "#2a2a2c"
GOLD = "#FFD21F"
TXT = "#e8e8ea"
MUTED = "#a9a9ad"
GREEN = "#6dff6d"
RED = "#ff5555"
PILL = {
    "Hike": ("#16401f", "#6dff6d"),
    "Hold": ("#3a3412", "#ffd84d"),
    "Cut": ("#3a1d4a", "#d98bff"),
}
BAR = {"cut": "#c26bff", "hold": "#ffc83d", "hike": "#4dff6a"}


def render_table(rows, eff_now: float, path: str):
    W = 1754
    top, header_h, row_h = 130, 44, 58
    H = top + header_h + row_h * len(rows) + 70

    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")

    ax.text(52, 80, "Rate Probability (Upcoming Meetings)", color=GOLD,
            fontsize=26, fontweight="bold", va="center", ha="left")
    ax.text(W - 52, 66, "SAINVEST_", color=GOLD, fontsize=18,
            fontweight="bold", va="center", ha="right")
    ax.text(W - 52, 96, f"Fed Funds Futures  |  Effective rate {eff_now:.2f}%",
            color=MUTED, fontsize=12, va="center", ha="right")

    cols = {"meeting": 170, "implied": 405, "adj": 640, "move": 876,
            "cut": 1112, "hold": 1347, "hike": 1583}
    heads = {"meeting": "Meeting", "implied": "Implied Basis Pts",
             "adj": "Adj Basis Pts", "move": "Probable Move",
             "cut": "Cut Probability", "hold": "Hold Probability",
             "hike": "Hike Probability"}

    ax.add_patch(Rectangle((52, top), W - 104, header_h, color=HEADER_BG))
    for k, x in cols.items():
        ax.text(x, top + header_h / 2, heads[k], color=MUTED, fontsize=15,
                ha="center", va="center")

    def num_color(v):
        return GREEN if v > 0 else (RED if v < 0 else GREEN)

    for i, r in enumerate(rows):
        y0 = top + header_h + i * row_h
        ax.add_patch(Rectangle((52, y0), W - 104, row_h, color=ROW_A if i % 2 == 0 else ROW_B))
        yc = y0 + row_h / 2

        ax.text(cols["meeting"], yc, r["date"], color=TXT, fontsize=16, ha="center", va="center")
        ax.text(cols["implied"], yc, f"{r['implied']:.1f}", color=num_color(r["implied"]),
                fontsize=16, fontweight="bold", ha="center", va="center")
        ax.text(cols["adj"], yc, f"{r['adj']:.1f}", color=num_color(r["adj"]),
                fontsize=16, fontweight="bold", ha="center", va="center")

        pill_bg, pill_fg = PILL[r["move"]]
        ax.add_patch(FancyBboxPatch((cols["move"] - 34, yc - 13), 68, 26,
                                    boxstyle="round,pad=0,rounding_size=13",
                                    color=pill_bg, lw=0))
        ax.text(cols["move"], yc, r["move"], color=pill_fg, fontsize=15,
                fontweight="bold", ha="center", va="center")

        for k in ("cut", "hold", "hike"):
            cx = cols[k]
            val = r[k]
            ax.text(cx, y0 + 18, f"{val:.1f}", color=TXT, fontsize=14,
                    ha="center", va="center")
            bx, bw, by = cx - 107, 215, y0 + 36
            ax.add_patch(FancyBboxPatch((bx, by), bw, 11,
                                        boxstyle="round,pad=0,rounding_size=5.5",
                                        color=TRACK, lw=0))
            if val > 0:
                ax.add_patch(FancyBboxPatch((bx, by), max(bw * val / 100, 11), 11,
                                            boxstyle="round,pad=0,rounding_size=5.5",
                                            color=BAR[k], lw=0))

    ax.text(W / 2, H - 28, "t.me/GoldSAinvest  |  Source: CME Fed Funds Futures (ZQ)  |  Statistical estimate, not investment advice",
            color="#6b6b70", fontsize=11, ha="center", va="center")

    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------
# Caption + Telegram
# ----------------------------------------------------------------------------
def build_caption(rows, eff_now: float, today: dt.date) -> str:
    first = rows[0]
    move_fa = {"Hike": "افزایش", "Hold": "ثبات", "Cut": "کاهش"}
    prob = {"Hike": first["hike"], "Hold": first["hold"], "Cut": first["cut"]}[first["move"]]
    total = rows[-1]["implied"]
    direction = "افزایش" if total > 0 else "کاهش"
    return (
        "📊 <b>احتمال تغییر نرخ فدرال‌رزرو</b>\n"
        f"جلسه بعدی ({first['date']}): <b>{move_fa[first['move']]} نرخ</b> با احتمال {prob:.0f}٪\n"
        f"نرخ مؤثر فعلی {eff_now:.2f}٪ | مسیر ضمنی بازار: {abs(total):.0f} bps {direction}\n\n"
        "📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>"
    )


def send_photo(path: str, caption: str):
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError("BOT_TOKEN / CHAT_ID are not set")
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption,
                                     "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    today = dt.date.today()
    eff_now = fetch_effective_rate()
    rows = compute_rows(eff_now, today)
    if not rows:
        print("ERROR: no Fed Funds futures data available for upcoming meetings.", file=sys.stderr)
        sys.exit(1)
    render_table(rows, eff_now, OUTPUT_PNG)
    caption = build_caption(rows, eff_now, today)
    print(caption)
    send_photo(OUTPUT_PNG, caption)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
