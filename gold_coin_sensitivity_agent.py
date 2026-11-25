import os
import warnings
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

warnings.filterwarnings("ignore")

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

TEHRAN = ZoneInfo("Asia/Tehran")

OZ_GRAMS = 31.1035
PURITY_18K = 0.75
EMAMI_GOLD_G = 8.133 * 0.9          # pure gold content of Emami coin (grams)

STEP_PCT = 0.02                      # grid step = ~2% of current price
HALF_STEPS = 3                       # 7 x 7 grid

OZ_STEP_CANDIDATES = [5, 10, 20, 25, 50, 100]
USD_STEP_CANDIDATES = [100, 200, 250, 500, 1000, 2000, 2500, 5000]

# ------------------------------------------------------------
# DATA
# ------------------------------------------------------------

def tgju_last(slugs):
    import algotik_tse as att
    last_err = None
    for slug in slugs:
        try:
            df = att.get_currency(name=slug, limit=10, date_format="gregorian",
                                  ascending=True, progress=False)
            s = pd.to_numeric(df["Close"], errors="coerce").dropna()
            if len(s):
                print(f"TGJU {slug}: {s.iloc[-1]}")
                return float(s.iloc[-1])
        except Exception as e:
            last_err = e
            print(f"TGJU {slug} failed: {e}")
    raise RuntimeError(f"TGJU failed for {slugs}: {last_err}")


def navasan_latest(items):
    key = os.environ.get("NAVASAN_API_KEY")
    if not key:
        raise RuntimeError("NAVASAN_API_KEY not set")
    r = requests.get("http://api.navasan.tech/latest/", params={"api_key": key}, timeout=20)
    r.raise_for_status()
    data = r.json()
    out = {}
    for it in items:
        entry = data[it]
        val = entry["value"] if isinstance(entry, dict) else entry
        out[it] = float(str(val).replace(",", ""))
    return out


def fetch_iran_prices():
    try:
        dollar = tgju_last(["dollar"])
        g18 = tgju_last(["geram18"])
        coin = tgju_last(["sekeh", "seke", "sekee"])
        return dollar, g18, coin
    except Exception as e:
        print(f"Falling back to Navasan: {e}")
        d = navasan_latest(["usd_sell", "18ayar", "sekkeh"])
        return d["usd_sell"], d["18ayar"], d["sekkeh"]


def fetch_ounce():
    import yfinance as yf
    for tk in ["GC=F", "XAUUSD=X"]:
        try:
            df = yf.download(tk, period="7d", interval="1d", progress=False, auto_adjust=True)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            s = df["Close"].dropna()
            if len(s):
                print(f"Ounce {tk}: {s.iloc[-1]}")
                return float(s.iloc[-1])
        except Exception as e:
            print(f"{tk} failed: {e}")
    raise RuntimeError("Could not fetch gold ounce price")


def normalize_units(dollar, g18, coin, ounce):
    """Bring everything to Toman. TGJU often quotes Rial."""
    if dollar > 1_000_000:
        dollar /= 10.0
    theo18 = ounce / OZ_GRAMS * PURITY_18K * dollar
    theo_c = ounce / OZ_GRAMS * EMAMI_GOLD_G * dollar

    def fix(v, theo):
        scale = min([1.0, 0.1, 10.0], key=lambda s: abs(np.log(v * s / theo)))
        return v * scale

    return dollar, fix(g18, theo18), fix(coin, theo_c)


# ------------------------------------------------------------
# MODEL
# ------------------------------------------------------------

def nice_step(x, candidates):
    return min(candidates, key=lambda c: abs(c - x))


def build_axes(ounce, dollar):
    oz_step = nice_step(ounce * STEP_PCT, OZ_STEP_CANDIDATES)
    usd_step = nice_step(dollar * STEP_PCT, USD_STEP_CANDIDATES)
    oz_c = round(ounce / oz_step) * oz_step
    usd_c = round(dollar / usd_step) * usd_step
    oz_vals = [oz_c + k * oz_step for k in range(-HALF_STEPS, HALF_STEPS + 1)]
    usd_vals = [usd_c + k * usd_step for k in range(-HALF_STEPS, HALF_STEPS + 1)]
    return oz_vals, usd_vals


def build_grid(oz_vals, usd_vals, grams_pure, premium):
    return np.array([[o / OZ_GRAMS * grams_pure * u * premium for o in oz_vals] for u in usd_vals])


# ------------------------------------------------------------
# CHART
# ------------------------------------------------------------

BG = "#0A0E17"
PANEL = "#0F1626"
GRID = "#1E293B"
TXT = "#F1F5F9"
MUTED = "#94A3B8"
GREEN = (0.09, 0.64, 0.29)
RED = (0.86, 0.15, 0.15)


def blend(pct, span=0.15):
    base = np.array([0.06, 0.09, 0.15])
    tgt = np.array(GREEN if pct >= 0 else RED)
    a = min(abs(pct) / span, 1.0) * 0.78
    return tuple(base * (1 - a) + tgt * a)


def pct_color(p):
    if abs(p) < 0.05:
        return MUTED
    return "#86EFAC" if p > 0 else "#FCA5A5"


def make_table_image(path, title, oz_vals, usd_vals, grid, market, ounce, dollar, theo, premium):
    plt.rcParams["font.family"] = "DejaVu Sans"
    W, H = 15.0, 10.0
    fig = plt.figure(figsize=(W, H), dpi=170, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")

    now = datetime.now(TEHRAN).strftime("%Y-%m-%d")
    ax.text(0.5, 9.55, "SAINVEST_", color="#F59E0B", fontsize=15, fontweight="bold", va="center")
    ax.text(0.5, 9.05, title, color=TXT, fontsize=21, fontweight="bold", va="center")
    ax.text(W - 0.5, 9.55, f"{now}  ·  Sensitivity: Gold Ounce × USD/Toman", color=MUTED,
            fontsize=11, ha="right", va="center")

    # stat strip
    stats = [
        ("OUNCE", f"${ounce:,.0f}", "#FDE68A"),
        ("DOLLAR", f"{dollar:,.0f}", "#7DD3FC"),
        ("MARKET", f"{market:,.0f}", "#FFFFFF"),
        ("THEORY", f"{theo:,.0f}", "#C4B5FD"),
        ("PREMIUM", f"{(premium - 1) * 100:+.1f}%", "#FCA5A5" if premium > 1 else "#86EFAC"),
    ]
    sx0, sx1 = 0.5, W - 0.5
    sw = (sx1 - sx0) / len(stats)
    for i, (k, v, c) in enumerate(stats):
        x = sx0 + i * sw
        ax.add_patch(Rectangle((x + 0.05, 8.15), sw - 0.1, 0.62, fc=PANEL, ec=GRID, lw=1.0))
        ax.text(x + 0.22, 8.46, k, color=MUTED, fontsize=10.5, va="center")
        ax.text(x + sw - 0.22, 8.46, v, color=c, fontsize=14, fontweight="bold", va="center", ha="right")

    # table geometry
    n = len(oz_vals)
    tx0, tx1 = 1.2, W - 0.5
    label_w = 1.9
    cw = (tx1 - tx0 - label_w) / n
    ch = 0.80
    top = 7.0
    hdr_h = 0.66

    ax.text(tx0 + label_w + cw * n / 2, 7.88, "GOLD OUNCE (USD)", color=MUTED, fontsize=11,
            ha="center", va="center", fontweight="bold")
    ax.text(0.62, top - ch * n / 2, "DOLLAR (TOMAN)", color=MUTED, fontsize=11, rotation=90,
            ha="center", va="center", fontweight="bold")

    # column headers
    for j, o in enumerate(oz_vals):
        x = tx0 + label_w + j * cw
        p = o / ounce - 1
        ax.add_patch(Rectangle((x + 0.03, top + 0.04), cw - 0.06, hdr_h - 0.04, fc="#16233B", ec=GRID, lw=1.0))
        ax.text(x + cw / 2, top + 0.42, f"${o:,.0f}", color="#FDE68A", fontsize=14, fontweight="bold",
                ha="center", va="center")
        ax.text(x + cw / 2, top + 0.18, f"{p * 100:+.1f}%", color=pct_color(p), fontsize=10.5,
                ha="center", va="center")

    # nearest cell to the current prices
    ci = int(np.argmin([abs(o - ounce) for o in oz_vals]))
    ri = int(np.argmin([abs(u - dollar) for u in usd_vals]))

    for i, u in enumerate(usd_vals):
        y = top - (i + 1) * ch
        p = u / dollar - 1
        ax.add_patch(Rectangle((tx0 + 0.03, y + 0.03), label_w - 0.06, ch - 0.06, fc="#16233B", ec=GRID, lw=1.0))
        ax.text(tx0 + label_w / 2, y + ch * 0.62, f"{u:,.0f}", color="#7DD3FC", fontsize=14,
                fontweight="bold", ha="center", va="center")
        ax.text(tx0 + label_w / 2, y + ch * 0.28, f"{p * 100:+.1f}%", color=pct_color(p), fontsize=10.5,
                ha="center", va="center")
        for j in range(n):
            x = tx0 + label_w + j * cw
            v = grid[i, j]
            pc = v / market - 1
            ax.add_patch(Rectangle((x + 0.03, y + 0.03), cw - 0.06, ch - 0.06, fc=blend(pc), ec=GRID, lw=0.8))
            ax.text(x + cw / 2, y + ch * 0.62, f"{v:,.0f}", color="#FFFFFF", fontsize=14,
                    fontweight="bold", ha="center", va="center")
            ax.text(x + cw / 2, y + ch * 0.27, f"{pc * 100:+.1f}%", color=pct_color(pc), fontsize=10.5,
                    ha="center", va="center")

    # highlight the cell closest to today's prices
    hx = tx0 + label_w + ci * cw
    hy = top - (ri + 1) * ch
    ax.add_patch(Rectangle((hx + 0.03, hy + 0.03), cw - 0.06, ch - 0.06, fc="none", ec="#FFFFFF", lw=2.6, zorder=5))

    ax.text(tx0, 1.05, "Cell = (Ounce ÷ 31.1035 × gold content × Dollar) × current premium   ·   "
                        "% = change vs current market price   ·   White frame = nearest to today",
            color=MUTED, fontsize=10, va="center")

    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path


# ------------------------------------------------------------
# TELEGRAM
# ------------------------------------------------------------

def send_photo(path, caption):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


def run_tables(ounce, dollar, g18, coin):
    oz_vals, usd_vals = build_axes(ounce, dollar)
    now = datetime.now(TEHRAN).strftime("%Y-%m-%d")
    jobs = [
        ("gold18_sensitivity.png", "Gold 18K (per gram) — Sensitivity Table", PURITY_18K, g18,
         "🥇 <b>جدول حساسیت طلای ۱۸ عیار</b>"),
        ("emami_sensitivity.png", "Emami Coin — Sensitivity Table", EMAMI_GOLD_G, coin,
         "🪙 <b>جدول حساسیت سکه امامی</b>"),
    ]
    for path, title, grams, market, cap in jobs:
        theo = ounce / OZ_GRAMS * grams * dollar
        premium = market / theo
        grid = build_grid(oz_vals, usd_vals, grams, premium)
        make_table_image(path, title, oz_vals, usd_vals, grid, market, ounce, dollar, theo, premium)
        send_photo(path, f"{cap}\n📅 {now}")


def main():
    ounce = fetch_ounce()
    dollar, g18, coin = fetch_iran_prices()
    dollar, g18, coin = normalize_units(dollar, g18, coin, ounce)
    print(f"ounce={ounce:.1f} dollar={dollar:,.0f} g18={g18:,.0f} coin={coin:,.0f}")
    run_tables(ounce, dollar, g18, coin)
    print("Sent.")


if __name__ == "__main__":
    main()
