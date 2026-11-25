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
import matplotlib.dates as mdates
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

TEHRAN = ZoneInfo("Asia/Tehran")
LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "3000"))
TGJU_SLUGS = ["geram18", "gold-18", "gold_18"]

MA_WINDOWS = [65, 85, 160, 240, 370]
UPPER_MULTIPLIERS = [1.1, 1.3, 1.6]
IMAGE_PATH = "gold18_ma_chart.png"

# ------------------------------------------------------------
# DATA
# ------------------------------------------------------------

def fetch_tgju():
    import algotik_tse as att
    last_err = None
    for slug in TGJU_SLUGS:
        try:
            df = att.get_currency(
                name=slug,
                limit=LOOKBACK_DAYS,
                date_format="gregorian",
                ascending=True,
                progress=False,
            ).copy()
            if df is None or df.empty:
                continue
            df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
            s = df["Close"].dropna()
            s.index = pd.to_datetime(s.index)
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if len(s) > 400:
                print(f"TGJU ok: {slug} ({len(s)} rows)")
                return s
        except Exception as e:
            last_err = e
            print(f"TGJU {slug} failed: {e}")
    raise RuntimeError(f"TGJU fetch failed: {last_err}")


def fetch_navasan():
    key = os.environ.get("NAVASAN_API_KEY")
    if not key:
        raise RuntimeError("NAVASAN_API_KEY not set")
    from datetime import timedelta
    end = int(datetime.utcnow().timestamp())
    start = int((datetime.utcnow() - timedelta(days=LOOKBACK_DAYS)).timestamp())
    r = requests.get(
        "http://api.navasan.tech/ohlcSearch/",
        params={"api_key": key, "item": "18ayar", "start": start, "end": end},
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    records = list(data.values()) if isinstance(data, dict) else data
    df = pd.DataFrame(records)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["close", "timestamp"])
    df["date"] = pd.to_datetime(df["timestamp"], unit="s").dt.normalize()
    s = df.sort_values("date").drop_duplicates("date", keep="last").set_index("date")["close"]
    return s.astype(float)


def get_price():
    try:
        return fetch_tgju()
    except Exception as e:
        print(f"Falling back to Navasan: {e}")
        return fetch_navasan()


# ------------------------------------------------------------
# ANALYSIS
# ------------------------------------------------------------

def compute(price):
    df = pd.DataFrame({"price": price})
    for w in MA_WINDOWS:
        df[f"MA{w}"] = df["price"].rolling(w).mean()
    for m in UPPER_MULTIPLIERS:
        df[f"MA370x{m}"] = df["MA370"] * m
    return df


def exp_regression(series):
    """ln(y) = a + b*t  (calendar days) -> fitted exponential curve."""
    s = series.dropna()
    t = (s.index - s.index[0]).days.values.astype(float)
    b, a = np.polyfit(t, np.log(s.values), 1)
    fitted = pd.Series(np.exp(a + b * t), index=s.index)
    ss_res = np.sum((np.log(s.values) - (a + b * t)) ** 2)
    ss_tot = np.sum((np.log(s.values) - np.log(s.values).mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
    annual = np.exp(b * 365) - 1
    return fitted, r2, annual


# ------------------------------------------------------------
# CHART
# ------------------------------------------------------------

BG = "#0B0F19"
PANEL = "#111827"
GRID = "#1F2937"
TXT = "#E5E7EB"
MUTED = "#9CA3AF"

STYLE = {
    "price": dict(color="#F9FAFB", lw=1.1, alpha=0.9),
    "MA65": dict(color="#38BDF8", lw=1.3),
    "MA85": dict(color="#34D399", lw=1.3),
    "MA160": dict(color="#FBBF24", lw=1.5),
    "MA240": dict(color="#F97316", lw=2.2),
    "MA370": dict(color="#A78BFA", lw=2.2),
    "MA370x1.1": dict(color="#FCA5A5", lw=1.2, ls="--"),
    "MA370x1.3": dict(color="#F87171", lw=1.3, ls="--"),
    "MA370x1.6": dict(color="#DC2626", lw=1.8, ls="--"),
}
LABELS = {
    "price": "Gold 18K",
    "MA65": "MA 65",
    "MA85": "MA 85",
    "MA160": "MA 160",
    "MA240": "MA 240 (Arbitrage)",
    "MA370": "MA 370",
    "MA370x1.1": "MA 370 × 1.1",
    "MA370x1.3": "MA 370 × 1.3",
    "MA370x1.6": "MA 370 × 1.6",
}


def fmt_num(x, _=None):
    if x >= 1e9:
        return f"{x / 1e9:.1f}B"
    if x >= 1e6:
        return f"{x / 1e6:.1f}M"
    if x >= 1e3:
        return f"{x / 1e3:.0f}K"
    return f"{x:.0f}"


def make_chart(df, reg240, reg1600):
    start = df["MA370"].first_valid_index() or df.index[0]
    d = df.loc[start:]

    fig, ax = plt.subplots(figsize=(16, 9), dpi=170, facecolor=BG)
    ax.set_facecolor(PANEL)

    for col in ["MA370x1.6", "MA370x1.3", "MA370x1.1", "MA370", "MA240", "MA160", "MA85", "MA65"]:
        ax.plot(d.index, d[col], label=LABELS[col], **STYLE[col])
    ax.plot(d.index, d["price"], label=LABELS["price"], zorder=6, **STYLE["price"])

    # fill between 1.3 and 1.6 (danger zone)
    ax.fill_between(d.index, d["MA370x1.3"], d["MA370x1.6"], color="#DC2626", alpha=0.07, zorder=1)

    (fit240, r2_240, ann240) = reg240
    (fit16, r2_16, ann16) = reg1600
    f240 = fit240.loc[fit240.index >= start]
    f16 = fit16.loc[fit16.index >= start]
    ax.plot(f240.index, f240.values, color="#FDBA74", lw=2.0, ls=(0, (6, 3)),
            label=f"Exp. Regression MA240  (R²={r2_240:.2f}, {ann240 * 100:+.0f}%/yr)", zorder=5)
    ax.plot(f16.index, f16.values, color="#FF4D6D", lw=2.0, ls=(0, (6, 3)),
            label=f"Exp. Regression MA370×1.6  (R²={r2_16:.2f}, {ann16 * 100:+.0f}%/yr)", zorder=5)

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_num))
    ax.yaxis.set_minor_formatter(FuncFormatter(fmt_num))
    ax.tick_params(axis="y", which="both", colors=MUTED, labelsize=10)
    ax.tick_params(axis="x", colors=MUTED, labelsize=10)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=12))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.grid(True, which="minor", color=GRID, lw=0.4, alpha=0.5)
    for sp in ax.spines.values():
        sp.set_color(GRID)

    # right-edge value tags
    last = d.iloc[-1]
    for col in ["MA370x1.6", "MA370x1.3", "MA370x1.1", "MA370", "MA240", "MA160", "MA85", "MA65"]:
        ax.annotate(fmt_num(last[col]), (d.index[-1], last[col]), xytext=(6, 0),
                    textcoords="offset points", color=STYLE[col]["color"], fontsize=8.5,
                    va="center", fontweight="bold")
    ax.annotate(fmt_num(last["price"]), (d.index[-1], last["price"]), xytext=(6, 0),
                textcoords="offset points", color="#FFFFFF", fontsize=9.5,
                va="center", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", fc="#374151", ec="none"))

    leg = ax.legend(loc="upper left", fontsize=9.5, frameon=True, facecolor=BG,
                    edgecolor=GRID, labelcolor=TXT, ncol=2)
    leg.get_frame().set_alpha(0.9)

    now = datetime.now(TEHRAN).strftime("%Y-%m-%d")
    fig.suptitle("SAINVEST_  |  Gold 18K — Moving Averages, Upper Bands & Exponential Regression",
                 color=TXT, fontsize=16, fontweight="bold", x=0.075, ha="left", y=0.965)
    ax.set_title(f"Log scale  •  Data: TGJU  •  {now}", color=MUTED, fontsize=10.5, loc="left", pad=10)

    fig.tight_layout(rect=[0, 0, 0.985, 0.95])
    fig.savefig(IMAGE_PATH, facecolor=BG)
    plt.close(fig)
    return IMAGE_PATH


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


def main():
    price = get_price()
    df = compute(price)
    reg240 = exp_regression(df["MA240"])
    reg1600 = exp_regression(df["MA370x1.6"])
    path = make_chart(df, reg240, reg1600)

    last = df.iloc[-1]
    now = datetime.now(TEHRAN).strftime("%Y-%m-%d")
    caption = (
        f"🥇 <b>طلای ۱۸ عیار | میانگین‌های متحرک و رگرسیون نمایی</b>\n"
        f"📅 {now}\n"
        f"💰 قیمت: <b>{last['price']:,.0f}</b>"
    )
    send_photo(path, caption)
    print("Sent.")


if __name__ == "__main__":
    main()
