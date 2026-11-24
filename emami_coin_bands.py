import os
import warnings
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
import requests
import algotik_tse as att

warnings.filterwarnings("ignore")

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]
NAVASAN_API_KEY = os.environ.get("NAVASAN_API_KEY")  # optional fallback

TEHRAN = ZoneInfo("Asia/Tehran")
LOOKBACK_DAYS = 3000
CEIL_MULT = 1.5
FORECAST_DAYS = 90
IMG = "emami_coin_bands.png"


# ---------------------------------------------------------------- data
def fetch_algotik():
    # asset name differs between algotik_tse versions -> try candidates
    candidates = ["seke", "sekee", "sekeh", "sekke", "sekkeh", "sekeh-emami", "seke-emami"]
    try:
        assets = att.list_tgju_assets()
        print("TGJU assets matching 'sek':")
        txt = assets.to_string() if hasattr(assets, "to_string") else str(assets)
        for line in txt.splitlines():
            if "sek" in line.lower() or "سکه" in line:
                print("  ", line)
    except Exception as e:
        print(f"list_tgju_assets failed: {e}")

    last_err = None
    for name in candidates:
        try:
            df = att.get_currency(
                name=name,
                limit=LOOKBACK_DAYS,
                date_format="gregorian",
                ascending=True,
                progress=False,
            ).copy()
            s = pd.to_numeric(df["Close"], errors="coerce").dropna()
            if len(s) < 300:
                continue
            s.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            print(f"algotik asset used: {name} ({len(s)} rows, last={s.iloc[-1]:,.0f})")
            return s[~s.index.duplicated(keep="last")]
        except Exception as e:
            last_err = e
    raise RuntimeError(f"no valid TGJU asset name worked: {last_err}")


def fetch_navasan():
    from datetime import timedelta
    end = int(datetime.utcnow().timestamp())
    start = int((datetime.utcnow() - timedelta(days=LOOKBACK_DAYS)).timestamp())
    r = requests.get(
        "http://api.navasan.tech/ohlcSearch/",
        params={"api_key": NAVASAN_API_KEY, "item": "sekkeh", "start": start, "end": end},
        timeout=30,
    )
    r.raise_for_status()
    data = r.json()
    recs = list(data.values()) if isinstance(data, dict) else data
    df = pd.DataFrame(recs)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["date"] = pd.to_datetime(pd.to_numeric(df["timestamp"]), unit="s").dt.normalize()
    df = df.dropna(subset=["close"]).sort_values("date").drop_duplicates("date", keep="last")
    return df.set_index("date")["close"]


def fetch_tgju(slug="sekee"):
    """Direct TGJU history (سکه امامی). Values are Rial -> converted to Toman."""
    import re
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
        "Referer": f"https://www.tgju.org/profile/{slug}",
    }
    url = f"https://api.tgju.org/v1/market/indicator/summary-table-data/{slug}"
    rows, start, page = [], 0, 1000
    while len(rows) < LOOKBACK_DAYS:
        r = requests.get(url, headers=headers, timeout=12,
                         params={"lang": "fa", "order_dir": "desc", "draw": 1,
                                 "start": start, "length": page})
        r.raise_for_status()
        chunk = r.json().get("data", [])
        if not chunk:
            break
        rows += chunk
        start += page
        if len(chunk) < page:
            break

    def num(x):
        x = re.sub(r"<[^>]+>", "", str(x)).replace(",", "").strip()
        try:
            return float(x)
        except ValueError:
            return np.nan

    out = {}
    for row in rows:
        # row: [open, low, high, close, change, change%, gregorian date, jalali date]
        date = next((pd.to_datetime(re.sub(r"<[^>]+>", "", str(c)).strip(), errors="coerce")
                     for c in row if re.match(r"^\s*20\d{2}[/-]\d{2}[/-]\d{2}", re.sub(r"<[^>]+>", "", str(c)))),
                    pd.NaT)
        close = num(row[3])
        if pd.notna(date) and pd.notna(close) and close > 0:
            out[date.normalize()] = close / 10.0  # Rial -> Toman
    s = pd.Series(out).sort_index()
    print(f"TGJU rows: {len(s)} ({s.index.min().date()} -> {s.index.max().date()})")
    return s


def get_price():
    try:
        s = fetch_tgju()
        if len(s) >= 300:
            return s
        print("TGJU history too short, trying fallbacks")
    except Exception as e:
        print(f"TGJU direct failed: {e}")
    try:
        s = fetch_algotik()
        if len(s) >= 300:
            return s
        print("algotik history too short, trying Navasan")
    except Exception as e:
        print(f"algotik failed: {e}")
    if not NAVASAN_API_KEY:
        raise RuntimeError("no data source available")
    return fetch_navasan()


# ---------------------------------------------------------------- model
def build(price):
    df = pd.DataFrame({"price": price})
    df["ma30"] = df["price"].rolling(30).mean()
    df["ma70"] = df["price"].rolling(70).mean()
    df["floor"] = df["price"].rolling(250).mean()          # MA250 = floor
    df["ceiling"] = df["floor"] * CEIL_MULT                # MA250 x4 = ceiling

    valid = df["ceiling"].dropna()
    t = (valid.index - valid.index[0]).days.values.astype(float)
    b, a = np.polyfit(t, np.log(valid.values), 1)          # ln(y) = a + b*t
    resid = np.log(valid.values) - (a + b * t)
    r2 = 1 - resid.var() / np.log(valid.values).var()

    t_all = (df.index - valid.index[0]).days.values.astype(float)
    df["exp_reg"] = np.exp(a + b * t_all)
    df.loc[df.index < valid.index[0], "exp_reg"] = np.nan

    fut_idx = pd.date_range(df.index[-1] + pd.Timedelta(days=1), periods=FORECAST_DAYS)
    t_f = (fut_idx - valid.index[0]).days.values.astype(float)
    fut = pd.Series(np.exp(a + b * t_f), index=fut_idx)

    return df, fut, {
        "b": b, "r2": r2,
        "annual": np.exp(b * 365) - 1,
        "doubling": np.log(2) / b if b > 0 else np.nan,
    }


# ---------------------------------------------------------------- chart
def fmt(x, _=None):
    return f"{x / 1e6:,.1f}M" if x >= 1e6 else f"{x:,.0f}"


def make_chart(df, fut, m):
    last = df.iloc[-1]
    plot_df = df.dropna(subset=["floor"])
    if len(plot_df) > 900:
        plot_df = plot_df.tail(900)

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(15, 10), dpi=150,
        gridspec_kw={"height_ratios": [3.2, 1]}, sharex=True,
    )
    ax.plot(plot_df.index, plot_df["price"], color="#222", lw=1.4, label="Emami Coin")
    ax.plot(plot_df.index, plot_df["ma30"], color="#1f77b4", lw=1.2, label="MA30")
    ax.plot(plot_df.index, plot_df["ma70"], color="#ff7f0e", lw=1.2, label="MA70")
    ax.plot(plot_df.index, plot_df["floor"], color="#2ca02c", lw=2.2, label="MA250 (Floor)")
    ax.plot(plot_df.index, plot_df["ceiling"], color="#d62728", lw=2.2, label="MA250 x4 (Ceiling)")
    ax.fill_between(plot_df.index, plot_df["floor"], plot_df["ceiling"], color="#999", alpha=0.07)
    ax.plot(plot_df.index, plot_df["exp_reg"], color="#9467bd", lw=2, ls="--",
            label=f"Exp. Regression of Ceiling (R²={m['r2']:.3f})")
    ax.plot(fut.index, fut.values, color="#9467bd", lw=2, ls=":", label=f"Projection +{FORECAST_DAYS}d")

    xr = fut.index[-1] + pd.Timedelta(days=4)
    for val, col in [(last["price"], "#222"), (last["ma30"], "#1f77b4"), (last["ma70"], "#ff7f0e"),
                     (last["floor"], "#2ca02c"), (last["ceiling"], "#d62728"), (fut.iloc[-1], "#9467bd")]:
        ax.annotate(fmt(val), (xr, val), color=col, fontsize=9, fontweight="bold", va="center")

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt))
    ax.yaxis.set_minor_formatter(mticker.FuncFormatter(fmt))
    ax.tick_params(axis="y", which="minor", labelsize=7)
    ax.set_xlim(plot_df.index[0], fut.index[-1] + pd.Timedelta(days=45))
    ax.grid(alpha=0.3, which="both")
    ax.legend(loc="upper left", fontsize=9)
    ax.set_title(
        f"SAINVEST_ | Emami Coin - Floor / Ceiling Bands  |  {last.name.date()}  |  "
        f"Price {last['price']:,.0f} (Toman)",
        fontsize=13, fontweight="bold",
    )

    pos = (plot_df["price"] - plot_df["floor"]) / (plot_df["ceiling"] - plot_df["floor"]) * 100
    ax2.plot(plot_df.index, pos, color="#333", lw=1.2)
    ax2.axhline(0, color="#2ca02c", lw=1.5)
    ax2.axhline(100, color="#d62728", lw=1.5)
    ax2.axhline(50, color="#888", lw=1, ls="--")
    ax2.fill_between(plot_df.index, 0, pos, where=pos < 0, color="#2ca02c", alpha=0.3)
    ax2.fill_between(plot_df.index, 100, pos, where=pos > 100, color="#d62728", alpha=0.3)
    ax2.set_ylabel("Position in band (%)")
    ax2.grid(alpha=0.3)
    ax2.annotate(f"{pos.iloc[-1]:.1f}%", (plot_df.index[-1], pos.iloc[-1]),
                 xytext=(6, 0), textcoords="offset points", fontsize=10, fontweight="bold")

    fig.tight_layout()
    fig.savefig(IMG, facecolor="white")
    plt.close(fig)
    return float(pos.iloc[-1])


# ---------------------------------------------------------------- telegram
def send(caption):
    with open(IMG, "rb") as f:
        r = requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
            data={"chat_id": CHAT_ID, "caption": caption[:1024]},
            files={"photo": f},
            timeout=60,
        )
    if r.status_code != 200:
        print(r.text)
    r.raise_for_status()


def main():
    price = get_price()
    df, fut, m = build(price)
    if df["floor"].dropna().empty:
        raise RuntimeError("حداقل ۲۵۰ روز داده لازم است")
    pos = make_chart(df, fut, m)
    last = df.iloc[-1]

    caption = (
        f"🪙 سکه امامی | {datetime.now(TEHRAN):%Y-%m-%d}\n"
        f"قیمت: {last['price']:,.0f}\n"
        f"MA30: {last['ma30']:,.0f} | MA70: {last['ma70']:,.0f}\n"
        f"🟢 کف (MA250): {last['floor']:,.0f}\n"
        f"🔴 سقف (MA250×4): {last['ceiling']:,.0f}\n"
        f"📍 موقعیت در بازه کف–سقف: {pos:.0f}٪\n"
        f"📈 رشد سالانه رگرسیون سقف: {m['annual'] * 100:.0f}٪"
    )
    send(caption)
    print(caption)


if __name__ == "__main__":
    main()
