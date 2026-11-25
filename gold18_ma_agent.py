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
SMI_IMAGE_PATH = "gold18_smi_chart.png"
SMI_SHORT, SMI_LONG, SMI_SIG = 105, 175, 42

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

BG = "#0A0E17"
PANEL = "#0F1626"
GRID = "#1E293B"
TXT = "#F1F5F9"
MUTED = "#94A3B8"

SERIES = [
    # key, label, color, lw, ls, zorder
    ("MA370x1.6", "370×1.6", "#EF4444", 1.6, (0, (5, 3)), 3),
    ("MA370x1.3", "370×1.3", "#FB923C", 1.5, (0, (5, 3)), 3),
    ("MA370x1.1", "370×1.1", "#FACC15", 1.4, (0, (5, 3)), 3),
    ("MA370", "MA 370", "#A78BFA", 2.8, "-", 5),
    ("MA240", "MA 240 (Arb.)", "#F97316", 2.8, "-", 5),
    ("MA160", "MA 160", "#22D3EE", 1.8, "-", 4),
    ("MA85", "MA 85", "#34D399", 1.4, "-", 4),
    ("MA65", "MA 65", "#60A5FA", 1.2, "-", 4),
]


def fmt_num(x, _=None):
    if x >= 1e9:
        return f"{x / 1e9:.2f}B"
    if x >= 1e6:
        return f"{x / 1e6:.1f}M"
    if x >= 1e3:
        return f"{x / 1e3:.0f}K"
    return f"{x:.0f}"


def spread_labels(items, log_gap):
    """items: list of (key, y). Returns dict key->adjusted y with min gap in log space."""
    items = sorted(items, key=lambda t: t[1])
    pos = [np.log(y) for _, y in items]
    adj = pos[:]
    for _ in range(200):
        moved = False
        for i in range(1, len(adj)):
            if adj[i] - adj[i - 1] < log_gap:
                push = (log_gap - (adj[i] - adj[i - 1])) / 2
                adj[i] += push
                adj[i - 1] -= push
                moved = True
        if not moved:
            break
    return {k: float(np.exp(v)) for (k, _), v in zip(items, adj)}


def make_chart(df, reg240, reg1600):
    plt.rcParams["font.family"] = "DejaVu Sans"
    start = df["MA370"].first_valid_index() or df.index[0]
    d = df.loc[start:].copy()
    last_date = d.index[-1]
    span = (last_date - d.index[0]).days
    x_end = last_date + pd.Timedelta(days=int(span * 0.25))

    fit240, r2_240, ann240 = reg240
    fit16, r2_16, ann16 = reg1600
    f240 = fit240.loc[fit240.index >= start]
    f16 = fit16.loc[fit16.index >= start]

    fig = plt.figure(figsize=(16, 10.5), dpi=170, facecolor=BG)
    gs = fig.add_gridspec(2, 1, height_ratios=[3.6, 1], hspace=0.07,
                          left=0.06, right=0.995, top=0.862, bottom=0.07)
    ax = fig.add_subplot(gs[0])
    axr = fig.add_subplot(gs[1], sharex=ax)

    for a in (ax, axr):
        a.set_facecolor(PANEL)
        for sp in a.spines.values():
            sp.set_color(GRID)
        a.grid(True, color=GRID, lw=0.7, alpha=0.8)
        a.tick_params(colors=MUTED, labelsize=11)

    # ---------------- main panel ----------------
    ax.fill_between(d.index, d["MA370x1.1"], d["MA370x1.3"], color="#FACC15", alpha=0.06, lw=0, zorder=1)
    ax.fill_between(d.index, d["MA370x1.3"], d["MA370x1.6"], color="#FB923C", alpha=0.09, lw=0, zorder=1)

    for key, label, color, lw, ls, z in SERIES:
        ax.plot(d.index, d[key], color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="round")

    ax.plot(f240.index, f240.values, color="#FDE68A", lw=2.0, ls=(0, (1, 2.2)), zorder=6)
    ax.plot(f16.index, f16.values, color="#FDA4AF", lw=2.0, ls=(0, (1, 2.2)), zorder=6)
    ax.plot(d.index, d["price"], color="#FFFFFF", lw=2.4, zorder=8)

    ax.set_yscale("log")
    ymin = min(d["price"].min(), d["MA65"].min(), d["MA370"].min()) * 0.93
    ymax = max(d["price"].max(), d["MA370x1.6"].max(), f16.max()) * 1.07
    ax.set_ylim(ymin, ymax)
    ax.set_xlim(d.index[0], x_end)
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 1.5, 2, 3, 4, 5, 7), numticks=30))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_num))
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.yaxis.tick_left()
    plt.setp(ax.get_xticklabels(), visible=False)

    # direct right-edge labels (no legend)
    labels = []
    for key, label, color, *_ in SERIES:
        labels.append((key, float(d[key].iloc[-1])))
    labels.append(("PRICE", float(d["price"].iloc[-1])))
    labels.append(("REG240", float(f240.iloc[-1])))
    labels.append(("REG16", float(f16.iloc[-1])))
    log_gap = (np.log(ymax) - np.log(ymin)) * 0.036
    adj = spread_labels(labels, log_gap)

    meta = {k: (lab, col) for k, lab, col, *_ in SERIES}
    meta["PRICE"] = ("Gold 18K", "#FFFFFF")
    meta["REG240"] = (f"Reg 240 · R² {r2_240:.2f}", "#FDE68A")
    meta["REG16"] = (f"Reg 370×1.6 · R² {r2_16:.2f}", "#FDA4AF")
    label_x = last_date + pd.Timedelta(days=int(span * 0.012))
    for key, y in labels:
        lab, col = meta[key]
        txt = f"{lab}  {fmt_num(y)}"
        is_price = key == "PRICE"
        ax.annotate(
            txt, xy=(last_date, y), xytext=(label_x, adj[key]), textcoords="data",
            color="#0A0E17" if is_price else col, fontsize=11.5 if is_price else 10.5,
            fontweight="bold", va="center", ha="left", annotation_clip=False, zorder=10,
            bbox=dict(boxstyle="round,pad=0.28", fc=col if is_price else BG, ec=col, lw=1.0),
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.8, shrinkA=0, shrinkB=0),
        )

    # ---------------- ratio panel ----------------
    ratio = d["price"] / d["MA370"]
    axr.axhspan(1.6, max(ratio.max() * 1.05, 1.7), color="#EF4444", alpha=0.10, lw=0)
    axr.axhspan(1.3, 1.6, color="#FB923C", alpha=0.09, lw=0)
    axr.axhspan(1.1, 1.3, color="#FACC15", alpha=0.06, lw=0)
    for lvl, col in [(1.0, "#A78BFA"), (1.1, "#FACC15"), (1.3, "#FB923C"), (1.6, "#EF4444")]:
        axr.hlines(lvl, d.index[0], last_date, color=col, lw=1.2, ls=(0, (5, 3)) if lvl != 1.0 else "-", alpha=0.9)
        axr.text(label_x, lvl, f"×{lvl:g}", color=col, fontsize=10.5, fontweight="bold",
                 va="center", ha="left", clip_on=False,
                 bbox=dict(boxstyle="round,pad=0.2", fc=PANEL, ec=col, lw=0.8))
    axr.plot(ratio.index, ratio.values, color="#FFFFFF", lw=1.9)
    cur = float(ratio.iloc[-1])
    axr.annotate(f"{cur:.2f}×", xy=(last_date, cur), xytext=(label_x + pd.Timedelta(days=int(span * 0.05)), cur),
                 textcoords="data", color="#0A0E17", fontsize=11, fontweight="bold", va="center",
                 annotation_clip=False, bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec="none"))
    axr.set_ylim(min(ratio.min() * 0.97, 0.95), max(ratio.max() * 1.06, 1.7))
    axr.set_ylabel("Price / MA370", color=MUTED, fontsize=11)
    axr.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=10))
    axr.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    # ---------------- header ----------------
    now = datetime.now(TEHRAN).strftime("%Y-%m-%d")
    fig.text(0.06, 0.975, "SAINVEST_", color="#F59E0B", fontsize=15, fontweight="bold", ha="left")
    fig.text(0.06, 0.937, "Gold 18K  ·  Moving Averages, Upper Bands & Exponential Regression",
             color=TXT, fontsize=19, fontweight="bold", ha="left")
    fig.text(0.995, 0.975, f"{now}  ·  TGJU  ·  log scale", color=MUTED, fontsize=11, ha="right")

    # key stats strip
    p = float(d["price"].iloc[-1])
    stats = [
        ("PRICE", fmt_num(p), "#FFFFFF"),
        ("vs MA240", f"{(p / d['MA240'].iloc[-1] - 1) * 100:+.1f}%", "#F97316"),
        ("vs MA370", f"{(p / d['MA370'].iloc[-1] - 1) * 100:+.1f}%", "#A78BFA"),
        ("to ×1.6 band", f"{(d['MA370x1.6'].iloc[-1] / p - 1) * 100:+.1f}%", "#EF4444"),
        ("Reg240 growth", f"{ann240 * 100:+.0f}%/yr", "#FDE68A"),
        ("Reg×1.6 growth", f"{ann16 * 100:+.0f}%/yr", "#FDA4AF"),
    ]
    n = len(stats)
    x0, x1 = 0.06, 0.995
    w = (x1 - x0) / n
    for i, (k, v, c) in enumerate(stats):
        cx = x0 + w * i
        fig.patches.append(plt.Rectangle((cx + 0.004, 0.870), w - 0.008, 0.026, transform=fig.transFigure,
                                         fc=PANEL, ec=GRID, lw=1.0))
        fig.text(cx + 0.012, 0.891, k, color=MUTED, fontsize=10.5, va="center", ha="left")
        fig.text(cx + w - 0.012, 0.891, v, color=c, fontsize=12.5, fontweight="bold", va="center", ha="right")

    fig.savefig(IMAGE_PATH, facecolor=BG)
    plt.close(fig)
    return IMAGE_PATH


# ------------------------------------------------------------
# SMI ERGODIC INDICATOR
# ------------------------------------------------------------

def compute_smi(price, short_len=SMI_SHORT, long_len=SMI_LONG, sig_len=SMI_SIG):
    """TradingView 'SMI Ergodic Indicator': TSI (double-smoothed momentum), signal EMA, oscillator."""
    ema = lambda x, n: x.ewm(span=n, adjust=False).mean()
    chg = price.diff()
    num = ema(ema(chg, long_len), short_len)
    den = ema(ema(chg.abs(), long_len), short_len)
    erg = 100 * num / den
    sig = ema(erg, sig_len)
    osc = erg - sig
    return pd.DataFrame({"price": price, "erg": erg, "sig": sig, "osc": osc})


def make_smi_chart(price, smi):
    plt.rcParams["font.family"] = "DejaVu Sans"
    d = smi.iloc[max(long_warm := SMI_LONG + SMI_SHORT, 0):].dropna()
    if d.empty:
        d = smi.dropna()
    last_date = d.index[-1]
    span = max((last_date - d.index[0]).days, 1)
    x_end = last_date + pd.Timedelta(days=int(span * 0.17))

    fig = plt.figure(figsize=(16, 10.5), dpi=170, facecolor=BG)
    gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 1.6, 1.0], hspace=0.07,
                          left=0.06, right=0.995, top=0.862, bottom=0.07)
    axp = fig.add_subplot(gs[0])
    axe = fig.add_subplot(gs[1], sharex=axp)
    axo = fig.add_subplot(gs[2], sharex=axp)
    for a in (axp, axe, axo):
        a.set_facecolor(PANEL)
        for sp in a.spines.values():
            sp.set_color(GRID)
        a.grid(True, color=GRID, lw=0.7, alpha=0.8)
        a.tick_params(colors=MUTED, labelsize=11)
    plt.setp(axp.get_xticklabels(), visible=False)
    plt.setp(axe.get_xticklabels(), visible=False)

    # price panel
    axp.plot(d.index, d["price"], color="#FFFFFF", lw=2.0)
    axp.set_yscale("log")
    axp.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 1.5, 2, 3, 4, 5, 7), numticks=30))
    axp.yaxis.set_major_formatter(FuncFormatter(fmt_num))
    axp.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    # shade bullish / bearish regimes (erg above/below signal)
    bull = (d["erg"] > d["sig"]).values
    axp.fill_between(d.index, 0, 1, where=bull, transform=axp.get_xaxis_transform(), color="#22C55E", alpha=0.07, lw=0)
    axp.fill_between(d.index, 0, 1, where=~bull, transform=axp.get_xaxis_transform(), color="#EF4444", alpha=0.07, lw=0)
    axp.set_xlim(d.index[0], x_end)
    axp.annotate(f"Gold 18K  {fmt_num(float(d['price'].iloc[-1]))}", xy=(last_date, float(d["price"].iloc[-1])),
                 xytext=(last_date + pd.Timedelta(days=int(span * 0.008)), float(d["price"].iloc[-1])),
                 textcoords="data", color="#0A0E17", fontsize=11, fontweight="bold", va="center", ha="left",
                 annotation_clip=False, bbox=dict(boxstyle="round,pad=0.28", fc="#FFFFFF", ec="none"))

    # SMI panel
    axe.axhline(0, color="#475569", lw=1.2)
    axe.plot(d.index, d["erg"], color="#38BDF8", lw=2.2)
    axe.plot(d.index, d["sig"], color="#F97316", lw=2.0)
    axe.fill_between(d.index, d["erg"], d["sig"], where=bull, color="#22C55E", alpha=0.12, lw=0)
    axe.fill_between(d.index, d["erg"], d["sig"], where=~bull, color="#EF4444", alpha=0.12, lw=0)
    axe.set_ylabel("SMI Ergodic", color=MUTED, fontsize=11)
    yr = float(max(d["erg"].max(), d["sig"].max()) - min(d["erg"].min(), d["sig"].min()))
    gap = yr * 0.09
    ev, sv = float(d["erg"].iloc[-1]), float(d["sig"].iloc[-1])
    ly = {"erg": ev, "sig": sv}
    if abs(ev - sv) < gap:
        mid = (ev + sv) / 2
        up, dn = ("erg", "sig") if ev >= sv else ("sig", "erg")
        ly[up], ly[dn] = mid + gap / 2, mid - gap / 2
    for key, col, txt in [("erg", "#38BDF8", "ERG"), ("sig", "#F97316", "SIG")]:
        v = float(d[key].iloc[-1])
        axe.annotate(f"{txt} {v:+.1f}", xy=(last_date, v),
                     xytext=(last_date + pd.Timedelta(days=int(span * 0.008)), ly[key]), textcoords="data",
                     color=col, fontsize=10.5, fontweight="bold", va="center", ha="left",
                     annotation_clip=False, bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec=col, lw=1.0),
                     arrowprops=dict(arrowstyle="-", color=col, lw=0.8, shrinkA=0, shrinkB=0))

    # oscillator histogram
    pos = d["osc"] >= 0
    axo.bar(d.index[pos], d["osc"][pos], width=1.0, color="#22C55E", alpha=0.85, lw=0)
    axo.bar(d.index[~pos], d["osc"][~pos], width=1.0, color="#EF4444", alpha=0.85, lw=0)
    axo.axhline(0, color="#475569", lw=1.2)
    axo.set_ylabel("Oscillator", color=MUTED, fontsize=11)
    ov = float(d["osc"].iloc[-1])
    axo.annotate(f"OSC {ov:+.1f}", xy=(last_date, ov),
                 xytext=(last_date + pd.Timedelta(days=int(span * 0.008)), ov), textcoords="data",
                 color="#22C55E" if ov >= 0 else "#EF4444", fontsize=10.5, fontweight="bold",
                 va="center", ha="left", annotation_clip=False,
                 bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec="#22C55E" if ov >= 0 else "#EF4444", lw=1.0))
    axo.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=10))
    axo.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    now = datetime.now(TEHRAN).strftime("%Y-%m-%d")
    fig.text(0.06, 0.975, "SAINVEST_", color="#F59E0B", fontsize=15, fontweight="bold", ha="left")
    fig.text(0.06, 0.937, "Gold 18K  ·  SMI Ergodic Indicator", color=TXT, fontsize=19, fontweight="bold", ha="left")
    fig.text(0.995, 0.975, f"{now}  ·  TGJU  ·  Short {SMI_SHORT} / Long {SMI_LONG} / Signal {SMI_SIG}",
             color=MUTED, fontsize=11, ha="right")

    state = "BULLISH" if d["erg"].iloc[-1] > d["sig"].iloc[-1] else "BEARISH"
    scol = "#22C55E" if state == "BULLISH" else "#EF4444"
    cross = np.sign(d["erg"] - d["sig"])
    last_cross = cross[cross != cross.shift(1)].index[-1]
    stats = [
        ("PRICE", fmt_num(float(d["price"].iloc[-1])), "#FFFFFF"),
        ("ERG", f"{d['erg'].iloc[-1]:+.1f}", "#38BDF8"),
        ("SIGNAL", f"{d['sig'].iloc[-1]:+.1f}", "#F97316"),
        ("OSC", f"{ov:+.1f}", "#22C55E" if ov >= 0 else "#EF4444"),
        ("STATE", state, scol),
        ("LAST CROSS", last_cross.strftime("%Y-%m-%d"), MUTED),
    ]
    n = len(stats); x0, x1 = 0.06, 0.995; w = (x1 - x0) / n
    for i, (k, v, c) in enumerate(stats):
        cx = x0 + w * i
        fig.patches.append(plt.Rectangle((cx + 0.004, 0.870), w - 0.008, 0.026, transform=fig.transFigure,
                                         fc=PANEL, ec=GRID, lw=1.0))
        fig.text(cx + 0.012, 0.883, k, color=MUTED, fontsize=10.5, va="center", ha="left")
        fig.text(cx + w - 0.012, 0.883, v, color=c, fontsize=12.5, fontweight="bold", va="center", ha="right")

    fig.savefig(SMI_IMAGE_PATH, facecolor=BG)
    plt.close(fig)
    return SMI_IMAGE_PATH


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

    smi = compute_smi(df["price"])
    smi_path = make_smi_chart(df["price"], smi)
    smi_caption = (
        f"🥇 <b>طلای ۱۸ عیار | SMI Ergodic</b>\n"
        f"📅 {now}  |  {SMI_SHORT}/{SMI_LONG}/{SMI_SIG}"
    )
    send_photo(smi_path, smi_caption)
    print("Sent.")


if __name__ == "__main__":
    main()
