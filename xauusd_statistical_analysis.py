"""
XAUUSD Statistical Deviation Agent (v2 - chart + short verdict)
----------------------------------------------------------------
Output: ONE chart image + a short Persian caption (no long text report).

Method (unchanged core, cleaner output):
  * Distance of price from 7 moving averages (SMA20/50/100/200, EMA20/50, WVMA20)
  * Z-score of each distance using EXPANDING stats shifted by 1 day (no lookahead)
  * Composite Z = average of the available Z-scores
  * Historical analogs: past days whose composite Z was similar to today's.
    Forward 1W / 1M / 3M outcomes are compared against the UNCONDITIONAL
    baseline (all days), so gold's natural upward drift is not mistaken for
    a signal. Sample size is reported as independent EPISODES (clusters of
    consecutive analog days), not raw day counts.

Chart panels:
  1. Price (last ~9 months) with SMA20/50/200
  2. Z-score of the distance from each moving average
  3. Win-rate in similar historical conditions vs baseline (1W/1M/3M)
"""

import os
import numpy as np
import pandas as pd
import yfinance as yf
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

TICKER = "GC=F"
HISTORY_PERIOD = "15y"
MIN_PERIODS_FOR_Z = 60
ANALOG_Z_TOLERANCE = 0.30
MIN_EPISODES = 8              # fewer independent episodes => "not enough evidence"
EPISODE_GAP_DAYS = 5          # gap (trading days) that separates two episodes
EDGE_THRESHOLD_PTS = 7.0      # win-rate edge vs baseline needed to call a tilt
PLOT_DAYS = 180
IMAGE_PATH = "xauusd_statistical_analysis.png"

FORWARD_HORIZONS = {"1W": 5, "1M": 21, "3M": 63}
FORWARD_FA = {"1W": "هفته", "1M": "ماه", "3M": "۳ ماه"}

MA_DEFINITIONS = [
    ("SMA_20", "SMA20"),
    ("SMA_50", "SMA50"),
    ("SMA_100", "SMA100"),
    ("SMA_200", "SMA200"),
    ("EMA_20", "EMA20"),
    ("EMA_50", "EMA50"),
    ("WVMA_20", "WVMA20"),
]

# zone colors
C_RED, C_ORANGE, C_GRAY, C_LGREEN, C_GREEN = "#D64545", "#F0A04B", "#9AA5B1", "#6CC08B", "#1F9D5A"
C_GOLD, C_BLUE = "#C9A227", "#38B6FF"


# --------------------------------------------------------------------------
# 1. Data
# --------------------------------------------------------------------------
def fetch_data():
    print(f"Downloading {HISTORY_PERIOD} of data for {TICKER}...")
    try:
        df = yf.download(TICKER, period=HISTORY_PERIOD, interval="1d",
                         multi_level_index=False, progress=False)
    except TypeError:
        df = yf.download(TICKER, period=HISTORY_PERIOD, interval="1d", progress=False)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
    df.dropna(subset=["Close"], inplace=True)
    return df


# --------------------------------------------------------------------------
# 2. Indicators + no-lookahead Z-scores
# --------------------------------------------------------------------------
def compute_indicators(df):
    df = df.copy()
    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["SMA_50"] = df["Close"].rolling(50).mean()
    df["SMA_100"] = df["Close"].rolling(100).mean()
    df["SMA_200"] = df["Close"].rolling(200).mean()
    df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
    df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()

    if "Volume" in df.columns and df["Volume"].fillna(0).sum() > 0:
        pv = df["Close"] * df["Volume"]
        vol_sum = df["Volume"].rolling(20).sum().replace(0, np.nan)
        df["WVMA_20"] = pv.rolling(20).sum() / vol_sum
    else:
        df["WVMA_20"] = np.nan

    z_cols = []
    for ma_col, _ in MA_DEFINITIONS:
        diff_col, z_col = f"Diff_{ma_col}", f"Z_{ma_col}"
        df[diff_col] = (df["Close"] - df[ma_col]) / df[ma_col] * 100
        exp_mean = df[diff_col].expanding(min_periods=MIN_PERIODS_FOR_Z).mean().shift(1)
        exp_std = df[diff_col].expanding(min_periods=MIN_PERIODS_FOR_Z).std().shift(1)
        df[z_col] = (df[diff_col] - exp_mean) / exp_std
        z_cols.append(z_col)

    # composite needs at least 4 valid components
    zdf = df[z_cols]
    df["Z_comp"] = zdf.mean(axis=1, skipna=True).where(zdf.notna().sum(axis=1) >= 4)

    for label, h in FORWARD_HORIZONS.items():
        df[f"Fwd_{h}d"] = (df["Close"].shift(-h) - df["Close"]) / df["Close"] * 100
    return df


def classify_z(z):
    """(english label, persian label, emoji, color)"""
    if pd.isna(z):
        return "N/A", "نامشخص", "⚪", C_GRAY
    if z >= 2:
        return "Very expensive", "خیلی گران", "🔴", C_RED
    if z >= 1:
        return "Expensive", "گران", "🟠", C_ORANGE
    if z > -1:
        return "Normal", "نرمال", "⚪", C_GRAY
    if z > -2:
        return "Cheap", "ارزان", "🟢", C_LGREEN
    return "Very cheap", "خیلی ارزان", "🟢", C_GREEN


# --------------------------------------------------------------------------
# 3. Analog backtest on the composite Z
# --------------------------------------------------------------------------
def count_episodes(positions, gap=EPISODE_GAP_DAYS):
    if len(positions) == 0:
        return 0
    pos = np.sort(np.asarray(positions))
    return int(1 + np.sum(np.diff(pos) > gap))


def analog_analysis(df):
    valid = df.dropna(subset=["Z_comp"])
    cur_z = float(valid["Z_comp"].iloc[-1])
    max_h = max(FORWARD_HORIZONS.values())

    pool = valid.iloc[:-max_h] if len(valid) > max_h else valid.iloc[0:0]
    mask = (pool["Z_comp"] - cur_z).abs() <= ANALOG_Z_TOLERANCE
    analogs = pool[mask]
    positions = [df.index.get_loc(i) for i in analogs.index]
    episodes = count_episodes(positions)

    out = {"cur_z": cur_z, "n_days": len(analogs), "episodes": episodes, "h": {}}
    for label, h in FORWARD_HORIZONS.items():
        col = f"Fwd_{h}d"
        base = df[col].dropna()
        fwd = analogs[col].dropna()
        if len(fwd) < 5 or len(base) < 50:
            out["h"][label] = None
            continue
        out["h"][label] = {
            "n": len(fwd),
            "win": float((fwd > 0).mean() * 100),
            "base_win": float((base > 0).mean() * 100),
            "median": float(fwd.median()),
            "base_median": float(base.median()),
            "mean": float(fwd.mean()),
        }
    return out


def build_verdict(an):
    """(short persian sentence, tilt) tilt in {'up','down',None}"""
    if an["episodes"] < MIN_EPISODES or an["h"].get("1M") is None:
        return "نمونه مشابه تاریخی کافی نیست؛ نتیجه‌گیری آماری معتبر نیست.", None

    h = an["h"]["1M"]
    edge = h["win"] - h["base_win"]
    med_edge = h["median"] - h["base_median"]

    if edge >= EDGE_THRESHOLD_PTS and med_edge > 0:
        return "در شرایط مشابه گذشته، یک ماه بعد بهتر از حالت عادی بوده؛ تمایل آماری صعودی (نه قطعی).", "up"
    if edge <= -EDGE_THRESHOLD_PTS and med_edge < 0:
        return "در شرایط مشابه گذشته، یک ماه بعد ضعیف‌تر از حالت عادی بوده؛ تمایل آماری اصلاحی (نه قطعی).", "down"
    return "فاصله از میانگین‌ها به‌تنهایی مزیت آماری مشخصی نسبت به حالت عادی نشان نمی‌دهد.", None


# --------------------------------------------------------------------------
# 4. Chart
# --------------------------------------------------------------------------
def z_color(z):
    return classify_z(z)[3]


def make_chart(df, an, path=IMAGE_PATH):
    last = df.iloc[-1]
    last_date = df.index[-1].strftime("%Y-%m-%d")
    comp_label_en, _, _, comp_color = classify_z(an["cur_z"])

    fig = plt.figure(figsize=(11, 9), dpi=150, facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 1], hspace=0.38, wspace=0.28)

    # --- Panel 1: price + MAs -------------------------------------------
    ax1 = fig.add_subplot(gs[0, :])
    plot_df = df.tail(PLOT_DAYS)
    ax1.plot(plot_df.index, plot_df["Close"], color="#111827", lw=1.8, label="Price")
    ax1.plot(plot_df.index, plot_df["SMA_20"], color=C_BLUE, lw=1.2, label="SMA20")
    ax1.plot(plot_df.index, plot_df["SMA_50"], color=C_GOLD, lw=1.4, label="SMA50")
    ax1.plot(plot_df.index, plot_df["SMA_200"], color="#7C3AED", lw=1.4, label="SMA200")
    ax1.scatter([plot_df.index[-1]], [last["Close"]], color=comp_color, s=60, zorder=5)
    ax1.set_xlim(plot_df.index[0], plot_df.index[-1] + pd.Timedelta(days=22))
    ax1.annotate(f"${last['Close']:,.0f}", (plot_df.index[-1], last["Close"]),
                 textcoords="offset points", xytext=(8, -4), ha="left",
                 fontsize=11, fontweight="bold")
    ax1.set_title(f"XAUUSD (GC=F)  |  {last_date}", fontsize=14, fontweight="bold", loc="left")
    ax1.legend(loc="lower left", ncol=4, frameon=False, fontsize=9)
    ax1.grid(alpha=0.25)
    ax1.spines[["top", "right"]].set_visible(False)

    # status badge
    ax1.text(0.995, 0.04, f"Composite Z = {an['cur_z']:+.2f}  ->  {comp_label_en}",
             transform=ax1.transAxes, ha="right", va="bottom", fontsize=12,
             fontweight="bold", color="white",
             bbox=dict(boxstyle="round,pad=0.45", facecolor=comp_color, edgecolor="none"))

    # --- Panel 2: Z-scores ------------------------------------------------
    ax2 = fig.add_subplot(gs[1, 0])
    names, zs = [], []
    for ma_col, short in MA_DEFINITIONS:
        z = last.get(f"Z_{ma_col}")
        if pd.notna(z):
            names.append(short)
            zs.append(float(z))
    y = np.arange(len(names))
    ax2.barh(y, zs, color=[z_color(z) for z in zs], height=0.62)
    for v in (-2, -1, 1, 2):
        ax2.axvline(v, color="#CBD2D9", lw=0.9, ls="--", zorder=0)
    ax2.axvline(0, color="#111827", lw=1)
    lim = max(2.6, max(abs(z) for z in zs) + 0.5) if zs else 2.6
    ax2.set_xlim(-lim, lim)
    ax2.set_yticks(y)
    ax2.set_yticklabels(names, fontsize=9)
    ax2.invert_yaxis()
    for yi, z in zip(y, zs):
        ax2.text(z + (0.08 if z >= 0 else -0.08), yi, f"{z:+.2f}",
                 va="center", ha="left" if z >= 0 else "right", fontsize=8.5)
    ax2.set_title("Distance from each MA (Z-score)", fontsize=11, fontweight="bold", loc="left")
    ax2.text(-lim, -0.75, "<- cheap", fontsize=8, color=C_GREEN, va="center")
    ax2.text(lim, -0.75, "expensive ->", fontsize=8, color=C_RED, va="center", ha="right")
    ax2.spines[["top", "right"]].set_visible(False)

    # --- Panel 3: win-rate vs baseline -----------------------------------
    ax3 = fig.add_subplot(gs[1, 1])
    labels = [k for k, v in an["h"].items() if v is not None]
    if labels:
        x = np.arange(len(labels))
        w = 0.36
        sim = [an["h"][k]["win"] for k in labels]
        base = [an["h"][k]["base_win"] for k in labels]
        b1 = ax3.bar(x - w / 2, sim, w, color=comp_color, label="Similar conditions")
        b2 = ax3.bar(x + w / 2, base, w, color="#CBD2D9", label="All days (baseline)")
        for rect, v in list(zip(b1, sim)) + list(zip(b2, base)):
            ax3.text(rect.get_x() + rect.get_width() / 2, v + 1.2, f"{v:.0f}%",
                     ha="center", fontsize=8.5)
        for xi, k in zip(x, labels):
            m = an["h"][k]["median"]
            ax3.text(xi - w / 2, 4, f"med\n{m:+.1f}%", ha="center", va="bottom",
                     fontsize=7.5, color="white", fontweight="bold")
        ax3.axhline(50, color="#111827", lw=0.8, ls=":")
        ax3.set_xticks(x)
        ax3.set_xticklabels(labels)
        ax3.set_ylim(0, 100)
        ax3.legend(loc="upper center", ncol=1, frameon=False, fontsize=8, bbox_to_anchor=(0.5, 1.0))
    else:
        ax3.text(0.5, 0.5, "Not enough similar history", ha="center", va="center")
        ax3.set_axis_off()
    ax3.set_title(f"Chance of gain afterwards ({an['episodes']} episodes)",
                  fontsize=11, fontweight="bold", loc="left")
    ax3.set_ylabel("% of cases positive", fontsize=9)
    ax3.spines[["top", "right"]].set_visible(False)

    fig.text(0.01, 0.005, "SAINVEST_  |  Statistical analysis only, not investment advice",
             fontsize=8, color="#6B7280")
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------
# 5. Caption (Persian, short)
# --------------------------------------------------------------------------
def build_caption(df, an):
    last = df.iloc[-1]
    last_date = df.index[-1].strftime("%Y-%m-%d")
    _, label_fa, emoji, _ = classify_z(an["cur_z"])
    verdict, _ = build_verdict(an)

    lines = [
        "🥇 <b>تحلیل آماری انس طلا (XAUUSD)</b>",
        f"💰 ${last['Close']:,.2f}  |  📅 {last_date}",
        "",
        f"{emoji} <b>وضعیت: {label_fa}</b> (Z ترکیبی {an['cur_z']:+.2f})",
        f"فاصله از SMA50: {last['Diff_SMA_50']:+.1f}٪ | از SMA200: {last['Diff_SMA_200']:+.1f}٪",
    ]

    shown = [(k, v) for k, v in an["h"].items() if v is not None]
    if shown and an["episodes"] >= MIN_EPISODES:
        lines.append("")
        lines.append(f"📊 در شرایط مشابه تاریخی ({an['episodes']} مورد مستقل)، احتمال رشد:")
        for k, v in shown:
            lines.append(f"• {FORWARD_FA[k]} بعد: {v['win']:.0f}٪ (حالت عادی {v['base_win']:.0f}٪)")

    lines += ["", f"🎯 <b>جمع‌بندی:</b> {verdict}", "", "⚠️ صرفاً تحلیل آماری؛ توصیه سرمایه‌گذاری نیست."]
    caption = "\n".join(lines)
    return caption[:1024]


# --------------------------------------------------------------------------
# 6. Telegram
# --------------------------------------------------------------------------
def send_photo_to_telegram(image_path, caption):
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError("BOT_TOKEN / CHAT_ID environment variables are not set.")
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(image_path, "rb") as photo:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                          files={"photo": photo}, timeout=60)
    if r.status_code != 200:
        print("Telegram API error response:", r.text)
    r.raise_for_status()


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
if __name__ == "__main__":
    data = fetch_data()
    data = compute_indicators(data)
    analysis = analog_analysis(data)
    path = make_chart(data, analysis)
    caption = build_caption(data, analysis)
    print(caption)
    send_photo_to_telegram(path, caption)
    print("Chart sent to Telegram successfully.")
