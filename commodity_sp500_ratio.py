"""
SAINVEST_ | Commodity-to-S&P 500 Ratio Agent
=============================================
Long-term relative valuation of commodities vs equities.

Data (free, no API key):
  - Commodities : FRED PPIACO (PPI All Commodities, monthly, back to 1913)
  - Equities    : S&P 500 (^GSPC, monthly) via yfinance

Output: one chart image (ratio on log scale + log Z-score) and a short
Persian caption sent to Telegram.
"""

import os
import io
import warnings

import numpy as np
import pandas as pd
import requests
import yfinance as yf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

START = "1970-01-01"
HORIZONS_M = {"۱۲ ماه": 12, "۳۶ ماه": 36}
Z_TOLERANCE = 0.5      # analogs: months at least as cheap as (current Z + tolerance)
MIN_ANALOGS = 12
CHART_PATH = "commodity_sp500_ratio.png"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def fetch_commodities() -> pd.Series:
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=PPIACO"
    r = requests.get(url, timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    dates = pd.to_datetime(df.iloc[:, 0])
    s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values,
                  index=dates.dt.to_period("M"))
    return s.dropna().rename("commodity")


def fetch_sp500() -> pd.Series:
    df = yf.download("^GSPC", start="1969-12-01", interval="1mo",
                     auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df["Close"].dropna()
    s.index = pd.to_datetime(s.index).to_period("M")
    s = s[~s.index.duplicated(keep="last")]
    return s.rename("sp500")


def build_dataset() -> pd.DataFrame:
    com, spx = fetch_commodities(), fetch_sp500()
    idx = pd.period_range(START[:7], spx.index.max(), freq="M")
    df = pd.DataFrame({"commodity": com.reindex(idx).ffill(limit=2),
                       "sp500": spx.reindex(idx)}).dropna()
    df["ratio"] = df["commodity"] / df["sp500"]
    df["ratio"] = df["ratio"] / df["ratio"].iloc[0] * 100   # 1970-01 = 100
    df["log_ratio"] = np.log(df["ratio"])
    mu, sd = df["log_ratio"].mean(), df["log_ratio"].std()
    df["z"] = (df["log_ratio"] - mu) / sd
    df.index = df.index.to_timestamp()
    return df


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def analyze(df: pd.DataFrame) -> dict:
    cur = df.iloc[-1]
    out = {
        "date": df.index[-1],
        "ratio": float(cur["ratio"]),
        "median": float(df["ratio"].median()),
        "z": float(cur["z"]),
        "pct_rank": float((df["ratio"] <= cur["ratio"]).mean() * 100),
        "forward": {},
    }
    for label, h in HORIZONS_M.items():
        fwd = df["ratio"].shift(-h) / df["ratio"] - 1
        pool = df.iloc[:-h]
        mask = pool["z"] <= cur["z"] + Z_TOLERANCE
        sample = fwd.loc[pool.index[mask]].dropna()
        if len(sample) >= MIN_ANALOGS:
            out["forward"][label] = {
                "n": len(sample),
                "win": float((sample > 0).mean() * 100),
                "median": float(sample.median() * 100),
            }
        else:
            out["forward"][label] = None
    return out


def status_label(z: float) -> str:
    if z <= -2:
        return "🟢 ارزانی شدید نسبت به سهام"
    if z <= -1:
        return "🟢 ارزان نسبت به سهام"
    if z < 1:
        return "⚪ نزدیک به میانه تاریخی"
    if z < 2:
        return "🔴 گران نسبت به سهام"
    return "🔴 گرانی شدید نسبت به سهام"


# ----------------------------------------------------------------------------
# Chart
# ----------------------------------------------------------------------------
def make_chart(df: pd.DataFrame, res: dict):
    gold, brown = "#B07D22", "#5E3B0E"
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(14, 9), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.2], "hspace": 0.08})
    fig.patch.set_facecolor("#FDFBF6")

    ax1.set_facecolor("#FDFBF6")
    ax1.plot(df.index, df["ratio"], color=gold, linewidth=2.6,
             label="Commodity / S&P 500 Ratio")
    ax1.fill_between(df.index, df["ratio"], df["ratio"].min() * 0.8,
                     color=gold, alpha=0.10)
    ax1.axhline(res["median"], color="#8B6F5A", linestyle="--", linewidth=1.5,
                label=f"Historical Median ({res['median']:.0f})")
    ax1.scatter([df.index[-1]], [res["ratio"]], color="#2E8B3E", s=90,
                zorder=5, edgecolor="#1B5E20")
    ax1.annotate(f"Now: {res['ratio']:.0f}  (Z {res['z']:+.2f})",
                 (df.index[-1], res["ratio"]), xytext=(-110, 35),
                 textcoords="offset points", fontsize=11, fontweight="bold",
                 color="#1B5E20",
                 arrowprops=dict(arrowstyle="->", color="#2E8B3E"))
    ax1.set_yscale("log")
    ax1.set_ylabel("Ratio, 1970 = 100 (log)", fontweight="bold")
    ax1.set_title("Commodity-to-S&P 500 Ratio  |  Long-Term Relative Valuation",
                  fontsize=16, fontweight="bold", color=brown, pad=14)
    ax1.grid(alpha=0.25, linestyle=":")
    ax1.legend(loc="upper right")

    ax2.set_facecolor("#FDFBF6")
    ax2.plot(df.index, df["z"], color=brown, linewidth=2)
    ax2.axhline(0, color="#8B6F5A", linewidth=1)
    for lvl in (2, -2):
        ax2.axhline(lvl, color="#A05050" if lvl > 0 else "#4C8C5A",
                    linestyle="--", linewidth=1)
    ax2.fill_between(df.index, df["z"], -2, where=(df["z"] < -2),
                     color="#4CAF50", alpha=0.35)
    ax2.set_ylabel("Log Z-Score (σ)", fontweight="bold")
    ax2.set_xlabel("Year", fontweight="bold")
    ax2.grid(alpha=0.25, linestyle=":")

    fig.savefig(CHART_PATH, dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)


# ----------------------------------------------------------------------------
# Telegram
# ----------------------------------------------------------------------------
def build_caption(res: dict) -> str:
    lines = [
        "📊 <b>نسبت کامودیتی به S&amp;P 500</b>",
        f"داده تا: {res['date'].strftime('%Y-%m')}",
        "",
        f"• نسبت فعلی (۱۹۷۰=۱۰۰): <b>{res['ratio']:.1f}</b> | میانه تاریخی: {res['median']:.1f}",
        f"• Z-Score لگاریتمی: <b>{res['z']:+.2f}</b> | صدک تاریخی: {res['pct_rank']:.1f}٪",
        f"• وضعیت: <b>{status_label(res['z'])}</b>",
        "",
        "<b>عملکرد نسبی آتی در موارد مشابه تاریخی:</b>",
    ]
    for label, r in res["forward"].items():
        if r is None:
            lines.append(f"• {label}: نمونه کافی نیست")
        else:
            lines.append(
                f"• {label}: احتمال بهتر شدن کالا نسبت به سهام {r['win']:.0f}٪ "
                f"| میانه {r['median']:+.0f}٪ (n={r['n']})")
    lines += ["", "⚠️ تحلیل آماری بر پایه داده تاریخی؛ نمونه‌ها همپوشان‌اند و توصیه سرمایه‌گذاری نیست."]
    return "\n".join(lines)[:1024]


def send_photo(path: str, caption: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption,
                                     "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


# ----------------------------------------------------------------------------
def main():
    df = build_dataset()
    print(f"Dataset: {len(df)} months, {df.index[0].date()} -> {df.index[-1].date()}")
    res = analyze(df)
    make_chart(df, res)
    caption = build_caption(res)
    print(caption)
    send_photo(CHART_PATH, caption)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
