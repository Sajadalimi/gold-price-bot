"""
SAINVEST_ | Gold Long-Term Trend & Standard-Deviation Bands (Monthly)
=====================================================================
- Monthly gold candles since 2000 (log-price scale)
- Linear regression on log(price) vs time  -> long-term trend line
- +-1 / 2 / 3 sigma bands (sigma = std of log residuals), symmetric in log space
- Second panel: % distance of price from trend line, with the same bands in %
- One chart image + short Persian caption -> Telegram

ENV: BOT_TOKEN, CHAT_ID
"""

import os
import math

import numpy as np
import pandas as pd
import requests
import yfinance as yf

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter, FixedLocator, NullLocator

import arabic_reshaper
from bidi.algorithm import get_display

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

TICKERS = ["GC=F", "XAUUSD=X"]   # futures first, spot as fallback
START = "2000-01-01"
SIGMAS = (1, 2, 3)
BAND_STYLE = {1: ("#2f3bd6", "--"), 2: ("#d93a3a", "--"), 3: ("#8c8c8c", ":")}
IMAGE_PATH = "gold_long_term_trend.png"


# --------------------------------------------------------------------------
# Persian text helpers
# --------------------------------------------------------------------------
_FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def fa(x):
    return str(x).translate(_FA_DIGITS)


def has_persian_letters(s):
    return any("\u0600" <= ch <= "\u06FF" and not ("\u06F0" <= ch <= "\u06F9") for ch in s)


def rtl(s):
    if not has_persian_letters(s):
        return s
    return get_display(arabic_reshaper.reshape(s))


def setup_font():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Vazirmatn", "Noto Naskh Arabic", "Noto Sans Arabic", "DejaVu Sans"]:
        if name in available:
            plt.rcParams["font.family"] = name
            print(f"Using font: {name}")
            break
    plt.rcParams["axes.unicode_minus"] = False


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def fetch_monthly():
    for ticker in TICKERS:
        try:
            d = yf.download(ticker, start=START, interval="1mo",
                            auto_adjust=False, progress=False)
            if isinstance(d.columns, pd.MultiIndex):
                d.columns = d.columns.get_level_values(0)
            d = d[["Open", "High", "Low", "Close"]].dropna()
            if len(d) > 100:
                d.index = pd.to_datetime(d.index).tz_localize(None)
                print(f"Using {ticker}: {len(d)} monthly bars")
                return d, ticker
        except Exception as e:
            print(f"{ticker} failed: {e}")
    raise RuntimeError("Could not fetch monthly gold data")


# --------------------------------------------------------------------------
# Model: log-linear regression + sigma bands
# --------------------------------------------------------------------------
def fit_trend(df):
    x = mdates.date2num(df.index.to_pydatetime())
    y = np.log(df["Close"].values.astype(float))
    slope, intercept = np.polyfit(x, y, 1)
    fit = intercept + slope * x
    resid = y - fit
    sigma = float(resid.std(ddof=1))
    r2 = 1 - resid.var() / y.var()
    return {
        "x": x, "fit": fit, "resid": resid, "sigma": sigma, "r2": float(r2),
        "trend": np.exp(fit),
        "annual_growth": math.exp(slope * 365.25) - 1,
    }


# --------------------------------------------------------------------------
# Chart
# --------------------------------------------------------------------------
def make_chart(df, m, path):
    x, close = m["x"], df["Close"].values
    sigma, fit = m["sigma"], m["fit"]
    trend = m["trend"]
    pct = (close / trend - 1) * 100

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(12, 13.5), sharex=True,
        gridspec_kw={"height_ratios": [3, 1.35], "hspace": 0.08},
    )
    fig.patch.set_facecolor("white")
    pad = 260  # days of right margin

    # ---------------- Panel 1: candles + trend + bands ----------------
    up, down = "#2e9e4f", "#d93a3a"
    cols = np.where(df["Close"].values >= df["Open"].values, up, down)
    body_lo = np.minimum(df["Open"].values, close)
    body_h = np.maximum(np.abs(close - df["Open"].values), close * 0.0007)
    ax.vlines(x, df["Low"].values, df["High"].values, colors=cols, linewidth=0.8, zorder=3)
    ax.bar(x, body_h, bottom=body_lo, width=20, color=cols, zorder=4)

    ax.plot(x, trend, color="black", linewidth=1.6, zorder=5,
            label=rtl(f"روند ({fa(f'{trend[-1]:,.1f}')})"))
    for k in SIGMAS:
        color, ls = BAND_STYLE[k]
        upper = np.exp(fit + k * sigma)
        lower = np.exp(fit - k * sigma)
        ax.plot(x, upper, color=color, linestyle=ls, linewidth=1.1, zorder=2,
                label=f"±{fa(k)}σ ({fa(f'{lower[-1]:,.1f}')} - {fa(f'{upper[-1]:,.1f}')})")
        ax.plot(x, lower, color=color, linestyle=ls, linewidth=1.1, zorder=2)

    ax.set_yscale("log")
    ymin = min(df["Low"].min() * 0.8, np.exp(fit - 3 * sigma).min() * 0.95)
    ymax = np.exp(fit[-1] + 3 * sigma) * 1.05
    ax.set_ylim(ymin, ymax)
    ticks = [t for t in (100, 200, 300, 500, 1000, 2000, 3000, 5000, 8000) if ymin <= t <= ymax]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fa(f"{v:,.0f}")))
    ax.set_ylabel(rtl("قیمت (دلار)"), fontsize=12)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    ax.legend(loc="upper left", frameon=False, fontsize=11)
    ax.text(0.5, 0.5, "SAINVEST_", transform=ax.transAxes, ha="center", va="center",
            fontsize=70, color="black", alpha=0.045, fontweight="bold", zorder=1)
    ax.tick_params(labelbottom=False)

    # ---------------- Panel 2: % distance from trend ----------------
    ax2.plot(x, pct, color="#1f2937", linewidth=1.3, zorder=4)
    ax2.fill_between(x, pct, 0, where=pct >= 0, color="#d93a3a", alpha=0.15, zorder=1)
    ax2.fill_between(x, pct, 0, where=pct < 0, color="#2e9e4f", alpha=0.15, zorder=1)
    ax2.axhline(0, color="black", linewidth=1.3, zorder=3)
    for k in SIGMAS:
        color, ls = BAND_STYLE[k]
        for sign in (1, -1):
            val = (math.exp(sign * k * sigma) - 1) * 100
            ax2.axhline(val, color=color, linestyle=ls, linewidth=1.0, zorder=2)
            ax2.text(x[-1] + pad * 0.08, val, f"{'+' if sign > 0 else '−'}{fa(k)}σ  ({fa(f'{val:+.0f}')}٪)",
                     color=color, fontsize=9, va="center", ha="left")
    ax2.scatter([x[-1]], [pct[-1]], color="#111111", s=40, zorder=6)
    ax2.annotate(fa(f"{pct[-1]:+.1f}") + "٪", (x[-1], pct[-1]),
                 textcoords="offset points", xytext=(-10, 10), ha="right",
                 fontsize=11, fontweight="bold")
    ax2.set_title(rtl("فاصله قیمت از خط روند و باندها (درصد)"), loc="right", fontsize=13)
    ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fa(f"{v:.0f}") + "٪"))
    ax2.set_ylabel(rtl("فاصله از روند"), fontsize=12)
    ax2.grid(True, alpha=0.25, linewidth=0.6)

    ax2.set_xlim(x[0] - 120, x[-1] + pad)
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fa(mdates.num2date(v).year)))

    # ---------------- Titles / footer ----------------
    fig.text(0.97, 0.972, rtl("روند بلندمدت اونس جهانی طلا و باندهای انحراف معیار"),
             ha="right", va="top", fontsize=19, fontweight="bold")
    fig.text(0.97, 0.948, rtl("تایم‌فریم ماهانه از ابتدای سال ۲۰۰۰"),
             ha="right", va="top", fontsize=11, color="#555555")
    fig.text(0.5, 0.012, "SAINVEST_", ha="center", fontsize=10, color="#888888")

    fig.subplots_adjust(top=0.92, bottom=0.06, left=0.08, right=0.96)
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --------------------------------------------------------------------------
# Caption (short, Persian, HTML)
# --------------------------------------------------------------------------
def position_text(z):
    n = int(math.floor(abs(z)))
    sign = "+" if z >= 0 else "−"
    if n >= 3:
        return f"فراتر از باند {sign}۳σ"
    inner = "خط روند" if n == 0 else f"{sign}{fa(n)}σ"
    outer = f"{sign}{fa(n + 1)}σ"
    return f"بین {inner} و {outer}"


def build_caption(df, m, ticker):
    price = float(df["Close"].iloc[-1])
    trend = float(m["trend"][-1])
    sigma = m["sigma"]
    z = float(m["resid"][-1] / sigma)
    dist = (price / trend - 1) * 100
    up1 = trend * math.exp(sigma)
    dn1 = trend * math.exp(-sigma)

    growth_txt = "{:.1f}".format(m["annual_growth"] * 100)
    r2_txt = "{:.2f}".format(m["r2"])

    def usd(v):
        return "$" + fa(f"{v:,.0f}")

    lines = [
        "📈 <b>روند بلندمدت اونس طلا | ماهانه از ۲۰۰۰</b>",
        "",
        f"💰 قیمت: <b>{usd(price)}</b>",
        f"📏 خط روند: {usd(trend)} (فاصله <b>{fa(f'{dist:+.1f}')}٪</b>)",
        f"📍 موقعیت: <b>{fa(f'{z:+.2f}')}σ</b> — {position_text(z)}",
        f"🔼 باند +۱σ: {usd(up1)}  |  🔽 باند −۱σ: {usd(dn1)}",
        f"📊 رشد سالانه روند: {fa(growth_txt)}٪  |  R² = {fa(r2_txt)}",
        "",
        "ℹ️ رگرسیون روی لگاریتم قیمت است؛ خط روند ارزش ذاتی یا پیش‌بینی نیست.",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Telegram
# --------------------------------------------------------------------------
def send_photo(path, caption):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(
            url,
            data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
            files={"photo": f},
            timeout=60,
        )
    if r.status_code != 200:
        print("Telegram API error response:", r.text)
    r.raise_for_status()


def main():
    setup_font()
    df, ticker = fetch_monthly()
    m = fit_trend(df)
    make_chart(df, m, IMAGE_PATH)
    caption = build_caption(df, m, ticker)
    print(caption)
    send_photo(IMAGE_PATH, caption)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
