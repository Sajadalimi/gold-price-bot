#!/usr/bin/env python3
"""
BTC & Circles — geometric risk-zone agent (SA Invest)

Logic (from the "Bitcoin & Circles" idea):
  * Work on the LOG price chart, in "chart space" (fixed aspect ratio).
  * Fit an UPPER circle to the swing highs and a LOWER circle to the swing lows.
    Their top arcs form a band that price travels inside.
  * Risk = where current price sits between the lower arc (low risk) and the
    upper arc (high risk). Arcs are projected forward to show future risk levels.
  * Output: ONE professional image sent to Telegram, no caption text.

Usage:
  python btc_circles_agent.py --demo --no-send     # offline test
  python btc_circles_agent.py                      # real run + Telegram

Env: TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, optional SA_LOGO (png path)
Deps: numpy pandas matplotlib requests yfinance
"""
import argparse
import io
import math
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
import requests

BRAND = "SA Invest"
LOGO_PATH = os.getenv("SA_LOGO", "assets/sa_invest_logo.png")
START = "2017-01-01"
PIVOT_WINDOW = 30      # days each side to call a swing high/low
ASPECT = 1.6           # chart-space width/height (circles depend on this)
HORIZON = 400          # days to project arcs forward
LOW_T, HIGH_T = 0.25, 0.75

BG, FG, GRID = "#0B1220", "#E6EAF2", "#1C2740"
GOLD, RED, GREEN, PRICE = "#D4AF37", "#E5484D", "#2EBD85", "#F5F7FB"


# ---------------------------------------------------------------- data
def load_prices(demo=False):
    if demo:
        rng = np.random.default_rng(7)
        n = 2600
        t = np.arange(n)
        ln = 9.0 + 2.5 * np.sin(np.pi * (t + 250) / 3300) + np.cumsum(rng.normal(0, 0.02, n)) * 0.35
        idx = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n)
        return pd.Series(np.exp(ln), index=idx)
    import yfinance as yf
    df = yf.download("BTC-USD", start=START, interval="1d", progress=False, auto_adjust=True)
    close = df["Close"].squeeze().dropna()
    if len(close) < 500:
        raise RuntimeError("Not enough BTC data returned")
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close


# ---------------------------------------------------------------- geometry
def pivots(y, w, kind):
    s = pd.Series(y)
    roll = s.rolling(2 * w + 1, center=True)
    ext = roll.max() if kind == "high" else roll.min()
    return np.where((s == ext).values)[0]


def fit_circle(x, y):
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    rhs = x ** 2 + y ** 2
    (a, b, c), *_ = np.linalg.lstsq(A, rhs, rcond=None)
    return a, b, math.sqrt(max(c + a * a + b * b, 1e-9))


def top_arc(x, a, b, r):
    d = r * r - (x - a) ** 2
    return np.where(d >= 0, b + np.sqrt(np.maximum(d, 0)), np.nan)


def build_arc(xp, yp, xa, ya, side):
    """Circle top-arc through pivots, then shifted so ALL prices stay inside
    (upper arc touches highs from above, lower arc touches lows from below)."""
    a, b, r = fit_circle(xp, yp)
    is_circle = (yp.mean() >= b) and r < 25
    if is_circle:
        r = max(r, 1.001 * np.abs(xa - a).max())
        base = lambda x: top_arc(x, a, b, r)
    else:  # degenerate fit -> parabola fallback
        co = np.polyfit(xp, yp, 2)
        base = lambda x: np.polyval(co, x)
    v = base(xa)
    shift = np.nanmax(ya - v) if side == "upper" else np.nanmin(ya - v)
    return (lambda x: base(x) + shift), is_circle


def analyse(close):
    ln = np.log(close.values)
    n = len(ln)
    lo, hi = ln.min(), ln.max()
    to_x = lambda i: np.asarray(i, dtype=float) / n * ASPECT
    to_y = lambda v: (np.asarray(v) - lo) / (hi - lo)
    to_p = lambda yn: np.exp(np.asarray(yn) * (hi - lo) + lo)

    xa, ya = to_x(np.arange(n)), to_y(ln)
    ih, il = pivots(ln, PIVOT_WINDOW, "high"), pivots(ln, PIVOT_WINDOW, "low")
    if len(ih) < 4 or len(il) < 4:
        raise RuntimeError("Not enough swing points to fit circles")

    up, up_circle = build_arc(xa[ih], ya[ih], xa, ya, "upper")
    lw, lw_circle = build_arc(xa[il], ya[il], xa, ya, "lower")

    fut = np.arange(n + HORIZON)
    xf = to_x(fut)
    U, L = to_p(up(xf)), to_p(lw(xf))

    u0, l0 = up(xa[-1:])[0], lw(xa[-1:])[0]
    risk = float(np.clip((ya[-1] - l0) / (u0 - l0), 0, 1)) if u0 > l0 else float("nan")
    if math.isnan(risk):
        raise RuntimeError("Arcs undefined at current date")

    dates = pd.date_range(close.index[0], periods=n + HORIZON, freq="D")
    return dict(dates=dates, n=n, U=U, L=L, risk=risk, circles=(up_circle, lw_circle))


# ---------------------------------------------------------------- chart
def money(v, _=None):
    return f"${v/1000:,.0f}k" if v >= 1000 else f"${v:,.0f}"


def draw_brand(fig):
    has_logo = os.path.exists(LOGO_PATH)
    if has_logo:
        try:
            img = plt.imread(LOGO_PATH)
            ax = fig.add_axes([0.835, 0.915, 0.07, 0.07])
            ax.imshow(img)
            ax.axis("off")
        except Exception:
            has_logo = False
    fig.text(0.975 if not has_logo else 0.975, 0.945, BRAND, color=GOLD, fontsize=17,
             fontweight="bold", ha="right", va="center")


def render(close, res):
    d, n = res["dates"], res["n"]
    U, L, risk = res["U"], res["L"], res["risk"]
    price = close.values

    fig = plt.figure(figsize=(13, 8), dpi=150, facecolor=BG)
    gs = fig.add_gridspec(2, 1, height_ratios=[6.2, 1], hspace=0.28,
                          left=0.07, right=0.97, top=0.88, bottom=0.07)
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(BG)

    ax.fill_between(d, L, U, color=GOLD, alpha=0.09, lw=0)
    ax.plot(d, U, color=RED, lw=1.8, label="High-risk arc")
    ax.plot(d, L, color=GREEN, lw=1.8, label="Low-risk arc")
    ax.plot(d[:n], price, color=PRICE, lw=1.1)
    ax.axvline(d[n - 1], color=GRID, lw=1, ls="--")
    ax.scatter([d[n - 1]], [price[-1]], s=55, color=GOLD, zorder=5)
    ax.annotate(money(price[-1]), (d[n - 1], price[-1]), xytext=(-12, 14),
                textcoords="offset points", color=GOLD, fontsize=11, fontweight="bold", ha="right")

    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(FuncFormatter(money))
    ax.yaxis.set_minor_formatter(FuncFormatter(money))
    ax.tick_params(axis="y", which="minor", labelsize=8, colors="#9AA7C0")
    ax.tick_params(colors=FG, labelsize=10)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.grid(color=GRID, lw=0.6, alpha=0.8)
    ymin = np.nanmin([price.min(), np.nanmin(L)]) * 0.85
    ymax = np.nanmax([price.max(), np.nanmax(U[:n])]) * 1.25
    ax.set_ylim(ymin, ymax)
    leg = ax.legend(loc="upper left", facecolor=BG, edgecolor=GRID, labelcolor=FG, fontsize=10)

    # projected band table
    rows = []
    for label, k in (("+3M", 90), ("+6M", 180), ("+12M", 365)):
        i = n - 1 + k
        if i < len(U) and not (np.isnan(U[i]) or np.isnan(L[i])):
            rows.append(f"{label}   {money(L[i])} – {money(U[i])}")
    if rows:
        ax.text(0.985, 0.04, "Projected band (low – high risk)\n" + "\n".join(rows),
                transform=ax.transAxes, color=FG, fontsize=10, ha="right", va="bottom",
                family="monospace",
                bbox=dict(boxstyle="round,pad=0.6", fc=BG, ec=GRID))

    # gauge
    gx = fig.add_subplot(gs[1])
    gx.set_facecolor(BG)
    cmap = LinearSegmentedColormap.from_list("r", [GREEN, "#E9C46A", RED])
    gx.imshow(np.linspace(0, 1, 256)[None, :], extent=[0, 1, 0, 1], aspect="auto", cmap=cmap)
    gx.axvline(LOW_T, color=BG, lw=2)
    gx.axvline(HIGH_T, color=BG, lw=2)
    gx.scatter([risk], [1.18], marker="v", s=260, color=FG, clip_on=False, zorder=5)
    gx.set_xlim(0, 1)
    gx.set_ylim(0, 1)
    gx.set_yticks([])
    gx.set_xticks([0.125, 0.5, 0.875])
    gx.set_xticklabels(["LOW RISK", "NEUTRAL", "HIGH RISK"], color=FG, fontsize=10)
    gx.tick_params(length=0)
    for s in gx.spines.values():
        s.set_visible(False)

    zone = "LOW RISK" if risk < LOW_T else "HIGH RISK" if risk > HIGH_T else "NEUTRAL"
    fig.text(0.07, 0.955, "BITCOIN & CIRCLES", color=FG, fontsize=22, fontweight="bold", va="center")
    fig.text(0.07, 0.915, f"Geometric risk map  ·  {d[n-1]:%d %b %Y}  ·  Risk {risk*100:.0f}%  ({zone})",
             color="#9AA7C0", fontsize=12, va="center")
    draw_brand(fig)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=BG)
    plt.close(fig)
    return buf.getvalue()


# ---------------------------------------------------------------- telegram
def send_telegram(png):
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not tok or not chat:
        raise SystemExit("Missing TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID (check GitHub secrets mapping)")
    r = requests.post(f"https://api.telegram.org/bot{tok}/sendPhoto",
                      data={"chat_id": chat},  # image only, no caption
                      files={"photo": ("btc_circles.png", png)}, timeout=60)
    r.raise_for_status()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--no-send", action="store_true")
    ap.add_argument("--out", default="btc_circles.png")
    args = ap.parse_args()

    close = load_prices(args.demo)
    res = analyse(close)
    png = render(close, res)
    with open(args.out, "wb") as f:
        f.write(png)
    print(f"risk={res['risk']:.2f} circles(up,low)={res['circles']}", file=sys.stderr)
    if not args.no_send:
        send_telegram(png)


if __name__ == "__main__":
    main()
