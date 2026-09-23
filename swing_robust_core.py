"""
swing_robust_core.py  (repo root)

Shared chart + Persian-report + Telegram plumbing for the three daily agents:
    gold_swing_robust_agent.py      (XAUUSD, yfinance)
    gold18k_swing_robust_agent.py   (18-karat gold IRR, Navasan, self-accumulated history)
    usd_swing_robust_agent.py       (USD/IRR free market, algotik_tse)

Keeps swing_robust.py (the indicator port) completely asset-agnostic; this
module only knows how to turn its output into a chart + a Persian Telegram
message, for any asset.
"""
from __future__ import annotations

import sys
import time

import numpy as np
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
from matplotlib.collections import LineCollection      # noqa: E402
from matplotlib.lines import Line2D                    # noqa: E402

try:
    import jdatetime
except Exception:
    jdatetime = None

BG, PANEL, GRID = "#FBF6EA", "#FFFDF7", "#E7DFCB"
BLUE, RED, GOLD = "#1CA3E0", "#E5533D", "#C9A227"
UP, DOWN = "#2E7D5B", "#B5473A"
SWING_COLORS = ["#E0B400", "#E9724C"]


# ----------------------------------------------------------------------------
def jalali(ts: pd.Timestamp) -> str:
    if jdatetime is None:
        return ts.strftime("%Y-%m-%d")
    j = jdatetime.date.fromgregorian(date=ts.date())
    return j.strftime("%Y/%m/%d")


# ----------------------------------------------------------------------------
def analyze(df: pd.DataFrame, rb: pd.DataFrame, sw: pd.DataFrame) -> dict:
    """Generic analysis of the last bar, independent of the asset/currency."""
    n = len(df)
    close = df["close"]
    last = rb.iloc[-1]
    state = int(last["state"])
    thr = 0.1 * last["x0"]

    if state == 1:
        trail, kind = last["lower"], "support"
        flip_level = trail - thr
        pending = close.iloc[-1] < flip_level
    else:
        trail, kind = last["upper"], "resistance"
        flip_level = trail + thr
        pending = close.iloc[-1] > flip_level

    flips_idx = np.flatnonzero(rb["signal"].to_numpy() != 0)
    flips = []
    for i in flips_idx[-3:][::-1]:
        b = i - 1
        flips.append({
            "dir": int(rb["signal"].iloc[i]),
            "break_date": df.index[b],
            "break_close": float(close.iloc[b]),
        })
    since = n - 1 - flips_idx[-1] if len(flips_idx) else None

    s_now, s_prev = float(sw["swing"].iloc[-1]), float(sw["swing"].iloc[-2])
    zone = "above60" if s_now > 60 else ("below40" if s_now < 40 else "mid")

    return {
        "date": df.index[-1], "close": float(close.iloc[-1]),
        "state": state, "kind": kind, "trail": float(trail),
        "flip_level": float(flip_level), "pending": bool(pending),
        "mid": float(last["mid"]), "x0": float(last["x0"]),
        "dist_pct": float((close.iloc[-1] - trail) / close.iloc[-1] * 100),
        "dist_x0": float((close.iloc[-1] - trail) / last["x0"]) if last["x0"] else float("nan"),
        "since": None if since is None else int(since), "flips": flips,
        "swing": s_now, "swing_prev": s_prev, "rsi": float(sw["rsi"].iloc[-1]),
        "zone": zone,
    }


# ----------------------------------------------------------------------------
def _colored_line(ax, x, y, cidx, colors, lw=1.8, z=3):
    segs, cols = [], []
    for k in range(len(x) - 1):
        if np.isnan(y[k]) or np.isnan(y[k + 1]) or np.isnan(cidx[k]):
            continue
        segs.append([(x[k], y[k]), (x[k + 1], y[k + 1])])
        cols.append(colors[int(cidx[k])])
    ax.add_collection(LineCollection(segs, colors=cols, linewidths=lw, zorder=z))


def make_chart(df, rb, sw, title, info, path, y_label="Price", bars=150,
               fmt="{:,.2f}", candles=True):
    """candles=False draws a close-only line (for the 18k-gold self-built,
    one-sample-per-day series, where O=H=L=C)."""
    d, r, s = df.iloc[-bars:], rb.iloc[-bars:], sw.iloc[-bars:]
    x = np.arange(len(d))
    o, h, l, c = (d[k].to_numpy() for k in ("open", "high", "low", "close"))

    fig, (ax, ax2) = plt.subplots(
        2, 1, figsize=(14, 9), sharex=True, facecolor=BG,
        gridspec_kw={"height_ratios": [3.2, 1.3], "hspace": 0.06})
    for a in (ax, ax2):
        a.set_facecolor(PANEL)
        a.grid(True, color=GRID, lw=0.8)
        for sp in a.spines.values():
            sp.set_color(GRID)

    if candles:
        col = np.where(c >= o, UP, DOWN)
        ax.vlines(x, l, h, colors=col, lw=0.9, zorder=2)
        ax.bar(x, np.where(np.abs(c - o) < 1e-9, 1e-6, c - o), bottom=o,
               width=0.6, color=col, zorder=2)
    else:
        ax.plot(x, c, color="#3B3320", lw=1.4, zorder=2)

    _colored_line(ax, x, r["upper"].to_numpy(), r["color_upper"].to_numpy(), [BLUE, RED])
    _colored_line(ax, x, r["lower"].to_numpy(), r["color_lower"].to_numpy(), [BLUE, RED])
    ax.plot(x, r["mid"].to_numpy(), color=GOLD, lw=1.2, zorder=3)

    sig = r["signal"].to_numpy()
    pad = (np.nanmax(h) - np.nanmin(l)) * 0.02 or (np.nanmax(c) - np.nanmin(c)) * 0.02
    up = np.flatnonzero(sig == 1)
    dn = np.flatnonzero(sig == -1)
    ax.scatter(up, l[up] - pad, marker="^", s=90, color=UP, zorder=4)
    ax.scatter(dn, h[dn] + pad, marker="v", s=90, color=DOWN, zorder=4)

    lo = np.nanmin(np.r_[l, r["upper"], r["lower"]])
    hi = np.nanmax(np.r_[h, r["upper"], r["lower"]])
    ax.set_ylim(lo - (hi - lo) * 0.05, hi + (hi - lo) * 0.05)
    ax.set_ylabel(y_label)
    ax.legend(handles=[
        Line2D([0], [0], color=BLUE, lw=2, label="Robust: adaptive-MA line"),
        Line2D([0], [0], color=RED, lw=2, label="Robust: trailing band"),
        Line2D([0], [0], color=GOLD, lw=1.5, label="Robust: mid"),
    ], loc="upper left", frameon=True, facecolor=PANEL, edgecolor=GRID, fontsize=9)

    trend = "BULL" if info["state"] == 1 else "BEAR"
    ax.set_title(
        f"{title} | Robust + Swing | {info['date']:%Y-%m-%d} "
        f"close {fmt.format(info['close'])} | Robust: {trend}",
        fontsize=13, color="#3B3320", loc="left", pad=10)

    sv = s["swing"].to_numpy()
    _colored_line(ax2, x, sv, s["color"].to_numpy(), SWING_COLORS, lw=2.0)
    for lv in (60, 40):
        ax2.axhline(lv, color="#9AA0A6", lw=1, ls=(0, (3, 1, 1, 1, 1, 1)), zorder=1)
    ymin = min(np.nanmin(sv), 40) - 5
    ymax = max(np.nanmax(sv), 60) + 5
    ax2.set_ylim(ymin, ymax)
    ax2.set_ylabel("Swing")
    ax2.text(0.995, 0.06, f"Swing {info['swing']:.2f}", transform=ax2.transAxes,
             ha="right", fontsize=10, color="#3B3320")

    step = max(1, len(d) // 10)
    ticks = np.arange(0, len(d), step)
    ax2.set_xticks(ticks)
    ax2.set_xticklabels([f"{d.index[i]:%Y-%m-%d}" for i in ticks], rotation=0, fontsize=9)
    ax.set_xlim(-1, len(d) + 1)

    fig.savefig(path, dpi=110, facecolor=BG, bbox_inches="tight")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------
def build_message_fa(asset_title: str, unit: str, source: str, i: dict,
                      header_extra: str = "") -> str:
    bull = i["state"] == 1
    trend = "صعودی 🟢" if bull else "نزولی 🔴"
    trail_name = "حمایت متحرک (باند پایین)" if bull else "مقاومت متحرک (باند بالا)"
    side = "بالای" if i["dist_pct"] >= 0 else "زیر"

    L = []
    L.append(f"📊 <b>بررسی روزانه {asset_title}</b>")
    L.append(f"📅 {jalali(i['date'])}  |  {i['date']:%Y-%m-%d}")
    L.append(f"💰 قیمت: <b>{i['close']:,.0f}</b> {unit}  (منبع: {source})")
    if header_extra:
        L.append(header_extra)
    L.append("")
    L.append("━━━ <b>اندیکاتور Robust</b> ━━━")
    L.append(f"روند فعلی: <b>{trend}</b>")
    if i["since"] is not None:
        L.append(f"مدت ماندن در این روند: {i['since']} کندل روزانه")
    L.append(f"{trail_name}: {i['trail']:,.0f}")
    if i["x0"]:
        L.append(f"فاصله قیمت از آن: {abs(i['dist_pct']):.2f}٪ ({side} باند) ≈ {abs(i['dist_x0']):.2f} برابر رنج x0")
    L.append(f"خط میانی: {i['mid']:,.0f}")
    if i["pending"]:
        nxt = "نزولی" if bull else "صعودی"
        L.append("")
        L.append(f"⚠️ آخرین مقدار از باند عبور کرده است؛ طبق منطق اندیکاتور "
                 f"تغییر روند به <b>{nxt}</b> در به‌روزرسانی بعدی ثبت می‌شود.")
    else:
        sign = "زیر" if bull else "بالای"
        L.append(f"سطح تقریبی تغییر روند: {sign} {i['flip_level']:,.0f}")

    if i["flips"]:
        L.append("")
        L.append("آخرین تغییر روندها:")
        for f in i["flips"]:
            arrow = "🟢 صعودی" if f["dir"] == 1 else "🔴 نزولی"
            L.append(f"• {jalali(f['break_date'])} ({f['break_date']:%Y-%m-%d}) → {arrow} | {f['break_close']:,.0f}")

    L.append("")
    L.append("━━━ <b>اندیکاتور Swing</b> ━━━")
    zone = {"above60": "بالای سطح ۶۰", "below40": "زیر سطح ۴۰", "mid": "بین ۴۰ و ۶۰"}[i["zone"]]
    slope = "در حال افزایش ↗️" if i["swing"] > i["swing_prev"] else "در حال کاهش ↘️"
    L.append(f"مقدار Swing: <b>{i['swing']:.2f}</b> (دیروز {i['swing_prev']:.2f}) – {slope}")
    L.append(f"موقعیت: {zone}")
    L.append(f"RSI(14) خام: {i['rsi']:.2f}")
    return "\n".join(L)


# ----------------------------------------------------------------------------
def _post(url, **kw):
    for attempt in range(3):
        try:
            r = requests.post(url, timeout=60, **kw)
            if r.ok:
                return r
            print("Telegram error:", r.status_code, r.text[:200], file=sys.stderr)
        except requests.RequestException as e:
            print("Telegram request failed:", e, file=sys.stderr)
        time.sleep(3 * (attempt + 1))
    raise RuntimeError("Telegram send failed after 3 attempts")


def send_photo(token, chat_id, path, caption=""):
    with open(path, "rb") as f:
        _post(f"https://api.telegram.org/bot{token}/sendPhoto",
              data={"chat_id": chat_id, "caption": caption[:1000]},
              files={"photo": f})


def send_text(token, chat_id, text, limit=4000):
    chunks, cur = [], ""
    for line in text.split("\n"):
        if len(cur) + len(line) + 1 > limit:
            chunks.append(cur)
            cur = ""
        cur += line + "\n"
    if cur.strip():
        chunks.append(cur)
    for ch in chunks:
        _post(f"https://api.telegram.org/bot{token}/sendMessage",
              data={"chat_id": chat_id, "text": ch, "parse_mode": "HTML",
                    "disable_web_page_preview": True})
