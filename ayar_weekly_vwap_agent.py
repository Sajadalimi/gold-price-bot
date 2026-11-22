# -*- coding: utf-8 -*-
"""
SAINVEST_ | عیار — Distance from WEEKLY VWAP (%) : cheap / expensive zones   (daily, image + short caption)
=========================================================================================================
Needs: ayar_common.py (same folder).   Env: BOT_TOKEN, CHAT_ID  (optional: SYMBOL, LAST_N, DRY_RUN=1)

Logic (same idea as the research snippet: Price vs Weekly VWAP and Diff % = (Close / VWAP - 1) * 100)
  * Week = Iranian trading week, starting Saturday.
  * Weekly VWAP = week-to-date, reset every week:   sum(traded value) / sum(volume)
        - exact when oxtapus returns traded value;  otherwise  sum(typical price * volume) / sum(volume)
        - sanity check: if value/volume disagrees with the close price (e.g. adjusted vs unadjusted
          prices) the agent falls back to typical price and says so in the chart.
  * Distance % = (Close / Weekly VWAP - 1) * 100
  * Zones: very cheap / cheap / fair / expensive / very expensive from the 10/25/75/90th percentiles of
    PAST distances on the SAME trading day of the week (day-1 distances are naturally tiny,
    day-5 distances are wide, so a single threshold would be wrong). Cut-offs use only past data.
  * Forward 5/10-day returns per zone (non-overlapping samples) show whether the zones really worked.
Telegram: ONE chart + short Persian caption.
"""

import sys
import math
import logging
import datetime as dt

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

import os
import ayar_common as C

SYMBOL = os.getenv("SYMBOL", "عیار")
NAME_EN = {"عیار": "Ayar"}.get(SYMBOL, SYMBOL)
LAST_N = int(os.getenv("LAST_N", "120"))
MIN_K = 30                    # min past observations per weekday-of-week to form cut-offs
QS = (0.10, 0.25, 0.75, 0.90)
HS = (5, 10)
log = logging.getLogger("weekly_vwap")

ZFA = ["خیلی ارزان", "ارزان", "نرمال", "گران", "خیلی گران"]
ZEN = ["VERY CHEAP", "CHEAP", "FAIR", "EXPENSIVE", "VERY EXPENSIVE"]
ZEM = ["🟢🟢", "🟢", "⚪", "🟠", "🔴"]
ZCOL = ["#1e8449", "#27ae60", "#95a5a6", "#e67e22", "#c0392b"]
CREAM, INK, GRID, MUTED, GOLD, BLUE = "#FAF5E9", "#1F2933", "#E8DFCB", "#8A8473", "#D9A400", "#0B8BD9"


# ----------------------------------------------------------------------------
# DATA + VWAP
# ----------------------------------------------------------------------------
def build(df):
    d = df.copy()
    if d["volume"].isna().all():
        raise RuntimeError("oxtapus returned no volume column - weekly VWAP cannot be computed")
    d = d[d["volume"] > 0].reset_index(drop=True)
    typical = (d["high"] + d["low"] + d["close"]) / 3
    method = "typical price x volume"
    pv = typical * d["volume"]
    if d["value"].notna().mean() > 0.9:
        dvwap = d["value"] / d["volume"]
        ratio = float((dvwap / d["close"]).iloc[-120:].median())
        if abs(ratio - 1) <= 0.05:
            pv = d["value"].fillna(typical * d["volume"])
            method = "traded value / volume"
        else:
            method = f"typical price x volume (value/volume off by {ratio - 1:+.0%})"
    d["pv"] = pv

    wd = d["date"].dt.weekday                                    # Mon=0 ... Sat=5
    d["week"] = d["date"] - pd.to_timedelta((wd - 5) % 7, unit="D")
    d["k"] = d.groupby("week").cumcount() + 1                    # trading day of the week
    d["vwap"] = d.groupby("week")["pv"].cumsum() / d.groupby("week")["volume"].cumsum()
    d["dist"] = (d["close"] / d["vwap"] - 1) * 100
    wk = d.groupby("week").agg(pv=("pv", "sum"), v=("volume", "sum"))
    d["prev_vwap"] = d["week"].map((wk["pv"] / wk["v"]).shift(1))
    return d, method


def zones(d):
    """Cut-offs per weekday-of-week from past data only; zone code 0..4."""
    cut = pd.DataFrame(index=d.index, columns=list(QS), dtype=float)
    for k, g in d.groupby("k"):
        for q in QS:
            cut.loc[g.index, q] = g["dist"].expanding(MIN_K).quantile(q).shift(1)
    ok = cut.notna().all(axis=1)
    code = pd.Series(np.nan, index=d.index)
    x = d["dist"]
    code[ok] = (2 - (x[ok] <= cut[0.25][ok]).astype(int) - (x[ok] <= cut[0.10][ok]).astype(int)
                + (x[ok] > cut[0.75][ok]).astype(int) + (x[ok] > cut[0.90][ok]).astype(int))
    return cut, code


def zone_stats(d, code):
    out = {}
    for z in range(5):
        row = {"days_pct": float((code == z).sum() / max(code.notna().sum(), 1) * 100)}
        for h in HS:
            fwd = ((d["close"].shift(-h) / d["close"] - 1) * 100)
            pos = np.where((code == z).values & fwd.notna().values)[0]
            row[h] = C._summ(fwd.iloc[C._nonoverlap(pos, h)])
        out[z] = row
    return out


def analyze(df):
    d, method = build(df)
    cut, code = zones(d)
    if code.notna().sum() < 100:
        raise RuntimeError(f"history too short for zones ({int(code.notna().sum())} usable days)")
    stats = zone_stats(d, code)
    cur = d.iloc[-1]
    k = int(cur["k"])
    same_k = d[(d["k"] == k)]["dist"]
    c_row = cut.iloc[-1]
    zc = int(code.iloc[-1]) if not np.isnan(code.iloc[-1]) else 2
    v = float(cur["vwap"])
    return {
        "d": d, "cut": cut, "code": code, "stats": stats, "method": method, "k": k, "zone": zc,
        "price": float(cur["close"]), "vwap": v, "dist": float(cur["dist"]), "date": cur["date"],
        "prev_vwap": float(cur["prev_vwap"]) if not np.isnan(cur["prev_vwap"]) else float("nan"),
        "pct_rank": float((same_k <= cur["dist"]).mean() * 100),
        "levels": {q: v * (1 + float(c_row[q]) / 100) for q in QS},
        "cutnow": {q: float(c_row[q]) for q in QS},
        "same_k": same_k,
    }


# ----------------------------------------------------------------------------
# CHART
# ----------------------------------------------------------------------------
def render(a, out, now):
    d = a["d"]
    w = d.iloc[-LAST_N:].reset_index(drop=True)
    cut = a["cut"].iloc[-LAST_N:].reset_index(drop=True)
    code = a["code"].iloc[-LAST_N:].reset_index(drop=True)
    m = len(w)
    x = np.arange(m)
    z = a["zone"]
    zc = ZCOL[z]

    fig = plt.figure(figsize=(16, 13.5), facecolor=CREAM)
    gs = GridSpec(3, 2, figure=fig, height_ratios=[4.2, 2.5, 2.9], hspace=0.30, wspace=0.14)
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, :], sharex=ax1)
    ax3 = fig.add_subplot(gs[2, 0])
    ax4 = fig.add_subplot(gs[2, 1])
    for ax in (ax1, ax2, ax3, ax4):
        ax.set_facecolor(CREAM)
        ax.grid(color=GRID, lw=.8)
        for s in ax.spines.values():
            s.set_color(GRID)
    for ax in (ax1, ax2):
        ax.yaxis.tick_right()
        ax.yaxis.set_label_position("right")

    # ---- panel 1: price vs weekly VWAP (reset every week) -------------------
    weeks = list(dict.fromkeys(w["week"]))
    for i, wk in enumerate(weeks):
        idx = np.where(w["week"].values == wk)[0]
        lo, hi = idx[0] - .5, idx[-1] + .5
        if i % 2 == 0:
            for ax in (ax1, ax2):
                ax.axvspan(lo, hi, color="#F1E9D3", alpha=.55, zorder=0)
        xs, pr, vw = x[idx], w["close"].values[idx], w["vwap"].values[idx]
        ax1.plot(xs, vw, color=BLUE, lw=2.6, zorder=3, solid_capstyle="round")
        ax1.fill_between(xs, pr, vw, where=pr >= vw, color=ZCOL[4], alpha=.20, interpolate=True, zorder=1)
        ax1.fill_between(xs, pr, vw, where=pr < vw, color=ZCOL[1], alpha=.22, interpolate=True, zorder=1)
    ax1.plot(x, w["close"], color=INK, lw=2.0, zorder=4)
    ax1.scatter(x, w["close"], c=[ZCOL[int(c)] if not np.isnan(c) else MUTED for c in code], s=26, zorder=5,
                edgecolor=INK, linewidths=.4)
    ax1.scatter([m - 1], [a["price"]], s=190, color=zc, edgecolor=INK, linewidths=1.4, zorder=7)
    ax1.annotate(f"{a['price']:,.0f}", (m - 1, a["price"]), textcoords="offset points", xytext=(-12, 14),
                 ha="right", fontsize=12, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=.9, edgecolor="none"))
    lo_y, hi_y = w["close"].min(), w["close"].max()
    pad = (hi_y - lo_y) * .12
    ax1.set_ylim(lo_y - pad, hi_y + pad * 1.6)

    card = [f"Price          {a['price']:,.0f}",
            f"Weekly VWAP    {a['vwap']:,.0f}",
            f"Distance       {a['dist']:+.2f}%",
            f"Zone           {ZEN[z]}",
            f"Same-weekday percentile  {a['pct_rank']:.0f}"]
    ax1.text(0.012, 0.975, "\n".join(card), transform=ax1.transAxes, va="top", ha="left", fontsize=12,
             family="monospace", color=INK, zorder=10,
             bbox=dict(boxstyle="round,pad=0.6", facecolor="white", edgecolor=zc, linewidth=2, alpha=.93))
    ax1.legend(handles=[Line2D([0], [0], color=INK, lw=2, label="Close"),
                        Line2D([0], [0], color=BLUE, lw=2.6, label="Weekly VWAP (week-to-date)"),
                        Patch(color=ZCOL[4], alpha=.3, label="Price above VWAP"),
                        Patch(color=ZCOL[1], alpha=.3, label="Price below VWAP")],
               loc="upper right", ncol=4, fontsize=10, framealpha=.93)
    ax1.set_ylabel("Price")
    ax1.set_title(f"{NAME_EN} · Price vs Weekly VWAP · EOD {now.strftime('%Y-%m-%d %H:%M')}",
                  loc="left", fontsize=20, fontweight="bold", color=INK)

    # ---- panel 2: distance bars coloured by zone ---------------------------
    bar_cols = [ZCOL[int(c)] if not np.isnan(c) else "#cfcfcf" for c in code]
    ax2.bar(x, w["dist"], color=bar_cols, width=.82, zorder=3)
    for q, col in ((0.90, ZCOL[4]), (0.75, ZCOL[3]), (0.25, ZCOL[1]), (0.10, ZCOL[0])):
        yv = a["cutnow"][q]
        ax2.hlines(yv, m - 6.5, m + 0.6, color=col, ls="--", lw=1.6, zorder=6)
        ax2.text(m + 0.9, yv, f"P{int(q * 100)}  {yv:+.1f}%", color=col, fontsize=9.5, va="center",
                 fontweight="bold")
    ax2.axhline(0, color=INK, lw=1)
    ax2.scatter([m - 1], [a["dist"]], s=90, color=zc, edgecolor=INK, zorder=6)
    ax2.set_ylabel("Distance from VWAP (%)")
    ax2.set_title(f"Distance from Weekly VWAP (%)   |   now {a['dist']:+.2f}%  ->  {ZEN[z]}", loc="left",
                  fontsize=13.5, fontweight="bold")
    ax2.legend(handles=[Patch(color=ZCOL[i], label=ZEN[i].title()) for i in range(5)] +
                       [Line2D([0], [0], color=MUTED, ls="--", lw=1.6, label="Today's cut-offs (this weekday)")],
               loc="upper left", ncol=6, fontsize=8.8, framealpha=.93)
    step = max(1, m // 9)
    tv = list(range(m - 1, -1, -step))[::-1]
    ax2.set_xticks(tv)
    ax2.set_xticklabels([C.jalali(w["date"].iloc[i].date()) for i in tv])
    plt.setp(ax1.get_xticklabels(), visible=False)
    ax1.set_xlim(-1, m + 10)

    # ---- panel 3 left: distribution on the same weekday ---------------------
    hist = a["same_k"].values
    bins = np.linspace(np.percentile(hist, 0.5), np.percentile(hist, 99.5), 41)
    cnt, edges = np.histogram(hist, bins=bins)
    mids = (edges[:-1] + edges[1:]) / 2
    cn = a["cutnow"]

    def zof(v):
        return 2 - int(v <= cn[0.25]) - int(v <= cn[0.10]) + int(v > cn[0.75]) + int(v > cn[0.90])

    ax3.bar(mids, cnt, width=(edges[1] - edges[0]) * .92, color=[ZCOL[zof(v)] for v in mids], alpha=.85, zorder=3)
    ax3.axvline(a["dist"], color=INK, lw=2.4, zorder=5)
    ax3.annotate(f"now {a['dist']:+.2f}%", (a["dist"], cnt.max() * .97), textcoords="offset points",
                 xytext=(8, -4), fontsize=11, fontweight="bold", va="top")
    ax3.set_title(f"Distribution on trading day {a['k']} of the week  (n={len(hist)})", loc="left",
                  fontsize=12.5, fontweight="bold")
    ax3.set_xlabel("Distance from weekly VWAP (%)")
    ax3.set_ylabel("Days")

    # ---- panel 3 right: what happened next, by zone -------------------------
    ax4.axis("off")
    h1, h2 = HS
    rows = []
    for zz in range(5):
        s = a["stats"][zz]

        def f(h, key, fmt):
            return fmt.format(s[h][key]) if key in s[h] else "n/a"

        rows.append([ZEN[zz].title(), f"{s['days_pct']:.0f}%", f(h1, "mean", "{:+.2f}%"), f(h1, "p_up", "{:.0f}%"),
                     f(h1, "p05", "{:+.1f}%"), f(h2, "mean", "{:+.2f}%"), f(h2, "p05", "{:+.1f}%"), str(s[h1]["n"])])
    tbl = ax4.table(cellText=rows, colLabels=["Zone", "Days", f"{h1}d avg", f"{h1}d up%", f"{h1}d tail",
                                              f"{h2}d avg", f"{h2}d tail", "n"],
                    colWidths=[.22, .09, .12, .11, .12, .12, .12, .07], loc="upper center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 2.0)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2f5597")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor(ZCOL[r - 1] + ("66" if r - 1 == z else "22"))
            if r - 1 == z:
                cell.set_text_props(weight="bold")
    ax4.set_title("What happened next, by zone  (avg = mean return, up% = P(gain), tail = worst 5%)", loc="left",
                  fontsize=11.5, fontweight="bold")
    lv = a["levels"]
    note = (f"Price levels at this week's VWAP ({a['vwap']:,.0f}):\n"
            f"  cheap up to   {lv[0.25]:,.0f}   (very cheap < {lv[0.10]:,.0f})\n"
            f"  expensive from {lv[0.75]:,.0f}  (very expensive > {lv[0.90]:,.0f})")
    if not np.isnan(a["prev_vwap"]):
        note += f"\nPrevious-week VWAP: {a['prev_vwap']:,.0f}  ({(a['price'] / a['prev_vwap'] - 1) * 100:+.2f}%)"
    ax4.text(0.0, 0.17, note, transform=ax4.transAxes, va="top", family="monospace", fontsize=10.2,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white", edgecolor=GRID))

    fig.text(0.012, 0.008, f"VWAP = {a['method']}, reset every Saturday · zones use past data only · "
             "Data: TSETMC via oxtapus · not investment advice", fontsize=9.3, color=MUTED)
    fig.text(0.99, 0.008, "SAINVEST_", fontsize=15, color=GOLD, ha="right", fontweight="bold")
    fig.savefig(out, dpi=130, bbox_inches="tight", facecolor=CREAM)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------
def caption(a):
    z = a["zone"]
    lv = a["levels"]
    s = a["stats"][z][5]
    lines = [
        f"📊 <b>{SYMBOL} | فاصله از VWAP هفتگی</b> · {C.jalali(a['date'].date())}",
        f"💰 قیمت {a['price']:,.0f} | VWAP هفتگی {a['vwap']:,.0f}",
        f"{ZEM[z]} فاصله: <b>{a['dist']:+.2f}٪</b> → <b>{ZFA[z]}</b>",
    ]
    if "mean" in s:
        lines.append(f"📈 در این منطقه، ۵ کندل بعد: میانگین {s['mean']:+.1f}٪ | احتمال رشد {s['p_up']:.0f}٪")
    lines.append(f"🎯 ارزان تا {lv[0.25]:,.0f} | گران از {lv[0.75]:,.0f}")
    sd = C.stale_days(a["date"])
    if sd > 4:
        lines.append(f"⚠️ آخرین کندل {sd} روز قبل است")
    return "\n".join(lines)


def run():
    now = dt.datetime.now(C.TEHRAN).replace(tzinfo=None)
    df, meta = C.fetch_ohlc(SYMBOL)
    a = analyze(df)
    out = f"weekly_vwap_{NAME_EN}.png"
    render(a, out, now)
    cap = caption(a)
    print(cap)
    log.info("VWAP method: %s | adjusted=%s", a["method"], meta["adjusted"])
    if C.DRY_RUN:
        return
    C.tg_photo(out, cap)


def main():
    logging.basicConfig(level=logging.INFO)
    try:
        run()
    except Exception as e:  # noqa: BLE001
        log.exception("agent failed")
        if C.BOT_TOKEN and C.CHAT_ID and not C.DRY_RUN:
            try:
                C.tg_text(f"⚠️ ایجنت VWAP هفتگی عیار با خطا مواجه شد:\n{type(e).__name__}: {e}"[:3500])
            except Exception:  # noqa: BLE001
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
