"""
SAINVEST_ | نسبت عیار / کارا — daily ratio agent  (image + short Persian caption)
===============================================================================
Needs: ayar_common.py (same folder).   Env: BOT_TOKEN, CHAT_ID  (optional DRY_RUN=1)

Logic of the original research script (ratio = Ayar / Kara, degree-2 polynomial on time,
deviation %, ±1σ/±2σ zones) with these improvements:
     - regression in LOG space (deviation = true % distance, stable bands)
     - Z-score is WALK-FORWARD (fit on past data only); analog backtest uses non-overlapping samples
     - distance of the ratio from its 19-day average (%) with risk zones (past-only percentile cut-offs)
     - Ayar's own distance from SMA19 shown too
Telegram: ONE chart + short caption.
"""

import sys
import math
import logging

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import ayar_common as C

CHART_FILE = "ayar_kara_daily.png"
DEGREE = 2
WF_MIN = 120
HORIZONS = (10, 20)
LAST_N = 260
log = logging.getLogger("ayar_kara")


def load():
    ay, s1 = C.get_ayar()
    ka, s2 = C.get_kara()
    df = pd.concat([ay.rename("ayar"), ka.rename("kara")], axis=1, join="inner").dropna()
    if len(df) < C.MIN_OBS:
        raise RuntimeError(f"Joint history too short: {len(df)} rows (need {C.MIN_OBS})")
    df["ratio"] = df["ayar"] / df["kara"]
    return df, ay, s1, s2


def valuation(df):
    y = np.log(df["ratio"].values)
    n = len(y)
    t = np.arange(n, dtype=float)
    ts = (t - t.mean()) / t.std()
    coef = np.polyfit(ts, y, DEGREE)
    res = y - np.polyval(coef, ts)
    sd = float(res.std(ddof=1))
    rss = float((res ** 2).sum())
    r2 = 1 - rss / float(((y - y.mean()) ** 2).sum())

    z_wf = np.full(n, np.nan)
    for i in range(WF_MIN, n):
        c = np.polyfit(ts[:i], y[:i], DEGREE)
        r_tr = y[:i] - np.polyval(c, ts[:i])
        s = r_tr.std(ddof=1)
        if s > 0:
            z_wf[i] = ((y[i] - np.polyval(c, ts[i])) - r_tr.mean()) / s
    z_wf = pd.Series(z_wf, index=df.index)
    z_in = pd.Series((res - res.mean()) / sd, index=df.index)
    z_now = z_wf.iloc[-1] if not np.isnan(z_wf.iloc[-1]) else z_in.iloc[-1]

    fit = pd.Series(np.exp(y - res), index=df.index)
    return {
        "fit": fit, "sd": sd, "r2": r2, "z_wf": z_wf, "z_in": z_in, "z": float(z_now),
        "dev": pd.Series((np.exp(res) - 1) * 100, index=df.index),
        "analogs": C.analog_stats(z_wf, df["ratio"], float(z_now), HORIZONS),
    }


def make_chart(df, rz, rz_ay, va, path=CHART_FILE):
    c = rz["cur"]
    vfa, _, ven, vcol = C.valuation_label(va["z"])
    zcol = C.ZONES_COLOR[c["zone"]]

    fig = plt.figure(figsize=(16, 15), facecolor="white")
    gs = GridSpec(3, 2, figure=fig, height_ratios=[3.1, 2.4, 2.2], hspace=0.38, wspace=0.16)

    ax1 = fig.add_subplot(gs[0, :])
    C.plot_price_zones(ax1, rz, "Ayar / Kara ratio", LAST_N)

    ax2 = fig.add_subplot(gs[1, 0])
    C.plot_dist(ax2, rz, LAST_N)

    ax3 = fig.add_subplot(gs[1, 1])
    r, fit, sd = df["ratio"], va["fit"], va["sd"]
    ax3.plot(r.index, r, color="#1f3b73", lw=1.8, label="Ratio")
    ax3.plot(fit.index, fit, color="#d62728", lw=2.6, label=f"Poly{DEGREE} fit (log, R²={va['r2']:.3f})")
    for k, col, a in ((1, "#f39c12", .14), (2, "#e74c3c", .08)):
        ax3.fill_between(fit.index, fit * math.exp(-k * sd), fit * math.exp(k * sd), color=col, alpha=a,
                         label=f"±{k}σ")
    ax3.scatter([r.index[-1]], [r.iloc[-1]], s=110, color=vcol, edgecolor="black", zorder=6)
    ax3.set_title(f"Ratio vs regression   |   {va['dev'].iloc[-1]:+.1f}%  Z={va['z']:+.2f}  ({ven})",
                  fontsize=12.5, fontweight="bold")
    ax3.legend(fontsize=8.5, loc="upper left")
    ax3.grid(alpha=.3)

    ax4 = fig.add_subplot(gs[2, 0])
    C.zone_table(ax4, rz)

    ax5 = fig.add_subplot(gs[2, 1])
    ax5.axis("off")
    ca = rz_ay["cur"]
    lines = [
        f"Date {c['date'].date()}   Ayar {df['ayar'].iloc[-1]:,.0f}   Kara {df['kara'].iloc[-1]:,.0f}",
        f"Ratio {c['price']:.3f}   SMA{C.SMA_WINDOW} {c['sma']:.3f}",
        f"Ratio distance from SMA{C.SMA_WINDOW}: {c['dist']:+.2f}%  ->  {C.ZONES_EN[c['zone']]}",
        f"  low-risk up to {c['low_max']:.3f} | high-risk from {c['high_min']:.3f}",
        f"Ayar distance from SMA{C.SMA_WINDOW}: {ca['dist']:+.2f}%  ->  {C.ZONES_EN[ca['zone']]}",
        "",
        f"Regression: poly{DEGREE} on log-ratio, R²={va['r2']:.3f}",
        f"Fair ratio {va['fit'].iloc[-1]:.3f}  ->  {va['dev'].iloc[-1]:+.1f}%  (Z walk-fwd {va['z']:+.2f})",
        "",
        "Analogs (similar Z, non-overlapping):",
    ]
    for h in HORIZONS:
        s = va["analogs"][h]
        lines.append(f"  {h:>2}d: mean {s['mean']:+.2f}% | P(up) {s['p_up']:.0f}% | n={s['n']}" if "mean" in s
                     else f"  {h:>2}d: insufficient sample (n={s['n']})")
    ax5.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=10.2,
             bbox=dict(boxstyle="round,pad=0.6", facecolor=zcol, alpha=0.12, edgecolor=zcol))

    fig.suptitle("SAINVEST_  |  Ayar / Kara ratio — daily   |   Data: TSETMC",
                 fontsize=17, fontweight="bold", y=0.95)
    fig.text(0.5, 0.075, "Statistical analysis of historical data — not investment advice. "
             "High ratio = Ayar rich vs Kara; low ratio = Ayar cheap vs Kara.",
             ha="center", fontsize=9, color="#555")
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def caption(df, rz, rz_ay, va):
    c, ca = rz["cur"], rz_ay["cur"]
    vfa, _, _, _ = C.valuation_label(va["z"])
    # ratio up => Ayar rich vs Kara
    side = "گران‌تر" if va["dev"].iloc[-1] > 0 else "ارزان‌تر"
    z_out = C.zone_outlook(rz, 10)
    lines = [
        f"⚖️ <b>نسبت عیار / کارا</b> · {C.jalali(c['date'].date())}",
        f"نسبت: {c['price']:.2f} | فاصله از میانگین {C.SMA_WINDOW} روزه: <b>{c['dist']:+.1f}٪</b>",
        f"{C.ZONES_EMOJI[c['zone']]} محدوده ریسک نسبت: <b>{C.ZONES_FA[c['zone']]}</b>",
        f"📐 عیار نسبت به کارا <b>{vfa}</b> ({abs(va['dev'].iloc[-1]):.1f}٪ {side} از روند)",
        f"🥇 عیار: {ca['dist']:+.1f}٪ از میانگین {C.SMA_WINDOW} روزه — {C.ZONES_FA[ca['zone']]}",
    ]
    if z_out:
        lines.append(f"📊 در این محدوده، ۱۰ روز بعد: میانگین {z_out['mean']:+.1f}٪ | احتمال افزایش نسبت {z_out['p_up']:.0f}٪")
    sd = C.stale_days(c["date"])
    if sd > 4:
        lines.append(f"⚠️ آخرین داده {sd} روز قبل است")
    return "\n".join(lines)


def run(df, ay, s1, s2):
    rz = C.risk_zones(df["ratio"])
    rz_ay = C.risk_zones(ay)
    va = valuation(df)
    make_chart(df, rz, rz_ay, va)
    cap = caption(df, rz, rz_ay, va)
    print(cap)
    if C.DRY_RUN:
        return
    C.tg_photo(CHART_FILE, cap)


def main():
    logging.basicConfig(level=logging.INFO)
    try:
        df, ay, s1, s2 = load()
        run(df, ay, s1, s2)
    except Exception as e:  # noqa: BLE001
        log.exception("agent failed")
        if C.BOT_TOKEN and C.CHAT_ID and not C.DRY_RUN:
            try:
                C.tg_text(f"⚠️ ایجنت عیار/کارا با خطا مواجه شد:\n{type(e).__name__}: {e}"[:3500])
            except Exception:  # noqa: BLE001
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
