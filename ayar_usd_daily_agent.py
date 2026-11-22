"""
SAINVEST_ | عیار (Gold ETF) — daily risk & valuation agent  (image + short Persian caption)
=======================================================================================
Needs: ayar_common.py (same folder).   Env: BOT_TOKEN, CHAT_ID  (optional DRY_RUN=1)

1) Valuation vs USD  (logic of the original fezar/USD polynomial-regression script, made more robust)
     - regression in LOG space: log(Ayar) ~ poly(log(USD)); degree 1..3 chosen by BIC
       (max-R² always picks the highest degree = over-fit)
     - deviation % = Ayar / fair value - 1 ;  Z-score is WALK-FORWARD (fit only on past data)
     - Engle-Granger cointegration p-value + residual half-life = "is the relationship stable?"
2) Risk zones from the distance to the 19-day average (%)
     - zone cut-offs = expanding percentiles (25/75/90) of PAST distances only
     - forward-return stats per zone use non-overlapping samples (honest n)
     - price levels of the low-risk / high-risk zones for tomorrow's decision
Telegram: ONE chart + short caption (no long text).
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

CHART_FILE = "ayar_usd_daily.png"
DEGREES = [1, 2, 3]
WF_MIN = 120
HORIZONS = (10, 20)
LAST_N = 260
log = logging.getLogger("ayar_usd")


# ----------------------------------------------------------------------------
def load():
    ay, s1 = C.get_ayar()
    usd, s2 = C.get_usd()
    df = pd.concat([ay.rename("ayar"), usd.rename("usd")], axis=1, join="inner").dropna()
    if len(df) < C.MIN_OBS:
        raise RuntimeError(f"Joint history too short: {len(df)} rows (need {C.MIN_OBS})")
    return df, ay, s1, s2


def half_life(res):
    b = np.polyfit(res[:-1], res[1:], 1)[0]
    return float(-math.log(2) / math.log(b)) if 0 < b < 1 else float("nan")


def coint_p(y, x):
    try:
        from statsmodels.tsa.stattools import coint
        return float(coint(y, x)[1])
    except Exception:  # noqa: BLE001
        return float("nan")


def valuation(df):
    y = np.log(df["ayar"].values)
    x = np.log(df["usd"].values)
    xs = (x - x.mean()) / x.std()
    n = len(y)
    fits = {}
    for d in DEGREES:
        coef = np.polyfit(xs, y, d)
        res = y - np.polyval(coef, xs)
        rss = float((res ** 2).sum())
        fits[d] = {"coef": coef, "res": res,
                   "r2": 1 - rss / float(((y - y.mean()) ** 2).sum()),
                   "bic": n * math.log(rss / n) + (d + 1) * math.log(n)}
    deg = min(fits, key=lambda k: fits[k]["bic"])
    f = fits[deg]
    res = f["res"]
    sd = float(res.std(ddof=1))

    z_wf = np.full(n, np.nan)                       # walk-forward Z (no lookahead)
    for i in range(WF_MIN, n):
        c = np.polyfit(xs[:i], y[:i], deg)
        r_tr = y[:i] - np.polyval(c, xs[:i])
        s = r_tr.std(ddof=1)
        if s > 0:
            z_wf[i] = ((y[i] - np.polyval(c, xs[i])) - r_tr.mean()) / s
    z_wf = pd.Series(z_wf, index=df.index)
    z_in = pd.Series((res - res.mean()) / sd, index=df.index)

    fair = pd.Series(np.exp(y - res), index=df.index)
    dev = pd.Series((np.exp(res) - 1) * 100, index=df.index)
    z_now = z_wf.iloc[-1] if not np.isnan(z_wf.iloc[-1]) else z_in.iloc[-1]
    usd_s = df["usd"]
    return {
        "deg": deg, "r2": f["r2"], "fits": fits, "fair": fair, "dev": dev, "sd_pct": (math.exp(sd) - 1) * 100,
        "z_wf": z_wf, "z_in": z_in, "z": float(z_now),
        "half_life": half_life(res), "coint_p": coint_p(y, x),
        "edge": bool(usd_s.iloc[-1] >= usd_s.quantile(.98) or usd_s.iloc[-1] <= usd_s.quantile(.02)),
        "analogs": C.analog_stats(z_wf, df["ayar"], float(z_now), HORIZONS),
    }


# ----------------------------------------------------------------------------
def make_chart(df, rz, va, path=CHART_FILE):
    c = rz["cur"]
    vfa, _, ven, vcol = C.valuation_label(va["z"])
    zcol = C.ZONES_COLOR[c["zone"]]

    fig = plt.figure(figsize=(16, 15), facecolor="white")
    gs = GridSpec(3, 2, figure=fig, height_ratios=[3.1, 2.2, 2.2], hspace=0.38, wspace=0.16)

    ax1 = fig.add_subplot(gs[0, :])
    C.plot_price_zones(ax1, rz, "Ayar (Gold ETF)", LAST_N)

    ax2 = fig.add_subplot(gs[1, 0])
    C.plot_dist(ax2, rz, LAST_N)

    ax3 = fig.add_subplot(gs[1, 1])
    dv = va["dev"].iloc[-LAST_N:]
    sd = va["sd_pct"]
    ax3.axhspan(2 * sd, 8 * sd, color="#c0392b", alpha=.10)
    ax3.axhspan(sd, 2 * sd, color="#e67e22", alpha=.12)
    ax3.axhspan(-2 * sd, -sd, color="#27ae60", alpha=.12)
    ax3.axhspan(-8 * sd, -2 * sd, color="#1e8449", alpha=.10)
    ax3.plot(dv.index, dv, color="#1f3b73", lw=1.8)
    for k in (-2, -1, 1, 2):
        ax3.axhline(k * sd, color="grey", ls=":", lw=1)
    ax3.axhline(0, color="black", lw=1)
    ax3.scatter([dv.index[-1]], [dv.iloc[-1]], s=110, color=vcol, edgecolor="black", zorder=6)
    lim = max(abs(dv).max(), 2.4 * sd) * 1.1
    ax3.set_ylim(-lim, lim)
    ax3.set_title(f"Ayar vs USD-implied fair value (%)   |   {dv.iloc[-1]:+.1f}%  Z={va['z']:+.2f}  ({ven})",
                  fontsize=12.5, fontweight="bold")
    ax3.grid(alpha=.3)

    ax4 = fig.add_subplot(gs[2, 0])
    C.zone_table(ax4, rz)

    ax5 = fig.add_subplot(gs[2, 1])
    ax5.axis("off")
    cp = va["coint_p"]
    stab = ("n/a" if np.isnan(cp) else ("stable" if cp < 0.05 else "weak" if cp < 0.15 else "NOT stable"))
    lines = [
        f"Date {c['date'].date()}   Ayar {c['price']:,.0f}   SMA{C.SMA_WINDOW} {c['sma']:,.0f}",
        f"Distance from SMA{C.SMA_WINDOW}: {c['dist']:+.2f}%   (percentile {c['pct_rank']:.0f})",
        f"ZONE: {C.ZONES_EN[c['zone']]}",
        f"  low-risk up to    {c['low_max']:>12,.0f}",
        f"  high-risk from    {c['high_min']:>12,.0f}",
        f"  extreme from      {c['extreme_min']:>12,.0f}",
        "",
        f"USD model: log-poly deg {va['deg']}  R²={va['r2']:.3f}",
        f"Fair value {va['fair'].iloc[-1]:,.0f}  ->  {va['dev'].iloc[-1]:+.1f}%  (Z walk-fwd {va['z']:+.2f})",
        f"Relationship: {stab} (coint p={cp:.3f})" if not np.isnan(cp) else "Relationship: n/a",
        f"Residual half-life: " + (f"{va['half_life']:.0f} days" if not np.isnan(va['half_life']) else "n/a"),
    ]
    if va["edge"]:
        lines += ["", "! USD at edge of historical range -> extrapolation"]
    ax5.text(0, 1, "\n".join(lines), va="top", family="monospace", fontsize=10.5,
             bbox=dict(boxstyle="round,pad=0.6", facecolor=zcol, alpha=0.12, edgecolor=zcol))

    fig.suptitle("SAINVEST_  |  Ayar daily risk & valuation   |   Data: TSETMC (Ayar), TGJU (USD)",
                 fontsize=17, fontweight="bold", y=0.95)
    fig.text(0.5, 0.075, "Statistical analysis of historical data — not investment advice. "
             "Risk is from a buyer's view: far above SMA19 = stretched, at/below SMA19 = pull-back.",
             ha="center", fontsize=9, color="#555")
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def caption(rz, va, df):
    c = rz["cur"]
    vfa, vem, _, _ = C.valuation_label(va["z"])
    out = va["analogs"].get(10, {})
    z_out = C.zone_outlook(rz, 10)
    lines = [
        f"🥇 <b>عیار | تحلیل روزانه</b> · {C.jalali(c['date'].date())}",
        f"💰 {c['price']:,.0f} | فاصله از میانگین {C.SMA_WINDOW} روزه: <b>{c['dist']:+.1f}٪</b>",
        f"{C.ZONES_EMOJI[c['zone']]} محدوده ریسک: <b>{C.ZONES_FA[c['zone']]}</b>",
        f"📐 نسبت به دلار: <b>{vfa}</b> ({va['dev'].iloc[-1]:+.1f}٪ از ارزش منصفانه)",
    ]
    if z_out:
        lines.append(f"📊 در این محدوده، ۱۰ روز بعد: میانگین {z_out['mean']:+.1f}٪ | احتمال رشد {z_out['p_up']:.0f}٪")
    lines.append(f"🎯 کم‌ریسک تا {c['low_max']:,.0f} | پرریسک از {c['high_min']:,.0f}")
    sd = C.stale_days(c["date"])
    if sd > 4:
        lines.append(f"⚠️ آخرین داده {sd} روز قبل است")
    return "\n".join(lines)


def run(df, ay, s1, s2):
    rz = C.risk_zones(ay)
    va = valuation(df)
    make_chart(df, rz, va)
    cap = caption(rz, va, df)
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
                C.tg_text(f"⚠️ ایجنت عیار با خطا مواجه شد:\n{type(e).__name__}: {e}"[:3500])
            except Exception:  # noqa: BLE001
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
