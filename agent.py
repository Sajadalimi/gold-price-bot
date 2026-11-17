"""
SAINVEST_ | Daily Coin Relative-Value Agent  (agent.py)
=====================================================
Full coin (تمام‌سکه) vs Half / Quarter coin and vs 18k gold.

Output: ONE professional dashboard image (English chart labels, light theme)
+ a very short Persian caption. No channel handle at the end of the caption.

Method (per pair  alt / full-coin ratio):
  1. Where the ratio sits in its own history  -> percentile + Z-score
  2. "Analog days": past days with a similar ratio -> probability that
     the alt asset beat the full coin over the next 20/30/60 days
  3. Tail risk of picking the alt (10th percentile of relative return)
  4. Edge score = 0.50*P(outperform) + 0.30*cheapness + 0.20*tail-risk score
     (>=55 alt favored, <=45 full coin favored, otherwise neutral)

18k gold is converted to its coin-equivalent intrinsic value
(1 coin = 8.133 g x 0.900 purity = 9.7596 g of 18k), so
ratio 1.0  = coin trades exactly at its gold value, <1.0 = coin carries a bubble.
"""

import os
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch

import algotik_tse as att

log = logging.getLogger("coin_agent")

# ============================================================
# CONFIG
# ============================================================
TEHRAN = ZoneInfo("Asia/Tehran")

BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "2500"))
MIN_OBS = int(os.getenv("MIN_OBS", "250"))
OUT_PATH = os.getenv("OUT_PATH", "coin_report.png")

HORIZONS = [20, 30, 60]
ANALOG_QUANTILE = 0.10      # closest 10% of days by ratio distance
MIN_ANALOGS = 20

W_PROB, W_CHEAP, W_TAIL = 0.50, 0.30, 0.20
ALT_FAVORED, FULL_FAVORED = 55, 45

COIN_GOLD18_EQ_GRAMS = 8.133 * 0.900 / 0.750   # 18k grams inside one coin
AED_USD_PEG = 3.6725

# (key, English label, Persian label, color)
PAIRS = [
    ("rob", "Quarter", "ربع‌سکه", "#D9822B"),
    ("nim", "Half", "نیم‌سکه", "#2F7F79"),
    ("gold18", "Gold 18k", "طلای ۱۸ عیار", "#7A5BA6"),
]

# algotik_tse symbol names differ between versions -> try several
CANDIDATES = {
    "sekeh": ["seke", "sekeh"],
    "rob": ["rob-seke", "rob_sekeh", "rob_seke", "rob-sekeh"],
    "nim": ["nim-seke", "nim_sekeh", "nim_seke", "nim-sekeh"],
    "gold18": ["geram18", "gold-18", "gold_18", "18ayar"],
    "dollar": ["dollar"],
    "derham": ["dirham", "derham"],
}

BG, INK, MUTED, GRID = "#FBF7EE", "#2B2B2B", "#7A746A", "#E6DFD0"
FULL_COLOR = "#3C4A5C"
GREEN, RED = "#2E8B57", "#B5473A"


# ============================================================
# DATA
# ============================================================
def get_series(key):
    """First working symbol name wins. Returns Close series or None."""
    for name in CANDIDATES[key]:
        try:
            df = att.get_currency(
                name=name, limit=LOOKBACK_DAYS, date_format="gregorian",
                ascending=True, progress=False,
            )
            if df is None or len(df) == 0 or "Close" not in df.columns:
                continue
            s = pd.to_numeric(df["Close"], errors="coerce").dropna()
            s.index = pd.to_datetime(s.index).normalize()
            s = s[~s.index.duplicated(keep="last")].sort_index()
            s = s[s > 0]
            if len(s) >= MIN_OBS:
                log.info("%s -> '%s' (%d rows)", key, name, len(s))
                return s
        except Exception as e:  # noqa: BLE001
            log.warning("%s: '%s' failed (%s)", key, name, e)
    log.warning("%s: no working symbol among %s", key, CANDIDATES[key])
    return None


def load_all():
    data = {k: get_series(k) for k in CANDIDATES}
    if data["sekeh"] is None:
        raise RuntimeError("Full coin (seke) data unavailable")
    return data


def normalize_gold18(gold18, sekeh):
    """Convert 18k gram price to coin-equivalent value and fix a x10 unit mismatch."""
    joined = pd.concat([gold18, sekeh], axis=1, join="inner").dropna()
    if joined.empty:
        return None
    ratio = joined.iloc[:, 0] * COIN_GOLD18_EQ_GRAMS / joined.iloc[:, 1]
    med = ratio.median()
    if med > 3:
        log.info("gold18 looks x10 too large -> dividing by 10")
        gold18 = gold18 / 10
    elif med < 0.3:
        log.info("gold18 looks x10 too small -> multiplying by 10")
        gold18 = gold18 * 10
    return gold18 * COIN_GOLD18_EQ_GRAMS


# ============================================================
# ANALYSIS
# ============================================================
def pair_analysis(alt, base):
    """alt / base ratio analysis. alt & base are aligned price Series."""
    ratio = (alt / base).dropna()
    cur = float(ratio.iloc[-1])
    pct = float((ratio <= cur).mean() * 100)
    std = ratio.std()
    z = float((cur - ratio.mean()) / std) if std > 0 else 0.0
    dist = (ratio - cur).abs()

    fwd = {}
    for h in HORIZONS:
        rel = (alt.shift(-h) / alt) / (base.shift(-h) / base) - 1
        tmp = pd.DataFrame({"d": dist, "rel": rel}).dropna()
        if len(tmp) < MIN_ANALOGS * 5:
            fwd[h] = None
            continue
        sample = tmp.loc[tmp["d"] <= tmp["d"].quantile(ANALOG_QUANTILE), "rel"]
        if len(sample) < MIN_ANALOGS:
            fwd[h] = None
            continue
        fwd[h] = {
            "n": len(sample),
            "n_eff": int(len(sample) / h),     # overlapping windows -> honest sample size
            "p_alt": float((sample > 0).mean()),
            "mean": float(sample.mean()),
            "p10": float(sample.quantile(0.10)),
        }

    valid = [v for v in fwd.values() if v]
    p_alt = np.mean([v["p_alt"] for v in valid]) * 100 if valid else 50.0
    tail = (np.clip((np.mean([v["p10"] for v in valid]) + 0.10) / 0.20, 0, 1) * 100) if valid else 50.0
    cheap = 100 - pct                           # low ratio = alt is cheap vs full coin
    edge = W_PROB * p_alt + W_CHEAP * cheap + W_TAIL * tail

    if edge >= ALT_FAVORED:
        verdict = "alt"
    elif edge <= FULL_FAVORED:
        verdict = "full"
    else:
        verdict = "neutral"

    return {
        "ratio": ratio, "cur": cur, "pct": pct, "z": z,
        "fwd": fwd, "edge": float(edge), "verdict": verdict,
    }


def dollar_snapshot(data):
    if data["dollar"] is None or data["derham"] is None:
        return None
    j = pd.concat([data["derham"], data["dollar"]], axis=1, join="inner").dropna()
    if len(j) < MIN_OBS:
        return None
    r = j.iloc[:, 0] / j.iloc[:, 1]
    cur = float(r.iloc[-1])
    return {
        "dev": (cur * AED_USD_PEG - 1) * 100,
        "pct": float((r <= cur).mean() * 100),
    }


def run_analysis(data):
    results = []
    for key, en, fa, color in PAIRS:
        alt = data.get(key)
        if alt is None:
            continue
        if key == "gold18":
            alt = normalize_gold18(alt, data["sekeh"])
            if alt is None:
                continue
        j = pd.concat([alt, data["sekeh"]], axis=1, join="inner").dropna()
        if len(j) < MIN_OBS:
            log.warning("%s: not enough overlap with full coin", key)
            continue
        a = pair_analysis(j.iloc[:, 0], j.iloc[:, 1])
        a.update(key=key, en=en, fa=fa, color=color)
        results.append(a)
    if not results:
        raise RuntimeError("No pair could be analysed")
    return results


# ============================================================
# CHART
# ============================================================
VERDICT_TXT = {"alt": "{} favored", "full": "Full coin favored", "neutral": "No clear edge"}


def verdict_text(r):
    return VERDICT_TXT[r["verdict"]].format(r["en"])


def verdict_color(r):
    return {"alt": r["color"], "full": FULL_COLOR, "neutral": MUTED}[r["verdict"]]


def style_axis(ax):
    ax.set_facecolor(BG)
    ax.grid(True, color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def draw_cards(ax, results):
    ax.set_xlim(0, len(results))
    ax.set_ylim(0, 1)
    ax.axis("off")
    for i, r in enumerate(results):
        ax.add_patch(FancyBboxPatch(
            (i + 0.03, 0.04), 0.94, 0.92, boxstyle="round,pad=0.0,rounding_size=0.04",
            fc="white", ec=GRID, lw=1.2, transform=ax.transData))
        ax.add_patch(FancyBboxPatch(
            (i + 0.03, 0.04), 0.018, 0.92, boxstyle="square,pad=0",
            fc=r["color"], ec="none", transform=ax.transData))
        ax.text(i + 0.09, 0.80, f"{r['en']}  /  Full coin", fontsize=11, color=MUTED, va="center")
        ax.text(i + 0.09, 0.52, verdict_text(r), fontsize=17, fontweight="bold",
                color=verdict_color(r), va="center")
        ax.text(i + 0.09, 0.24,
                f"ratio {r['cur']:.3f}   |   percentile {r['pct']:.0f}   |   Z {r['z']:+.2f}",
                fontsize=10, color=INK, va="center")
        ax.text(i + 0.90, 0.80, f"{r['edge']:.0f}", fontsize=20, fontweight="bold",
                color=verdict_color(r), va="center", ha="right")


def draw_ratio(ax, r):
    s = r["ratio"]
    m, sd = s.mean(), s.std()
    style_axis(ax)
    ax.fill_between(s.index, m - sd, m + sd, color=r["color"], alpha=0.10, lw=0)
    ax.plot(s.index, s.values, color=r["color"], lw=1.6)
    ax.axhline(m, color=MUTED, ls="--", lw=1)
    ax.scatter([s.index[-1]], [s.iloc[-1]], color=INK, s=38, zorder=5)
    ax.set_title(f"{r['en']} / Full ratio", fontsize=11, color=INK, loc="left", fontweight="bold")
    ax.text(0.99, 0.04, "mean ± 1σ", transform=ax.transAxes, ha="right", fontsize=8.5, color=MUTED)


def draw_outperformance(ax, results):
    style_axis(ax)
    n = len(results)
    width = 0.8 / n
    x = np.arange(len(HORIZONS))
    for i, r in enumerate(results):
        vals = [(r["fwd"][h]["p_alt"] * 100) if r["fwd"][h] else np.nan for h in HORIZONS]
        pos = x - 0.4 + width * (i + 0.5)
        bars = ax.bar(pos, np.nan_to_num(vals), width * 0.92, color=r["color"], label=r["en"])
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, (0 if np.isnan(v) else v) + 1.5,
                    "n/a" if np.isnan(v) else f"{v:.0f}%", ha="center", fontsize=9, color=INK)
    ax.axhline(50, color=INK, lw=1, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h} days" for h in HORIZONS])
    ax.set_ylim(0, 100)
    ax.set_ylabel("P(beats full coin)  %", color=MUTED, fontsize=9)
    ax.set_title("Historical outperformance probability (similar-ratio days)",
                 fontsize=11, color=INK, loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=9, ncol=n, loc="upper right")


def draw_edge(ax, results):
    style_axis(ax)
    ax.grid(False, axis="y")
    ys = np.arange(len(results))[::-1]
    lim = max(15, max(abs(r["edge"] - 50) for r in results) + 14)
    for y, r in zip(ys, results):
        v = r["edge"] - 50
        ax.barh(y, v, color=r["color"] if v >= 0 else FULL_COLOR, height=0.55)
        ax.text(v + (1 if v >= 0 else -1), y, f"{r['edge']:.0f} / {100 - r['edge']:.0f}",
                va="center", ha="left" if v >= 0 else "right", fontsize=10, color=INK)
    ax.axvline(0, color=INK, lw=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([r["en"] for r in results], fontsize=10, color=INK)
    ax.set_xlim(-lim, lim)
    ax.set_xlabel("◀ Full coin favored        Alt favored ▶   (alt / full score)", color=MUTED, fontsize=9)
    ax.set_title("Edge score vs full coin", fontsize=11, color=INK, loc="left", fontweight="bold")


def make_chart(results, dollar, now):
    plt.rcParams["font.family"] = "DejaVu Sans"
    k = len(results)
    fig = plt.figure(figsize=(16, 12.5), dpi=110, facecolor=BG)
    gs = GridSpec(3, k, figure=fig, height_ratios=[0.8, 1.05, 1.15],
                  hspace=0.38, wspace=0.22, left=0.05, right=0.97, top=0.89, bottom=0.075)

    fig.text(0.05, 0.955, "SAINVEST_", fontsize=22, fontweight="bold", color=INK)
    fig.text(0.05, 0.925, "Coin Relative Value  ·  Full coin vs Half / Quarter / Gold 18k",
             fontsize=12, color=MUTED)
    fig.text(0.97, 0.955, now.strftime("%Y-%m-%d  %H:%M Tehran"), fontsize=11,
             color=MUTED, ha="right")
    if dollar:
        fig.text(0.97, 0.925,
                 f"USD (AED-implied): {dollar['dev']:+.2f}% vs peg  ·  percentile {dollar['pct']:.0f}",
                 fontsize=10.5, color=MUTED, ha="right")

    draw_cards(fig.add_subplot(gs[0, :]), results)
    for i, r in enumerate(results):
        draw_ratio(fig.add_subplot(gs[1, i]), r)

    if k >= 3:
        draw_outperformance(fig.add_subplot(gs[2, :k - 1]), results)
        draw_edge(fig.add_subplot(gs[2, k - 1]), results)
    else:
        draw_outperformance(fig.add_subplot(gs[2, :1]), results)
        draw_edge(fig.add_subplot(gs[2, 1:]), results)

    fig.text(0.05, 0.022,
             "Method: ratio percentile/Z + analog-day outperformance (20/30/60d) + tail risk.  "
             "Gold 18k converted to coin-equivalent value (1.0 = no coin bubble).  "
             "Statistical analysis only, not investment advice.",
             fontsize=8.5, color=MUTED)
    fig.savefig(OUT_PATH, facecolor=BG)
    plt.close(fig)
    return OUT_PATH


# ============================================================
# TELEGRAM
# ============================================================
FA_VERDICT = {"alt": "{} جذاب‌تر", "full": "تمام‌سکه جذاب‌تر", "neutral": "بدون برتری معنادار"}


def build_caption(results, dollar, now):
    lines = [f"📊 <b>SAINVEST_ | ارزش نسبی سکه</b>  🗓 {now.strftime('%Y-%m-%d')}", ""]
    for r in results:
        f30 = r["fwd"].get(30)
        extra = f" | احتمال برتری ۳۰ روزه {f30['p_alt'] * 100:.0f}٪" if f30 else ""
        lines.append(
            f"• {r['fa']} به تمام‌سکه: صدک {r['pct']:.0f} → "
            f"<b>{FA_VERDICT[r['verdict']].format(r['fa'])}</b>{extra}"
        )
    if dollar:
        lines.append("")
        lines.append(f"💵 دلار (درهم‌محور): {dollar['dev']:+.2f}٪ نسبت به نرخ ثابت | صدک {dollar['pct']:.0f}")
    lines.append("")
    lines.append("⚠️ تحلیل آماری است، توصیه سرمایه‌گذاری نیست.")
    return "\n".join(lines)[:1000]


def send_photo(path, caption):
    if not BOT_TOKEN or not CHAT_ID:
        log.warning("BOT_TOKEN / CHAT_ID not set - skipping Telegram send")
        return
    with open(path, "rb") as f:
        r = requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
            data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
            files={"photo": f}, timeout=60,
        )
    if r.status_code != 200:
        log.error("Telegram error: %s", r.text)
    r.raise_for_status()


# ============================================================
# MAIN
# ============================================================
def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    now = datetime.now(TEHRAN)

    data = load_all()
    results = run_analysis(data)
    dollar = dollar_snapshot(data)

    path = make_chart(results, dollar, now)
    caption = build_caption(results, dollar, now)
    print(caption)
    send_photo(path, caption)
    log.info("Done: %s", path)


if __name__ == "__main__":
    main()
