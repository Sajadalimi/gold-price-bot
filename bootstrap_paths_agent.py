"""
SA Invest | Hypothetical Price Paths - Exponentially-Weighted Block Bootstrap (USD & Gold 18k)
=============================================================================================
File: bootstrap_paths_agent.py   (workflow: .github/workflows/bootstrap_paths.yml)

Method (same idea as the Ravand chart "مسیر فرضی دلار با تداوم الگوی دوره پایه")
--------------------------------------------------------------------------------
 1) Base period: from 1397/01/01 (2018-03-21) to the last available day.
 2) Block bootstrap of historical daily LOG returns: the path is built from blocks of BLOCK consecutive
    returns (keeps volatility clustering / short-term autocorrelation).
 3) Exponential weighting: the probability of drawing a block that starts at day i is proportional to
    0.5 ** (age_i / HALFLIFE_DAYS)  -> recent observations are drawn more often than old ones.
 4) N_SIMS paths from today until the end of the current Jalali year (Esfand 29/30).
 5) Output per asset: ONE image (history + median dashed path + 50/80/95% fans + end-of-year levels),
    Persian text (needs matplotlib>=3.11, or arabic-reshaper + python-bidi), SA Invest logo + name.  Telegram = images only (no caption / no extra text).

The result assumes that the statistical behaviour of the base period continues (no regime change,
no policy intervention).  It is a scenario simulation, not a forecast.

Data: TGJU through algotik_tse (fallback: direct tgju.org API, then CSV cache in data/).
ENV : BOT_TOKEN, CHAT_ID | optional: DRY_RUN=1, HALFLIFE_DAYS (730), BLOCK (10), N_SIMS (20000),
      LOGO_PATH (assets/sainvest_logo.png), OUT_DIR (.), LOG_Y=1 (log y-axis)
Offline test:  python bootstrap_paths_agent.py --demo
"""

import os
import re
import sys
import math
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")

try:
    import jdatetime
except Exception:  # noqa
    jdatetime = None
# matplotlib >= 3.11 shapes + orders Persian text natively (do NOT reshape manually there, it reverses the text).
NATIVE_FA = tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 11)
try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    HAVE_LIBS = True
except Exception:  # noqa
    HAVE_LIBS = False
HAVE_FA = NATIVE_FA or HAVE_LIBS

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
DEMO = "--demo" in sys.argv
DRY_RUN = os.environ.get("DRY_RUN") == "1" or DEMO
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

BASE_START = pd.Timestamp("2018-03-21")          # 1397/01/01
HALFLIFE_DAYS = float(os.getenv("HALFLIFE_DAYS", "730"))
BLOCK = int(os.getenv("BLOCK", "10"))
N_SIMS = int(os.getenv("N_SIMS", "20000"))
SEED = 1405
LOG_Y = os.getenv("LOG_Y") == "1"
LOGO_PATH = os.getenv("LOGO_PATH", "assets/sainvest_logo.png")
OUT_DIR = Path(os.getenv("OUT_DIR", "."))
DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)
BRAND = "SA Invest"
FETCH_LIMIT = 4500

ASSETS = {
    "USD": {"fa": "دلار", "en": "USD", "names": ["dollar", "price_dollar_rl", "usd"], "direct": ["price_dollar_rl"],
            "rial_threshold": 400_000, "unit_fa": "ارقام به تومان", "unit_en": "Toman",
            "title_fa": "مسیر فرضی دلار با تداوم الگوی دوره پایه", "base_fa": "نرخ دلار در دوره پایه",
            "sub_fa": "شبیه‌سازی نرخ دلار", "file": "bootstrap_usd.png"},
    "Gold18": {"fa": "طلای ۱۸ عیار", "en": "Gold 18k", "names": ["geram18", "gold18", "18ayar"], "direct": ["geram18"],
               "rial_threshold": 100_000_000, "unit_fa": "ارقام به تومان (هر گرم)", "unit_en": "Toman per gram",
               "title_fa": "مسیر فرضی طلای ۱۸ عیار با تداوم الگوی دوره پایه", "base_fa": "قیمت طلای ۱۸ عیار در دوره پایه",
               "sub_fa": "شبیه‌سازی قیمت طلای ۱۸ عیار", "file": "bootstrap_gold18.png"},
}

BG, INK, MUTED, GRIDC = "#FFFFFF", "#1d2330", "#7b8494", "#e4e7ec"
HIST, MEDIAN, LBL = "#9b1c31", "#0a0a7a", "#3d6a99"
B95, B80, B50 = "#dce9f6", "#a8c6e4", "#6a9fcc"
GOLD = "#F5C242"

plt.rcParams.update({"font.family": ["Vazirmatn", "Vazir", "Noto Naskh Arabic", "DejaVu Sans"],
                     "axes.unicode_minus": False})

_FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
_AR2EN = str.maketrans("۰۱۲۳۴۵۶۷۸۹٫٬", "0123456789.,")
_DATE_RE = re.compile(r"(20\d\d)[/-](\d{1,2})[/-](\d{1,2})")


def fa_digits(s):
    return str(s).translate(_FA_DIGITS)


def fa(text):
    """Persian text for matplotlib (reshaped + bidi).  Falls back to the raw text if libs are missing."""
    if NATIVE_FA or not HAVE_LIBS:
        return text
    return get_display(arabic_reshaper.reshape(text))


def T(fa_text, en_text):
    return fa(fa_text) if HAVE_FA else en_text


def jalali(ts, fmt="{y}-{m:02d}"):
    if jdatetime is None:
        return f"{ts.year}-{ts.month:02d}"
    j = jdatetime.date.fromgregorian(date=ts.date())
    return fmt.format(y=j.year, m=j.month, d=j.day)


# ----------------------------------------------------------------------------
# 1. DATA  (algotik_tse -> direct TGJU -> CSV cache)
# ----------------------------------------------------------------------------
def _clean(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    s = s[s > 0]
    s.index = pd.to_datetime(s.index).normalize()
    return s[~s.index.duplicated(keep="last")].sort_index()


def _num(x):
    t = re.sub(r"<[^>]+>", "", str(x)).translate(_AR2EN).replace(",", "").strip()
    try:
        return float(t)
    except ValueError:
        return None


def fetch_algotik(names):
    import algotik_tse as att
    for name in names:
        try:
            df = att.get_currency(name=name, limit=FETCH_LIMIT, date_format="gregorian", ascending=True, progress=False)
            if df is None or len(df) == 0:
                continue
            df = df.copy()
            df.columns = [str(c).strip().capitalize() for c in df.columns]
            s = _clean(pd.Series(pd.to_numeric(df["Close"], errors="coerce").values, index=pd.to_datetime(df.index)))
            if len(s) > 500:
                print(f"  algotik '{name}' -> {len(s)} rows")
                return s
        except Exception as e:  # noqa
            print(f"  algotik '{name}' failed: {type(e).__name__}: {str(e)[:90]}")
    return None


def fetch_tgju_direct(slugs):
    hdr = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/124 Safari/537.36",
           "Accept": "application/json", "Referer": "https://www.tgju.org/"}
    for slug in slugs:
        try:
            url = f"https://api.tgju.org/v1/market/indicator/summary-table-data/{slug}"
            r = requests.get(url, params={"lang": "fa", "order_dir": "asc"}, headers=hdr, timeout=40)
            data = r.json().get("data") if r.status_code == 200 else None
            if not data:
                continue
            dates, closes = [], []
            for row in data:
                cells = list(row.values()) if isinstance(row, dict) else list(row)
                d = None
                for c in cells:
                    m = _DATE_RE.search(re.sub(r"<[^>]+>", "", str(c)).translate(_AR2EN))
                    if m:
                        d = pd.Timestamp(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                        break
                nums = [_num(c) for c in cells[:4]]
                if d is not None and len(nums) >= 4 and nums[3] is not None:
                    dates.append(d)
                    closes.append(nums[3])
            s = _clean(pd.Series(closes, index=dates))
            if len(s) > 500:
                print(f"  tgju direct '{slug}' -> {len(s)} rows")
                return s
        except Exception as e:  # noqa
            print(f"  tgju direct '{slug}' failed: {type(e).__name__}: {str(e)[:90]}")
    return None


def get_series(key):
    cfg = ASSETS[key]
    cache = DATA_DIR / f"bootstrap_{key.lower()}.csv"
    print(f"Fetching {key} ...")
    s = None
    try:
        s = fetch_algotik(cfg["names"])
    except Exception as e:  # noqa
        print("  algotik unavailable:", e)
    if s is None:
        s = fetch_tgju_direct(cfg["direct"])
    if s is not None:
        s.rename("close").to_frame().reset_index().rename(columns={"index": "date"}).to_csv(cache, index=False)
    elif cache.exists():
        print("  live fetch failed -> using cache")
        c = pd.read_csv(cache, parse_dates=[0])
        s = _clean(pd.Series(c.iloc[:, 1].values, index=c.iloc[:, 0]))
    if s is None:
        raise RuntimeError(f"No data for {key}")
    if float(s.iloc[-1]) > cfg["rial_threshold"]:       # Rial -> Toman
        s = s / 10.0
    s = s[s.index >= BASE_START]
    if len(s) < 500:
        raise RuntimeError(f"{key}: base period too short ({len(s)} rows)")
    print(f"  {key}: {len(s)} rows, {s.index[0].date()} -> {s.index[-1].date()}")
    return s


def demo_series(key, seed):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(BASE_START, pd.Timestamp.today().normalize())
    mu, vol, start = (0.00150, 0.012, 4500.0) if key == "USD" else (0.00195, 0.009, 2.0e5)
    return pd.Series(start * np.exp(np.cumsum(rng.normal(mu, vol, len(idx)))), index=idx)


# ----------------------------------------------------------------------------
# 2. SIMULATION: exponentially-weighted block bootstrap
# ----------------------------------------------------------------------------
def year_end(last_date):
    """Last day of the current Jalali year (Esfand 29/30)."""
    if jdatetime is None:
        return pd.Timestamp(last_date.year + 1, 3, 20)
    jy = jdatetime.date.fromgregorian(date=last_date.date()).year
    g = jdatetime.date(jy + 1, 1, 1).togregorian()
    return pd.Timestamp(g.year, g.month, g.day) - pd.Timedelta(days=1)


def simulate(close, end_date, seed=SEED):
    rng = np.random.default_rng(seed)
    x = close.values.astype(float)
    r = np.diff(np.log(x))
    n = len(r)
    span_days = max((close.index[-1] - close.index[0]).days, 1)
    rows_per_day = n / span_days
    days_left = max((end_date - close.index[-1]).days, 1)
    m = max(int(round(days_left * rows_per_day)), 2)
    # exponential weights: half-life in calendar days -> rows
    age_days = (close.index[-1] - close.index[1:]).days.values.astype(float)
    w_row = 0.5 ** (age_days / HALFLIFE_DAYS)
    starts_all = np.arange(0, n - BLOCK + 1)
    p = w_row[starts_all]
    p = p / p.sum()
    nb = int(math.ceil(m / BLOCK))
    starts = rng.choice(starts_all, size=(N_SIMS, nb), p=p)
    idx = (starts[..., None] + np.arange(BLOCK)).reshape(N_SIMS, -1)[:, :m]
    paths = x[-1] * np.exp(np.cumsum(r[idx], axis=1))
    paths = np.concatenate([np.full((N_SIMS, 1), x[-1]), paths], axis=1)
    qs = {q: np.percentile(paths, q, axis=0) for q in (2.5, 10, 25, 50, 75, 90, 97.5)}
    dates = pd.date_range(close.index[-1], end_date, periods=m + 1)
    eff = 1.0 / float((p ** 2).sum())
    return {"dates": dates, "q": qs, "m": m, "eff_blocks": eff, "weight_recent_1y": float(
        p[age_days[starts_all] <= 365].sum())}


# ----------------------------------------------------------------------------
# 3. CHART  (Ravand-style, SA Invest branded)
# ----------------------------------------------------------------------------
def brand(fig, y=0.945):
    x_txt, used = 0.075, False
    if os.path.exists(LOGO_PATH):
        try:
            img = plt.imread(LOGO_PATH)
            axl = fig.add_axes([0.02, y - 0.01, 0.09, 0.05])
            axl.imshow(img)
            axl.axis("off")
            x_txt, used = 0.125, True
        except Exception as e:  # noqa
            print("logo load failed:", e)
    if not used:
        fig.patches.append(FancyBboxPatch((0.025, y - 0.004), 0.036, 0.036, boxstyle="round,pad=0,rounding_size=0.007",
                                          transform=fig.transFigure, fc=GOLD, ec="none", zorder=5))
        fig.text(0.043, y + 0.014, "SA", ha="center", va="center", color=INK, fontsize=14, fontweight="bold", zorder=6)
    fig.text(x_txt, y + 0.014, BRAND, ha="left", va="center", color=INK, fontsize=18, fontweight="bold")


def fmt_fa(v, _=None):
    return fa_digits(f"{v:,.0f}")


def make_chart(key, close, sim, end_date, path):
    cfg = ASSETS[key]
    fig = plt.figure(figsize=(12.8, 10.4), facecolor=BG)
    brand(fig)
    fig.text(0.975, 0.935, T(cfg["title_fa"], f"{cfg['en']}: hypothetical path (base-period pattern persists)"),
             ha="right", va="center", fontsize=25 if HAVE_FA else 17, fontweight="bold", color=INK)
    jy0 = jalali(close.index[0], "{y}")
    jy1 = jalali(end_date, "{y}")
    sub = fa_digits(f"{cfg['sub_fa']} با روش بوت‌استرپ بلوکی با وزن‌دهی نمایی؛ دوره پایه {jy0} تا {jy1} ـ {cfg['unit_fa']}")
    fig.text(0.975, 0.887, T(sub, f"Exp-weighted block bootstrap | base {jy0}-{jy1} | {cfg['unit_en']}"),
             ha="right", va="center", fontsize=13.5, color=INK)

    ax = fig.add_axes([0.115, 0.12, 0.845, 0.70])
    ax.set_facecolor(BG)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(INK)
    ax.grid(axis="y", color=GRIDC, ls=":", lw=0.9)
    ax.set_axisbelow(True)
    ax.text(0.5, 0.45, BRAND, transform=ax.transAxes, ha="center", va="center", fontsize=110, fontweight="bold",
            color="#8d93a3", alpha=0.07, zorder=0)

    last_d = close.index[-1]
    q, d = sim["q"], sim["dates"]
    ax.fill_between(d, q[2.5], q[97.5], color=B95, lw=0, zorder=2)
    ax.fill_between(d, q[10], q[90], color=B80, lw=0, zorder=3)
    ax.fill_between(d, q[25], q[75], color=B50, lw=0, zorder=4)
    ax.plot(close.index, close.values, color=HIST, lw=2.4, zorder=6)
    ax.plot(d, q[50], color=MEDIAN, lw=2.6, ls=(0, (4, 2.5)), zorder=7)
    ax.axvline(last_d, color="#555", ls=":", lw=1.1, zorder=5)

    # end-of-year labels with de-overlap
    levels = [(97.5, q[97.5][-1]), (90, q[90][-1]), (75, q[75][-1]), (50, q[50][-1]),
              (25, q[25][-1]), (10, q[10][-1]), (2.5, q[2.5][-1])]
    top = float(q[97.5].max()) * 1.10
    ax.set_ylim(0 if not LOG_Y else float(close.min()) * 0.8, top)
    if LOG_Y:
        ax.set_yscale("log")
    yr = top - ax.get_ylim()[0]
    gap = yr * 0.043
    pos = []
    for i, (_, v) in enumerate(levels):
        pos.append(v if i == 0 else min(v, pos[-1] - gap))
    span = (d[-1] - close.index[0]).days
    x_end = d[-1]
    x_lbl = x_end + pd.Timedelta(days=span * 0.035)
    for (pq, v), yp in zip(levels, pos):
        col = MEDIAN if pq == 50 else LBL
        ax.plot([x_end, x_lbl], [v, yp], color=col, lw=0.9, alpha=0.8, zorder=8)
        ax.scatter([x_end], [v], s=16, color=col, zorder=9)
        ax.text(x_lbl + pd.Timedelta(days=span * 0.004), yp, fmt_fa(v), ha="left", va="center", fontsize=13,
                fontweight="bold" if pq == 50 else "normal", color=col, zorder=9)
    ax.set_xlim(close.index[0] - pd.Timedelta(days=45), x_end + pd.Timedelta(days=span * 0.17))

    # ticks: start of each Jalali year + end of the horizon
    ticks, labels = [], []
    if jdatetime is not None:
        for jy in range(jdatetime.date.fromgregorian(date=close.index[0].date()).year,
                        jdatetime.date.fromgregorian(date=end_date.date()).year + 1):
            g = jdatetime.date(jy, 1, 1).togregorian()
            t = pd.Timestamp(g.year, g.month, g.day)
            if close.index[0] - pd.Timedelta(days=45) <= t <= last_d:
                ticks.append(t)
                labels.append("\u200e" + fa_digits(f"{jy}-01"))
    ticks.append(end_date)
    labels.append("\u200e" + fa_digits(jalali(end_date)))
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels, rotation=62, ha="right", fontsize=11)
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_fa))
    ax.tick_params(axis="y", labelsize=12, length=0)
    ax.tick_params(axis="x", length=3)

    handles = [Patch(fc=B95, label=T("بازه شبیه‌سازی ۹۵ درصدی", "95% simulation range")),
               Patch(fc=B80, label=T("بازه شبیه‌سازی ۸۰ درصدی", "80% simulation range")),
               Patch(fc=B50, label=T("بازه شبیه‌سازی ۵۰ درصدی", "50% simulation range")),
               Line2D([0], [0], color=HIST, lw=2.4, label=T(cfg["base_fa"], f"{cfg['en']} in base period")),
               Line2D([0], [0], color=MEDIAN, lw=2.4, ls=(0, (4, 2.5)), label=T("میانه مسیرهای فرضی", "Median of simulated paths"))]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 0.99), frameon=False, fontsize=12.5,
              labelspacing=1.1, handlelength=2.6)
    fig.text(0.075, 0.035, T(fa_digits(f"روش: بوت‌استرپ بلوکی (طول بلوک {BLOCK}) با نیمه‌عمر وزن‌دهی {int(HALFLIFE_DAYS)} روز | "
                                        f"{N_SIMS:,} مسیر | منبع داده: TGJU"),
                             f"Block bootstrap (block {BLOCK}), half-life {int(HALFLIFE_DAYS)}d, {N_SIMS:,} paths | data: TGJU"),
             ha="left", fontsize=10, color=MUTED)
    fig.text(0.975, 0.035, BRAND, ha="right", fontsize=11, color=MUTED, fontweight="bold")
    fig.savefig(path, dpi=100, facecolor=BG)
    plt.close(fig)
    print(f"chart saved: {path}")


# ----------------------------------------------------------------------------
# 4. TELEGRAM (image only, no caption)
# ----------------------------------------------------------------------------
def send_photo(path):
    if DRY_RUN:
        print(f"[DRY_RUN] photo {path}")
        return
    with open(path, "rb") as f:
        r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto", data={"chat_id": CHAT_ID},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


def main():
    if not DRY_RUN and (not BOT_TOKEN or not CHAT_ID):
        raise RuntimeError("BOT_TOKEN / CHAT_ID are not set")
    if not HAVE_FA:
        print("WARNING: matplotlib<3.11 and arabic_reshaper/python-bidi missing -> English labels in the image")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, key in enumerate(ASSETS):
        close = demo_series(key, 10 + i) if DEMO else get_series(key)
        end_date = year_end(close.index[-1])
        sim = simulate(close, end_date)
        q = sim["q"]
        print(f"{key}: last {close.iloc[-1]:,.0f} | to {end_date.date()} ({sim['m']} rows) | median {q[50][-1]:,.0f} | "
              f"50% [{q[25][-1]:,.0f}, {q[75][-1]:,.0f}] | 95% [{q[2.5][-1]:,.0f}, {q[97.5][-1]:,.0f}] | "
              f"weight on last 365d {sim['weight_recent_1y'] * 100:.0f}%")
        out = OUT_DIR / ASSETS[key]["file"]
        make_chart(key, close, sim, end_date, out)
        paths.append(out)
    for p in paths:
        send_photo(p)
    print("Done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
