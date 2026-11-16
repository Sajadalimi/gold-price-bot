"""
SAINVEST_ | USD Year-End Monte Carlo (GBM) Agent
===================================================
پیش‌بینی بازه‌ای (نه عددی) نرخ دلار تا پایان سال شمسی با شبیه‌سازی مونت‌کارلو و GBM.

مدل (دقیقاً همان فرمول پست):
    Price(t) = Price(t-1) * exp( (Drift - 0.5*Vol^2)*dt + Vol*sqrt(dt)*Z ),  Z ~ N(0,1)
    - Drift و Vol از لگ‌بازده‌های تاریخی (از ۱۳۹۷/۰۱/۰۴ تا آخرین داده) تخمین زده می‌شوند.
    - ۵۰ هزار مسیر مستقل تا آخر سال شمسی جاری ساخته می‌شود.
    - تعداد گام‌ها = تعداد روزهای کاری باقی‌مانده (بر اساس تراکم واقعی داده‌ها، نه روز تقویمی).

اضافه‌ها برای دقت و صداقت آماری (در کپشن خیلی کوتاه می‌آیند):
    1) کنترل رژیم اخیر: همان مدل فقط روی ۲ سال اخیر
    2) کنترل دم‌ضخیم: بوت‌استرپ بازده‌های واقعی (به‌جای نرمال)
    3) بک‌تست Walk-forward: بازه ۹۰٪ مدل در گذشته واقعاً چند درصد مواقع پوشش داده؟

داده: TGJU از طریق algotik_tse (بدون مصرف سهمیه Navasan)؛ فقط اگر خطا داد، Navasan (usd_sell).
ENV: BOT_TOKEN, CHAT_ID  (اختیاری: NAVASAN_API_KEY برای fallback)
بدون BOT_TOKEN اسکریپت فقط نمودار را ذخیره و کپشن را چاپ می‌کند (حالت تست).
"""

import os
import sys
import warnings
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import requests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")
NAVASAN_API_KEY = os.environ.get("NAVASAN_API_KEY")

CALIBRATION_START = date(2018, 3, 24)   # 1397/01/04
N_PATHS = 50_000
SEED = 1405
RECENT_YEARS = 2                        # کنترل رژیم اخیر
MAX_ABS_LOGRET = 0.30                   # بازده تک‌گامی بالاتر از این = خطای داده، از کالیبراسیون حذف می‌شود
STALE_DAYS = 5                          # اگر آخرین داده قدیمی‌تر از این باشد هشدار می‌دهد

SHOW_BACKTEST = True                    # نمایش خط بک‌تست پوشش بازه در کپشن
MIN_TRAIN_OBS = 500
BACKTEST_STEP = 5
Z90 = 1.6448536269514722                # کوانتایل نرمال برای بازه ۹۰٪

CHART_PATH = "usd_year_end_montecarlo.png"


# --------------------------------------------------------------------------
# Jalali <-> Gregorian (بدون وابستگی به jdatetime)
# --------------------------------------------------------------------------
def g2j(gy, gm, gd):
    g_d_m = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    if gy > 1600:
        jy, gy = 979, gy - 1600
    else:
        jy, gy = 0, gy - 621
    gy2 = gy + 1 if gm > 2 else gy
    days = (365 * gy + (gy2 + 3) // 4 - (gy2 + 99) // 100 + (gy2 + 399) // 400
            - 80 + gd + g_d_m[gm - 1])
    jy += 33 * (days // 12053)
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365
    if days < 186:
        jm, jd = 1 + days // 31, 1 + days % 31
    else:
        jm, jd = 7 + (days - 186) // 30, 1 + (days - 186) % 30
    return jy, jm, jd


def j2g(jy, jm, jd):
    jy += 1595
    days = (-355668 + 365 * jy + (jy // 33) * 8 + ((jy % 33) + 3) // 4 + jd
            + ((jm - 1) * 31 if jm < 7 else (jm - 7) * 30 + 186))
    gy = 400 * (days // 146097)
    days %= 146097
    if days > 36524:
        days -= 1
        gy += 100 * (days // 36524)
        days %= 36524
        if days >= 365:
            days += 1
    gy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        gy += (days - 1) // 365
        days = (days - 1) % 365
    gd = days + 1
    leap = (gy % 4 == 0 and gy % 100 != 0) or gy % 400 == 0
    sal = [0, 31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    gm = 0
    while gm < 13 and gd > sal[gm]:
        gd -= sal[gm]
        gm += 1
    return date(gy, gm, gd)


def jstr(d):
    jy, jm, jd = g2j(d.year, d.month, d.day)
    return f"{jy}/{jm:02d}/{jd:02d}"


def target_year_info(last_date):
    """سال شمسی هدف، تاریخ آخرین روز آن، و تعداد روز تقویمی باقی‌مانده."""
    jy, _, _ = g2j(last_date.year, last_date.month, last_date.day)
    year_end = j2g(jy + 1, 1, 1) - timedelta(days=1)
    rem = (year_end - last_date).days
    if rem < 7:                       # خیلی نزدیک به عید: هدف = پایان سال بعد
        jy += 1
        year_end = j2g(jy + 1, 1, 1) - timedelta(days=1)
        rem = (year_end - last_date).days
    return jy, year_end, rem


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def _to_toman(s: pd.Series) -> pd.Series:
    # TGJU به ریال می‌دهد (~2.6M)، Navasan به تومان (~260K)
    return s / 10.0 if float(s.iloc[-1]) > 1_000_000 else s


def fetch_algotik() -> pd.Series:
    import algotik_tse as att
    df = att.get_currency(name="dollar", limit=3500, date_format="gregorian",
                          ascending=True, progress=False).copy()
    if df.empty:
        raise RuntimeError("algotik_tse: no data")
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        for c in ("Date", "date", "Datetime"):
            if c in df.columns:
                idx = pd.to_datetime(df[c])
                break
        else:
            idx = pd.to_datetime(idx)
    idx = pd.DatetimeIndex(idx)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s = pd.Series(pd.to_numeric(df["Close"], errors="coerce").values, index=idx.normalize())
    return s


def fetch_navasan() -> pd.Series:
    if not NAVASAN_API_KEY:
        raise RuntimeError("NAVASAN_API_KEY not set")
    end_ts = int(datetime.utcnow().timestamp())
    start_ts = int(datetime.combine(CALIBRATION_START, datetime.min.time()).timestamp())
    r = requests.get("http://api.navasan.tech/ohlcSearch/",
                     params={"api_key": NAVASAN_API_KEY, "item": "usd_sell",
                             "start": start_ts, "end": end_ts}, timeout=30)
    r.raise_for_status()
    data = r.json()
    records = list(data.values()) if isinstance(data, dict) else data
    df = pd.DataFrame(records)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["close", "timestamp"])
    idx = pd.to_datetime(df["timestamp"], unit="s").dt.normalize()
    return pd.Series(df["close"].values, index=pd.DatetimeIndex(idx))


def get_prices() -> pd.Series:
    try:
        s = fetch_algotik()
        src = "TGJU (algotik_tse)"
    except Exception as e:
        print(f"algotik_tse failed ({e}); trying Navasan fallback...")
        s = fetch_navasan()
        src = "Navasan"
    s = s.dropna().sort_index()
    s = s[~s.index.duplicated(keep="last")]
    s = s[s > 0]
    s = _to_toman(s)
    s = s[s.index >= pd.Timestamp(CALIBRATION_START)]
    if len(s) < MIN_TRAIN_OBS:
        raise RuntimeError(f"داده کافی نیست ({len(s)} رکورد)")
    print(f"Data source: {src} | {len(s)} rows | {s.index[0].date()} -> {s.index[-1].date()}")
    return s


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
def calibrate(r):
    r = r[~np.isnan(r)]
    return float(r.mean()), float(r.std(ddof=1))


def simulate_gbm(p0, m, s, steps, n_paths, rng):
    """GBM با فرمول پست: (Drift - 0.5*Vol^2)*dt + Vol*sqrt(dt)*Z  (هر گام dt=1)."""
    mu = m + 0.5 * s * s                       # Drift حسابی
    inc = (mu - 0.5 * s * s) + s * rng.standard_normal((n_paths, steps))
    logp = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(inc, axis=1)], axis=1)
    return p0 * np.exp(logp)


def bootstrap_terminal(p0, r, steps, n_paths, rng):
    r = r[~np.isnan(r)]
    idx = rng.integers(0, len(r), size=(n_paths, steps))
    return p0 * np.exp(r[idx].sum(axis=1))


def analytic_quantiles(p0, m, s, steps):
    c = p0 * np.exp(steps * m)
    w = Z90 * s * np.sqrt(steps)
    return {"p05": c * np.exp(-w), "p50": c, "p95": c * np.exp(w)}


def walk_forward_coverage(logp, r, steps):
    """بازه ۹۰٪ GBM در گذشته (فقط با داده‌ی تا آن روز) چند درصد مواقع پوشش داده؟"""
    n = len(r)
    hits = below = above = total = 0
    for i in range(MIN_TRAIN_OBS, n - steps + 1, BACKTEST_STEP):
        tr = r[:i]
        tr = tr[~np.isnan(tr)]
        m, s = tr.mean(), tr.std(ddof=1)
        realized = logp[i + steps] - logp[i]
        z = (realized - steps * m) / (s * np.sqrt(steps))
        total += 1
        if z < -Z90:
            below += 1
        elif z > Z90:
            above += 1
        else:
            hits += 1
    if total < 20:
        return None
    return {"n": total, "inside": hits / total, "below": below / total, "above": above / total}


def analyze(prices: pd.Series) -> dict:
    logp = np.log(prices.values.astype(float))
    r_all = np.diff(logp)
    r = r_all.copy()
    r[np.abs(r) > MAX_ABS_LOGRET] = np.nan

    last_date = prices.index[-1].date()
    first_date = prices.index[0].date()
    span_days = (last_date - first_date).days
    obs_per_day = len(r_all) / span_days
    obs_per_year = obs_per_day * 365.25

    ty, year_end, rem_days = target_year_info(last_date)
    steps = max(1, int(round(rem_days * obs_per_day)))

    year_start = j2g(ty, 1, 1)
    ref_slice = prices[prices.index <= pd.Timestamp(year_start - timedelta(days=1))]
    if len(ref_slice):
        ref_price, ref_date = float(ref_slice.iloc[-1]), ref_slice.index[-1].date()
    else:
        ref_price, ref_date = float(prices.iloc[0]), first_date

    p0 = float(prices.iloc[-1])
    m, s = calibrate(r)

    rng = np.random.default_rng(SEED)
    paths = simulate_gbm(p0, m, s, steps, N_PATHS, rng)
    term = paths[:, -1]
    q = np.percentile(term, [5, 25, 50, 75, 95])
    fan = np.percentile(paths, [5, 25, 50, 75, 95], axis=0)
    prob_below = float((term < p0).mean())
    del paths

    # کنترل ۱: رژیم اخیر
    n_recent = int(RECENT_YEARS * obs_per_year)
    m2, s2 = calibrate(r[-n_recent:])
    recent = analytic_quantiles(p0, m2, s2, steps)

    # کنترل ۲: بوت‌استرپ (دم‌ضخیم)
    bt = bootstrap_terminal(p0, r, steps, N_PATHS, np.random.default_rng(SEED + 1))
    bq = np.percentile(bt, [5, 50, 95])

    # کنترل ۳: بک‌تست پوشش
    cov = walk_forward_coverage(logp, r, steps) if SHOW_BACKTEST else None

    stale = (date.today() - last_date).days > STALE_DAYS

    return {
        "prices": prices, "p0": p0, "last_date": last_date, "target_year": ty,
        "year_end": year_end, "year_start": year_start, "rem_days": rem_days, "steps": steps,
        "ref_price": ref_price, "ref_date": ref_date,
        "m": m, "s": s, "g_ann": m * obs_per_year, "vol_ann": s * np.sqrt(obs_per_year),
        "term": term, "q": q, "fan": fan, "prob_below": prob_below,
        "recent": recent, "boot": {"p05": bq[0], "p50": bq[1], "p95": bq[2]},
        "cov": cov, "stale": stale, "n_obs": len(r_all),
    }


# --------------------------------------------------------------------------
# Chart
# --------------------------------------------------------------------------
BG, PANEL, GRID, TXT = "#0B1220", "#111A2B", "#243049", "#D8E1F0"
ORANGE, CYAN, BLUE, RED = "#F6B352", "#7FDBEA", "#3D6FB6", "#E5736B"


def _k(x, _=None):
    return f"{x:,.0f}"


def make_chart(res: dict, path: str):
    prices, p0, steps = res["prices"], res["p0"], res["steps"]
    q, fan = res["q"], res["fan"]
    last_date, year_end, ty = res["last_date"], res["year_end"], res["target_year"]

    # --- history window: current Jalali year, at least 120 obs
    pos = prices.index.searchsorted(pd.Timestamp(res["year_start"]))
    start = min(pos, len(prices) - 120)
    hist = prices.iloc[max(start, 0):]
    fdates = pd.date_range(pd.Timestamp(last_date), pd.Timestamp(year_end), periods=steps + 1)

    fig = plt.figure(figsize=(12, 10), dpi=150, facecolor=BG)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1], hspace=0.32,
                          left=0.07, right=0.91, top=0.86, bottom=0.10)

    fig.text(0.07, 0.945, f"USD/IRR | Year-End {ty} Forecast Range (Monte Carlo / GBM)",
             color="white", fontsize=17, fontweight="bold", ha="left")
    fig.text(0.07, 0.918,
             f"{N_PATHS:,} paths | {steps} steps | calibrated on {res['n_obs']:,} daily log-returns "
             f"since 1397/01/04 | prices in thousand Toman",
             color=TXT, fontsize=9.5, ha="left", alpha=0.8)

    # ---- Panel 1: fan chart
    ax = fig.add_subplot(gs[0])
    ax.set_facecolor(PANEL)
    ax.plot(hist.index, hist.values / 1000, color=ORANGE, lw=1.8, label="Observed")
    ax.fill_between(fdates, fan[0] / 1000, fan[4] / 1000, color=BLUE, alpha=0.30, label="90% interval")
    ax.fill_between(fdates, fan[1] / 1000, fan[3] / 1000, color=BLUE, alpha=0.45, label="50% interval")
    ax.plot(fdates, fan[2] / 1000, color=CYAN, lw=2.2, label="Median (P50)")
    ax.axvline(pd.Timestamp(last_date), color=TXT, lw=0.9, ls=":", alpha=0.7)
    for val, lab in ((q[0], "P05"), (q[2], "P50"), (q[4], "P95")):
        ax.annotate(f"{lab}: {val/1000:,.0f}", (fdates[-1], val / 1000), xytext=(6, 0),
                    textcoords="offset points", color=CYAN if lab == "P50" else TXT,
                    fontsize=9.5, va="center", fontweight="bold" if lab == "P50" else "normal",
                    annotation_clip=False)
    ax.annotate(f"Last: {p0/1000:,.0f}", (pd.Timestamp(last_date), p0 / 1000), xytext=(-8, 12),
                textcoords="offset points", color=ORANGE, fontsize=10, ha="right", fontweight="bold")

    ticks, labels = [], []
    x0, x1 = hist.index[0].date(), year_end
    jy, jm, _ = g2j(x0.year, x0.month, x0.day)
    while True:
        d = j2g(jy, jm, 1)
        if d > x1:
            break
        if d >= x0:
            ticks.append(pd.Timestamp(d))
            labels.append(f"{jy}/{jm:02d}")
        jm += 1
        if jm > 12:
            jm, jy = 1, jy + 1
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_xlim(hist.index[0], pd.Timestamp(year_end))
    ax.yaxis.set_major_formatter(FuncFormatter(_k))
    ax.set_title("Observed prices and simulated range to year-end (Jalali calendar)",
                 color="white", fontsize=11.5, loc="left", pad=10)
    ax.legend(loc="upper left", facecolor=PANEL, edgecolor=GRID, labelcolor=TXT, fontsize=9)

    # ---- Panel 2: terminal distribution
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor(PANEL)
    t = res["term"] / 1000
    lo, hi = np.percentile(t, [0.3, 99.5])
    ax2.hist(t[(t >= lo) & (t <= hi)], bins=90, density=True, color=BLUE, alpha=0.85)
    ax2.axvspan(lo, p0 / 1000, color=RED, alpha=0.13)
    ax2.axvline(p0 / 1000, color=ORANGE, lw=1.8, ls="--")
    ax2.axvline(q[2] / 1000, color=CYAN, lw=2.2)
    ax2.axvline(q[0] / 1000, color=TXT, lw=1.2, ls=":")
    ax2.axvline(q[4] / 1000, color=TXT, lw=1.2, ls=":")
    ymax = ax2.get_ylim()[1]
    ax2.text(q[2] / 1000, ymax * 0.97, f" P50 {q[2]/1000:,.0f}", color=CYAN, fontsize=9.5, va="top")
    ax2.text(p0 / 1000, ymax * 0.80, f"Today {p0/1000:,.0f} ", color=ORANGE, fontsize=9.5, ha="right")
    ax2.text(lo, ymax * 0.97, f" P(year-end < today) = {res['prob_below']*100:.1f}%",
             color=RED, fontsize=10, fontweight="bold", va="top")
    ax2.text(q[4] / 1000, ymax * 0.60, f" P05–P95: {q[0]/1000:,.0f} – {q[4]/1000:,.0f}",
             color=TXT, fontsize=9.5)
    ax2.set_xlim(lo, hi)
    ax2.set_xlabel("Simulated year-end price (thousand Toman)", color=TXT)
    ax2.set_ylabel("Density", color=TXT)
    ax2.set_title("Distribution of simulated year-end prices", color="white",
                  fontsize=11.5, loc="left", pad=10)

    for a in (ax, ax2):
        a.tick_params(colors=TXT, labelsize=9)
        a.grid(color=GRID, alpha=0.6, lw=0.6)
        for sp in a.spines.values():
            sp.set_color(GRID)
    fig.text(0.07, 0.015, "Model-based scenarios only. Not a guaranteed forecast or investment advice.",
             color=TXT, fontsize=8.5, alpha=0.7)

    fig.savefig(path, facecolor=BG)
    plt.close(fig)


# --------------------------------------------------------------------------
# Caption (Persian, Telegram HTML) — بدون آیدی/لینک کانال در انتها
# --------------------------------------------------------------------------
def kt(x):
    return f"{x/1000:,.0f}"


def pct(x, signed=True):
    return f"{x*100:+.1f}٪" if signed else f"{x*100:.1f}٪"


def build_caption(res: dict) -> str:
    q, p0 = res["q"], res["p0"]
    rc, bt, cov = res["recent"], res["boot"], res["cov"]
    ty = res["target_year"]

    lines = [
        f"📊 <b>پیش‌بینی بازه‌ای نرخ دلار تا پایان سال {ty} | مونت‌کارلو (GBM)</b>",
        f"آخرین داده: {jstr(res['last_date'])} | نرخ: <b>{p0:,.0f}</b> تومان",
    ]
    if res["stale"]:
        lines.append("⚠️ داده‌ی آخر قدیمی است؛ ممکن است منبع به‌روز نشده باشد.")
    lines += [
        "",
        f"🎯 <b>میانه سناریوها (P50):</b> {kt(q[2])} هزار تومان ({pct(q[2]/p0-1)} نسبت به امروز)",
        f"📐 <b>بازه ۹۰٪ (P05 تا P95):</b> {kt(q[0])} تا {kt(q[4])} هزار تومان",
        f"▫️ بازه ۵۰٪ (P25 تا P75): {kt(q[1])} تا {kt(q[3])} هزار تومان",
        f"⬇️ احتمال پایان سال پایین‌تر از نرخ امروز: <b>{pct(res['prob_below'], False)}</b>",
        f"📈 بازدهی میانه نسبت به آخر سال قبل ({jstr(res['ref_date'])}): {pct(q[2]/res['ref_price']-1)}",
        "",
        f"⚙️ رشد ذاتی سالانه {res['g_ann']*100:.1f}٪ | نوسان سالانه {res['vol_ann']*100:.1f}٪ | "
        f"{N_PATHS:,} مسیر × {res['steps']} روز کاری",
        "",
        "🔍 <b>کنترل مدل</b>",
        f"• فقط {RECENT_YEARS} سال اخیر: میانه {kt(rc['p50'])} | بازه ۹۰٪ {kt(rc['p05'])} تا {kt(rc['p95'])}",
        f"• بوت‌استرپ (دم‌ضخیم): میانه {kt(bt['p50'])} | بازه ۹۰٪ {kt(bt['p05'])} تا {kt(bt['p95'])}",
    ]
    if cov:
        lines.append(
            f"• بک‌تست: بازه ۹۰٪ این مدل در گذشته در {cov['inside']*100:.0f}٪ مواقع واقعاً پوشش داده "
            f"({cov['above']*100:.0f}٪ بالاتر از سقف، {cov['below']*100:.0f}٪ پایین‌تر از کف)"
        )
    lines += [
        "",
        "⚠️ سناریوی آماری بر پایه رفتار گذشته است؛ شوک‌های سیاسی/تحریمی را شامل نمی‌شود و توصیه سرمایه‌گذاری نیست.",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------
# Telegram
# --------------------------------------------------------------------------
def send_photo(path: str, caption: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram API error response:", r.text)
    r.raise_for_status()


def send_text(text: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    r = requests.post(url, data={"chat_id": CHAT_ID, "text": text, "parse_mode": "HTML",
                                 "disable_web_page_preview": True}, timeout=30)
    if r.status_code != 200:
        print("Telegram API error response:", r.text)
    r.raise_for_status()


def deliver(path: str, caption: str):
    # سقف کپشن تلگرام ۱۰۲۴ نویسه است؛ اگر بلندتر بود، عکس با تیتر + متن کامل جدا
    if len(caption) <= 1024:
        send_photo(path, caption)
    else:
        head = caption.split("\n\n")[0]
        send_photo(path, head)
        send_text(caption)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def run(prices: pd.Series):
    res = analyze(prices)
    make_chart(res, CHART_PATH)
    caption = build_caption(res)
    print(caption)
    print(f"\nCaption length: {len(caption)}")
    return res, caption


def main():
    prices = get_prices()
    res, caption = run(prices)
    if not BOT_TOKEN or not CHAT_ID:
        print("BOT_TOKEN/CHAT_ID not set — dry run, nothing sent.")
        return
    deliver(CHART_PATH, caption)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
