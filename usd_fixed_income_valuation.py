"""
SAINVEST_ | USD vs Fixed-Income Fund Valuation Agent
====================================================
ارزش‌گذاری دلار نسبت به بازده صندوق درآمد ثابت (کارا) — داده از oxtapus
(USD از tgju، کارا از tsetmc).

منطق اصلی (همان خط فکری usd_kara_ratio: fetch → ratio/trend → deviation →
mean-reversion → Monte Carlo → backtest) با این ارتقاها:

  1) کار روی لگاریتم قیمت‌ها: ln(USD) = a + b·ln(KARA) + e
     صندوق درآمد ثابت با نرخ تقریباً ثابت رشد می‌کند، پس ln(KARA) یک «ساعت
     بازده بدون ریسک» است و b = حساسیت دلار به این ساعت. ارزش منصفانه دلار =
     exp(a + b·ln KARA) و انحراف e = ln(USD) − ln(Fair).
  2) رگرسیون غلتان (Rolling OLS) و کاملاً خارج‌نمونه: ارزش منصفانه‌ی هر روز فقط
     با داده‌ی قبل از همان روز برآورد می‌شود → بدون Look-ahead (در نسخه‌ی قبلی
     چندجمله‌ای روی کل داده فیت می‌شد و بک‌تست خوش‌بینانه بود).
  3) آستانه‌های گران/ارزان = پرسنتایل‌های «گسترشی» (expanding) انحراف تا همان
     روز، نه ثابت ۵٪ و نه محاسبه‌شده روی آینده.
  4) آزمون ADF + برآورد OU (نیم‌عمر بازگشت) روی انحراف خارج‌نمونه.
  5) مونت‌کارلو: مسیر OU برای انحراف + رانش و نوسان صندوق → فن‌چارت قیمت
     دلار (تومان) در افق ۲۰ روز معاملاتی.
  6) بک‌تست شرطی روی «بازده نسبی دلار نسبت به صندوق» (نه فقط بازده دلار)،
     با شمارش نمونه‌های مستقل (غیرهم‌پوشان) تا معناداری بیش‌برآورد نشود.

خروجی: یک تصویر حرفه‌ای (PNG) + کپشن کوتاه به تلگرام.

ENV: BOT_TOKEN, CHAT_ID
اجرای آزمایشی بدون اینترنت/ارسال:  python usd_fixed_income_valuation.py --demo
"""
import tse_cache  # noqa
import os
import sys
import warnings
from datetime import datetime, date

import numpy as np
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter, NullFormatter

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
FUND_SYMBOL = "کارا"            # صندوق درآمد ثابت
USD_ASSET = "دلار"              # دلار آزاد (tgju)
LOOKBACK_YEARS = 6
ROLL_WINDOW = 480               # پنجره‌ی رگرسیون غلتان (≈ ۲ سال معاملاتی)
MIN_HIST_FOR_THRESH = 120       # حداقل تاریخچه برای پرسنتایل‌های گسترشی
MC_HORIZON = 20                 # افق مونت‌کارلو (روز معاملاتی)
MC_PATHS = 20000
BT_HORIZONS = [10, 20, 60]
LOWER_P, UPPER_P = 10, 90

OUT_PNG = os.environ.get("OUT_PNG", "usd_fixed_income_valuation.png")
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

# SAINVEST_ dark theme
BG, PANEL, GRID, FG = "#060607", "#0d0e10", "#1c1f23", "#e8e8ea"
CYAN, BLUE, GREEN, RED, AMBER, MUTED = "#22E5FF", "#38B6FF", "#3ddc84", "#ff5c5c", "#ffb454", "#8a8f98"

# ---------------------------------------------------------------------------
# Persian text rendering (arabic_reshaper + bidi). If they are missing the
# English fallback is drawn instead, so the image is never garbled.
# ---------------------------------------------------------------------------
try:
    import arabic_reshaper
    from bidi.algorithm import get_display

    HAVE_FA = True
except Exception:  # pragma: no cover
    HAVE_FA = False


def T(fa_text, en_text=None):
    return en_text if en_text is not None else fa_text  # image text is English-only


plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# Jalali <-> Gregorian (no external dependency)
# ---------------------------------------------------------------------------
def g2j(gy, gm, gd):
    g_d_m = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    gy2 = gy + 1 if gm > 2 else gy
    days = 355666 + 365 * gy + (gy2 + 3) // 4 - (gy2 + 99) // 100 + (gy2 + 399) // 400 + gd + g_d_m[gm - 1]
    jy = -1595 + 33 * (days // 12053)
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
    days = -355668 + 365 * jy + (jy // 33) * 8 + ((jy % 33) + 3) // 4 + jd
    days += (jm - 1) * 31 if jm < 7 else (jm - 7) * 30 + 186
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
    return gy, gm, gd


def parse_any_date(v):
    """Gregorian date / datetime / Jalali string ('1404/05/12', '1404-05-12', 14040512) -> Timestamp."""
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return pd.Timestamp(v).normalize()
    s = str(v).strip()
    if s.isdigit() and len(s) == 8:
        y, m, d = int(s[:4]), int(s[4:6]), int(s[6:8])
    else:
        parts = s.replace("/", "-")[:10].split("-")
        y, m, d = int(parts[0]), int(parts[1]), int(parts[2])
    if y < 1700:
        y, m, d = j2g(y, m, d)
    return pd.Timestamp(y, m, d)


def jalali_label(x, _pos=None):
    d = mdates.num2date(x)
    jy, jm, _ = g2j(d.year, d.month, d.day)
    return f"{jy % 100:02d}/{jm:02d}"


# ---------------------------------------------------------------------------
# DATA (oxtapus)
# ---------------------------------------------------------------------------
DATE_CANDIDATES = ["trading_date", "date", "j_date", "jdate", "persian_date", "gregorian_date", "datetime"]
CLOSE_CANDIDATES = ["close_price", "close", "final_price", "last_price", "adj_close", "price", "value"]


def _polars_to_pandas(df):
    if isinstance(df, pd.DataFrame):
        return df.copy()
    return pd.DataFrame(df.to_dict(as_series=False))  # avoids pyarrow dependency


def _pick_col(df, candidates, what):
    cols = {c.lower(): c for c in df.columns}
    for cand in candidates:
        if cand in cols:
            return cols[cand]
    raise KeyError(f"ستون {what} پیدا نشد؛ ستون‌های موجود: {list(df.columns)}")


def _to_series(df, name):
    df = _polars_to_pandas(df)
    if "symbol" in df.columns and df["symbol"].nunique() > 1:
        df = df[df["symbol"] == df["symbol"].iloc[0]]
    dcol = _pick_col(df, DATE_CANDIDATES, "تاریخ")
    ccol = _pick_col(df, CLOSE_CANDIDATES, "قیمت پایانی")
    s = pd.Series(pd.to_numeric(df[ccol], errors="coerce").values,
                  index=[parse_any_date(v) for v in df[dcol]], name=name)
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s[s > 0].dropna()


def fetch_oxtapus():
    import oxtapus as ox  # pip install oxtapus

    today = pd.Timestamp.today().normalize()
    start_g = today - pd.DateOffset(years=LOOKBACK_YEARS)
    jy, jm, jd = g2j(start_g.year, start_g.month, start_g.day)
    start_candidates = [f"{jy:04d}/{jm:02d}/{jd:02d}", start_g.strftime("%Y-%m-%d")]

    def _call(fn, *args, **kw):
        last = None
        for st in start_candidates:  # docs show both Jalali and ISO styles
            try:
                return fn(*args, start=st, **kw)
            except Exception as e:  # noqa: BLE001
                last = e
        raise last

    print("Fetching USD (oxtapus.tgju)...")
    usd = _call(ox.tgju.daily_prices, USD_ASSET)
    print(f"Fetching {FUND_SYMBOL} (oxtapus.tsetmc)...")
    fund = _call(ox.tsetmc.daily_prices, [FUND_SYMBOL])
    return _to_series(usd, "usd"), _to_series(fund, "fund")


def build_dataset(usd, fund):
    df = pd.concat([usd, fund], axis=1, join="inner").dropna()
    df = df[(df["usd"] > 0) & (df["fund"] > 0)]
    # tgju قیمت دلار را معمولاً به ریال می‌دهد؛ نمایش به تومان
    unit_div = 10.0 if df["usd"].median() > 200_000 else 1.0
    df["usd"] = df["usd"] / unit_div
    if len(df) < ROLL_WINDOW + 200:
        raise RuntimeError(f"داده‌ی مشترک کافی نیست ({len(df)} ردیف؛ حداقل {ROLL_WINDOW + 200} لازم است)")
    return df


def demo_dataset(seed=7):
    """Synthetic cointegrated data for offline testing of the whole pipeline."""
    rng = np.random.default_rng(seed)
    n = 1500
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    lnK = np.cumsum(rng.normal(0.0011, 0.0006, n)) + np.log(1000)
    e = np.zeros(n)
    for t in range(1, n):
        e[t] = 0.985 * e[t - 1] + rng.normal(0, 0.012)
    jumps = np.cumsum(rng.normal(0, 0.004, n))
    lnU = 1.35 * lnK + 0.6 * jumps + e + np.log(35000) - 1.35 * np.log(1000)
    return pd.DataFrame({"usd": np.exp(lnU), "fund": np.exp(lnK)}, index=idx)


# ---------------------------------------------------------------------------
# MODEL: rolling out-of-sample fair value  ln U = a + b ln K
# ---------------------------------------------------------------------------
def rolling_fair_value(lnU, lnK, W):
    n = len(lnU)
    a_arr, b_arr, sd_arr, r2_arr = (np.full(n, np.nan) for _ in range(4))
    fair = np.full(n, np.nan)
    for t in range(W, n):
        yw, xw = lnU[t - W:t], lnK[t - W:t]
        X = np.column_stack([np.ones(W), xw])
        coef, *_ = np.linalg.lstsq(X, yw, rcond=None)
        res = yw - X @ coef
        a_arr[t], b_arr[t] = coef
        sd_arr[t] = res.std(ddof=2)
        r2_arr[t] = 1 - res.var() / yw.var() if yw.var() > 0 else np.nan
        fair[t] = coef[0] + coef[1] * lnK[t]
    e = lnU - fair  # log deviation (positive = dollar rich vs fund)
    return dict(fair=fair, e=e, a=a_arr, b=b_arr, sd=sd_arr, r2=r2_arr)


def expanding_thresholds(e, W, min_hist):
    n = len(e)
    lo, hi = np.full(n, np.nan), np.full(n, np.nan)
    for t in range(W + min_hist, n):
        h = e[W:t]
        lo[t], hi[t] = np.percentile(h, [LOWER_P, UPPER_P])
    return lo, hi


# ---------------------------------------------------------------------------
# Mean reversion: ADF + AR(1)/OU
# ---------------------------------------------------------------------------
def adf_test(x):
    """ADF (constant). Uses statsmodels when available; falls back to a plain DF-with-1-lag."""
    x = np.asarray(x, float)
    try:
        from statsmodels.tsa.stattools import adfuller

        stat, p, _, _, crit, _ = adfuller(x, autolag="AIC")
        return dict(stat=float(stat), p=float(p), crit5=float(crit["5%"]), stationary=bool(stat < crit["5%"]))
    except Exception:  # noqa: BLE001
        dx = np.diff(x)
        y = dx[1:]
        X = np.column_stack([np.ones(len(y)), x[1:-1], dx[:-1]])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        s2 = res @ res / (len(y) - 3)
        se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
        stat = coef[1] / se
        return dict(stat=float(stat), p=None, crit5=-2.86, stationary=bool(stat < -2.86))


def ou_fit(e):
    e = np.asarray(e, float)
    x0, x1 = e[:-1], e[1:]
    X = np.column_stack([np.ones(len(x0)), x0])
    (c, phi), *_ = np.linalg.lstsq(X, x1, rcond=None)
    res = x1 - X @ np.array([c, phi])
    sig = res.std(ddof=2)
    phi_c = float(np.clip(phi, 1e-6, 0.9995))
    half = np.log(2) / -np.log(phi_c) if phi < 0.9995 else np.inf
    mu = c / (1 - phi) if abs(1 - phi) > 1e-9 else 0.0
    return dict(c=c, phi=phi_c, mu=mu, sigma_step=sig, half_life=half, sigma_eq=sig / np.sqrt(1 - phi_c ** 2))


# ---------------------------------------------------------------------------
# Monte Carlo: OU deviation + fund drift -> USD price fan
# ---------------------------------------------------------------------------
def monte_carlo(price0, lnK, last_a, last_b, e0, ou, horizon=MC_HORIZON, n_paths=MC_PATHS, seed=11):
    rng = np.random.default_rng(seed)
    r = np.diff(lnK[-61:])
    g, sK = float(r.mean()), float(r.std())
    e = np.empty((n_paths, horizon + 1))
    e[:, 0] = e0
    for t in range(1, horizon + 1):
        e[:, t] = ou["mu"] + (e[:, t - 1] - ou["mu"]) * ou["phi"] + rng.normal(0, ou["sigma_step"], n_paths)
    lnK_path = lnK[-1] + np.cumsum(np.column_stack([np.zeros(n_paths), rng.normal(g, sK, (n_paths, horizon))]), axis=1)
    price = np.exp(last_a + last_b * lnK_path + e)
    price = price / np.exp(last_a + last_b * lnK[-1] + e0) * price0  # anchor day-0 to the actual price
    cross = (np.sign(e) != np.sign(e0)).any(axis=1)  # crossed fair value within horizon
    q = {p: np.percentile(price, p, axis=0) for p in (5, 25, 50, 75, 95)}
    return dict(fan=q, prob_cross=float(cross.mean()), prob_up=float((price[:, -1] > price0).mean()),
                end_median=float(q[50][-1]), end_p5=float(q[5][-1]), end_p95=float(q[95][-1]),
                horizon=horizon, fund_daily=g)


# ---------------------------------------------------------------------------
# Backtest (no look-ahead; thresholds are expanding percentiles)
# ---------------------------------------------------------------------------
def independent_count(idx, h):
    cnt, last = 0, -10 ** 9
    for i in idx:
        if i - last >= h:
            cnt += 1
            last = i
    return cnt


def backtest(lnU, lnK, e, lo, hi, W, min_hist, horizons):
    n = len(e)
    valid = np.arange(W + min_hist, n)
    sig = np.zeros(n, int)
    sig[valid] = np.where(e[valid] >= hi[valid], -1, np.where(e[valid] <= lo[valid], 1, 0))
    zones = [(-1, T("دلار گران (≥P90)", "USD rich (>=P90)")),
             (1, T("دلار ارزان (≤P10)", "USD cheap (<=P10)")),
             (0, T("همه روزها (پایه)", "All days (baseline)"))]
    rows = []
    for z, label in zones:
        base_idx = valid if z == 0 else np.where(sig == z)[0]
        for h in horizons:
            idx = base_idx[base_idx + h < n]
            if len(idx) == 0:
                continue
            u = np.exp(lnU[idx + h] - lnU[idx]) - 1
            f = np.exp(lnK[idx + h] - lnK[idx]) - 1
            ex = (1 + u) / (1 + f) - 1
            win = np.nan if z == 0 else float(((ex < 0) if z == -1 else (ex > 0)).mean() * 100)
            rows.append(dict(zone=label, h=h, n=len(idx), n_ind=independent_count(idx, h),
                             usd=float(u.mean() * 100), excess=float(ex.mean() * 100), win=win))
    return rows


# ---------------------------------------------------------------------------
# Status
# ---------------------------------------------------------------------------
def status_from_percentile(pct):
    if pct >= UPPER_P:
        return T("دلار گران", "USD RICH"), RED
    if pct >= 75:
        return T("نسبتاً گران", "Slightly rich"), AMBER
    if pct <= LOWER_P:
        return T("دلار ارزان", "USD CHEAP"), GREEN
    if pct <= 25:
        return T("نسبتاً ارزان", "Slightly cheap"), "#9be37f"
    return T("منصفانه", "FAIR"), BLUE


# ---------------------------------------------------------------------------
# Image
# ---------------------------------------------------------------------------
def fmt_int(x, _pos=None):
    return f"{x:,.0f}"


def card(ax, x, y, w, h, title, value, color=FG, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.018",
                                fc=PANEL, ec=GRID, lw=1.2, transform=ax.transAxes))
    ax.text(x + w / 2, y + h * 0.78, title, ha="center", va="center", color=MUTED, fontsize=10.5,
            transform=ax.transAxes)
    ax.text(x + w / 2, y + h * 0.38, value, ha="center", va="center", color=color, fontsize=17,
            fontweight="bold", transform=ax.transAxes)
    if sub:
        ax.text(x + w / 2, y + h * 0.10, sub, ha="center", va="center", color=MUTED, fontsize=8.5,
                transform=ax.transAxes)


def style_ax(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, lw=0.7, alpha=0.9)


def render_image(ctx, path):
    d = ctx
    dates = d["dates"]
    W = d["W"]
    fig = plt.figure(figsize=(12, 20), dpi=150, facecolor=BG)
    gs = GridSpec(6, 1, height_ratios=[3.3, 3.2, 2.0, 1.6, 2.6, 3.0], hspace=0.45,
                  left=0.075, right=0.965, top=0.965, bottom=0.045, figure=fig)

    # ---- header ----
    ax0 = fig.add_subplot(gs[0])
    ax0.axis("off")
    ax0.text(1.0, 0.985, T("ارزش‌گذاری دلار نسبت به صندوق درآمد ثابت", "USD valuation vs fixed-income fund"),
             ha="right", va="top", color=CYAN, fontsize=19, fontweight="bold", transform=ax0.transAxes)
    ax0.text(0.0, 0.985, "SAINVEST_", ha="left", va="top", color=FG, fontsize=15, fontweight="bold",
             transform=ax0.transAxes)
    jy, jm, jd = g2j(dates[-1].year, dates[-1].month, dates[-1].day)
    ax0.text(1.0, 0.895, T(f"داده تا {jy}/{jm:02d}/{jd:02d}  |  مدل: ln(دلار)=a+b·ln({FUND_SYMBOL})  |  b={d['b']:.2f}  R²={d['r2']:.2f}",
                          f"data to {dates[-1].date()} | ln(USD)=a+b*ln(fund) | b={d['b']:.2f} R2={d['r2']:.2f}"),
             ha="right", va="top", color=MUTED, fontsize=10, transform=ax0.transAxes)
    cw, ch, gap = 0.228, 0.25, 0.02
    xs = [1 - (i + 1) * cw - i * gap for i in range(4)]
    dev_pct = d["dev_pct"]
    card(ax0, xs[0], 0.56, cw, ch, T("دلار (تومان)", "USD (Toman)"), f"{d['price']:,.0f}", FG)
    card(ax0, xs[1], 0.56, cw, ch, T("ارزش منصفانه (تومان)", "Fair value (Toman)"), f"{d['fair']:,.0f}", CYAN)
    card(ax0, xs[2], 0.56, cw, ch, T("انحراف از منصفانه", "Deviation"), f"{dev_pct:+.1f}%", d["status_color"],
         sub=T(f"پرسنتایل تاریخی {d['pct']:.0f}", f"percentile {d['pct']:.0f}"))
    card(ax0, xs[3], 0.56, cw, ch, T("وضعیت", "Status"), d["status"], d["status_color"])
    hl = d["ou"]["half_life"]
    hl_txt = f"{hl:.0f}" if np.isfinite(hl) else "∞"
    card(ax0, xs[0], 0.28, cw, ch, T("نیم‌عمر بازگشت (روز)", "Half-life (days)"), hl_txt, AMBER)
    adf = d["adf"]
    card(ax0, xs[1], 0.28, cw, ch, T("آزمون ADF (انحراف)", "ADF (deviation)"),
         T("میانگین‌گرا ✓", "mean-reverting") if adf["stationary"] else T("میانگین‌گرا نیست", "not mean-rev."),
         GREEN if adf["stationary"] else RED, sub=f"t={adf['stat']:.2f}  (5%: {adf['crit5']:.2f})")
    mc = d["mc"]
    card(ax0, xs[2], 0.28, cw, ch, T(f"احتمال رسیدن به منصفانه ({mc['horizon']} روز)", f"P(reach fair, {mc['horizon']}d)"),
         f"{mc['prob_cross'] * 100:.0f}%", BLUE)
    chg = (mc["end_median"] / d["price"] - 1) * 100
    card(ax0, xs[3], 0.28, cw, ch, T(f"میانه قیمت {mc['horizon']} روز آینده", f"Median price +{mc['horizon']}d"),
         f"{mc['end_median']:,.0f}", GREEN if chg >= 0 else RED, sub=f"{chg:+.1f}%")

    card(ax0, xs[0], 0.0, cw, ch, "Fund yield (ann.)", f"{d['fund_ann']:+.1f}%", CYAN, sub="last 365 days")
    card(ax0, xs[1], 0.0, cw, ch, "USD return (ann.)", f"{d['usd_ann']:+.1f}%", AMBER, sub="last 365 days")
    gap_ = d["usd_ann"] - d["fund_ann"]
    card(ax0, xs[2], 0.0, cw, ch, "USD minus fund", f"{gap_:+.1f} pp", GREEN if gap_ < 0 else RED, sub="carry gap (1y)")
    card(ax0, xs[3], 0.0, cw, ch, "Deviation z-score", f"{d['zscore']:+.2f}", d["status_color"], sub="vs equilibrium sigma")

    # ---- panel 1: price vs fair value channel ----
    N = min(len(dates) - W, 900)
    sl = slice(len(dates) - N, None)
    dt = dates[sl]
    price, fair = d["price_arr"][sl], np.exp(d["fair_log"][sl])
    q_lo, q_hi = d["q_lo_all"], d["q_hi_all"]
    upper, lower = fair * np.exp(q_hi), fair * np.exp(q_lo)
    ax1 = fig.add_subplot(gs[1])
    style_ax(ax1)
    ax1.fill_between(dt, lower, upper, color=BLUE, alpha=0.07, lw=0)
    ax1.plot(dt, upper, color=RED, lw=1, ls=":", alpha=0.7)
    ax1.plot(dt, lower, color=GREEN, lw=1, ls=":", alpha=0.7)
    ax1.fill_between(dt, upper, np.maximum(price, upper), color=RED, alpha=0.35, lw=0)
    ax1.fill_between(dt, lower, np.minimum(price, lower), color=GREEN, alpha=0.35, lw=0)
    ax1.plot(dt, fair, color=AMBER, lw=1.7, ls="--", label=T("ارزش منصفانه (رگرسیون غلتان)", "Fair value (rolling OLS)"))
    ax1.plot(dt, price, color=CYAN, lw=2.2, label=T("دلار", "USD"))
    ax1.set_yscale("log")
    ax1.yaxis.set_major_formatter(FuncFormatter(fmt_int))
    ax1.yaxis.set_minor_formatter(NullFormatter())
    from matplotlib.ticker import FixedLocator
    lo_, hi_ = float(np.nanmin(lower)), float(np.nanmax(upper))
    ticks = np.unique(np.round(np.geomspace(lo_, hi_, 7), -3))
    ax1.yaxis.set_major_locator(FixedLocator(ticks))
    ax1.set_ylim(lo_ * 0.97, hi_ * 1.03)
    ax1.xaxis.set_major_formatter(FuncFormatter(jalali_label))
    ax1.set_title(T("دلار در برابر ارزش منصفانه‌ی هم‌ارز با بازده درآمد ثابت (کانال P10–P90)",
                    "USD vs fixed-income-implied fair value (P10-P90 channel)"),
                  color=FG, fontsize=12.5, loc="right", pad=10)
    ax1.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=9, loc="upper left")

    # ---- panel 2: deviation oscillator ----
    dev_series = (np.exp(d["e"]) - 1) * 100
    ax2 = fig.add_subplot(gs[2])
    style_ax(ax2)
    ddt, dv = dates[sl], dev_series[sl]
    ax2.fill_between(ddt, 0, dv, where=dv >= 0, color=RED, alpha=0.30, lw=0)
    ax2.fill_between(ddt, 0, dv, where=dv < 0, color=GREEN, alpha=0.30, lw=0)
    ax2.plot(ddt, dv, color=BLUE, lw=1.3)
    for val, col, lab in [(d["p_hi"], RED, "P90"), (d["p_lo"], GREEN, "P10"),
                          (d["p75"], MUTED, "P75"), (d["p25"], MUTED, "P25")]:
        ax2.axhline(val, color=col, ls="--", lw=0.9, alpha=0.8)
        ax2.text(ddt[0], val, f" {lab} ({val:+.1f}%)", color=col, fontsize=8, va="bottom")
    ax2.axhline(0, color=MUTED, lw=1)
    ax2.scatter([ddt[-1]], [dv[-1]], color=d["status_color"], s=60, zorder=5)
    ax2.set_ylabel("%", color=MUTED)
    ax2.xaxis.set_major_formatter(FuncFormatter(jalali_label))
    ax2.set_title(T("انحراف دلار از ارزش منصفانه (٪) — مثبت یعنی دلار گران‌تر از صندوق", "Deviation from fair value (%)"),
                  color=FG, fontsize=12.5, loc="right", pad=10)

    # ---- panel: rolling beta & R2 ----
    axb = fig.add_subplot(gs[3])
    style_ax(axb)
    axb.plot(dates[sl], d["beta_arr"][sl], color=CYAN, lw=1.6, label="Rolling beta (USD sensitivity to fund)")
    axb.set_ylabel("beta", color=CYAN)
    axr = axb.twinx()
    axr.plot(dates[sl], d["r2_arr"][sl], color=AMBER, lw=1.2, ls="--", label="Rolling R2")
    axr.set_ylabel("R2", color=AMBER)
    axr.tick_params(colors=MUTED, labelsize=9)
    for sp in axr.spines.values():
        sp.set_color(GRID)
    axb.xaxis.set_major_formatter(FuncFormatter(jalali_label))
    axb.set_title("Model stability: rolling beta and R2 (480-day window)", color=FG, fontsize=12.5, loc="right", pad=10)
    h1, l1 = axb.get_legend_handles_labels(); h2, l2 = axr.get_legend_handles_labels()
    axb.legend(h1 + h2, l1 + l2, facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=9, loc="upper left")

    # ---- panel 3: Monte Carlo fan ----
    ax3 = fig.add_subplot(gs[4])
    style_ax(ax3)
    hist_n = 60
    hx = np.arange(-hist_n + 1, 1)
    ax3.plot(hx, d["price_arr"][-hist_n:], color=CYAN, lw=2.2, label=T("قیمت واقعی", "Actual"))
    fx = np.arange(0, mc["horizon"] + 1)
    f = mc["fan"]
    ax3.fill_between(fx, f[5], f[95], color=CYAN, alpha=0.10, lw=0, label="P5–P95")
    ax3.fill_between(fx, f[25], f[75], color=CYAN, alpha=0.22, lw=0, label="P25–P75")
    ax3.plot(fx, f[50], color=AMBER, lw=2.2, label=T("میانه", "Median"))
    ax3.axvline(0, color=MUTED, lw=0.8, ls=":")
    ax3.axhline(d["fair"], color=GREEN, lw=1, ls="--", alpha=0.8)
    ax3.text(-hist_n + 1, d["fair"], T(" ارزش منصفانه‌ی امروز", " today's fair value"), color=GREEN, fontsize=8.5, va="bottom")
    ax3.annotate(f"{f[95][-1]:,.0f}", (fx[-1], f[95][-1]), color=MUTED, fontsize=8.5, ha="right", va="bottom")
    ax3.annotate(f"{f[50][-1]:,.0f}", (fx[-1], f[50][-1]), color=AMBER, fontsize=9, ha="right", va="bottom")
    ax3.annotate(f"{f[5][-1]:,.0f}", (fx[-1], f[5][-1]), color=MUTED, fontsize=8.5, ha="right", va="top")
    ax3.yaxis.set_major_formatter(FuncFormatter(fmt_int))
    ax3.set_xlabel(T("روز معاملاتی (۰ = امروز)", "trading days (0 = today)"), color=MUTED, fontsize=9)
    ax3.set_title(T(f"مسیر محتمل قیمت دلار — مونت‌کارلو OU + رانش صندوق ({mc['horizon']} روز، {MC_PATHS:,} مسیر)",
                    f"USD price fan - OU + fund drift ({mc['horizon']}d)"), color=FG, fontsize=12.5, loc="right", pad=10)
    ax3.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=9, loc="upper left", ncol=4)

    # ---- panel 4: backtest table ----
    ax4 = fig.add_subplot(gs[5])
    ax4.axis("off")
    ax4.set_title(T("بک‌تست خارج‌نمونه — بازده آتی پس از سیگنال (آستانه: پرسنتایل گسترشی)",
                    "Out-of-sample backtest after signals (expanding percentiles)"),
                  color=FG, fontsize=12.5, loc="right", pad=6)
    header = [T("ناحیه", "Zone"), T("افق (روز)", "Horizon"), T("n (مستقل)", "n (indep.)"),
              T("بازده دلار ٪", "USD ret %"), T("بازده نسبی به صندوق ٪", "Excess vs fund %"), T("نرخ برد ٪", "Win %")]
    cells = []
    for r in d["bt"]:
        cells.append([r["zone"], f"{r['h']}", f"{r['n']} ({r['n_ind']})", f"{r['usd']:+.1f}",
                      f"{r['excess']:+.1f}", "—" if np.isnan(r["win"]) else f"{r['win']:.0f}"])
    tbl = ax4.table(cellText=cells, colLabels=header, loc="upper center", cellLoc="center",
                    colWidths=[0.26, 0.11, 0.15, 0.14, 0.2, 0.12])
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 1.45)
    for (row, col), cell in tbl.get_celld().items():
        cell.set_edgecolor(GRID)
        if row == 0:
            cell.set_facecolor(PANEL)
            cell.set_text_props(color=CYAN, fontweight="bold")
        else:
            cell.set_facecolor(BG)
            cell.set_text_props(color=FG)
            if col == 4:
                try:
                    v = float(cells[row - 1][4])
                    cell.set_text_props(color=GREEN if v > 0 else RED if v < 0 else FG)
                except ValueError:
                    pass
    ax4.text(1.0, -0.04, T("«بازده نسبی» = بازده دلار نسبت به بازده صندوق. n مستقل = نمونه‌های غیرهم‌پوشان؛ "
                           "اعتبار آماری را با آن بسنجید.",
                           "Excess = USD return relative to fund return. n(indep.) = non-overlapping samples."),
             ha="right", va="top", color=MUTED, fontsize=8.5, transform=ax4.transAxes)
    fig.text(0.5, 0.008, T("تحلیل آماری بر پایه داده‌ی تاریخی؛ توصیه‌ی سرمایه‌گذاری نیست  |  داده: oxtapus (tgju / tsetmc)",
                           "Statistical analysis only - not investment advice | data: oxtapus"),
             ha="center", color=MUTED, fontsize=8.5)
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def analyze(df):
    dates = df.index
    lnU, lnK = np.log(df["usd"].values), np.log(df["fund"].values)
    W = min(ROLL_WINDOW, len(df) // 2)
    m = rolling_fair_value(lnU, lnK, W)
    e = m["e"]
    lo, hi = expanding_thresholds(e, W, MIN_HIST_FOR_THRESH)
    e_oos = e[W:]
    pct_now = float((e_oos[:-1] <= e_oos[-1]).mean() * 100)  # rank of today vs prior history

    adf = adf_test(e_oos)
    ou = ou_fit(e_oos)
    mc = monte_carlo(float(df["usd"].iloc[-1]), lnK, m["a"][-1], m["b"][-1], float(e[-1]), ou)
    bt = backtest(lnU, lnK, e, lo, hi, W, MIN_HIST_FOR_THRESH, BT_HORIZONS)

    def ann(x):
        k = np.searchsorted(dates.values, (dates[-1] - pd.Timedelta(days=365)).to_datetime64())
        k = min(k, len(x) - 2)
        days = (dates[-1] - dates[k]).days
        return (x[-1] / x[k]) ** (365.0 / max(days, 1)) - 1
    fund_ann, usd_ann = ann(df["fund"].values) * 100, ann(df["usd"].values) * 100
    zscore = float((e[-1] - ou["mu"]) / ou["sigma_eq"])
    dev_oos_pct = (np.exp(e_oos) - 1) * 100
    status, color = status_from_percentile(pct_now)
    return dict(
        dates=dates, W=W, e=e, price_arr=df["usd"].values, fair_log=m["fair"],
        price=float(df["usd"].iloc[-1]), fair=float(np.exp(m["fair"][-1])),
        dev_pct=float((np.exp(e[-1]) - 1) * 100), pct=pct_now, status=status, status_color=color,
        fund_ann=float(fund_ann), usd_ann=float(usd_ann), zscore=zscore, beta_arr=m["b"], r2_arr=m["r2"],
        b=float(m["b"][-1]), r2=float(m["r2"][-1]), adf=adf, ou=ou, mc=mc, bt=bt,
        q_lo_all=float(np.percentile(e_oos, LOWER_P)), q_hi_all=float(np.percentile(e_oos, UPPER_P)),
        p_lo=float(np.percentile(dev_oos_pct, LOWER_P)), p_hi=float(np.percentile(dev_oos_pct, UPPER_P)),
        p25=float(np.percentile(dev_oos_pct, 25)), p75=float(np.percentile(dev_oos_pct, 75)),
    )


def build_caption(d):
    mc = d["mc"]
    chg = (mc["end_median"] / d["price"] - 1) * 100
    hl = d["ou"]["half_life"]
    hl_txt = f"{hl:.0f} روز" if np.isfinite(hl) else "—"
    plain_status = {RED: "گران", AMBER: "نسبتاً گران", GREEN: "ارزان", "#9be37f": "نسبتاً ارزان", BLUE: "منصفانه"}[d["status_color"]]
    return (
        "💵 <b>ارزش‌گذاری دلار نسبت به صندوق درآمد ثابت</b>\n"
        f"دلار: <b>{d['price']:,.0f}</b> | منصفانه: <b>{d['fair']:,.0f}</b> تومان\n"
        f"انحراف: <b>{d['dev_pct']:+.1f}٪</b> → دلار <b>{plain_status}</b>\n"
        f"نیم‌عمر بازگشت: {hl_txt} | میانه {mc['horizon']} روز آینده: {mc['end_median']:,.0f} ({chg:+.1f}٪)\n"
        "⚠️ تحلیل آماری، نه توصیه‌ی سرمایه‌گذاری"
    )


def send_photo(path, caption):
    if not BOT_TOKEN or not CHAT_ID:
        print("BOT_TOKEN/CHAT_ID تنظیم نشده؛ ارسال انجام نشد.")
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


def main():
    demo = "--demo" in sys.argv
    if demo:
        df = demo_dataset()
    else:
        usd, fund = fetch_oxtapus()
        df = build_dataset(usd, fund)
    print(f"Dataset: {len(df)} rows, {df.index[0].date()} → {df.index[-1].date()}")

    ctx = analyze(df)
    render_image(ctx, OUT_PNG)
    caption = build_caption(ctx)
    print(caption)
    print(f"Image: {OUT_PNG}")
    if not demo:
        send_photo(OUT_PNG, caption)
        print("Sent to Telegram.")


if __name__ == "__main__":
    main()
