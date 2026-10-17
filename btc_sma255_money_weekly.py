"""
SAINVEST_ | Bitcoin SMA-255 vs Broad Money (weekly agent)
===========================================================
Replicates the model of Sadeghi (2026), "Monetary Elasticity of Bitcoin's
255-Day Moving Average" (US M2 model + reconstructed four-block global model).

Model (exactly as in the paper)
-------------------------------
  Dependent variable : SMA-255 of the daily BTC price (simple, 255 days)
  Regressor          : money stock M, in US dollars (NOT trillions)
  Specification      : ln SMA255_t = alpha + beta * ln M_t   (plain OLS, daily sample)
  Sample             : first day of 2015 -> last available day
  Money (monthly values carried forward to the daily calendar):
     (i)  US M2          = FRED M2SL (billions -> dollars)
     (ii) Global 4-block = US M2 + CN M2 / CNY-per-USD + EZ M3 * USD-per-EUR
                           + JP M2 / JPY-per-USD
  Fitted value        : exp(alpha + beta * ln M_t)
  Gap                 : SMA255 / fitted - 1

Data
----
  BTC price   : CoinMetrics community API (PriceUSD, free, no key); fallback yfinance.
                (The paper used BGeometrics btc-price; differences are tiny.)
  US M2       : FRED M2SL
  FX          : FRED DEXCHUS, DEXUSEU, DEXJPUS (monthly averages)
  Euro M3     : FRED MABMM301EZM189N (ends Nov 2023) -> linearly extended to
                the Aug-2026 anchor (EUR 17.63T), as in the paper
  China M2    : interpolated between published anchor levels (see ANCHORS below)
  Japan M2    : interpolated between published anchor levels (see ANCHORS below)

IMPORTANT: the paper does not publish its China/Japan anchor tables. Only the
Aug-2026 values (CNY 356.8T, JPY 1,280T) are given. The earlier year-end anchors
below are approximate public figures - edit them if you have better numbers.
The US M2 model does NOT depend on any of this and is the reference model.

Env vars: BOT_TOKEN, CHAT_ID   (optional: DRY_RUN=1 -> no Telegram, just save charts)
"""

import io
import os
import sys
import time
import traceback
from datetime import datetime, timezone, timedelta

import numpy as np
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")
DRY_RUN = os.environ.get("DRY_RUN", "0") == "1"
SEND_SCATTER = os.environ.get("SEND_SCATTER", "0") == "1"

SMA_WINDOW = 255
SAMPLE_START = pd.Timestamp("2015-01-01")
OUT_DIR = os.environ.get("OUT_DIR", "reports")

TEHRAN = timezone(timedelta(hours=3, minutes=30))
UA = {"User-Agent": "Mozilla/5.0 (SAINVEST_ agent)"}

# --- Anchor levels (first day of month). Edit/extend these as new data appears.
# China M2, CNY trillion (year-end, approximate public figures; last = paper)
CN_M2_ANCHORS_T = {
    "2013-12-01": 110.7, "2014-12-01": 122.8, "2015-12-01": 139.2,
    "2016-12-01": 155.0, "2017-12-01": 167.7, "2018-12-01": 182.7,
    "2019-12-01": 198.6, "2020-12-01": 218.7, "2021-12-01": 238.3,
    "2022-12-01": 266.4, "2023-12-01": 292.3, "2024-12-01": 313.5,
    "2025-12-01": 335.0, "2026-08-01": 356.8,
}
# Japan M2, JPY trillion (year-end, approximate; last = paper)
JP_M2_ANCHORS_T = {
    "2013-12-01": 780, "2014-12-01": 810, "2015-12-01": 840,
    "2016-12-01": 870, "2017-12-01": 900, "2018-12-01": 925,
    "2019-12-01": 955, "2020-12-01": 1040, "2021-12-01": 1100,
    "2022-12-01": 1140, "2023-12-01": 1175, "2024-12-01": 1215,
    "2025-12-01": 1250, "2026-08-01": 1280,
}
# Euro-area M3 extension anchor (paper): EUR 17.63 trillion in Aug 2026
EZ_M3_ANCHOR = ("2026-08-01", 17.63e12)

# Date of the newest hand-maintained anchor (used for the staleness warning)
LAST_ANCHOR_DATE = pd.Timestamp("2026-08-01")


# ----------------------------------------------------------------------------
# HTTP helper
# ----------------------------------------------------------------------------
def _get(url, params=None, tries=5, timeout=(15, 120)):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout, headers=UA)
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  request failed ({i + 1}/{tries}): {e}")
            time.sleep(5 * (i + 1))
    raise last


# ----------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------
def fetch_btc_coinmetrics():
    print("Fetching BTC price from CoinMetrics...")
    url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    params = {"assets": "btc", "metrics": "PriceUSD", "frequency": "1d",
              "start_time": "2013-06-01", "page_size": 10000}
    rows = []
    js = _get(url, params).json()
    while True:
        rows += js.get("data", [])
        nxt = js.get("next_page_url")
        if not nxt:
            break
        js = _get(nxt).json()
    if not rows:
        raise RuntimeError("CoinMetrics returned no rows")
    df = pd.DataFrame(rows)
    idx = pd.to_datetime(df["time"], utc=True).dt.tz_localize(None).dt.normalize()
    s = pd.Series(pd.to_numeric(df["PriceUSD"], errors="coerce").values, index=idx).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s


def fetch_btc_yfinance():
    print("Fetching BTC price from yfinance (fallback)...")
    import yfinance as yf
    df = yf.download("BTC-USD", start="2014-09-01", progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = df["Close"].dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s[~s.index.duplicated(keep="last")].sort_index()


def fetch_btc():
    try:
        s = fetch_btc_coinmetrics()
    except Exception as e:  # noqa: BLE001
        print(f"CoinMetrics failed: {e}")
        s = fetch_btc_yfinance()
    if len(s) < SMA_WINDOW + 100:
        raise RuntimeError("BTC history too short")
    return s


def fetch_fred(series_id):
    api_key = os.environ.get("FRED_API_KEY")
    if api_key:  # optional, more reliable than the CSV endpoint
        try:
            js = _get("https://api.stlouisfed.org/fred/series/observations",
                      params={"series_id": series_id, "api_key": api_key, "file_type": "json",
                              "observation_start": "2013-01-01"}).json()
            obs = js["observations"]
            s = pd.Series(pd.to_numeric([o["value"] for o in obs], errors="coerce").values
                          if False else pd.to_numeric(pd.Series([o["value"] for o in obs]),
                                                      errors="coerce").values,
                          index=pd.to_datetime([o["date"] for o in obs])).dropna()
            if not s.empty:
                return s
        except Exception as e:  # noqa: BLE001
            print(f"FRED API failed for {series_id}, trying CSV: {e}")
    # cosd limits the download to 2013+ (daily FX series otherwise go back to 1971 = slow)
    r = _get("https://fred.stlouisfed.org/graph/fredgraph.csv",
             params={"id": series_id, "cosd": "2013-01-01"})
    df = pd.read_csv(io.StringIO(r.text))
    dcol = df.columns[0]
    vcol = series_id if series_id in df.columns else df.columns[1]
    s = pd.Series(pd.to_numeric(df[vcol], errors="coerce").values,
                  index=pd.to_datetime(df[dcol]))
    s = s.dropna()
    if s.empty:
        raise RuntimeError(f"FRED {series_id} empty")
    return s


def _month_start(s):
    s = s.copy()
    s.index = s.index.to_period("M").to_timestamp()
    return s[~s.index.duplicated(keep="last")]


def anchors_to_monthly(anchors, scale):
    a = pd.Series({pd.Timestamp(k): float(v) * scale for k, v in anchors.items()}).sort_index()
    months = pd.date_range(a.index[0], a.index[-1], freq="MS")
    s = a.reindex(a.index.union(months)).interpolate(method="time").reindex(months)
    return s


def _scale_to_units(s):
    """FRED unit differs between OECD series; force level into plain currency units."""
    mx = float(s.max())
    for mult in (1, 1e3, 1e6, 1e9):
        if 1e12 <= mx * mult <= 1e16:
            return s * mult
    return s


def extend_linear(s, anchor_date, anchor_value):
    anchor_date = pd.Timestamp(anchor_date)
    last_date = s.index[-1]
    if last_date >= anchor_date:
        return s
    months = pd.date_range(last_date, anchor_date, freq="MS")
    n = len(months) - 1
    last_val = float(s.iloc[-1])
    ext = pd.Series([last_val + (anchor_value - last_val) * k / n for k in range(n + 1)],
                    index=months)
    return pd.concat([s.iloc[:-1], ext])


def build_money():
    """Returns monthly DataFrame (USD): us, cn, ez, jp (may be NaN if unavailable), global."""
    print("Fetching US M2 (FRED M2SL)...")
    us = _month_start(fetch_fred("M2SL")) * 1e9  # billions -> dollars
    us_last_obs = us.index[-1]

    out = pd.DataFrame({"us": us})
    out_global_ok = True
    try:
        print("Fetching FX (FRED)...")
        cny = _month_start(fetch_fred("DEXCHUS").resample("MS").mean().dropna())  # CNY per USD
        eur = _month_start(fetch_fred("DEXUSEU").resample("MS").mean().dropna())  # USD per EUR
        jpy = _month_start(fetch_fred("DEXJPUS").resample("MS").mean().dropna())  # JPY per USD

        print("Fetching euro-area M3 (FRED MABMM301EZM189N)...")
        ez_local = _scale_to_units(_month_start(fetch_fred("MABMM301EZM189N")))
        ez_local = extend_linear(ez_local, *EZ_M3_ANCHOR)
        cn_local = anchors_to_monthly(CN_M2_ANCHORS_T, 1e12)
        jp_local = anchors_to_monthly(JP_M2_ANCHORS_T, 1e12)

        months = pd.date_range("2013-01-01", pd.Timestamp.today().to_period("M").to_timestamp(),
                               freq="MS")
        def on(s):
            return s.reindex(s.index.union(months)).ffill().bfill().reindex(months)

        out = pd.DataFrame({
            "us": on(us),
            "cn": on(cn_local) / on(cny),
            "ez": on(ez_local) * on(eur),
            "jp": on(jp_local) / on(jpy),
        })
        out["global"] = out[["us", "cn", "ez", "jp"]].sum(axis=1)
    except Exception as e:  # noqa: BLE001
        out_global_ok = False
        print(f"Global 4-block build failed, US model only: {e}")
        months = pd.date_range("2013-01-01", pd.Timestamp.today().to_period("M").to_timestamp(),
                               freq="MS")
        out = pd.DataFrame({"us": us.reindex(us.index.union(months)).ffill().reindex(months)})
        out["global"] = np.nan
    return out, us_last_obs, out_global_ok


# ----------------------------------------------------------------------------
# MODEL
# ----------------------------------------------------------------------------
def fit_model(sma, money):
    """OLS of ln(SMA) on ln(M). Returns dict. Inputs are aligned daily series."""
    df = pd.concat({"sma": sma, "m": money}, axis=1).dropna()
    df = df[(df.index >= SAMPLE_START) & (df["sma"] > 0) & (df["m"] > 0)]
    x = np.log(df["m"].values)
    y = np.log(df["sma"].values)
    beta, alpha = np.polyfit(x, y, 1)
    yhat = alpha + beta * x
    ss_res = float(((y - yhat) ** 2).sum())
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1 - ss_res / ss_tot
    fitted = pd.Series(np.exp(yhat), index=df.index)
    resid = pd.Series(y - yhat, index=df.index)  # log residual
    gap = df["sma"] / fitted - 1
    sd = float(resid.std(ddof=1))
    z = float(resid.iloc[-1] / sd) if sd > 0 else 0.0
    pct_rank = float((resid < resid.iloc[-1]).mean() * 100)
    gap_4w = None
    d4 = df.index[-1] - pd.Timedelta(days=28)
    if d4 >= df.index[0]:
        gap_4w = float(gap.asof(d4))
    return {
        "alpha": float(alpha), "beta": float(beta), "r2": float(r2),
        "df": df, "fitted": fitted, "resid": resid, "gap": gap,
        "sma_last": float(df["sma"].iloc[-1]), "fit_last": float(fitted.iloc[-1]),
        "gap_last": float(gap.iloc[-1]), "gap_4w": gap_4w,
        "z": z, "pct_rank": pct_rank, "resid_sd": sd,
        "band_lo": float(fitted.iloc[-1] * np.exp(-sd)),
        "band_hi": float(fitted.iloc[-1] * np.exp(sd)),
        "n": len(df), "last_date": df.index[-1],
    }


# ----------------------------------------------------------------------------
# CHARTS
# ----------------------------------------------------------------------------
BG, FG, GRID = "#0f1117", "#d0d3da", "#2a2e3a"
C_PRICE, C_SMA, C_M2, C_GLOBAL = "#9a9ea8", "#e8872b", "#f5d20a", "#5aa9e6"


def _style(ax):
    ax.set_facecolor(BG)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(colors=FG, labelsize=8)
    ax.grid(True, color=GRID, lw=0.6, alpha=0.7)
    ax.yaxis.label.set_color(FG)
    ax.xaxis.label.set_color(FG)


def make_chart(price, sma, res, title, fit_label, fit_color, box_title, box_eq, path, step=True):
    fig, ax = plt.subplots(figsize=(13, 6), dpi=150)
    fig.patch.set_facecolor(BG)
    _style(ax)
    p = price[price.index >= SAMPLE_START]
    ax.plot(p.index, p.values, color=C_PRICE, lw=0.8, label="BTC daily")
    s = sma[sma.index >= SAMPLE_START].dropna()
    ax.plot(s.index, s.values, color=C_SMA, lw=1.8, label="SMA-255")
    f = res["fitted"]
    ax.plot(f.index, f.values, color=fit_color, lw=1.4, ls="--",
            drawstyle="steps-post" if step else "default", label=fit_label)
    ax.set_yscale("log")
    ax.set_ylabel("USD (log scale)")
    ax.set_xlim(SAMPLE_START, price.index[-1] + pd.Timedelta(days=80))
    ax.set_title(title, color=FG, fontsize=11)
    leg = ax.legend(loc="upper left", fontsize=8, facecolor=BG, edgecolor=GRID)
    for t in leg.get_texts():
        t.set_color(FG)
    box = (f"{box_title} | start 2015\n{box_eq}\n"
           f"R^2 = {res['r2']:.3f}\n"
           f"SMA-255 ${res['sma_last']:,.0f}\n"
           f"Model ${res['fit_last']:,.0f}")
    ax.text(0.985, 0.03, box, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=7.5, family="monospace", color=FG,
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#171a23", edgecolor=GRID))
    fig.text(0.01, 0.01, "SAINVEST_ | method: Sadeghi (2026)", color="#6b7080", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_scatter(res_us, res_gl, path):
    ncols = 2 if res_gl is not None else 1
    fig, axes = plt.subplots(1, ncols, figsize=(13, 5), dpi=130)
    fig.patch.set_facecolor(BG)
    axes = np.atleast_1d(axes)
    for ax, res, name in zip(axes, [res_us, res_gl][:ncols], ["US M2", "Global 4-block"]):
        _style(ax)
        d = res["df"]
        ax.scatter(d["m"] / 1e12, d["sma"], s=3, color="#5aa9e6")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Money, $T (log)")
        ax.set_ylabel("SMA-255 (log)")
        ax.set_title(f"{name}  R2={res['r2']:.3f}", color=FG, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, facecolor=fig.get_facecolor())
    plt.close(fig)


# ----------------------------------------------------------------------------
# REPORT (Persian, Telegram HTML)
# ----------------------------------------------------------------------------
def _pos(gap):
    return "زیر" if gap < 0 else "بالای"


def _fmt_gap(g):
    return f"{g * 100:+.1f}٪"


def _z_label(z):
    az = abs(z)
    if az < 0.5:
        return "نزدیک به خط مدل"
    if az < 1:
        return "کمی" + (" بالاتر از مدل" if z > 0 else " پایین‌تر از مدل")
    if az < 2:
        return "محسوساً" + (" بالاتر از مدل" if z > 0 else " پایین‌تر از مدل")
    return "فاصله افراطی " + ("بالای مدل" if z > 0 else "زیر مدل")


def build_report(price_last, price_date, res_us, res_gl, us_last_obs, anchor_warn, global_ok):
    now = datetime.now(TEHRAN).strftime("%Y-%m-%d")
    L = []
    L.append("🟠 <b>مدل میانگین ۲۵۵ روزه بیت‌کوین × حجم پول | گزارش هفتگی</b>")
    L.append(f"تاریخ گزارش: {now}  |  آخرین داده قیمت: {price_date:%Y-%m-%d}")
    L.append("")
    L.append(f"💰 قیمت روزانه: <b>${price_last:,.0f}</b>")
    L.append(f"📏 میانگین ۲۵۵ روزه (SMA-255): <b>${res_us['sma_last']:,.0f}</b>")
    L.append("")
    L.append("<b>📐 مدل لگاریتمی: ln SMA = α + β·ln M</b>")
    L.append("")
    L.append("💵 <b>مدل دلار (US M2) — خط پایه قابل‌اعتماد</b>")
    L.append(f"• کشش (β): <b>{res_us['beta']:.2f}</b>  |  برازش R²: <b>{res_us['r2']:.3f}</b>")
    L.append(f"• معادله: ln SMA = {res_us['alpha']:.2f} + {res_us['beta']:.2f}·ln M2")
    L.append(f"• ارزش مدل: <b>${res_us['fit_last']:,.0f}</b>  |  فاصله میانگین از مدل: <b>{_fmt_gap(res_us['gap_last'])}</b>")
    L.append(f"• باند ±۱σ مدل: ${res_us['band_lo']:,.0f} تا ${res_us['band_hi']:,.0f}")
    L.append(f"• Z-score باقیمانده: {res_us['z']:+.2f} ({_z_label(res_us['z'])}) | صدک تاریخی: {res_us['pct_rank']:.0f}٪")
    if res_us["gap_4w"] is not None:
        d = (res_us["gap_last"] - res_us["gap_4w"]) * 100
        trend = "در حال بسته شدن شکاف" if (abs(res_us["gap_last"]) < abs(res_us["gap_4w"])) else "در حال بازتر شدن شکاف"
        L.append(f"• تغییر فاصله نسبت به ۴ هفته قبل: {d:+.1f} واحد درصد ({trend})")
    L.append("")
    if res_gl is not None:
        L.append("🌍 <b>مدل دنیا (نقدینگی چهاربلوک: آمریکا + چین + حوزه یورو + ژاپن)</b>")
        L.append(f"• کشش (β): <b>{res_gl['beta']:.2f}</b>  |  برازش R²: <b>{res_gl['r2']:.3f}</b>")
        L.append(f"• معادله: ln SMA = {res_gl['alpha']:.2f} + {res_gl['beta']:.2f}·ln G")
        L.append(f"• ارزش مدل: <b>${res_gl['fit_last']:,.0f}</b>  |  فاصله میانگین از مدل: <b>{_fmt_gap(res_gl['gap_last'])}</b>")
        L.append(f"• Z-score باقیمانده: {res_gl['z']:+.2f} | صدک تاریخی: {res_gl['pct_rank']:.0f}٪")
        L.append("⚠️ سری دنیا بخشی بازسازی‌شده است (چین/ژاپن درون‌یابی، یورو برون‌یابی پس از ۲۰۲۳)؛ آن را سقف خوش‌بینانه بگیرید، نه عدد قطعی.")
        L.append("")
    elif not global_ok:
        L.append("🌍 مدل دنیا: در این اجرا داده‌های لازم در دسترس نبود.")
        L.append("")

    L.append("<b>📌 به زبان ساده</b>")
    L.append(f"یک درصد پول بیشتر در مدل دلار با حدود {res_us['beta']:.1f} درصد میانگین ۲۵۵ روزه بالاتر همراه بوده است.")
    L.append(f"اکنون میانگین ۲۵۵ روزه حدود {abs(res_us['gap_last']) * 100:.0f}٪ {_pos(res_us['gap_last'])} خط مدل دلار است.")
    if res_gl is not None:
        L.append(f"مدل دنیا آن را حدود {abs(res_gl['gap_last']) * 100:.0f}٪ {_pos(res_gl['gap_last'])} خط خودش نشان می‌دهد.")
    L.append("")
    L.append(f"🗓 آخرین داده M2 آمریکا: {us_last_obs:%Y-%m} (مقادیر ماهانه تا ماه بعد ثابت نگه داشته می‌شوند)")
    if anchor_warn:
        L.append(anchor_warn)
    L.append("")
    L.append("ℹ️ رابطه توصیفی است نه علّی؛ هر دو سری روند صعودی دارند و عواملی مثل هاوینگ، پذیرش و نرخ واقعی در باقیمانده جذب می‌شوند. کشش ثابت فرض شده و شکست ساختاری آزموده نشده است.")
    L.append("⚠️ توصیه خرید یا فروش نیست.")
    L.append("روش: Sadeghi (2026) — مدل‌سازی و محاسبه: SAINVEST_")
    L.append("")
    L.append("📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>")
    return "\n".join(L)


# ----------------------------------------------------------------------------
# TELEGRAM
# ----------------------------------------------------------------------------
def send_photo(path, caption):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption[:1024],
                                     "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram photo error:", r.text)
    r.raise_for_status()


def send_text(text):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    chunks, rest = [], text
    while rest:
        if len(rest) <= 4000:
            chunks.append(rest)
            break
        cut = rest.rfind("\n", 0, 4000)
        cut = cut if cut > 0 else 4000
        chunks.append(rest[:cut])
        rest = rest[cut:].lstrip("\n")
    for c in chunks:
        r = requests.post(url, data={"chat_id": CHAT_ID, "text": c, "parse_mode": "HTML",
                                     "disable_web_page_preview": True}, timeout=30)
        if r.status_code != 200:
            print("Telegram text error:", r.text)
        r.raise_for_status()


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def run():
    os.makedirs(OUT_DIR, exist_ok=True)
    price = fetch_btc()
    sma = price.rolling(SMA_WINDOW).mean()

    monthly, us_last_obs, global_ok = build_money()
    # monthly money -> daily calendar, carried forward
    daily = monthly.reindex(monthly.index.union(price.index)).ffill().reindex(price.index)

    res_us = fit_model(sma, daily["us"])
    res_gl = None
    if global_ok and daily["global"].notna().any():
        res_gl = fit_model(sma, daily["global"])

    print(f"US M2   : beta={res_us['beta']:.3f} alpha={res_us['alpha']:.2f} "
          f"R2={res_us['r2']:.3f} fit=${res_us['fit_last']:,.0f} gap={res_us['gap_last']:+.1%}")
    if res_gl:
        print(f"Global  : beta={res_gl['beta']:.3f} alpha={res_gl['alpha']:.2f} "
              f"R2={res_gl['r2']:.3f} fit=${res_gl['fit_last']:,.0f} gap={res_gl['gap_last']:+.1%}")

    p1 = os.path.join(OUT_DIR, "btc_sma255_us_m2.png")
    make_chart(price, sma, res_us, "SAINVEST_  |  BTC SMA-255 vs US M2", "M2 regression",
               C_M2, "US M2 model",
               f"ln SMA = {res_us['alpha']:.2f} + {res_us['beta']:.2f} ln M2", p1)
    paths = [(p1, f"📈 SMA-255 × US M2 | β={res_us['beta']:.2f} | R²={res_us['r2']:.3f}\n"
                  f"میانگین ${res_us['sma_last']:,.0f} | مدل ${res_us['fit_last']:,.0f} "
                  f"({_fmt_gap(res_us['gap_last'])})")]
    if res_gl is not None:
        p2 = os.path.join(OUT_DIR, "btc_sma255_global.png")
        make_chart(price, sma, res_gl, "SAINVEST_  |  BTC SMA-255 vs global 4-block money",
                   "Global 4-block regression", C_GLOBAL, "Global 4-block",
                   f"US+CN+EZ+JP in USD\nln SMA = {res_gl['alpha']:.2f} + {res_gl['beta']:.2f} ln G",
                   p2)
        paths.append((p2, f"🌍 SMA-255 × نقدینگی جهانی چهاربلوک | β={res_gl['beta']:.2f} | R²={res_gl['r2']:.3f}\n"
                          f"میانگین ${res_gl['sma_last']:,.0f} | مدل ${res_gl['fit_last']:,.0f} "
                          f"({_fmt_gap(res_gl['gap_last'])})"))
    if SEND_SCATTER:
        p3 = os.path.join(OUT_DIR, "btc_sma255_scatter.png")
        make_scatter(res_us, res_gl, p3)
        paths.append((p3, "پراکندگی لگ-لگ: SMA-255 در برابر حجم پول"))

    anchor_warn = ""
    if (pd.Timestamp.today() - LAST_ANCHOR_DATE).days > 100:
        anchor_warn = (f"⚠️ ورودی‌های دستی چین/ژاپن/اروپا آخرین‌بار برای {LAST_ANCHOR_DATE:%Y-%m} "
                       "به‌روز شده‌اند؛ مدل دنیا کم‌دقت‌تر می‌شود تا این اعداد به‌روز شوند.")
    price_date = price.index[-1]
    if (pd.Timestamp.today().normalize() - price_date).days > 5:
        anchor_warn += f"\n⚠️ داده قیمت تا {price_date:%Y-%m-%d} است (قدیمی)."

    report = build_report(float(price.iloc[-1]), price_date, res_us, res_gl,
                          us_last_obs, anchor_warn.strip(), global_ok)
    print(report)

    if DRY_RUN or not BOT_TOKEN or not CHAT_ID:
        print("DRY RUN / no credentials: not sending to Telegram.")
        return report, [p for p, _ in paths]

    for p, cap in paths:
        send_photo(p, cap)
    send_text(report)
    print("Sent to Telegram successfully.")
    return report, [p for p, _ in paths]


def main():
    try:
        run()
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        if BOT_TOKEN and CHAT_ID and not DRY_RUN:
            try:
                send_text(f"⚠️ ایجنت SMA-255 × حجم پول با خطا مواجه شد:\n{e}")
            except Exception:  # noqa: BLE001
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
