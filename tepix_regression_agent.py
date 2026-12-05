#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SAINVEST_ | TEPIX Long-Term Log-Linear Regression Agent (TSETMC edition)
=======================================================================
File     : tepix_regression_agent.py  (repo root)
Workflow : .github/workflows/tepix_regression_agent.yml

Data     : TSETMC index API (cdn.tsetmc.com GetIndexB2History, same as the year-end
           Monte Carlo agent) merged with a local cache (data/tepix_history.csv);
           fallbacks: TGJU (api.tgju.org) and algotik_tse. Newest last date wins.
Model    : ln(Close_monthly) = a + b * t   (t = months, closure/war gaps removed)
Bands    : Trend * exp(k * sigma),  k = -3..+3
Output   : ONE chart image (PNG: chart + Z-score + SD targets) + short Persian caption with signal
           -> Telegram. (No channel handle at the end of messages.)

ENV:
    BOT_TOKEN, CHAT_ID      (required, same secrets as the other agents)
    TGJU_SLUG               (optional) TGJU indicator slug of the TEPIX page.
                            If empty, SLUG_CANDIDATES are tried one by one.
"""
import os
import re
import sys
import time
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

warnings.filterwarnings("ignore")

# ============================== SETTINGS ====================================
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

TGJU_SLUG = os.environ.get("TGJU_SLUG", "").strip()
# Slug of the "شاخص کل بورس" page on tgju.org/profile/<slug>. Verify once from the
# page URL in your browser; set it as repo variable TGJU_SLUG to skip guessing.
SLUG_CANDIDATES = ["tse_index", "tepix", "tedpix", "bourse", "tse"]

TSETMC_INDEX_CODE = "32097828799138957"   # شاخص کل
DATA_DIR = os.environ.get("DATA_DIR", "data")
CACHE_FILE = os.path.join(DATA_DIR, "tepix_history.csv")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36"

MIN_DAILY_ROWS = 500            # a candidate slug must return at least this many rows
FORECAST_MONTHS = 12
GAP_THRESHOLD_DAYS = 25         # pause longer than this = closure ("war gap")
MANUAL_GAPS = []                # e.g. [("2025-06-13", "2025-06-29")]
MONTH_DAYS = 30.4375
STALE_DAYS = 7                  # warn in the report if last data is older than this

TZ_TEHRAN = timezone(timedelta(hours=3, minutes=30))
OUT_PNG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tepix_regression.png")

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "fa-IR,fa;q=0.9,en;q=0.8",
    "Referer": "https://www.tgju.org/",
}

# brand: cream theme, English axis labels (Persian only in the caption/details)
BG, PANEL, INK, GRID = "#faf6ec", "#fffdf7", "#1d1d1b", "#00000014"
UP, DOWN = "#1f9d8a", "#d9534f"
C1, C2, C3 = "#2e8b57", "#c9a227", "#c0392b"


# ============================== DATA (TSETMC / TGJU) ========================
_TAG = re.compile(r"<[^>]+>")
_AD_DATE = re.compile(r"^(19|20)\d\d/\d\d/\d\d$")


def _clean(x):
    return _TAG.sub("", str(x)).replace(",", "").replace("٬", "").strip()


def _num(x):
    try:
        return float(_clean(x))
    except ValueError:
        return np.nan


def _rows_to_df(rows):
    """TGJU table row = [open, low, high, close, change, pct, date_AD, date_Jalali]."""
    recs = []
    for r in rows:
        cells = [_clean(c) for c in r]
        date = next((c for c in cells if _AD_DATE.match(c)), None)
        if date is None or len(cells) < 4:
            continue
        o, lo, hi, c = (_num(v) for v in cells[:4])
        recs.append((pd.Timestamp(date.replace("/", "-")), o, hi, lo, c))
    df = pd.DataFrame(recs, columns=["Date", "Open", "High", "Low", "Close"])
    if df.empty:
        return df
    df = df.set_index("Date").sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.replace(0, np.nan).dropna(subset=["Close"])
    for c in ("Open", "High", "Low"):
        df[c] = df[c].fillna(df["Close"])
    return df[["Open", "High", "Low", "Close"]]


def _read_cache():
    if not os.path.exists(CACHE_FILE):
        return None
    try:
        c = pd.read_csv(CACHE_FILE, parse_dates=["Date"]).set_index("Date").sort_index()
        c = c[["Open", "High", "Low", "Close"]].dropna(subset=["Close"])
        print(f"[data] cache loaded: {CACHE_FILE} ({len(c)} rows)")
        return c
    except Exception as e:  # noqa: BLE001
        print(f"[data] could not read cache: {e}")
        return None


def fetch_tsetmc_index(_slug=None):
    """Total index straight from TSETMC (same endpoint as the Monte Carlo agent) + local cache."""
    url = f"https://cdn.tsetmc.com/api/Index/GetIndexB2History/{TSETMC_INDEX_CODE}"
    cache = _read_cache()
    live, last_err = None, None
    for attempt in range(3):
        try:
            r = requests.get(url, headers={"User-Agent": UA, "Accept": "application/json"}, timeout=40)
            r.raise_for_status()
            raw = pd.DataFrame(r.json()["indexB2"])
            out = pd.DataFrame({"Date": pd.to_datetime(raw["dEven"].astype(str), format="%Y%m%d"),
                                "Close": pd.to_numeric(raw["xNivInuClMresIbs"], errors="coerce")})
            # optional OHLC columns (used only if the API returns them; otherwise Close)
            for col, src in (("Open", "xNivInuPrMresIbs"), ("High", "xNivInuPhMresIbs"),
                             ("Low", "xNivInuPbMresIbs")):
                out[col] = pd.to_numeric(raw[src], errors="coerce") if src in raw.columns else np.nan
            out = out.dropna(subset=["Close"]).set_index("Date").sort_index()
            out = out[out["Close"] > 0]
            for col in ("Open", "High", "Low"):
                out[col] = out[col].where(out[col] > 0).fillna(out["Close"])
            if len(out) < 500:
                raise ValueError(f"too few rows from TSETMC: {len(out)}")
            live = out[["Open", "High", "Low", "Close"]]
            print("[data] live TSETMC OK")
            break
        except Exception as e:  # noqa: BLE001
            last_err = e
            time.sleep(3 * (attempt + 1))
    if live is None:
        if cache is None:
            raise RuntimeError(f"TSETMC live fetch failed: {last_err}")
        print(f"[data] WARNING live fetch failed -> cache only ({last_err})")
        return cache
    df = pd.concat([cache, live]) if cache is not None else live
    df = df[~df.index.duplicated(keep="last")].sort_index()
    try:
        os.makedirs(DATA_DIR, exist_ok=True)
        df.to_csv(CACHE_FILE, index_label="Date")
        print(f"[data] cache updated: {CACHE_FILE} ({len(df)} rows)")
    except Exception as e:  # noqa: BLE001
        print(f"[data] cache not written: {e}")
    return df


def fetch_tgju_slug(slug, page=2000):
    url = f"https://api.tgju.org/v1/market/indicator/summary-table-data/{slug}"
    hdr = {**HEADERS, "Cache-Control": "no-cache", "Pragma": "no-cache"}
    rows, start = [], 0
    while True:
        params = {"lang": "fa", "order_dir": "asc", "start": start, "length": page,
                  "from": "", "to": "", "convert_to_ad": 1,
                  "_": int(time.time() * 1000)}          # cache-buster
        r = requests.get(url, params=params, headers=hdr, timeout=30)
        r.raise_for_status()
        js = r.json()
        data = js.get("data") or []
        rows.extend(data)
        start += len(data)
        total = js.get("recordsFiltered") or js.get("recordsTotal") or 0
        if not data or start >= int(total or 0):
            break
    return _rows_to_df(rows)


def fetch_algotik_fallback(slug):
    import algotik_tse as att
    df = att.get_currency(name=slug, limit=6000, date_format="gregorian",
                          ascending=True, progress=False).copy()
    df.index = pd.to_datetime(df.index).normalize()
    out = pd.DataFrame(index=df.index)
    out["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    for c in ("Open", "High", "Low"):
        out[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else out["Close"]
    return out.dropna(subset=["Close"])[["Open", "High", "Low", "Close"]]


SOURCES = (("tsetmc", fetch_tsetmc_index),
           ("tgju-api", fetch_tgju_slug),
           ("algotik", fetch_algotik_fallback))


def fetch_index():
    slugs = [TGJU_SLUG] if TGJU_SLUG else SLUG_CANDIDATES
    cands, errors, ts_done = [], [], False
    for slug in slugs:
        for name, fn in SOURCES:
            if name == "tsetmc":           # slug-independent: run only once
                if ts_done:
                    continue
                ts_done = True
            try:
                df = fn(slug)
                if len(df) >= MIN_DAILY_ROWS:
                    cands.append((df.index[-1], len(df), slug, name, df))
                    print(f"cand: {slug}/{name} last={df.index[-1]:%Y-%m-%d} rows={len(df)}")
                else:
                    errors.append(f"{slug}/{name}: only {len(df)} rows")
            except Exception as e:  # noqa: BLE001
                errors.append(f"{slug}/{name}: {type(e).__name__}: {str(e)[:120]}")
    if not cands:
        raise RuntimeError("TGJU data could not be fetched for TEPIX.\n" + "\n".join(errors))
    cands.sort(key=lambda t: (t[0], t[1]), reverse=True)   # newest date first
    last, n, slug, name, df = cands[0]
    print(f"Data OK: slug={slug} via {name} (last={last:%Y-%m-%d}, {n} rows)")
    return df, slug


# ============================== MODEL =======================================
def detect_gaps(dates):
    d = pd.Series(pd.DatetimeIndex(dates)).sort_values().reset_index(drop=True)
    diff = d.diff().dt.days
    gaps = [(d[i - 1], d[i]) for i in diff[diff > GAP_THRESHOLD_DAYS].index]
    for a, b in MANUAL_GAPS:
        gaps.append((pd.Timestamp(a), pd.Timestamp(b)))
    return sorted(gaps)


class TimeAxis:
    """Calendar date -> 'adjusted months' with closure gaps removed (War Gap: Adjusted)."""

    def __init__(self, t0, gaps):
        self.t0, self.gaps = pd.Timestamp(t0), gaps

    def months(self, dates):
        dates = pd.DatetimeIndex(dates)
        days = np.asarray((dates - self.t0).days, dtype=float)
        for a, b in self.gaps:
            gap_len = (b - a).days
            days = days - np.clip(np.asarray((dates - a).days, dtype=float), 0, gap_len)
        return days / MONTH_DAYS


def to_monthly(daily):
    return daily.resample("MS").agg({"Open": "first", "High": "max",
                                     "Low": "min", "Close": "last"}).dropna()


def fit_loglinear(x, price):
    y = np.log(price)
    b, a = np.polyfit(x, y, 1)
    res = y - (a + b * x)
    ss_res, ss_tot = np.sum(res ** 2), np.sum((y - y.mean()) ** 2)
    return a, b, 1 - ss_res / ss_tot, np.sqrt(ss_res / (len(x) - 2)), res


def zone_text(z):
    if abs(z) <= 1:
        return "-1 to +1 SD"
    k = int(np.floor(abs(z)))
    if k >= 3:
        return "Above +3 SD" if z > 0 else "Below -3 SD"
    return f"+{k} to +{k + 1} SD" if z > 0 else f"-{k} to -{k + 1} SD"


# ============================== ROBUST (Robust.mq5) =========================
def robust(df, period_seconds=86400):
    """
    Line-by-line port of Robust.mq5 (full recalculation path).
    MQL arrays are 'series' (index 0 = NEWEST bar) -> we keep the same indexing
    internally and flip back to chronological order at the end.
    Buffers: a0/a1 = plot1 (value / color idx), a2 = plot2 (mid line),
             a4/a5 = plot3 (value / color idx); color idx 0 = DeepSkyBlue, 1 = Tomato.
    """
    N = len(df)
    if N <= 14:
        raise ValueError("Robust needs more than 14 bars")
    h = df["High"].values[::-1].astype(float)
    l = df["Low"].values[::-1].astype(float)
    c = df["Close"].values[::-1].astype(float)
    t = ((df.index - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).values[::-1]
    nan = np.nan

    # ---- adaptive (Kaufman-style) averages a7 / a8 -------------------------
    a7 = np.full(N, nan)
    a8 = np.full(N, nan)
    a7[N - 8] = c[N - 8]
    a8[N - 8] = c[N - 8]
    for i in range(N - 9, -1, -1):
        v = 0.0
        for j in range(8):
            v += abs(c[i + j] - c[i + j + 1])
        r = abs(c[i] - c[i + 8]) / v if v != 0.0 else 0.0
        k = r * 0.5333333333333333 + 0.1333333333333333
        a7[i] = c[i] * k * k + a7[i + 1] * (1.0 - k * k)
        k = r * 0.2 + 0.1333333333333333
        a8[i] = c[i] * k * k + a8[i + 1] * (1.0 - k * k)

    # ---- true-range moving averages a10 (14) / a11 (200) -------------------
    def tr(i):
        return max(h[i], c[i + 1]) - min(l[i], c[i + 1])

    def tr_ma(period):
        out = np.full(N, nan)
        s = N - period - 1
        u = 0.0
        for i in range(N - 2, s - 1, -1):
            u += tr(i)
        out[s] = u / period
        for i in range(s - 1, -1, -1):
            out[i] = out[i + 1] + (tr(i) - tr(i + period)) / period
        return out

    a10 = tr_ma(14)
    a11 = tr_ma(200) if N > 200 else np.full(N, nan)

    def x0(i):
        if not np.isnan(a11[i]):
            return a11[i]
        if not np.isnan(a10[i]):
            return a10[i]
        return 0.0

    # ---- bands a6 / a9 ------------------------------------------------------
    L = N - 15
    a6 = np.zeros(N)
    a9 = np.zeros(N)
    for i in range(L, -1, -1):
        a6[i] = max(a7[i], a8[i]) + x0(i)
        a9[i] = min(a7[i], a8[i]) - x0(i)

    # ---- state machine ------------------------------------------------------
    a0 = np.full(N, nan)
    a2 = np.full(N, nan)
    a4 = np.full(N, nan)
    a1 = np.zeros(N)
    a5 = np.zeros(N)
    state = np.zeros(N, dtype=int)        # 0 none, 61 bullish, 173 bearish
    q0, t0 = 0, 0
    events = []                           # (trigger series-index j, 'BUY'/'SELL')

    for i in range(L, -1, -1):
        j = i + 1
        if q0 == 61:
            if c[j] < a4[j] - x0(j) * 0.1:                       # -> bearish
                a0[i] = a6[i]
                a2[i] = max(a7[i], a8[i])
                a4[i] = min(a7[i], a8[i])
                a2[i] = (a2[i] + a4[i]) / 2.0
                a1[j] = 1.0
                a5[j] = 0.0
                a1[i] = 1.0
                a5[i] = 0.0
                q0 = 173
                t0 = t[j]
                events.append((j, "SELL"))
            else:                                                 # stay bullish
                a0[i] = max(a7[i], a8[i])
                a2[i] = min(a7[i], a8[i])
                a4[i] = max(a4[j], a9[i]) if (t[i] - t0 > period_seconds) else a9[i]
                a2[i] = (a2[i] + a0[i]) / 2.0
                a1[i] = 0.0
                a5[i] = 1.0
        elif q0 == 173:
            if c[j] > a0[j] + x0(j) * 0.1:                       # -> bullish
                a0[i] = max(a7[i], a8[i])
                a2[i] = min(a7[i], a8[i])
                a4[i] = a9[i]
                a2[i] = (a2[i] + a0[i]) / 2.0
                a1[j] = 0.0
                a5[j] = 1.0
                a1[i] = 0.0
                a5[i] = 1.0
                q0 = 61
                t0 = t[j]
                events.append((j, "BUY"))
            else:                                                 # stay bearish
                a0[i] = min(a0[j], a6[i]) if (t[i] - t0 > period_seconds) else a6[i]
                a2[i] = max(a7[i], a8[i])
                a4[i] = min(a7[i], a8[i])
                a2[i] = (a2[i] + a4[i]) / 2.0
                a1[i] = 1.0
                a5[i] = 0.0
        else:                                                     # q0 == 0 (start)
            if c[j] > a6[j] + x0(j) * 0.1:
                a0[i] = max(a7[i], a8[i])
                a2[i] = min(a7[i], a8[i])
                a4[i] = a9[i]
                a2[i] = (a2[i] + a0[i]) / 2.0
                a1[i] = 0.0
                a5[i] = 1.0
                q0 = 61
                t0 = t[j]
                events.append((j, "BUY"))
            elif c[j] < a9[j] - x0(j) * 0.1:
                a0[i] = a6[i]
                a2[i] = max(a7[i], a8[i])
                a4[i] = min(a7[i], a8[i])
                a2[i] = (a2[i] + a4[i]) / 2.0
                a1[i] = 1.0
                a5[i] = 0.0
                q0 = 173
                t0 = t[j]
                events.append((j, "SELL"))
        state[i] = q0

    rev = lambda a: a[::-1]
    out = pd.DataFrame({
        "line1": rev(a0), "col1": rev(a1),        # plot 1
        "mid": rev(a2),                           # plot 2 (yellow)
        "line3": rev(a4), "col3": rev(a5),        # plot 3
        "band_hi": rev(a6), "band_lo": rev(a9),
        "ma_fast": rev(a7), "ma_slow": rev(a8),
        "atr14": rev(a10), "atr200": rev(a11), "state": rev(state),
    }, index=df.index)
    ev = [(df.index[N - 1 - j], d, float(df["Close"].iloc[N - 1 - j])) for j, d in events]
    return out, ev


# ============================== SWING (Swing.mq5) ===========================
def swing(df, last_bar_closed=True):
    """Port of Swing.mq5: Wilder RSI(14) smoothed by an adaptive (efficiency-ratio) filter."""
    c = df["Close"].values.astype(float)
    N = len(c)
    if N < 21:
        raise ValueError("Swing needs at least 21 bars")
    b0 = np.full(N, np.nan)
    b1 = np.ones(N)
    b2 = np.zeros(N)
    b3 = np.zeros(N)
    b4 = np.zeros(N)

    def rsi(i):
        if b4[i] != 0.0:
            return 100.0 - 100.0 / (1.0 + b3[i] / b4[i])
        return 100.0 if b3[i] != 0.0 else 50.0

    x = y = 0.0
    for i in range(1, 15):
        d = c[i] - c[i - 1]
        if d > 0.0:
            x += d
        else:
            y -= d
    b3[14], b4[14] = x / 14.0, y / 14.0
    b2[14] = rsi(14)
    for i in range(15, N):
        d = c[i] - c[i - 1]
        b3[i] = (b3[i - 1] * 13.0 + (d if d > 0.0 else 0.0)) / 14.0
        b4[i] = (b4[i - 1] * 13.0 + (-d if d < 0.0 else 0.0)) / 14.0
        b2[i] = rsi(i)

    b0[16] = b2[16]
    for i in range(17, N):
        n = abs(b2[i] - b2[i - 1]) + abs(b2[i - 1] - b2[i - 2]) + abs(b2[i - 2] - b2[i - 3])
        e = abs(b2[i] - b2[i - 3]) / n if n != 0.0 else 0.0
        k = e * 0.7777777777777778 + 0.2222222222222222
        b0[i] = b0[i - 1] + k * k * (b2[i] - b0[i - 1])
        b1[i] = 1.0
    b1[N - 1] = 1.0 if last_bar_closed else 0.0     # color idx: 0 = yellow, 1 = coral
    return pd.DataFrame({"swing": b0, "color": b1, "rsi": b2}, index=df.index)


def build_signal(df):
    """Signal logic taken from the original report: Robust (state machine) + Swing (RSI filter)."""
    rb, ev = robust(df, 86400)
    sw = swing(df, True)
    st = int(rb["state"].iloc[-1])
    bull = st == 61
    stop = float(rb["line3"].iloc[-1] if bull else rb["line1"].iloc[-1]) if st else float("nan")
    sw_last = float(sw["swing"].iloc[-1])
    sw_txt = "بالای ۶۰ (قدرت صعودی)" if sw_last > 60 else ("زیر ۴۰ (ضعف/نزولی)" if sw_last < 40
                                                          else "بین ۴۰ تا ۶۰ (خنثی)")
    last_ev = ev[-1] if ev else None
    if bull:
        fa, en, col = "وضعیت Robust: صعودی (خرید)", "BUY (Robust bullish)", C1
    elif st:
        fa, en, col = "وضعیت Robust: نزولی (فروش)", "SELL (Robust bearish)", C3
    else:
        fa, en, col = "وضعیت Robust: بدون سیگنال", "NO SIGNAL", "#8a8470"
    return dict(fa=fa, en=en, color=col, stop=stop, swing=sw_last, swing_txt=sw_txt,
                last_event=last_ev, events=ev, bull=bull)


def analyse(daily):
    gaps = detect_gaps(daily.index)
    monthly = to_monthly(daily)
    ax = TimeAxis(monthly.index[0], gaps)
    x = ax.months(monthly.index)
    a, b, r2, sigma, res = fit_loglinear(x, monthly["Close"].values)

    current = float(daily["Close"].iloc[-1])
    last_date = daily.index[-1]
    x_now = float(ax.months([last_date])[0])
    trend_now = float(np.exp(a + b * x_now))
    z = float(np.log(current / trend_now) / sigma)
    monthly_g = float(np.exp(b) - 1)

    stats = dict(
        current=current, trend=trend_now, r2=float(r2), monthly_g=monthly_g,
        annual_g=float((1 + monthly_g) ** 12 - 1), sigma=float(sigma), n=len(monthly),
        distance=current / trend_now - 1, z=z, zone=zone_text(z),
        last_date=last_date, gaps=gaps,
        targets={k: trend_now * float(np.exp(k * sigma)) for k in (1, 2, 3, -1, -2, -3)},
    )
    proj = []
    for h in (0, 3, 6, 12):
        tr = float(np.exp(a + b * (x_now + h)))
        proj.append(dict(h=h, trend=tr, **{f"sd{k}": tr * float(np.exp(k * sigma))
                                           for k in (1, 2, 3, -1, -2, -3)}))
    return dict(daily=daily, monthly=monthly, ax=ax, x=x, a=a, b=b, sigma=sigma,
                z_series=res / sigma, stats=stats, proj=proj)


# ============================== CHART =======================================
def build_chart(R, path=OUT_PNG):
    m, ax_t, a, b, s = R["monthly"], R["ax"], R["a"], R["b"], R["sigma"]
    S = R["stats"]
    grid = pd.date_range(m.index[0], m.index[-1] + pd.DateOffset(months=FORECAST_MONTHS), freq="MS")
    trend = np.exp(a + b * ax_t.months(grid))

    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(13, 12.5), facecolor=BG,
                                     gridspec_kw={"height_ratios": [3.2, 1.2, 1.5], "hspace": 0.3})
    for a_ in (a1, a2):
        a_.set_facecolor(PANEL)
        a_.grid(True, color=GRID, linewidth=0.8)
        for sp in a_.spines.values():
            sp.set_color(INK)

    a1.fill_between(grid, trend * np.exp(-s), trend * np.exp(s), color=C1, alpha=0.09, lw=0)
    for k, col in ((1, C1), (2, C2), (3, C3)):
        a1.plot(grid, trend * np.exp(k * s), color=col, lw=1.2, ls=":", label=f"+{k} SD")
        a1.plot(grid, trend * np.exp(-k * s), color=col, lw=1.2, ls=":", label=f"-{k} SD")
    a1.plot(grid, trend, color=INK, lw=2.2, ls="--", label="Log-Linear Trend")

    d = R["daily"]
    a1.plot(d.index, d["Close"], color="#9a9585", lw=0.7, alpha=0.8, label="TEPIX (daily)")
    a1.plot(m.index, m["Close"], color=UP, lw=1.8, label="TEPIX (monthly close)")
    for g0, g1 in S["gaps"]:
        a1.axvspan(g0, g1, color="#787878", alpha=0.18, lw=0)
    a1.scatter([S["last_date"]], [S["current"]], color=DOWN, s=45, zorder=5)
    a1.annotate(f"{S['current']:,.0f}", (S["last_date"], S["current"]),
                textcoords="offset points", xytext=(8, 8), fontsize=10, color=INK)

    a1.set_yscale("log")
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    a1.yaxis.set_minor_formatter(NullFormatter())
    a1.set_ylabel("TEPIX (log scale)", color=INK)
    a1.set_title(f"SAINVEST_  |  TEPIX LONG-TERM LOG-LINEAR REGRESSION   "
                 f"(Z = {S['z']:+.2f},  {S['zone']})", color=INK, fontsize=14,
                 fontweight="bold", pad=12)
    sg = R["signal"]
    sig_en, sig_col = sg["en"], sg["color"]
    since = f" since {sg['last_event'][0]:%Y-%m-%d}" if sg["last_event"] else ""
    cut = d.index[max(0, len(d) - 750)]
    for dt, kind, px in sg["events"]:
        if dt < cut:
            continue
        if kind == "BUY":
            a1.scatter([dt], [px * 0.97], marker="^", s=55, color=UP, edgecolor=INK, linewidth=0.6, zorder=6)
        else:
            a1.scatter([dt], [px * 1.03], marker="v", s=55, color=DOWN, edgecolor=INK, linewidth=0.6, zorder=6)
    a1.text(0.99, 0.04, f"SIGNAL: {sig_en}{since}  |  Swing {sg['swing']:.1f}", transform=a1.transAxes, ha="right", va="bottom",
            fontsize=13, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.4", fc=sig_col, ec="none"))
    a1.legend(loc="upper left", ncol=3, fontsize=8.5, framealpha=0.9)

    z = R["z_series"]
    cols = [C3 if abs(v) >= 2 else (C2 if abs(v) >= 1 else C1) for v in z]
    a2.bar(m.index, z, width=22, color=cols)
    for k, col in ((1, C1), (2, C2), (3, C3)):
        for sg in (1, -1):
            a2.axhline(sg * k, color=col, lw=0.9, ls=":")
    a2.axhline(0, color=INK, lw=1.3, ls="--")
    a2.set_ylabel("Z-Score (SD)", color=INK)
    a2.set_title("Detrended Z-Score (monthly)", color=INK, fontsize=11)

    # SD targets table
    a3.axis("off")
    a3.set_title("SD Targets", color=INK, fontsize=11)
    rows = []
    for k in (3, 2, 1, 0, -1, -2, -3):
        lvl = S["trend"] if k == 0 else S["targets"][k]
        name = "Trend" if k == 0 else f"{k:+d} SD"
        rows.append([name, f"{lvl:,.0f}", f"{(lvl / S['current'] - 1) * 100:+.1f}%"])
    tb = a3.table(cellText=rows, colLabels=["Level", "Price", "vs Current"],
                  cellLoc="center", loc="center", colWidths=[0.2, 0.3, 0.25])
    tb.auto_set_font_size(False)
    tb.set_fontsize(10.5)
    tb.scale(1, 1.35)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor("#00000022")
        cell.set_facecolor("#efe9d8" if r == 0 else PANEL)
        if r > 0 and rows[r - 1][0] == "Trend":
            cell.set_text_props(fontweight="bold")

    fig.savefig(path, dpi=140, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


# ============================== TELEGRAM TEXT ===============================
def fmt(v, d=0):
    return f"{v:,.{d}f}"


def pct(v, d=2, sign=False):
    return f"{v * 100:+.{d}f}%" if sign else f"{v * 100:.{d}f}%"


def build_caption(R, slug):
    S, sg = R["stats"], R["signal"]
    pos = "بالاتر" if S["distance"] >= 0 else "پایین‌تر"
    return (
        "📊 <b>رگرسیون بلندمدت شاخص کل (TEPIX)</b>\n"
        f"شاخص: <b>{fmt(S['current'])}</b> | خط روند: {fmt(S['trend'])}\n"
        f"{pct(abs(S['distance']), 1)} {pos} از روند | Z-Score: <b>{S['z']:+.2f}</b>\n"
        f"محدوده: {S['zone']}\n"
        f"رشد سالانه روند: {pct(S['annual_g'], 1)}\n"
        f"🎯 <b>{sg['fa']}</b>"
        + (f" (از {sg['last_event'][0]:%Y-%m-%d})" if sg["last_event"] else "") + "\n"
        + (f"{'حد پایین' if sg['bull'] else 'حد بالای'} متحرک: {fmt(sg['stop'])} | " if sg["stop"] == sg["stop"] else "")
        + f"Swing: {sg['swing']:.1f} — {sg['swing_txt']}"
        + stale_note(S)
    )


def stale_note(S):
    age = (pd.Timestamp(datetime.now(TZ_TEHRAN).date()) - S["last_date"]).days
    return f"\n⚠️ آخرین داده {age} روز قدیمی است." if age > STALE_DAYS else ""


def tg_photo(path, caption):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption[:1024],
                                     "parse_mode": "HTML"}, files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram photo error:", r.text)
    r.raise_for_status()


def tg_text(text):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    while text:
        cut = len(text) if len(text) <= 4000 else (text.rfind("\n", 0, 4000) or 4000)
        r = requests.post(url, data={"chat_id": CHAT_ID, "text": text[:cut], "parse_mode": "HTML",
                                     "disable_web_page_preview": True}, timeout=30)
        if r.status_code != 200:
            print("Telegram text error:", r.text)
        r.raise_for_status()
        text = text[cut:].lstrip("\n")


# ============================== MAIN ========================================
def main():
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError("BOT_TOKEN / CHAT_ID are not set")
    try:
        daily, slug = fetch_index()
    except Exception as e:  # tell the channel owner instead of failing silently
        msg = f"⚠️ ایجنت رگرسیون شاخص کل نتوانست داده TGJU را بگیرد.\n{e}"
        print(msg, file=sys.stderr)
        tg_text(msg)
        sys.exit(1)

    R = analyse(daily)
    R["signal"] = build_signal(daily)
    S = R["stats"]
    print(f"months={S['n']} R2={S['r2']:.4f} sigma={S['sigma']:.4f} z={S['z']:+.3f} zone={S['zone']}")

    png = build_chart(R)
    tg_photo(png, build_caption(R, slug))
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
