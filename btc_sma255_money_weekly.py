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

PART 2 - FCS Sadeqi (Sadeghi 2026, "A Probabilistic Full-Cycle Synthesis for Bitcoin"):
  Monte Carlo (20,000 draws, fixed seed) over bottom zone x peak multiple x duration;
  outputs expected/median peak, percentiles, event probabilities, peak-date window,
  plus the historical-cycle table recomputed from live price data.
  Calibration note: the paper does not state the width of the bottom-date window; a uniform
  +-3 months around mid-Nov 2026 reproduces every number in the paper's Tables 2 and 3.

Env vars: BOT_TOKEN, CHAT_ID  (optional: FRED_API_KEY, BGEOMETRICS_TOKEN, ONLY=money|fcs)   (optional: DRY_RUN=1 -> no Telegram, just save charts)
"""

import io
import os
import sys
import time
import traceback
from datetime import datetime, timezone, timedelta

from concurrent.futures import ThreadPoolExecutor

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
UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
      "Accept": "text/csv,application/json,text/plain,*/*", "Accept-Language": "en-US,en;q=0.9"}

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
def _get(url, params=None, tries=2, timeout=(8, 25), headers=None):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=timeout, headers=headers or UA)
            r.raise_for_status()
            return r
        except Exception as e:  # noqa: BLE001
            last = e
            print(f"  request failed ({i + 1}/{tries}): {e}", flush=True)
            time.sleep(3)
    raise last


# ----------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------
DATA_DIR = os.environ.get("DATA_DIR", "data")
STALE = []  # names of series served from cache (shown as a warning in the report)


CACHE_VALIDATORS = {}


def cached(name, fn, *a):
    """Run fn(*a); on success store to data/cache_<name>.csv, on failure fall back to that file."""
    path = os.path.join(DATA_DIR, f"cache_{name}.csv")
    try:
        s = fn(*a)
        os.makedirs(DATA_DIR, exist_ok=True)
        s.to_frame("v").to_csv(path, index_label="date")
        return s
    except Exception as e:  # noqa: BLE001
        if os.path.exists(path):
            print(f"  !! {name}: live fetch failed ({e}); USING CACHED COPY", flush=True)
            d = pd.read_csv(path)
            dates = pd.to_datetime(d.iloc[:, 0], errors="coerce")
            vals = pd.to_numeric(d.iloc[:, 1], errors="coerce")
            ok = dates.notna() & vals.notna()
            cs = pd.Series(vals[ok].values, index=dates[ok].values)
            v = CACHE_VALIDATORS.get(name)
            if v is not None:
                try:
                    v(cs)
                except Exception as ve:  # noqa: BLE001
                    print(f"  !! cache for {name} is INVALID and is ignored: {ve}", flush=True)
                    try:
                        os.remove(path)
                    except OSError:
                        pass
                    raise e
            STALE.append(name)
            return cs
        raise


def _bg_headers():
    h = dict(UA)
    tok = os.environ.get("BGEOMETRICS_TOKEN")
    if tok:
        h["Authorization"] = f"Bearer {tok}"
    return h


def fetch_bgeometrics(endpoint):
    """BGeometrics Bitcoin Data API (the source used in the papers). Defensive parsing."""
    print(f"Fetching BGeometrics {endpoint}...", flush=True)
    js = _get(f"https://bitcoin-data.com/v1/{endpoint}", tries=1, timeout=(8, 60),
              headers=_bg_headers()).json()
    rows = js if isinstance(js, list) else js.get("data", [])
    dates, vals = [], []
    skip = {"d", "date", "theDay", "unixTs", "timestamp"}
    for o in rows:
        d = o.get("d") or o.get("date") or o.get("theDay")
        v = None
        for k, x in o.items():
            if k in skip:
                continue
            try:
                v = float(x)
                break
            except (TypeError, ValueError):
                continue
        if d is not None and v is not None:
            dates.append(d)
            vals.append(v)
    if not dates:
        raise RuntimeError(f"BGeometrics {endpoint}: no parsable rows")
    s = pd.Series(vals, index=pd.to_datetime(dates).tz_localize(None).normalize())
    return s[~s.index.duplicated(keep="last")].sort_index()


def fetch_realized_price():
    """Realized price (USD). BGeometrics first, CoinMetrics (CapRealUSD / SplyCur) fallback."""
    try:
        return float(fetch_bgeometrics("realized-price").iloc[-1])
    except Exception as e:  # noqa: BLE001
        print(f"  BGeometrics realized-price failed: {e}", flush=True)
    r = _get("https://community-api.coinmetrics.io/v4/timeseries/asset-metrics",
             {"assets": "btc", "metrics": "CapRealUSD,SplyCur", "frequency": "1d", "page_size": 5})
    last = r.json()["data"][-1]
    return float(last["CapRealUSD"]) / float(last["SplyCur"])


def fetch_btc_coinmetrics():
    print("Fetching BTC price from CoinMetrics...")
    url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics"
    params = {"assets": "btc", "metrics": "PriceUSD", "frequency": "1d",
              "start_time": "2013-06-01", "page_size": 10000}
    rows = []
    js = _get(url, params, tries=3, timeout=(8, 60)).json()
    while True:
        rows += js.get("data", [])
        nxt = js.get("next_page_url")
        if not nxt:
            break
        js = _get(nxt, tries=3, timeout=(8, 60)).json()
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


BTC_NEED_FROM = pd.Timestamp("2014-04-30")   # SMA-255 must exist on 2015-01-01


def _btc_validate(s):
    if len(s) < 3000 or s.index[0] > pd.Timestamp("2014-10-31"):
        raise RuntimeError(f"BTC history starts {s.index[0]:%Y-%m-%d} (need 2014-04 or earlier)")
    if (pd.Timestamp.today().normalize() - s.index[-1]).days > 2:
        raise RuntimeError(f"BTC last date {s.index[-1]:%Y-%m-%d} is stale (need yesterday/today)")
    return s


def _fetch_btc_live():
    """Merge several sources: the freshest source wins on overlap, older sources
    back-fill earlier history and gaps (BGeometrics free tier returns only ~4 years)."""
    merged = None
    for name, fn in (("BGeometrics", lambda: fetch_bgeometrics("btc-price")),
                     ("CoinMetrics", fetch_btc_coinmetrics),
                     ("yfinance", fetch_btc_yfinance)):
        try:
            s = fn()
            s = s[s > 0].dropna()
            print(f"BTC source {name}: {len(s)} rows, {s.index[0]:%Y-%m-%d} -> {s.index[-1]:%Y-%m-%d}", flush=True)
            if merged is None:
                merged = s
            else:
                a, b = (s, merged) if s.index[-1] > merged.index[-1] else (merged, s)
                merged = a.combine_first(b)
            merged = merged.sort_index()
            try:
                _btc_validate(merged)
                if merged.index[0] <= BTC_NEED_FROM:
                    break
            except RuntimeError:
                pass
        except Exception as e:  # noqa: BLE001
            print(f"  {name} failed: {e}", flush=True)
    if merged is None:
        raise RuntimeError("no BTC price source worked")
    _btc_validate(merged)
    print(f"BTC price merged: {len(merged)} rows, {merged.index[0]:%Y-%m-%d} -> {merged.index[-1]:%Y-%m-%d}", flush=True)
    return merged


def fetch_btc():
    return cached("btc_price", _fetch_btc_live)


CACHE_VALIDATORS["btc_price"] = lambda s: _btc_validate_cache(s)


def _btc_validate_cache(s):
    if len(s) < 3000 or s.index[0] > pd.Timestamp("2014-10-31"):
        raise RuntimeError("cached BTC history too short")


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


# Fallback only (if FRED is unreachable): approximate euro-area M3, EUR trillion
EZ_M3_FALLBACK_T = {
    "2013-12-01": 9.9, "2014-12-01": 10.4, "2015-12-01": 10.9, "2016-12-01": 11.5,
    "2017-12-01": 12.1, "2018-12-01": 12.5, "2019-12-01": 13.3, "2020-12-01": 14.8,
    "2021-12-01": 15.6, "2022-12-01": 16.0, "2023-12-01": 16.1, "2026-08-01": 17.63,
}


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as e:  # noqa: BLE001
        print(f"  FAILED {getattr(fn, '__name__', fn)}{a}: {e}", flush=True)
        return None


def validate_m2(s):
    """Reject anything that is not US M2 (e.g. M1 ~19.7T would silently ruin the fit).
    Reference (FRED M2SL, billions): ~11,600 in Jan 2015, ~23,300 in Aug 2026."""
    s = s.dropna()
    if s.empty:
        raise RuntimeError("M2 series empty")
    last = float(s.iloc[-1])
    if not (21000 <= last <= 32000):
        raise RuntimeError(f"M2 sanity check failed: latest value {last:,.0f}bn "
                           f"(dated {s.index[-1]:%Y-%m}, {len(s)} rows) is not US M2 "
                           "(expected ~23,000-24,000bn in 2026)")
    early = s[s.index <= pd.Timestamp("2015-01-31")]
    if not early.empty:
        e = float(early.iloc[-1])
        if not (10800 <= e <= 12400):
            raise RuntimeError(f"M2 sanity check failed: Jan-2015 value {e:,.0f}bn (expected ~11,600bn)")
    return s


def fetch_us_m2_fed_ddp():
    """Fallback: Federal Reserve H.6 Data Download Program (monthly M2, SA, billions)."""
    r = _get("https://www.federalreserve.gov/datadownload/Output.aspx",
             params={"rel": "H6", "series": "798e2796917702a5f8423426ba7e6b42", "lastobs": "",
                     "from": "", "to": "", "filetype": "csv", "label": "include",
                     "layout": "seriescolumn"})
    dates, vals = [], []
    for line in r.text.splitlines():
        parts = line.strip().split(",")
        if len(parts) >= 2 and len(parts[0]) == 7 and parts[0][4] == "-":
            try:
                vals.append(float(parts[1]))
                dates.append(pd.Timestamp(parts[0] + "-01"))
            except ValueError:
                continue
    s = pd.Series(vals, index=dates).dropna()
    if s.empty:
        raise RuntimeError("Fed DDP M2 parse failed")
    return validate_m2(s)


CACHE_VALIDATORS["m2sl"] = validate_m2


def fetch_us_m2():
    try:
        return validate_m2(fetch_fred("M2SL"))
    except Exception as e:  # noqa: BLE001
        print(f"  FRED M2SL failed ({e}); trying Federal Reserve DDP...", flush=True)
        return fetch_us_m2_fed_ddp()


def fetch_fx(fred_id, yf_ticker):
    """Daily FX: yfinance first (fast), FRED as fallback."""
    try:
        import yfinance as yf
        df = yf.download(yf_ticker, start="2013-01-01", progress=False,
                         auto_adjust=True, timeout=20)
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        s = df["Close"].dropna()
        s.index = pd.to_datetime(s.index).tz_localize(None)
        if len(s) > 500:
            return s
    except Exception as e:  # noqa: BLE001
        print(f"  yfinance {yf_ticker} failed: {e}", flush=True)
    return fetch_fred(fred_id)


def build_money():
    """Returns monthly DataFrame (USD): us, cn, ez, jp, global."""
    print("Fetching money & FX in parallel...", flush=True)
    with ThreadPoolExecutor(max_workers=5) as ex:
        f_us = ex.submit(_safe, cached, "m2sl", fetch_us_m2)
        f_cny = ex.submit(_safe, cached, "cny", fetch_fx, "DEXCHUS", "CNY=X")      # CNY per USD
        f_eur = ex.submit(_safe, cached, "eur", fetch_fx, "DEXUSEU", "EURUSD=X")   # USD per EUR
        f_jpy = ex.submit(_safe, cached, "jpy", fetch_fx, "DEXJPUS", "JPY=X")      # JPY per USD
        f_ez = ex.submit(_safe, cached, "ez_m3", fetch_fred, "MABMM301EZM189N")
        us_raw, cny_raw, eur_raw, jpy_raw, ez_raw = (f.result() for f in (f_us, f_cny, f_eur, f_jpy, f_ez))

    if us_raw is None:
        raise RuntimeError("هیچ منبع معتبری برای M2 آمریکا در دسترس نبود (FRED و Fed ناموفق؛ کش معتبر هم وجود ندارد). "
                           "راه‌حل: کلید رایگان FRED را با نام FRED_API_KEY در Secrets بگذار، یا CSV سری M2SL "
                           "را از fred.stlouisfed.org/series/M2SL دانلود و به نام data/cache_m2sl.csv commit کن "
                           "(آخرین مقدارش باید حدود ۲۳٬۰۰۰ باشد).")
    try:
        us_raw = validate_m2(us_raw)
    except Exception as e:  # noqa: BLE001
        bad = os.path.join(DATA_DIR, "cache_m2sl.csv")
        if os.path.exists(bad):
            os.remove(bad)  # self-heal: never keep (or re-commit) a wrong M2 cache
            print(f"  deleted invalid cache file {bad}", flush=True)
        raise RuntimeError(f"{e}. If data/cache_m2sl.csv exists it is the WRONG series: delete it and "
                           "replace it with the CSV downloaded from fred.stlouisfed.org/series/M2SL.")
    us = _month_start(us_raw) * 1e9  # billions -> dollars
    us_last_obs = us.index[-1]
    months = pd.date_range("2013-01-01", pd.Timestamp.today().to_period("M").to_timestamp(), freq="MS")

    def on(x):
        return x.reindex(x.index.union(months)).ffill().bfill().reindex(months)

    out = pd.DataFrame({"us": on(us)})
    out["global"] = np.nan
    global_ok = False
    try:
        if cny_raw is None or eur_raw is None or jpy_raw is None:
            raise RuntimeError("FX series unavailable")
        cny = _month_start(cny_raw.resample("MS").mean().dropna())
        eur = _month_start(eur_raw.resample("MS").mean().dropna())
        jpy = _month_start(jpy_raw.resample("MS").mean().dropna())
        if ez_raw is not None:
            ez_local = extend_linear(_scale_to_units(_month_start(ez_raw)), *EZ_M3_ANCHOR)
        else:
            print("  euro M3 from FRED unavailable -> using approximate fallback anchors", flush=True)
            ez_local = anchors_to_monthly(EZ_M3_FALLBACK_T, 1e12)
        cn_local = anchors_to_monthly(CN_M2_ANCHORS_T, 1e12)
        jp_local = anchors_to_monthly(JP_M2_ANCHORS_T, 1e12)
        out["cn"] = on(cn_local) / on(cny)
        out["ez"] = on(ez_local) * on(eur)
        out["jp"] = on(jp_local) / on(jpy)
        out["global"] = out[["us", "cn", "ez", "jp"]].sum(axis=1)
        global_ok = True
    except Exception as e:  # noqa: BLE001
        print(f"Global 4-block build failed, US model only: {e}", flush=True)
    return out, us_last_obs, global_ok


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


# Reference points taken from the papers / FRED, used to audit the live data
PAPER_PRICE_POINTS = [  # (window start, window end, min|max, paper value)
    ("2015-01-01", "2015-03-31", "min", 178), ("2017-10-01", "2018-01-31", "max", 19279),
    ("2018-10-01", "2019-02-28", "min", 3237), ("2021-09-01", "2021-12-31", "max", 67566),
    ("2022-09-01", "2022-12-31", "min", 15787), ("2025-08-01", "2025-12-31", "max", 124824),
]
M2_CHECKS = [("2021-01-01", 19359.7), ("2023-10-01", 20732.9)]   # FRED M2SL, billions
PAPER_BLOCKS_AUG26 = {"us": 23.3, "cn": 53.0, "ez": 20.4, "jp": 8.1}  # $T


def data_checks(price, monthly):
    """Audit the inputs against known reference values. Returns (lines, n_bad)."""
    lines, bad = [], 0
    for t0, t1, kind, ref in PAPER_PRICE_POINTS:
        w = price[t0:t1]
        if w.empty:
            lines.append(f"⚠️ قیمت {t0[:7]}: داده وجود ندارد")
            bad += 1
            continue
        v = float(w.min() if kind == "min" else w.max())
        ok = abs(v / ref - 1) < 0.03
        bad += (not ok)
        lines.append(f"{'✅' if ok else '⚠️'} قیمت {t0[:7]}: {v:,.0f} (مقاله {ref:,})")
    seg = price[price.index >= pd.Timestamp("2014-04-01")]
    miss = (seg.index[-1] - seg.index[0]).days + 1 - len(seg)
    ok = miss <= 0.01 * len(seg)
    bad += (not ok)
    lines.append(f"{'✅' if ok else '⚠️'} پیوستگی قیمت روزانه: {miss} روز گمشده از {len(seg)} (شروع {price.index[0]:%Y-%m-%d})")
    for d, ref in M2_CHECKS:
        try:
            v = float(monthly["us"].loc[pd.Timestamp(d)]) / 1e9
            ok = abs(v / ref - 1) < 0.015
        except Exception:  # noqa: BLE001
            v, ok = float("nan"), False
        bad += (not ok)
        lines.append(f"{'✅' if ok else '⚠️'} M2 آمریکا {d[:7]}: {v:,.0f} میلیارد (FRED {ref:,.0f})")
    try:
        row = monthly.loc[pd.Timestamp("2026-08-01")]
        comp = {k: float(row[k]) / 1e12 for k in ("us", "cn", "ez", "jp") if k in row.index}
        if len(comp) == 4:
            txt = " | ".join(f"{k.upper()} {comp[k]:.1f}/{PAPER_BLOCKS_AUG26[k]}" for k in comp)
            ok = all(abs(comp[k] / PAPER_BLOCKS_AUG26[k] - 1) < 0.05 for k in comp)
            bad += (not ok)
            lines.append(f"{'✅' if ok else '⚠️'} بلوک‌های اوت ۲۰۲۶ ($T، محاسبه/مقاله): {txt}")
    except Exception:  # noqa: BLE001
        pass
    # informational (no pass/fail): lets us compare against the paper's charts by eye
    sma = price.rolling(SMA_WINDOW).mean()
    pts = []
    for d in ("2015-01-01", "2018-07-01", "2022-03-01", "2023-01-01", "2026-01-01"):
        v = sma.asof(pd.Timestamp(d))
        pts.append(f"{d[:7]}: {v:,.0f}" if pd.notna(v) else f"{d[:7]}: -")
    lines.append("ℹ️ SMA-255 در تاریخ‌های کلیدی → " + " | ".join(pts))
    mp = []
    for d in ("2015-01-01", "2019-12-01", "2020-06-01", "2022-04-01", "2026-08-01"):
        try:
            mp.append(f"{d[:7]}: {float(monthly['us'].loc[pd.Timestamp(d)]) / 1e9:,.0f}")
        except Exception:  # noqa: BLE001
            mp.append(f"{d[:7]}: -")
    lines.append("ℹ️ M2 آمریکا (میلیارد $) → " + " | ".join(mp))
    return lines, bad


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


def build_report(price_last, price_date, res_us, res_gl, us_last_obs, anchor_warn, global_ok, dq=None):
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
    if dq:
        L.append("<b>🔬 کنترل کیفیت داده (مقایسه با مقدارهای مرجع)</b>")
        L.extend(dq)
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
# PART 2: FCS SADEQI  (probabilistic full-cycle synthesis)
# ----------------------------------------------------------------------------
FCS_N = int(os.environ.get("FCS_DRAWS", "20000"))
FCS_SEED = 42
BOTTOM_ZONES = [(45e3, 55e3, 0.20), (55e3, 70e3, 0.50), (70e3, 85e3, 0.30)]
MULT_ZONES = [(2.6, 3.4, 0.45), (3.4, 4.6, 0.40), (4.6, 6.0, 0.15)]
DUR_ZONES = [(28, 32, 0.25), (32, 37, 0.55), (37, 42, 0.20)]   # months
BOTTOM_CENTER = pd.Timestamp("2026-11-15")      # ~17 months before the Apr-2028 halving
BOTTOM_HALF_WIDTH_MONTHS = 3.0                  # calibrated (paper does not state it)
MONTH_DAYS = 30.4375

# (trough window, peak window) for the three completed cycles (paper Table 1)
CYCLE_WINDOWS = [
    (("2015-01-01", "2015-03-31"), ("2017-10-01", "2018-01-31")),
    (("2018-10-01", "2019-02-28"), ("2021-09-01", "2021-12-31")),
    (("2022-09-01", "2022-12-31"), ("2025-08-01", "2025-12-31")),
]


def _mixture(rng, zones, n):
    w = np.array([z[2] for z in zones])
    idx = rng.choice(len(zones), size=n, p=w / w.sum())
    lo = np.array([z[0] for z in zones])[idx]
    hi = np.array([z[1] for z in zones])[idx]
    return rng.uniform(lo, hi), idx


def cycles_table(price):
    rows = []
    for (t0, t1), (p0, p1) in CYCLE_WINDOWS:
        t = price[t0:t1]
        pk = price[p0:p1]
        if t.empty or pk.empty:
            return None
        td, pd_ = t.idxmin(), pk.idxmax()
        rows.append({"trough_date": td, "trough": float(t.min()), "peak_date": pd_,
                     "peak": float(pk.max()),
                     "months": (pd_ - td).days / MONTH_DAYS,
                     "multiple": float(pk.max() / t.min())})
    lm = np.log([r["multiple"] for r in rows])
    slope, icpt = np.polyfit(np.arange(len(lm)), lm, 1)
    next_mult = float(np.exp(icpt + slope * len(lm)))
    return rows, next_mult


def fcs_monte_carlo(n=FCS_N, seed=FCS_SEED):
    rng = np.random.default_rng(seed)
    bottom, _ = _mixture(rng, BOTTOM_ZONES, n)
    mult, _ = _mixture(rng, MULT_ZONES, n)
    dur, _ = _mixture(rng, DUR_ZONES, n)
    off = rng.uniform(-BOTTOM_HALF_WIDTH_MONTHS, BOTTOM_HALF_WIDTH_MONTHS, n)
    bdate = BOTTOM_CENTER + pd.to_timedelta(off * MONTH_DAYS, unit="D")
    pdate = bdate + pd.to_timedelta(dur * MONTH_DAYS, unit="D")
    peak = bottom * mult
    yr = np.asarray(pdate.year)
    r = {
        "n": n, "peak": peak, "pdate": pdate, "bottom": bottom,
        "e_bottom": float(bottom.mean()), "e_peak": float(peak.mean()),
        "med_peak": float(np.median(peak)),
        "p10": float(np.percentile(peak, 10)), "p90": float(np.percentile(peak, 90)),
        "e_dur": float(dur.mean()),
        "med_date": pd.Timestamp(int(np.median(pdate.asi8))),
        "ge": {k: float((peak >= k).mean()) for k in (150e3, 200e3, 250e3, 300e3)},
        "y2029": float((yr == 2029).mean()), "y2030": float((yr == 2030).mean()),
        "before_jul29": float((pdate < pd.Timestamp("2029-07-01")).mean()),
        "bot_lt55": float((bottom < 55e3).mean()), "bot_gt70": float((bottom > 70e3).mean()),
        "cond150": float(peak[peak >= 150e3].mean()) if (peak >= 150e3).any() else float("nan"),
    }
    return r


def make_fcs_charts(r, path_hist, path_scatter):
    # Figure 1: histogram
    fig, ax = plt.subplots(figsize=(13, 5.5), dpi=140)
    fig.patch.set_facecolor(BG)
    _style(ax)
    ax.hist(np.clip(r["peak"] / 1e3, 100, 500), bins=70, range=(100, 500), color="#5aa9e6")
    ax.axvline(r["med_peak"] / 1e3, color="#f5d20a", ls="--", lw=1.4,
               label=f"median ${r['med_peak'] / 1e3:,.0f}k")
    ax.axvline(r["e_peak"] / 1e3, color="#e0463c", ls=":", lw=1.4,
               label=f"expected ${r['e_peak'] / 1e3:,.0f}k")
    ax.set_xlabel("Cycle peak (thousand USD)")
    ax.set_ylabel("Frequency")
    ax.set_title("SAINVEST_  |  FCS Sadeqi: next-cycle peak distribution", color=FG, fontsize=11)
    leg = ax.legend(fontsize=8, facecolor=BG, edgecolor=GRID, loc="upper right")
    for t in leg.get_texts():
        t.set_color(FG)
    fig.text(0.01, 0.01, "SAINVEST_ | method: Sadeghi (2026) FCS Sadeqi", color="#6b7080", fontsize=7)
    fig.tight_layout()
    fig.savefig(path_hist, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Figure 2: joint date/price scatter
    fig, ax = plt.subplots(figsize=(13, 5.5), dpi=140)
    fig.patch.set_facecolor(BG)
    _style(ax)
    k = min(8000, len(r["peak"]))
    ax.scatter(r["pdate"][:k], r["peak"][:k], s=3, color="#3d7db3", alpha=0.35)
    for lvl, col in ((150e3, "#e0463c"), (200e3, "#e8872b"), (250e3, "#f5d20a")):
        ax.axhline(lvl, color=col, ls=":", lw=1.1, label=f"{lvl / 1e3:,.0f}k")
    ax.scatter([r["med_date"]], [r["med_peak"]], s=60, color="#f5d20a", zorder=5, label="median")
    ax.set_yscale("log")
    ax.set_ylabel("USD (log)")
    ax.set_title("SAINVEST_  |  FCS Sadeqi: probable peak window", color=FG, fontsize=11)
    leg = ax.legend(fontsize=8, facecolor=BG, edgecolor=GRID, loc="upper left")
    for t in leg.get_texts():
        t.set_color(FG)
    fig.tight_layout()
    fig.savefig(path_scatter, facecolor=fig.get_facecolor())
    plt.close(fig)


def build_fcs_report(price, r, cyc, realized):
    now = datetime.now(TEHRAN).strftime("%Y-%m-%d")
    last = float(price.iloc[-1])
    L = []
    L.append("🔮 <b>FCS Sadeqi | سنتز احتمالاتی چرخه کامل بیت‌کوین</b>")
    L.append(f"تاریخ گزارش: {now}  |  شبیه‌سازی: {r['n']:,} مسیر مونت‌کارلو")
    L.append("")
    L.append("<b>📍 وضعیت فعلی</b>")
    L.append(f"• قیمت: <b>${last:,.0f}</b>")
    cyc_rows = None
    if cyc is not None:
        cyc_rows, next_mult = cyc
        pk = cyc_rows[-1]
        dd = last / pk["peak"] - 1
        mths = (price.index[-1] - pk["peak_date"]).days / MONTH_DAYS
        L.append(f"• سقف چرخه‌ی قبل: ${pk['peak']:,.0f} ({pk['peak_date']:%Y-%m}) | افت فعلی از سقف: {dd * 100:+.0f}٪ | {mths:.0f} ماه از سقف گذشته")
        e_dd = r["e_bottom"] / pk["peak"] - 1
        L.append(f"• کف مورد انتظار مدل (${r['e_bottom']:,.0f}) یعنی افت {abs(e_dd) * 100:.0f}٪ از سقف")
    sma438 = price.rolling(438).mean().iloc[-1]
    y26 = price[price.index >= pd.Timestamp("2026-01-01")]
    L.append(f"• میانگین ۴۳۸ روزه: ${sma438:,.0f}")
    if not y26.empty:
        L.append(f"• بازه ۲۰۲۶: ${y26.min():,.0f} تا ${y26.max():,.0f}")
    if realized:
        L.append(f"• Realized Price: ${realized:,.0f} (فاصله قیمت از آن: {(last / realized - 1) * 100:+.0f}٪)")
    L.append("")
    if cyc_rows:
        L.append("<b>🕰 چرخه‌های کامل‌شده (محاسبه‌شده از داده)</b>")
        for i, c in enumerate(cyc_rows):
            L.append(f"• {c['trough_date']:%Y-%m} ${c['trough']:,.0f} → {c['peak_date']:%Y-%m} ${c['peak']:,.0f} | {c['months']:.1f} ماه | {c['multiple']:.1f}×")
        L.append(f"• برون‌یابی لگ‌خطی ضرایب: چرخه‌ی بعد ≈ {next_mult:.1f}× (فقط سناریوی استرس/کران پایین)")
        L.append("")
    L.append("<b>🎲 فرض‌های مدل</b>")
    L.append("• کف: ۴۵–۵۵k (احتمال ۲۰٪) | ۵۵–۷۰k (۵۰٪) | ۷۰–۸۵k (۳۰٪)؛ تاریخ کف حدود نیمه نوامبر ۲۰۲۶ (۱۷ ماه مانده به هاوینگ آوریل ۲۰۲۸)")
    L.append("• ضریب سقف/کف: ۲٫۶–۳٫۴× (۴۵٪) | ۳٫۴–۴٫۶× (۴۰٪) | ۴٫۶–۶٫۰× (۱۵٪)")
    L.append("• مدت کف تا سقف: ۲۸–۳۲ ماه (۲۵٪) | ۳۲–۳۷ (۵۵٪) | ۳۷–۴۲ (۲۰٪)")
    L.append("")
    L.append("<b>📊 نتایج</b>")
    L.append(f"• کف مورد انتظار: <b>${r['e_bottom']:,.0f}</b>")
    L.append(f"• سقف مورد انتظار: <b>${r['e_peak']:,.0f}</b>  |  میانه: <b>${r['med_peak']:,.0f}</b>")
    L.append(f"• صدک ۱۰ تا ۹۰ سقف: ${r['p10']:,.0f} تا ${r['p90']:,.0f}")
    L.append(f"• مدت مورد انتظار: {r['e_dur']:.1f} ماه  |  میانه تاریخ سقف: <b>{r['med_date']:%Y-%m-%d}</b>")
    L.append("")
    L.append("<b>🎯 احتمال رویدادها</b>")
    for k, v in r["ge"].items():
        L.append(f"• سقف ≥ ${k / 1e3:,.0f}k: <b>{v * 100:.0f}٪</b>")
    L.append(f"• سقف در ۲۰۲۹: {r['y2029'] * 100:.0f}٪ | در ۲۰۳۰: {r['y2030'] * 100:.0f}٪ | قبل از ژوئیه ۲۰۲۹: {r['before_jul29'] * 100:.0f}٪")
    L.append(f"• کف زیر ۵۵k: {r['bot_lt55'] * 100:.0f}٪ | کف بالای ۷۰k: {r['bot_gt70'] * 100:.0f}٪")
    L.append(f"• میانگین سقف به شرط سقف ≥ ۱۵۰k: ${r['cond150']:,.0f}")
    L.append("")
    L.append("ℹ️ این ابزار «مکان‌یاب زمان و بزرگی چرخه» است، نه قیمت تضمین‌شده. اگر رشد نقدینگی متوقف شود ضریب بعدی می‌تواند به سمت ۱٫۹× برود (سقف حدود ۱۲۰–۱۵۰k)؛ با شتاب نقدینگی، دم راست بالای ۳۰۰k چاق‌تر می‌شود. پیمایش با seed ثابت انجام شده تا خروجی هفته‌به‌هفته فقط با تغییر داده تغییر کند.")
    L.append("⚠️ توصیه خرید یا فروش نیست.")
    L.append("روش: Sadeghi (2026) FCS Sadeqi — محاسبه: SAINVEST_")
    L.append("")
    L.append("📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>")
    return "\n".join(L)


def run_fcs(price):
    cyc = _safe(cycles_table, price)
    realized = _safe(fetch_realized_price)
    r = fcs_monte_carlo()
    p1 = os.path.join(OUT_DIR, "fcs_peak_distribution.png")
    p2 = os.path.join(OUT_DIR, "fcs_peak_window.png")
    make_fcs_charts(r, p1, p2)
    print(f"FCS: E[bottom]={r['e_bottom']:,.0f} E[peak]={r['e_peak']:,.0f} median={r['med_peak']:,.0f} "
          f"P>=200k={r['ge'][200e3]:.0%} median date={r['med_date']:%Y-%m-%d}", flush=True)
    report = build_fcs_report(price, r, cyc, realized)
    caps = [(p1, f"🔮 FCS Sadeqi | سقف مورد انتظار ${r['e_peak'] / 1e3:,.0f}k | میانه ${r['med_peak'] / 1e3:,.0f}k"),
            (p2, f"🗓 پنجره‌ی احتمالی سقف | میانه {r['med_date']:%Y-%m}")]
    return caps, report


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def run_money(price):
    sma = price.rolling(SMA_WINDOW).mean()
    monthly, us_last_obs, global_ok = build_money()
    daily = monthly.reindex(monthly.index.union(price.index)).ffill().reindex(price.index)

    res_us = fit_model(sma, daily["us"])
    res_gl = None
    if global_ok and daily["global"].notna().any():
        res_gl = fit_model(sma, daily["global"])

    print(f"US M2   : beta={res_us['beta']:.3f} alpha={res_us['alpha']:.2f} "
          f"R2={res_us['r2']:.3f} fit=${res_us['fit_last']:,.0f} gap={res_us['gap_last']:+.1%}", flush=True)
    if res_gl:
        print(f"Global  : beta={res_gl['beta']:.3f} alpha={res_gl['alpha']:.2f} "
              f"R2={res_gl['r2']:.3f} fit=${res_gl['fit_last']:,.0f} gap={res_gl['gap_last']:+.1%}", flush=True)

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

    warn = ""
    if (pd.Timestamp.today() - LAST_ANCHOR_DATE).days > 100:
        warn = (f"⚠️ ورودی‌های دستی چین/ژاپن/اروپا آخرین‌بار برای {LAST_ANCHOR_DATE:%Y-%m} "
                "به‌روز شده‌اند؛ مدل دنیا کم‌دقت‌تر می‌شود تا این اعداد به‌روز شوند.")
    price_date = price.index[-1]
    if (pd.Timestamp.today().normalize() - price_date).days > 5:
        warn += f"\n⚠️ داده قیمت تا {price_date:%Y-%m-%d} است (قدیمی)."
    stale = [x for x in STALE if x != "btc_price"]
    if stale:
        warn += f"\n⚠️ این سری‌ها از کش قدیمی خوانده شدند (دانلود زنده ناموفق بود): {', '.join(stale)}"

    dq, n_bad = data_checks(price, monthly)
    print("DATA CHECKS:\n" + "\n".join(dq), flush=True)
    if n_bad:
        warn += f"\n⚠️ {n_bad} مورد از کنترل‌های کیفیت داده رد نشد؛ نتایج رگرسیون معتبر نیست تا داده اصلاح شود."
    report = build_report(float(price.iloc[-1]), price_date, res_us, res_gl,
                          us_last_obs, warn.strip(), global_ok, dq)
    return paths, report


def run_check():
    """ONLY=check: probe every data source (parallel, ~15s) and report status to log + Telegram."""
    fred_key = os.environ.get("FRED_API_KEY")
    tests = [
        ("Telegram API", "https://api.telegram.org/", None),
        ("CoinMetrics (BTC price)", "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics",
         {"assets": "btc", "metrics": "PriceUSD", "frequency": "1d", "page_size": 2}),
        ("BGeometrics btc-price", "https://bitcoin-data.com/v1/btc-price", None),
        ("FRED CSV  M2SL", "https://fred.stlouisfed.org/graph/fredgraph.csv",
         {"id": "M2SL", "cosd": "2026-01-01"}),
        ("FRED API  M2SL", "https://api.stlouisfed.org/fred/series/observations",
         {"series_id": "M2SL", "api_key": fred_key or "MISSING", "file_type": "json",
          "observation_start": "2026-01-01"}),
        ("Fed DDP (H.6)", "https://www.federalreserve.gov/datadownload/Output.aspx",
         {"rel": "H6", "series": "798e2796917702a5f8423426ba7e6b42", "filetype": "csv",
          "label": "include", "layout": "seriescolumn", "lastobs": "3"}),
        ("Yahoo (yfinance host)", "https://query1.finance.yahoo.com/v8/finance/chart/EURUSD=X", None),
    ]

    def probe(t):
        name, url, params = t
        t0 = time.time()
        try:
            r = requests.get(url, params=params, headers=UA, timeout=(8, 15))
            return f"{'✅' if r.status_code < 400 else '❌'} {name}: HTTP {r.status_code}, {len(r.content):,} bytes, {time.time() - t0:.1f}s"
        except Exception as e:  # noqa: BLE001
            return f"❌ {name}: {type(e).__name__} after {time.time() - t0:.1f}s"

    with ThreadPoolExecutor(max_workers=len(tests)) as ex:
        lines = list(ex.map(probe, tests))
    lines.append(f"🔑 FRED_API_KEY set: {'YES' if fred_key else 'NO'}")
    lines.append(f"🔑 BGEOMETRICS_TOKEN set: {'YES' if os.environ.get('BGEOMETRICS_TOKEN') else 'NO'}")
    cache = os.path.join(DATA_DIR, "cache_m2sl.csv")
    lines.append(f"📁 data/cache_m2sl.csv exists: {'YES' if os.path.exists(cache) else 'NO'}")
    msg = "🔍 تشخیص منبع‌های داده (GitHub Actions)\n" + "\n".join(lines)
    print(msg, flush=True)
    if not DRY_RUN and BOT_TOKEN and CHAT_ID:
        send_text(msg)


def run():
    os.makedirs(OUT_DIR, exist_ok=True)
    only = os.environ.get("ONLY", "").lower()
    if only == "check":
        run_check()
        return []
    price = fetch_btc()
    if "btc_price" in STALE:
        print("WARNING: BTC price from cache", flush=True)

    outputs, errors = [], []
    if only in ("", "money"):
        try:
            outputs.append(run_money(price))
            print(outputs[-1][1], flush=True)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            errors.append(f"بخش SMA-255 × پول: {e}")
    if only in ("", "fcs"):
        try:
            outputs.append(run_fcs(price))
            print(outputs[-1][1], flush=True)
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            errors.append(f"بخش FCS Sadeqi: {e}")

    can_send = not (DRY_RUN or not BOT_TOKEN or not CHAT_ID)
    if not can_send:
        print("DRY RUN / no credentials: not sending to Telegram.", flush=True)
    else:
        for caps, report in outputs:
            for p, cap in caps:
                send_photo(p, cap)
            send_text(report)
        if errors:
            send_text("⚠️ بخشی از ایجنت با خطا مواجه شد:\n" + "\n".join(errors))
        print("Sent to Telegram.", flush=True)
    if not outputs:
        raise RuntimeError("; ".join(errors) or "nothing produced")
    if errors:
        print("PARTIAL FAILURE:", errors, flush=True)
    return outputs


def main():
    try:
        run()
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        if BOT_TOKEN and CHAT_ID and not DRY_RUN:
            try:
                send_text(f"⚠️ ایجنت BTC با خطا مواجه شد:\n{e}")
            except Exception:  # noqa: BLE001
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
