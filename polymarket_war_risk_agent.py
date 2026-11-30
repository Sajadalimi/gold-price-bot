"""
SAINVEST_ | Polymarket War-Risk Index (+ Brent oil) -> USD agent      (v2: new Polymarket API layer)
=====================================================================================================
1) Pulls every Iran / US war related market from Polymarket (public Gamma + Data API, no key needed)
   and classifies each as ESCALATION (strike, invasion, troops, Hormuz closure ...) or
   DE-ESCALATION (ceasefire, deal, ...).
   Data layer follows docs.polymarket.com:
     - Gamma  /events/keyset (cursor pagination, version=v1&v2, closed=false/true)
     - V1 (CTF) markets -> clobTokenIds ; V2 markets -> positionIds
     - price history  -> data-api.polymarket.com/v2/prices-history (interval=max, 12h buckets, cursor paging)
       (legacy CLOB /prices-history kept only as fallback)
2) War-Risk Index (WRI, 0-100) = market-implied probability of a war-type event within the next 30 days:
     - every "by date T" contract is converted to a constant-horizon (30-day equivalent) probability
       p30 = 1-(1-p)^(30/T)  -> removes the artificial time decay of contracts approaching their deadline;
     - ESC markets: risk = p30 ; DE markets: risk = 1 - p30;
     - chain-linked daily index, weights = sqrt(volume) x 4p(1-p); a contract's last EXPIRY_BUFFER_DAYS ignored;
     - the last value is anchored to today's volume-weighted market level;
     - the index is only defined on days with >= MIN_MARKETS live contracts.
3) Brent oil (yfinance BZ=F, fallback CL=F) is a control variable everywhere.
4) Robust link tests: cross-correlation (lags -5..+5), joint test of the five "index leads" lags,
   correlation after removing the 3 largest jump days, weekly correlation, Granger (conditional on oil).
5) Forecast: direct h-day regressions (HAC) with walk-forward OOS evaluation vs a historical-mean benchmark.
   Model chosen automatically: FULL (WRI + oil) / OIL model / BASELINE.
6) One image (English text only) + short Persian caption -> Telegram.

ENV: BOT_TOKEN, CHAT_ID
Offline tests:  python polymarket_war_risk_agent.py --demo        (WRI leads USD)
                python polymarket_war_risk_agent.py --demo-null   (no relation)
"""

import os
import re
import sys
import json
import math
import time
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
from matplotlib.ticker import FuncFormatter

try:
    from scipy import stats as sps
except Exception:  # pragma: no cover
    sps = None

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# CONFIG  (keyword lists are easy to tune)
# ---------------------------------------------------------------------------
GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA = "https://data-api.polymarket.com"
BUCKET_SECONDS = 43200       # 12h buckets: the finest grain that covers a market's whole life

TOPIC_RE = re.compile(r"\b(iran|iranian|tehran|hormuz|khamenei|irgc)\b", re.I)
DE_RE = re.compile(
    r"cease-?fire|truce|peace|\bdeal\b|agreement|negotiat|\btalks?\b|de-?escalat|"
    r"end (?:of )?(?:the )?(?:us |u\.s\. )?(?:military|war|conflict|hostilities|operations|strikes)|"
    r"withdraw|sanctions? (?:relief|lifted)", re.I)
ESC_RE = re.compile(
    r"strike|attack|invad|invasion|troops|boots on|ground (?:war|operation|offensive)|\bwar\b|"
    r"military (?:action|operation|strike|conflict)|bomb|missile|hostilit|blockade|"
    r"clos(?:e|ure) (?:of )?(?:the )?strait|nuclear (?:weapon|test|bomb)|assassinat|regime (?:change|fall)", re.I)

SEARCH_QUERIES = ["Iran", "Iran war", "US strike Iran", "Iran ceasefire", "Iran invade", "Strait of Hormuz",
                  "Iran nuclear", "Iran regime", "Israel Iran", "Iran deal"]
MIN_VOLUME = 3_000           # USD, drop illiquid markets
MAX_LIVE = 45                # all live markets first ...
MAX_HIST = 35                # ... then the biggest resolved ones (history only)
HORIZON_DAYS = 30            # constant-horizon probability
EXPIRY_BUFFER_DAYS = 7
MIN_MARKETS = 3

USD_ASSET = "دلار"
LOOKBACK_YEARS = 2
LAGS = list(range(-5, 6))
GRANGER_P = 3
FC_HORIZONS = list(range(1, 11))
MAIN_H = 5
MIN_OBS = 80

OUT_PNG = os.environ.get("OUT_PNG", "polymarket_war_risk.png")
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

BG, PANEL, GRID, FG = "#060607", "#0d0e10", "#1c1f23", "#e8e8ea"
CYAN, BLUE, GREEN, RED, AMBER, MUTED = "#22E5FF", "#38B6FF", "#3ddc84", "#ff5c5c", "#ffb454", "#8a8f98"
plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# Jalali helpers (oxtapus returns Jalali dates)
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
# USD (oxtapus / tgju) and Brent (yfinance)
# ---------------------------------------------------------------------------
DATE_CANDIDATES = ["trading_date", "date", "j_date", "jdate", "persian_date", "gregorian_date", "datetime"]
CLOSE_CANDIDATES = ["close_price", "close", "final_price", "last_price", "adj_close", "price", "value"]


def _to_pandas(df):
    if isinstance(df, pd.DataFrame):
        return df.copy()
    return pd.DataFrame(df.to_dict(as_series=False))


def _pick(df, cands, what):
    cols = {c.lower(): c for c in df.columns}
    for c in cands:
        if c in cols:
            return cols[c]
    raise KeyError(f"column for {what} not found; available: {list(df.columns)}")


def fetch_usd():
    import oxtapus as ox

    today = pd.Timestamp.today().normalize()
    st = today - pd.DateOffset(years=LOOKBACK_YEARS)
    jy, jm, jd = g2j(st.year, st.month, st.day)
    last = None
    for start in (f"{jy:04d}/{jm:02d}/{jd:02d}", st.strftime("%Y-%m-%d")):
        try:
            raw = ox.tgju.daily_prices(USD_ASSET, start=start)
            break
        except Exception as e:  # noqa: BLE001
            last = e
    else:
        raise last
    df = _to_pandas(raw)
    s = pd.Series(pd.to_numeric(df[_pick(df, CLOSE_CANDIDATES, "close")], errors="coerce").values,
                  index=[parse_any_date(v) for v in df[_pick(df, DATE_CANDIDATES, "date")]], name="usd")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = s[s > 0].dropna()
    if s.median() > 200_000:  # rial -> toman
        s = s / 10.0
    return s


def fetch_oil():
    try:
        import yfinance as yf
    except Exception as e:  # noqa: BLE001
        print("yfinance not available; running without oil:", e)
        return None, None
    for sym in ("BZ=F", "CL=F"):
        try:
            h = yf.download(sym, period=f"{LOOKBACK_YEARS + 1}y", interval="1d", progress=False, auto_adjust=False)
            if h is None or h.empty:
                continue
            c = h["Close"]
            if isinstance(c, pd.DataFrame):
                c = c.iloc[:, 0]
            c = c.dropna().astype(float)
            c.index = pd.to_datetime(c.index).tz_localize(None).normalize()
            c = c[~c.index.duplicated(keep="last")]
            print(f"oil series: {sym}, {len(c)} rows")
            return c.rename("oil"), sym
        except Exception as e:  # noqa: BLE001
            print("oil fetch failed:", sym, e)
    return None, None


# ---------------------------------------------------------------------------
# Polymarket  (new API layer)
# ---------------------------------------------------------------------------
UA = {"User-Agent": "sainvest-agent/2.0"}


class ApiError(RuntimeError):
    def __init__(self, status, msg):
        super().__init__(f"{status} {msg}")
        self.status = status


def _get(url, params=None, tries=4):
    """GET with Retry-After handling (429/503). 4xx validation errors raise immediately."""
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=40, headers=UA)
        except Exception as e:  # noqa: BLE001
            last = e
            time.sleep(1.5 * (i + 1))
            continue
        if r.status_code == 200:
            return r.json()
        if r.status_code in (429, 503):
            try:
                wait = float(r.headers.get("Retry-After", 2 * (i + 1)))
            except ValueError:
                wait = 2 * (i + 1)
            last = ApiError(r.status_code, r.text[:150])
            time.sleep(min(wait, 30))
            continue
        raise ApiError(r.status_code, r.text[:200])
    raise last


def _js(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except Exception:  # noqa: BLE001
            return None
    return x


def _ts(x):
    if not x:
        return pd.NaT
    try:
        t = pd.Timestamp(x)
        if t.tzinfo is not None:
            t = t.tz_convert(None)
        return t.normalize()
    except Exception:  # noqa: BLE001
        return pd.NaT


def _keyset_events(base_params, max_pages=8):
    """Walk /events/keyset with after_cursor <- next_cursor; falls back if an optional param is rejected (422)."""
    params = dict(base_params)
    cursor, out = None, []
    for _ in range(max_pages):
        p = dict(params, limit=100)
        if cursor:
            p["after_cursor"] = cursor
        try:
            data = _get(f"{GAMMA}/events/keyset", p)
        except ApiError as e:
            if e.status == 422 and ("order" in params or "ascending" in params):
                params.pop("order", None)
                params.pop("ascending", None)
                continue
            if e.status == 422 and "version" in params:
                params.pop("version", None)      # older deployment: CTF (v1) markets only
                continue
            raise
        out += (data or {}).get("events") or []
        cursor = (data or {}).get("next_cursor")
        if not cursor:
            break
    return out


def _outcome_ids(m):
    """(yes_asset_id, version). V2 -> positionIds, V1/CTF -> clobTokenIds. YES located by outcome label."""
    outcomes = [str(o).lower() for o in (_js(m.get("outcomes")) or [])]
    if outcomes != ["yes", "no"]:
        return None, None
    ver = (m.get("version") or "v1").lower()
    ids = m.get("positionIds") if ver == "v2" else None
    ids = ids or _js(m.get("clobTokenIds")) or m.get("positionIds") or []
    if len(ids) < 2:
        return None, ver
    return str(ids[outcomes.index("yes")]), ver


def discover_markets():
    events = {}
    for closed in ("false", "true"):
        try:
            evs = _keyset_events(dict(tag_slug="iran", closed=closed, order="volume", ascending="false",
                                      version=["v1", "v2"]))
        except Exception as e:  # noqa: BLE001
            print("events/keyset failed:", e)
            continue
        for ev in evs:
            events[ev.get("id") or ev.get("slug")] = ev
    for q in SEARCH_QUERIES:                     # extra recall: the 'iran' tag misses some markets
        for page in (1, 2):
            try:
                data = _get(f"{GAMMA}/public-search", dict(q=q, limit_per_type=50, page=page, keep_closed_markets=1))
            except Exception as e:  # noqa: BLE001
                print("search failed:", q, e)
                break
            evs = (data or {}).get("events") or []
            for ev in evs:
                events.setdefault(ev.get("id") or ev.get("slug"), ev)
            if not evs:
                break
    print(f"events collected: {len(events)}")

    out, seen, skipped = [], set(), []
    today = pd.Timestamp.today().normalize()
    for ev in events.values():
        etitle = ev.get("title") or ""
        for m in ev.get("markets") or []:
            q = m.get("question") or ""
            key = m.get("conditionId") or m.get("id")
            if key in seen or not TOPIC_RE.search(f"{etitle} {q}"):
                continue
            seen.add(key)
            asset, ver = _outcome_ids(m)
            if asset is None:
                skipped.append(("not Yes/No or no outcome id", q))
                continue
            kind = None
            for text in (q, etitle):
                if DE_RE.search(text):
                    kind = "DE"
                    break
                if ESC_RE.search(text):
                    kind = "ESC"
                    break
            if kind is None:
                skipped.append(("unclassified", q))
                continue
            vol = float(m.get("volumeNum") or m.get("volume") or 0)
            if vol < MIN_VOLUME:
                continue
            prices = _js(m.get("outcomePrices")) or []
            end = _ts(m.get("endDate") or ev.get("endDate"))
            closed = bool(m.get("closed")) or (pd.notna(end) and end <= today)
            out.append(dict(q=q, kind=kind, vol=vol, token=asset, version=ver, end=end, closed=closed,
                            p_now=float(prices[0]) if prices else np.nan))
    live = sorted([m for m in out if not m["closed"]], key=lambda d: -d["vol"])[:MAX_LIVE]
    hist = sorted([m for m in out if m["closed"]], key=lambda d: -d["vol"])[:MAX_HIST]
    print(f"classified: {len(out)} (live {len(live)}, resolved {len(hist)}); skipped Iran-topic markets: {len(skipped)}")
    for why, q in skipped[:15]:
        print(f"   skipped [{why}] {q}")
    return live + hist


def _history_v2(token, max_pages=20):
    rows, cursor = [], None
    for _ in range(max_pages):
        p = dict(token_id=token, interval="max", bucket_seconds=BUCKET_SECONDS)
        if cursor:
            p = dict(token_id=token, cursor=cursor)      # the cursor carries window + page size
        data = _get(f"{DATA}/v2/prices-history", p)
        rows += (data or {}).get("data") or []
        pg = (data or {}).get("pagination") or {}
        cursor = pg.get("next_cursor")
        if not (pg.get("has_more") and cursor):
            break
    return rows


def _history_legacy(token):
    for fid in (720, 60):
        try:
            data = _get(f"{CLOB}/prices-history", dict(market=token, interval="max", fidelity=fid))
        except Exception:  # noqa: BLE001
            continue
        h = (data or {}).get("history") or []
        if h:
            return [dict(timestamp=x["t"], price=x["p"], resolution_seconds=fid * 60) for x in h]
    return []


def fetch_history(token, closed=False):
    """Daily YES-price series (last observation of each UTC day), or None."""
    try:
        rows = _history_v2(token)
    except Exception as e:  # noqa: BLE001
        print("  v2 history failed, using legacy CLOB:", str(e)[:80])
        rows = []
    if not rows:
        rows = _history_legacy(token)
    if len(rows) < 3:
        return None
    df = pd.DataFrame(rows)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df.dropna(subset=["price"]).sort_values("timestamp")
    # resolved markets end with an on-chain settlement tick (exactly 0/1, resolution_seconds == 0): drop it,
    # otherwise it injects an artificial 0/100 jump into the index
    if closed and len(df) and df.iloc[-1].get("resolution_seconds", 1) == 0 and df.iloc[-1]["price"] in (0.0, 1.0):
        df = df.iloc[:-1]
    if len(df) < 3:
        return None
    s = pd.Series(df["price"].values, index=pd.to_datetime(df["timestamp"], unit="s").dt.normalize())
    return s.groupby(level=0).last()


def build_panel(markets):
    cols, meta = {}, []
    for i, m in enumerate(markets):
        s = fetch_history(m["token"], m["closed"])
        time.sleep(0.15)
        if s is None:
            continue
        cols[i] = s
        meta.append(dict(m, id=i))
    if not cols:
        raise RuntimeError("no price history could be downloaded from Polymarket")
    panel = pd.DataFrame(cols).sort_index()
    panel = panel.reindex(pd.date_range(panel.index.min(), pd.Timestamp.today().normalize()))
    return panel, meta


# ---------------------------------------------------------------------------
# War-Risk Index
# ---------------------------------------------------------------------------
def build_index(panel, meta, kinds=("ESC", "DE"), min_mk=MIN_MARKETS):
    ms = [m for m in meta if m["kind"] in kinds]
    if not ms:
        return None
    ids = [m["id"] for m in ms]
    P = panel[ids].clip(0.001, 0.999).ffill(limit=3)
    R = pd.DataFrame(index=P.index, columns=ids, dtype=float)
    Pm = pd.DataFrame(index=P.index, columns=ids, dtype=float)
    wv = {}
    for m in ms:
        i = m["id"]
        p = P[i].copy()
        if pd.notna(m["end"]):
            T = np.asarray((m["end"] - p.index).days, dtype=float)
            p = p.where(pd.Series(T > EXPIRY_BUFFER_DAYS, index=p.index))
        else:
            T = np.full(len(p), 180.0)
        Tc = np.clip(T, 7, 365)
        r30 = 1 - (1 - p.values) ** (HORIZON_DAYS / Tc)      # constant-horizon probability
        r = r30 if m["kind"] == "ESC" else 1 - r30
        R[i] = r * 100.0
        Pm[i] = p.values
        wv[i] = math.sqrt(max(m["vol"], 1.0))
    wv = pd.Series(wv)
    ps = Pm.shift(1)
    W = (4 * ps * (1 - ps)).clip(lower=0.05) * wv
    dR = R.diff()
    valid = dR.notna() & W.notna()
    num = (dR * W).where(valid).sum(axis=1)
    den = W.where(valid).sum(axis=1)
    d = (num / den).where(valid.sum(axis=1) >= 1).clip(-20, 20)
    cnt = R.notna().sum(axis=1)
    lvl = (R * wv).sum(axis=1) / (R.notna() * wv).sum(axis=1).replace(0, np.nan)
    ok = cnt >= min_mk
    if not ok.any():
        return None
    cum = d.where(ok).fillna(0).cumsum()[ok]
    idx = cum - cum.iloc[-1] + float(lvl[ok].iloc[-1])
    idx.name = "wri"
    return dict(idx=idx, count=cnt, level=lvl)


# ---------------------------------------------------------------------------
# Statistics (numpy / scipy only)
# ---------------------------------------------------------------------------
def ols_hac(X, y, L):
    n, k = X.shape
    XtXi = np.linalg.pinv(X.T @ X)
    b = XtXi @ X.T @ y
    e = y - X @ b
    Xe = X * e[:, None]
    S = Xe.T @ Xe
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        G = Xe[l:].T @ Xe[:-l]
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi * n / max(n - k, 1)
    se = np.sqrt(np.clip(np.diag(V), 1e-18, None))
    return b, se, b / se, e


def p_from_t(t):
    t = abs(t)
    if sps is not None:
        return float(2 * sps.norm.sf(t))
    return float(math.erfc(t / math.sqrt(2)))


def granger(y, x, controls=None, p=GRANGER_P):
    """F-test: do lags of x add information to y given own lags (+ lags of controls)?"""
    n = len(y)
    rows = n - p
    Y = y[p:]
    lag = lambda a: np.column_stack([a[p - k:n - k] for k in range(1, p + 1)])  # noqa: E731
    base = [np.ones(rows), lag(y)]
    for c in controls or []:
        base.append(lag(c))
    X0 = np.column_stack(base)
    X1 = np.column_stack([X0, lag(x)])

    def rss(X):
        b = np.linalg.lstsq(X, Y, rcond=None)[0]
        r = Y - X @ b
        return float(r @ r)

    r0, r1 = rss(X0), rss(X1)
    dfn, dfd = p, rows - X1.shape[1]
    F = ((r0 - r1) / dfn) / (r1 / dfd)
    return float(sps.f.sf(F, dfn, dfd)) if sps is not None else float("nan")


def cross_corr(y, x, lags):
    out = []
    for k in lags:
        m = pd.concat([y, x.shift(k)], axis=1).dropna()
        out.append(float(m.corr().iloc[0, 1]) if len(m) > 10 else np.nan)
    return np.array(out)


def joint_lead_p(xc, n):
    """Chi-square test on the five 'index leads' lags together: n * sum(rho_k^2) ~ chi2(5)."""
    r = np.array([xc[i] for i, k in enumerate(LAGS) if k >= 1])
    if sps is None or np.isnan(r).any():
        return float("nan")
    return float(sps.chi2.sf(n * float((r ** 2).sum()), len(r)))


def analyze_link(usd, wri, oil=None):
    full_cal = pd.date_range(wri.index.min(), max(wri.index.max(), usd.index.max()))
    df = pd.DataFrame({"usd": usd, "wri": wri.reindex(full_cal).ffill().reindex(usd.index)})
    if oil is not None:
        df["oil"] = oil.reindex(oil.index.union(full_cal)).ffill().reindex(usd.index)
    df = df[(df.index >= wri.index.min()) & (df.index <= wri.index.max())].dropna()
    res = dict(n=len(df), df=df, has_oil=oil is not None and "oil" in df.columns)
    if len(df) < MIN_OBS:
        res.update(ok=False)
        return res
    y = np.log(df["usd"]).diff().rename("y")
    x = df["wri"].diff().rename("x")
    parts = [y, x]
    if res["has_oil"]:
        parts.append(np.log(df["oil"]).diff().rename("o"))
    d = pd.concat(parts, axis=1).dropna()
    xc = cross_corr(d["y"], d["x"], LAGS)
    n = len(d)
    band = 1.96 / math.sqrt(n)
    lead_p = joint_lead_p(xc, n)
    # robustness: remove the 3 largest index-jump days
    ex = d["x"].abs().nlargest(3).index
    y_ex, x_ex = d["y"].copy(), d["x"].copy()
    y_ex[ex] = np.nan
    x_ex[ex] = np.nan
    xc_ex = cross_corr(y_ex, x_ex, LAGS)
    c0_ex = float(xc_ex[LAGS.index(0)])
    lead_p_ex = joint_lead_p(xc_ex, n - 3)
    # weekly
    wk = df.resample("W").last().dropna()
    wy, wx = np.log(wk["usd"]).diff(), wk["wri"].diff()
    w = pd.concat([wy.rename("y"), wx.rename("x")], axis=1).dropna()
    w_c0 = float(w.corr().iloc[0, 1]) if len(w) > 12 else np.nan
    w_c1 = float(pd.concat([w["y"], w["x"].shift(1)], axis=1).dropna().corr().iloc[0, 1]) if len(w) > 12 else np.nan
    # Granger (conditional on oil when available)
    ctrl = [d["o"].values] if res["has_oil"] else None
    g_p = granger(d["y"].values, d["x"].values, ctrl)
    g_oil = granger(d["y"].values, d["o"].values, [d["x"].values]) if res["has_oil"] else float("nan")
    best_i = max([i for i, k in enumerate(LAGS) if k >= 1], key=lambda i: abs(xc[i]) if not np.isnan(xc[i]) else -1)
    c0 = float(xc[LAGS.index(0)])
    res.update(ok=True, d=d, xc=xc, band=band, n_d=n, lead_p=lead_p, lead_p_ex=lead_p_ex, c0=c0, c0_ex=c0_ex,
               best_lag=LAGS[best_i], best_corr=float(xc[best_i]), w_c0=w_c0, w_c1=w_c1,
               granger_p=g_p, granger_oil_p=g_oil, contemp_sig=bool(abs(c0) > band))
    if res["has_oil"]:
        res.update(oil_wri_c0=float(d[["x", "o"]].corr().iloc[0, 1]), oil_usd_c0=float(d[["y", "o"]].corr().iloc[0, 1]))
    return res


# feature columns: 0 dWRI(5)  1 WRI - MA20  2 USD 5d return  3 oil 5d return
def make_features(df):
    s_w = pd.Series(df["wri"].values)
    cols = [(s_w - s_w.shift(MAIN_H)).values, (s_w - s_w.rolling(20).mean()).values,
            pd.Series(np.log(df["usd"].values)).diff(MAIN_H).values]
    if "oil" in df.columns:
        cols.append(pd.Series(np.log(df["oil"].values)).diff(MAIN_H).values)
    return np.column_stack(cols), np.log(df["usd"].values)


def direct_targets(lp, h):
    t = np.full(len(lp), np.nan)
    t[:-h] = lp[h:] - lp[:-h]
    return t


def walk_forward(F, lp, h=MAIN_H):
    n = len(lp)
    y = direct_targets(lp, h)
    valid = np.where(~np.isnan(F).any(axis=1))[0]
    if len(valid) < 60:
        return None
    start = valid[0] + int(0.5 * (n - valid[0]))
    sets = {"full": list(range(F.shape[1])), "base": [2] + ([3] if F.shape[1] > 3 else [])}
    pr = {k: [] for k in sets}
    bench, act = [], []
    for i in range(start, n - h):
        tr = [j for j in valid if j <= i - h and not np.isnan(y[j])]
        if len(tr) < 30:
            continue
        for k, cols in sets.items():
            X = np.column_stack([np.ones(len(tr)), F[tr][:, cols]])
            b = np.linalg.lstsq(X, y[tr], rcond=None)[0]
            pr[k].append(float(np.r_[1.0, F[i, cols]] @ b))
        bench.append(float(np.mean(y[tr])))
        act.append(float(y[i]))
    if len(act) < 20:
        return None
    full, base, bench, act = map(np.array, (pr["full"], pr["base"], bench, act))
    sse = lambda p: float(((act - p) ** 2).sum())  # noqa: E731
    hit_v = np.sign(full - bench) == np.sign(act - bench)
    k = int(hit_v.sum())
    pv = float(sps.binomtest(k, len(act), 0.5, alternative="greater").pvalue) if sps is not None else float("nan")
    return dict(r2=1 - sse(full) / sse(bench), r2_base=1 - sse(base) / sse(bench), r2_inc=1 - sse(full) / sse(base),
                hit=float(hit_v.mean()), hit_p=pv, n=len(act), has_oil=F.shape[1] > 3)


def forecast_models(df, cols):
    """cols = feature indices to use (empty list = baseline mean model)."""
    F, lp = make_features(df)
    rows = np.where(~np.isnan(F).any(axis=1))[0]
    last = len(lp) - 1
    p0 = float(df["usd"].iloc[-1])
    mus, qs, coefs = {}, {}, {}
    for h in FC_HORIZONS:
        y = direct_targets(lp, h)
        tr = [j for j in rows if not np.isnan(y[j])]
        X = np.column_stack([np.ones(len(tr))] + ([F[tr][:, cols]] if cols else []))
        b, se, t, e = ols_hac(X, y[tr], max(h, 1))
        xl = np.r_[1.0, F[last, cols]] if cols else np.array([1.0])
        mus[h] = float(xl @ b)
        qs[h] = {q: float(np.percentile(e, q)) for q in (5, 25, 50, 75, 95)}
        coefs[h] = (b, se, t)
    fan = {q: np.array([p0 * math.exp(mus[h] + qs[h][q]) for h in FC_HORIZONS]) for q in (5, 25, 50, 75, 95)}

    def eff(feature, scale):
        if feature not in cols:
            return None
        pos = 1 + cols.index(feature)
        b, se, t = coefs[MAIN_H]
        f = lambda z: float((math.exp(scale * z) - 1) * 100)  # noqa: E731
        return dict(pct=f(b[pos]), lo=f(b[pos] - 1.96 * se[pos]), hi=f(b[pos] + 1.96 * se[pos]), p=p_from_t(float(t[pos])))

    return dict(fan=fan, mus=mus, p0=p0, eff_wri=eff(0, 10.0), eff_oil=eff(3, math.log(1.10)))


# ---------------------------------------------------------------------------
# Demo data (offline tests)
# ---------------------------------------------------------------------------
def demo_markets(seed=3):
    rng = np.random.default_rng(seed)
    n = 300
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n)
    F = np.zeros(n)
    for t in range(1, n):
        F[t] = 0.97 * F[t - 1] + rng.normal(0, 0.18)
    cols, meta = {}, []
    names = [("Will the US strike Iran by {}?", "ESC"), ("Will the US invade Iran by {}?", "ESC"),
             ("US-Iran ceasefire by {}?", "DE"), ("Will Iran close the Strait of Hormuz by {}?", "ESC"),
             ("US troops in Iran by {}?", "ESC"), ("US-Iran deal by {}?", "DE"),
             ("Will Israel attack Iran by {}?", "ESC"), ("Will the US end military operations against Iran by {}?", "DE"),
             ("Will Iran test a nuclear weapon by {}?", "ESC")]
    for i, (nm, kind) in enumerate(names):
        sign = 1 if kind == "ESC" else -1
        z = -0.8 + sign * 0.9 * F + 0.5 * np.cumsum(rng.normal(0, 0.12, n))
        p = 1 / (1 + np.exp(-z))
        end = dates[-1] - pd.Timedelta(days=int(rng.integers(15, 150))) if i % 4 == 0 else \
            dates[-1] + pd.Timedelta(days=int(rng.integers(20, 200)))
        cols[i] = pd.Series(p, index=dates)
        meta.append(dict(q=nm.format(end.strftime("%b %d")), kind=kind, vol=float(rng.integers(50, 3000) * 1e3),
                         token=str(i), p_now=p[-1], end=end, closed=bool(end <= dates[-1]), id=i))
    return pd.DataFrame(cols), meta


def demo_series(idx, linked, seed=5):
    rng = np.random.default_rng(seed)
    x = idx.diff().fillna(0).values
    n = len(x)
    o = 0.0002 * x + rng.normal(0, 0.016, n)           # oil: weak same-day link with WRI
    y = 0.0007 + rng.normal(0, 0.0065, n) + 0.07 * np.r_[0, o[:-1]]
    if linked:
        y[1:] += 0.0011 * x[:-1] + 0.0006 * np.r_[0, x[:-2]]
    dates = idx.index
    keep = dates.dayofweek < 5
    usd = pd.Series(60000 * np.exp(np.cumsum(y))[keep], index=dates[keep], name="usd")
    oil = pd.Series(80 * np.exp(np.cumsum(o))[keep], index=dates[keep], name="oil")
    return usd, oil


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def style_ax(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, lw=0.7, alpha=0.9)


def card(ax, x, y, w, h, title, value, color=FG, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.018",
                                fc=PANEL, ec=GRID, lw=1.2, transform=ax.transAxes))
    ax.text(x + w / 2, y + h * 0.80, title, ha="center", va="center", color=MUTED, fontsize=10, transform=ax.transAxes)
    ax.text(x + w / 2, y + h * 0.42, value, ha="center", va="center", color=color,
            fontsize=17 if len(value) <= 14 else 12.5, fontweight="bold", transform=ax.transAxes)
    if sub:
        ax.text(x + w / 2, y + h * 0.11, sub, ha="center", va="center", color=MUTED, fontsize=8.2, transform=ax.transAxes)


def regime(v):
    if v >= 70:
        return "HIGH", RED
    if v >= 50:
        return "ELEVATED", AMBER
    if v >= 25:
        return "MODERATE", BLUE
    return "LOW", GREEN


def pfmt(p):
    return "n/a" if p is None or (isinstance(p, float) and np.isnan(p)) else f"{p:.3f}"


MODE_LABEL = {"full": "WRI + oil model", "oil": "oil/momentum model (WRI not predictive)", "baseline": "baseline (mean + noise)"}


def render(ctx, path):
    ix, link, fc, wf, mode = ctx["ix"], ctx["link"], ctx["fc"], ctx["wf"], ctx["mode"]
    wri = ix["all"]["idx"]
    usd, oil = ctx["usd"], ctx["oil"]
    cur = float(wri.iloc[-1])
    chg7 = float(cur - wri.iloc[-8]) if len(wri) > 8 else float("nan")
    reg, reg_col = regime(cur)
    n_live = int(ix["all"]["count"].iloc[-1])

    fig = plt.figure(figsize=(12, 25), dpi=150, facecolor=BG)
    gs = GridSpec(7, 1, height_ratios=[4.4, 3.0, 2.6, 2.3, 2.3, 3.2, 3.2], hspace=0.5, left=0.075, right=0.925,
                  top=0.97, bottom=0.04, figure=fig)
    # ----- header cards -----
    ax0 = fig.add_subplot(gs[0])
    ax0.axis("off")
    ax0.text(1.0, 0.985, "Polymarket War-Risk Index + Oil vs USD", ha="right", va="top", color=CYAN, fontsize=19,
             fontweight="bold", transform=ax0.transAxes)
    ax0.text(0.0, 0.985, "SAINVEST_", ha="left", va="top", color=FG, fontsize=15, fontweight="bold", transform=ax0.transAxes)
    ax0.text(1.0, 0.925, f"{ctx['n_markets']} Iran/US markets | WRI = 30-day-equivalent probability | data to "
                         f"{wri.index[-1].date()} | {link['n']} overlapping USD days", ha="right", va="top",
             color=MUTED, fontsize=9.5, transform=ax0.transAxes)
    cw, ch, gap = 0.232, 0.19, 0.022
    xs = [0.008 + i * (cw + gap) for i in range(4)]
    rows = [0.665, 0.445, 0.225, 0.005]
    card(ax0, xs[0], rows[0], cw, ch, "War-Risk Index (0-100)", f"{cur:.1f}", reg_col, sub=f"{n_live} live markets today")
    card(ax0, xs[1], rows[0], cw, ch, "7-day change", f"{chg7:+.1f} pp", RED if chg7 > 0 else GREEN)
    card(ax0, xs[2], rows[0], cw, ch, "Regime", reg, reg_col)
    card(ax0, xs[3], rows[0], cw, ch, "USD (Toman)", f"{float(usd.iloc[-1]):,.0f}", FG)
    if link["ok"]:
        card(ax0, xs[0], rows[1], cw, ch, "Corr dUSD vs dWRI (lag 0)", f"{link['c0']:+.2f}", CYAN,
             sub=f"ex top-3 jump days: {link['c0_ex']:+.2f} | noise +/-{link['band']:.2f}")
        card(ax0, xs[1], rows[1], cw, ch, "Joint test: WRI leads USD", pfmt(link["lead_p"]),
             GREEN if link["lead_p"] < 0.10 else RED, sub=f"lags 1-5 together | ex-jumps p={pfmt(link['lead_p_ex'])}")
        card(ax0, xs[2], rows[1], cw, ch, "Granger p (WRI -> USD | oil)" if link["has_oil"] else "Granger p (WRI -> USD)",
             pfmt(link["granger_p"]), GREEN if link["granger_p"] < 0.05 else RED, sub="< 0.05 needed for the gate")
        vcol = {"PREDICTIVE LINK": GREEN, "WEAK PREDICTIVE LINK": GREEN, "CONTEMPORANEOUS ONLY": AMBER,
                "FAILS OUT-OF-SAMPLE": AMBER}.get(ctx["verdict"], RED)
        card(ax0, xs[3], rows[1], cw, ch, "Verdict", ctx["verdict"].title(), vcol, sub="Granger + lead test + OOS")
    if oil is not None and link["ok"] and link["has_oil"]:
        o5 = (float(oil.iloc[-1]) / float(oil.iloc[-6]) - 1) * 100 if len(oil) > 6 else float("nan")
        card(ax0, xs[0], rows[2], cw, ch, f"Brent oil ({ctx['oil_sym']})", f"{float(oil.iloc[-1]):.1f}", AMBER, sub=f"last 5d: {o5:+.1f}%")
        card(ax0, xs[1], rows[2], cw, ch, "Corr dWRI vs dOil (lag 0)", f"{link['oil_wri_c0']:+.2f}", CYAN,
             sub=f"oil vs USD (lag 0): {link['oil_usd_c0']:+.2f}")
        card(ax0, xs[2], rows[2], cw, ch, "Granger p (Oil -> USD | WRI)", pfmt(link["granger_oil_p"]),
             GREEN if link["granger_oil_p"] < 0.05 else MUTED, sub="< 0.05 = oil leads USD")
        e = fc["eff_oil"]
        card(ax0, xs[3], rows[2], cw, ch, f"Oil +10% (5d) -> USD next {MAIN_H}d", f"{e['pct']:+.1f}%" if e else "n/a", AMBER,
             sub=(f"95% CI {e['lo']:+.1f} .. {e['hi']:+.1f}" if e else "oil not in selected model"))
    else:
        for i in range(4):
            card(ax0, xs[i], rows[2], cw, ch, "Oil", "n/a", MUTED, sub="oil series unavailable")
    p5, p50, p95 = fc["fan"][5][MAIN_H - 1], fc["fan"][50][MAIN_H - 1], fc["fan"][95][MAIN_H - 1]
    card(ax0, xs[0], rows[3], cw, ch, f"Median USD +{MAIN_H}d", f"{p50:,.0f}", GREEN if p50 >= fc["p0"] else RED,
         sub=f"{(p50 / fc['p0'] - 1) * 100:+.1f}% | {mode}")
    card(ax0, xs[1], rows[3], cw, ch, f"P5 - P95 (+{MAIN_H}d)", f"{p5 / 1000:,.0f}k-{p95 / 1000:,.0f}k", BLUE)
    if wf:
        card(ax0, xs[2], rows[3], cw, ch, "OOS R2 (full vs mean)", f"{wf['r2'] * 100:+.1f}%", GREEN if wf["r2"] > 0 else RED,
             sub=f"hit-rate {wf['hit'] * 100:.0f}% (p={pfmt(wf['hit_p'])}) | n={wf['n']}")
        card(ax0, xs[3], rows[3], cw, ch, "WRI added value (OOS R2)", f"{wf['r2_inc'] * 100:+.1f}%",
             GREEN if wf["r2_inc"] > 0 else RED, sub="vs oil/momentum-only model")
    else:
        card(ax0, xs[2], rows[3], cw, ch, "OOS R2", "n/a", MUTED, sub="not enough history")
        card(ax0, xs[3], rows[3], cw, ch, "WRI added value", "n/a", MUTED)

    # ----- panel 1: WRI vs USD -----
    ax1 = fig.add_subplot(gs[1])
    style_ax(ax1)
    ax1.plot(wri.index, wri.values, color=RED, lw=2, label="War-Risk Index (left)")
    ax1.fill_between(wri.index, 0, wri.values, color=RED, alpha=0.12, lw=0)
    ax1.set_ylim(0, max(30, float(wri.max()) * 1.15))
    ax1.set_ylabel("WRI", color=RED)
    ax1b = ax1.twinx()
    u = usd[(usd.index >= wri.index.min())]
    ax1b.plot(u.index, u.values, color=CYAN, lw=2, label="USD, Toman (right)")
    ax1b.tick_params(colors=MUTED, labelsize=9)
    ax1b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    for sp in ax1b.spines.values():
        sp.set_color(GRID)
    ax1.xaxis.set_major_formatter(FuncFormatter(jalali_label))
    ax1.set_title("War-Risk Index (Polymarket) vs USD price", color=FG, fontsize=12.5, loc="right", pad=10)
    h1, l1 = ax1.get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=9, loc="upper left")

    # ----- panel 2: WRI vs Brent -----
    axo = fig.add_subplot(gs[2])
    style_ax(axo)
    if oil is not None:
        axo.plot(wri.index, wri.values, color=RED, lw=1.8, label="War-Risk Index (left)")
        axo.set_ylim(0, max(30, float(wri.max()) * 1.15))
        axo.set_ylabel("WRI", color=RED)
        axo2 = axo.twinx()
        o_ = oil[oil.index >= wri.index.min()]
        axo2.plot(o_.index, o_.values, color=AMBER, lw=2, label=f"Brent ({ctx['oil_sym']}), $ (right)")
        axo2.tick_params(colors=MUTED, labelsize=9)
        for sp in axo2.spines.values():
            sp.set_color(GRID)
        axo.xaxis.set_major_formatter(FuncFormatter(jalali_label))
        a, b = axo.get_legend_handles_labels()
        c, d_ = axo2.get_legend_handles_labels()
        axo.legend(a + c, b + d_, facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=9, loc="upper left")
    else:
        axo.text(0.5, 0.5, "Brent series unavailable (yfinance)", color=MUTED, ha="center", va="center", transform=axo.transAxes)
    axo.set_title("War-Risk Index vs Brent oil", color=FG, fontsize=12.5, loc="right", pad=10)

    # ----- panel 3: components -----
    ax2 = fig.add_subplot(gs[3])
    style_ax(ax2)
    if ix.get("esc") is not None:
        e = ix["esc"]["idx"]
        ax2.plot(e.index, e.values, color=AMBER, lw=1.8, label="Escalation markets (strike / invade / troops / Hormuz)")
    if ix.get("de") is not None:
        d_ = ix["de"]["idx"]
        ax2.plot(d_.index, d_.values, color=BLUE, lw=1.8, label="De-escalation failure (1 - ceasefire / deal odds)")
    ax2.set_ylim(0, max(30, float(wri.max()) * 1.3))
    ax2.xaxis.set_major_formatter(FuncFormatter(jalali_label))
    ax2.set_title("Index components (30-day-equivalent probability, %)", color=FG, fontsize=12.5, loc="right", pad=10)
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=9, loc="upper left")

    # ----- panel 4: cross-correlation -----
    ax3 = fig.add_subplot(gs[4])
    style_ax(ax3)
    if link["ok"]:
        cols = [GREEN if (k >= 1 and abs(c) > link["band"]) else (AMBER if abs(c) > link["band"] else BLUE)
                for k, c in zip(LAGS, link["xc"])]
        ax3.bar(LAGS, link["xc"], color=cols, width=0.7)
        ax3.axhline(link["band"], color=RED, ls="--", lw=1)
        ax3.axhline(-link["band"], color=RED, ls="--", lw=1)
        ax3.axhline(0, color=MUTED, lw=0.8)
        ax3.set_xticks(LAGS)
        ax3.set_xlabel("lag k (days):  k > 0 -> WRI change leads USD return  |  k < 0 -> USD leads WRI", color=MUTED, fontsize=9)
        ax3.set_title(f"Cross-correlation: USD daily return vs WRI change (weekly: lag0 {link['w_c0']:+.2f}, "
                      f"WRI-leads-1w {link['w_c1']:+.2f})", color=FG, fontsize=11.5, loc="right", pad=10)
    else:
        ax3.text(0.5, 0.5, "Not enough overlapping history yet", color=MUTED, ha="center", va="center", transform=ax3.transAxes)

    # ----- panel 5: forecast -----
    ax4 = fig.add_subplot(gs[5])
    style_ax(ax4)
    hist_n = 40
    hu = usd.iloc[-hist_n:]
    ax4.plot(np.arange(-len(hu) + 1, 1), hu.values, color=CYAN, lw=2.2, label="Actual USD")
    fx = np.arange(0, len(FC_HORIZONS) + 1)
    f = {q: np.r_[fc["p0"], fc["fan"][q]] for q in (5, 25, 50, 75, 95)}
    ax4.fill_between(fx, f[5], f[95], color=AMBER, alpha=0.10, lw=0, label="P5-P95")
    ax4.fill_between(fx, f[25], f[75], color=AMBER, alpha=0.22, lw=0, label="P25-P75")
    ax4.plot(fx, f[50], color=AMBER, lw=2.2, label="Median")
    ax4.axvline(0, color=MUTED, lw=0.8, ls=":")
    for q, col, va in ((95, MUTED, "bottom"), (50, AMBER, "bottom"), (5, MUTED, "top")):
        ax4.annotate(f"{f[q][-1]:,.0f}", (fx[-1], f[q][-1]), color=col, fontsize=8.5, ha="right", va=va)
    ax4.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax4.set_xlabel("trading days (0 = last close)", color=MUTED, fontsize=9)
    ax4.set_title(f"USD forecast, next {len(FC_HORIZONS)} trading days - {MODE_LABEL[mode]}", color=FG, fontsize=12.5,
                  loc="right", pad=10)
    ax4.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=9, loc="upper left", ncol=4)
    notes = []
    if fc["eff_wri"]:
        e = fc["eff_wri"]
        notes.append(f"+10pp WRI over 5d -> USD {e['pct']:+.1f}% next {MAIN_H}d (95% CI {e['lo']:+.1f} .. {e['hi']:+.1f}, p={e['p']:.2f})")
    if wf:
        notes.append(f"OOS R2 vs mean: full {wf['r2'] * 100:+.1f}% | oil/momentum only {wf['r2_base'] * 100:+.1f}% | "
                     f"WRI added {wf['r2_inc'] * 100:+.1f}%")
    if notes:
        ax4.text(0.99, 0.04, "\n".join(notes), transform=ax4.transAxes, ha="right", va="bottom", color=FG, fontsize=9,
                 bbox=dict(boxstyle="round", fc=PANEL, ec=GRID))

    # ----- panel 6: market table -----
    ax5 = fig.add_subplot(gs[6])
    ax5.axis("off")
    ax5.set_title("Largest live markets in the basket (in the last 7 days)", color=FG, fontsize=12.5, loc="right", pad=6)
    cells = [[r["q"][:62] + ("..." if len(r["q"]) > 62 else ""), r["kind"], f"{r['p'] * 100:.0f}", f"{r['d7']:+.0f}",
              f"{r['vol'] / 1e6:.2f}", f"{r['T']}"] for r in ctx["table"]]
    if cells:
        tbl = ax5.table(cellText=cells, colLabels=["Market", "Type", "YES %", "7d chg pp", "Volume $M", "Days left"],
                        loc="upper center", cellLoc="center", colWidths=[0.52, 0.07, 0.09, 0.11, 0.11, 0.1])
        tbl.auto_set_font_size(False)
        tbl.set_fontsize(9)
        tbl.scale(1, 1.5)
        for (row, col), cell in tbl.get_celld().items():
            cell.set_edgecolor(GRID)
            if row == 0:
                cell.set_facecolor(PANEL)
                cell.set_text_props(color=CYAN, fontweight="bold")
            else:
                cell.set_facecolor(BG)
                color = FG
                if col == 1:
                    color = AMBER if cells[row - 1][1] == "ESC" else BLUE
                if col == 3:
                    v = float(cells[row - 1][3])
                    risk_up = (v > 0) == (cells[row - 1][1] == "ESC")
                    color = FG if v == 0 else (RED if risk_up else GREEN)
                cell.set_text_props(color=color)
    fig.text(0.5, 0.012, "Statistical analysis of prediction-market data; not investment advice  |  data: Polymarket, oxtapus (tgju), yfinance",
             ha="center", color=MUTED, fontsize=8.5)
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def live_table(panel, meta, k=10):
    rows = []
    last = panel.index[-1]
    for m in meta:
        s = panel[m["id"]].dropna()
        if s.empty or (last - s.index[-1]).days > 3:
            continue
        if pd.notna(m["end"]) and m["end"] <= last:
            continue
        p = float(s.iloc[-1])
        prev = s[s.index <= s.index[-1] - pd.Timedelta(days=7)]
        d7 = (p - float(prev.iloc[-1])) * 100 if len(prev) else 0.0
        T = int((m["end"] - last).days) if pd.notna(m["end"]) else -1
        rows.append(dict(q=m["q"], kind=m["kind"], p=p, d7=d7, vol=m["vol"], T=T))
    rows.sort(key=lambda r: -r["vol"])
    return rows[:k]


def decide(usd, oil, ix):
    wri = ix["all"]["idx"]
    link = analyze_link(usd, wri, oil)
    wf, mode, verdict = None, "baseline", "INSUFFICIENT DATA"
    if link["ok"]:
        F, lp = make_features(link["df"])
        wf = walk_forward(F, lp)
        lead_ok = (not np.isnan(link["lead_p"])) and link["lead_p"] < 0.10
        pred = (link["granger_p"] < 0.05) and lead_ok
        oos_ok = (wf is not None) and wf["r2"] > 0 and wf["r2_inc"] > 0
        if pred and oos_ok:
            verdict, mode = ("WEAK PREDICTIVE LINK" if wf["r2_inc"] < 0.02 else "PREDICTIVE LINK"), "full"
        elif pred:
            verdict = "FAILS OUT-OF-SAMPLE"
        elif link["contemp_sig"]:
            verdict = "CONTEMPORANEOUS ONLY"
        else:
            verdict = "NO RELIABLE LINK"
        if mode != "full" and link["has_oil"] and wf is not None and wf["r2_base"] > 0:
            mode = "oil"
    return link, wf, mode, verdict


def build_caption(ctx):
    wri = ctx["ix"]["all"]["idx"]
    cur = float(wri.iloc[-1])
    chg7 = float(cur - wri.iloc[-8]) if len(wri) > 8 else 0.0
    reg = {"HIGH": "بالا", "ELEVATED": "افزایش‌یافته", "MODERATE": "متوسط", "LOW": "پایین"}[regime(cur)[0]]
    link, fc, wf = ctx["link"], ctx["fc"], ctx["wf"]
    verdict_fa = {"PREDICTIVE LINK": "رابطه‌ی پیش‌بینی‌کننده تأیید شد",
                  "WEAK PREDICTIVE LINK": "رابطه‌ی پیش‌بینی‌کننده‌ی ضعیف (تأییدشده خارج‌نمونه)",
                  "CONTEMPORANEOUS ONLY": "فقط همبستگی هم‌زمان؛ پیش‌بینی‌پذیر نیست",
                  "FAILS OUT-OF-SAMPLE": "نشانه‌ی ضعیف؛ در آزمون خارج‌نمونه تأیید نشد",
                  "NO RELIABLE LINK": "رابطه‌ی معنادار نیست",
                  "INSUFFICIENT DATA": "داده‌ی هم‌پوشان کافی نیست"}[ctx["verdict"]]
    mode_fa = {"full": "مدل شاخص + نفت", "oil": "مدل نفت/مومنتوم", "baseline": "مبنا"}[ctx["mode"]]
    p5, p50, p95 = (fc["fan"][q][MAIN_H - 1] for q in (5, 50, 95))
    lines = [
        "⚔️ <b>شاخص ریسک جنگ (Polymarket)، نفت و دلار</b>",
        f"شاخص: <b>{cur:.0f}</b> از ۱۰۰ ({reg}) | تغییر هفتگی: <b>{chg7:+.1f}</b>",
        f"نتیجه: {verdict_fa}",
    ]
    if link["ok"]:
        lines.append(f"همبستگی همزمان: {link['c0']:+.2f} | Granger p: {link['granger_p']:.2f}")
    if ctx["oil"] is not None and len(ctx["oil"]) > 6:
        o5 = (float(ctx["oil"].iloc[-1]) / float(ctx["oil"].iloc[-6]) - 1) * 100
        lines.append(f"برنت: {float(ctx['oil'].iloc[-1]):.1f} ({o5:+.1f}٪ در ۵ روز)")
    lines.append(f"دلار {MAIN_H} روز آینده ({mode_fa}): میانه {p50:,.0f} | بازه ۹۰٪: {p5:,.0f} تا {p95:,.0f}")
    lines.append("⚠️ تحلیل آماری، نه توصیه‌ی سرمایه‌گذاری")
    return "\n".join(lines)


def send_photo(path, caption):
    if not BOT_TOKEN or not CHAT_ID:
        print("BOT_TOKEN/CHAT_ID not set; skipping send.")
        return
    with open(path, "rb") as f:
        r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
                          data={"chat_id": CHAT_ID, "caption": caption, "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


def main():
    demo = "--demo" in sys.argv or "--demo-null" in sys.argv
    oil_sym = None
    if demo:
        panel, meta = demo_markets()
        oil_sym = "BZ=F (synthetic)"
    else:
        markets = discover_markets()
        for m in markets[:12]:
            print(f"  [{m['kind']}/{m.get('version', '?')}] {'closed' if m['closed'] else 'LIVE'} ${m['vol']:,.0f}  {m['q']}")
        if len(markets) < 3:
            raise RuntimeError("fewer than 3 Iran/US war markets found; check keyword config / API response")
        panel, meta = build_panel(markets)
    ix = {"all": build_index(panel, meta), "esc": build_index(panel, meta, ("ESC",), 2),
          "de": build_index(panel, meta, ("DE",), 2)}
    if ix["all"] is None:
        raise RuntimeError("could not build the index (too few markets alive at the same time)")
    print(f"WRI defined on {len(ix['all']['idx'])} days: {ix['all']['idx'].index[0].date()} -> {ix['all']['idx'].index[-1].date()}")
    if demo:
        usd, oil = demo_series(ix["all"]["idx"], linked="--demo-null" not in sys.argv)
    else:
        usd = fetch_usd()
        oil, oil_sym = fetch_oil()

    link, wf, mode, verdict = decide(usd, oil, ix)
    if link["ok"]:
        cols_by_mode = {"full": list(range(4 if link["has_oil"] else 3)), "oil": [2, 3], "baseline": []}
        fc = forecast_models(link["df"], cols_by_mode[mode])
    else:
        base = pd.DataFrame({"usd": usd, "wri": ix["all"]["idx"].reindex(usd.index).ffill().fillna(0)})
        fc = forecast_models(base, [])
    ctx = dict(ix=ix, link=link, wf=wf, mode=mode, verdict=verdict, fc=fc, usd=usd, oil=oil,
               oil_sym=oil_sym if oil is not None else None, table=live_table(panel, meta), n_markets=len(meta))
    render(ctx, OUT_PNG)
    caption = build_caption(ctx)
    print(caption)
    if link["ok"]:
        print(f"verdict={verdict} mode={mode} granger_p={link['granger_p']:.3f} lead_joint_p={link['lead_p']:.3f} "
              f"c0={link['c0']:+.3f} (ex-jumps {link['c0_ex']:+.3f}) weekly_lead={link['w_c1']:+.3f}")
        if wf:
            print(f"OOS: R2_full={wf['r2']:+.3f} R2_oilbase={wf['r2_base']:+.3f} WRI_added={wf['r2_inc']:+.3f} hit={wf['hit']:.2f}")
    print("Image:", OUT_PNG)
    if not demo:
        send_photo(OUT_PNG, caption)
        print("Sent to Telegram.")


if __name__ == "__main__":
    main()
