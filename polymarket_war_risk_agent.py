"""
SAINVEST_ | Polymarket War-Risk Index -> USD agent
==================================================
1) Pulls every Iran / US war related market from Polymarket (public Gamma + CLOB
   APIs, no key needed) and classifies each as ESCALATION (strike, invasion,
   troops, Hormuz closure ...) or DE-ESCALATION (ceasefire, deal, talks, end of
   operations ...).
2) Builds the War-Risk Index (WRI, 0-100 = market-implied probability of
   war-type outcomes):
     - every market is converted to a "risk-oriented" probability
       (ESC: p, DE: 1-p);
     - chain-linked daily index: ΔWRI_t = weighted mean of Δrisk_i,t over the
       markets alive on both days; weights = sqrt(volume) x information factor
       4p(1-p). This removes the artificial drift of "by date X" contracts
       (they decay to 0 as the deadline approaches) and the jumps caused by
       markets entering/leaving the basket;
     - the last value is anchored to today's volume-weighted market level.
3) Tests the relation with the USD price (oxtapus / tgju):
     daily + weekly cross-correlation of USD log-returns with ΔWRI at lags
     -5..+5, Granger causality (index -> USD), then
     direct h-day forecasting regressions (HAC / Newey-West) with a
     walk-forward out-of-sample test vs a historical-mean benchmark
     (OOS R2, hit-rate).
4) The index-based forecast is used ONLY when the link passes the gate
   (Granger + lead-correlation + positive OOS R2); otherwise the agent says so
   and shows the baseline distribution. No forced forecast.
5) One professional image (English text only) + short Persian caption -> Telegram.

ENV: BOT_TOKEN, CHAT_ID
Offline tests:  python polymarket_war_risk_agent.py --demo        (index leads USD)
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
                  "Iran nuclear", "Iran regime", "Israel Iran"]
MIN_VOLUME = 10_000          # USD, drop illiquid markets
MAX_MARKETS = 45
EXPIRY_BUFFER_DAYS = 3       # ignore a contract's last days (price collapses mechanically)
MIN_MARKETS = 2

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


# ---------------------------------------------------------------------------
# USD data (oxtapus / tgju)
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


# ---------------------------------------------------------------------------
# Polymarket
# ---------------------------------------------------------------------------
def _get(url, params=None, tries=3):
    last = None
    for i in range(tries):
        try:
            r = requests.get(url, params=params, timeout=40, headers={"User-Agent": "sainvest-agent/1.0"})
            if r.status_code == 200:
                return r.json()
            last = RuntimeError(f"{r.status_code} {r.text[:150]}")
        except Exception as e:  # noqa: BLE001
            last = e
        time.sleep(1.5 * (i + 1))
    raise last


def _js(x):
    if isinstance(x, str):
        try:
            return json.loads(x)
        except Exception:  # noqa: BLE001
            return None
    return x


def discover_markets():
    """Return list of dicts for Yes/No Iran-war markets (open + resolved)."""
    events = {}
    # 1) tag listing (open and closed)
    for closed in ("false", "true"):
        for off in range(0, 500, 100):
            try:
                try:
                    data = _get(f"{GAMMA}/events", dict(tag_slug="iran", closed=closed, limit=100, offset=off,
                                                       order="volume", ascending="false"))
                except Exception:  # noqa: BLE001
                    data = _get(f"{GAMMA}/events", dict(tag_slug="iran", closed=closed, limit=100, offset=off))
            except Exception as e:  # noqa: BLE001
                print("events fetch failed:", e)
                break
            if not data:
                break
            for ev in data:
                events[ev.get("id") or ev.get("slug")] = ev
            if len(data) < 100:
                break
    # 2) text searches
    for q in SEARCH_QUERIES:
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

    out, seen = [], set()
    for ev in events.values():
        etitle = ev.get("title") or ""
        for m in ev.get("markets") or []:
            q = m.get("question") or ""
            key = m.get("conditionId") or m.get("id")
            if key in seen:
                continue
            if not TOPIC_RE.search(f"{etitle} {q}"):
                continue
            outcomes = _js(m.get("outcomes")) or []
            if [str(o).lower() for o in outcomes] != ["yes", "no"]:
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
                continue
            vol = float(m.get("volumeNum") or m.get("volume") or 0)
            if vol < MIN_VOLUME:
                continue
            toks = _js(m.get("clobTokenIds")) or []
            prices = _js(m.get("outcomePrices")) or []
            if not toks:
                continue
            seen.add(key)
            end = m.get("endDate") or ev.get("endDate")
            out.append(dict(q=q, kind=kind, vol=vol, token=toks[0],
                            p_now=float(prices[0]) if prices else np.nan,
                            end=pd.Timestamp(end).tz_localize(None).normalize() if end and pd.Timestamp(end).tzinfo is None
                            else (pd.Timestamp(end).tz_convert(None).normalize() if end else pd.NaT),
                            closed=bool(m.get("closed"))))
    out.sort(key=lambda d: -d["vol"])
    return out[:MAX_MARKETS]


def fetch_history(token):
    for fid in (1440, 720, 60):
        try:
            data = _get(f"{CLOB}/prices-history", dict(market=token, interval="max", fidelity=fid))
        except Exception:  # noqa: BLE001
            continue
        h = (data or {}).get("history") or []
        if len(h) >= 3:
            s = pd.Series([x["p"] for x in h],
                          index=pd.to_datetime([x["t"] for x in h], unit="s").normalize())
            return s.groupby(level=0).last()
    return None


def build_panel(markets):
    cols, meta = {}, []
    for i, m in enumerate(markets):
        s = fetch_history(m["token"])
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
def build_index(panel, meta, kinds=("ESC", "DE")):
    ids = [m["id"] for m in meta if m["kind"] in kinds]
    if not ids:
        return None
    P = panel[ids].clip(0.001, 0.999).copy()
    P = P.ffill(limit=3)  # fill short gaps only
    R = pd.DataFrame(index=P.index, columns=ids, dtype=float)
    Wv = {}
    for m in meta:
        if m["id"] not in ids:
            continue
        i = m["id"]
        r = P[i] if m["kind"] == "ESC" else 1 - P[i]
        # drop last days to expiry and anything after expiry
        if pd.notna(m["end"]):
            r = r.where(r.index < m["end"] - pd.Timedelta(days=EXPIRY_BUFFER_DAYS))
        R[i] = r * 100.0
        Wv[i] = math.sqrt(max(m["vol"], 1.0))
    wv = pd.Series(Wv)
    p_prev = (R / 100.0).shift(1)
    info = (4 * p_prev * (1 - p_prev)).clip(lower=0.05)
    W = info * wv
    dR = R.diff()
    valid = dR.notna() & W.notna()
    num = (dR * W).where(valid).sum(axis=1)
    den = W.where(valid).sum(axis=1)
    d = (num / den).where(valid.sum(axis=1) >= 1).clip(-20, 20)
    cnt = R.notna().sum(axis=1)
    lvl = (R * wv).sum(axis=1) / (R.notna() * wv).sum(axis=1).replace(0, np.nan)
    ok = cnt >= MIN_MARKETS
    d = d.where(ok)
    cum = d.fillna(0).cumsum()
    first = ok.idxmax() if ok.any() else None
    if first is None:
        return None
    cum = cum[cum.index >= first]
    last_level = lvl[ok].dropna().iloc[-1]
    idx = cum - cum.iloc[-1] + last_level
    idx.name = "wri"
    return dict(idx=idx, count=cnt, level=lvl, ok=ok)


# ---------------------------------------------------------------------------
# Statistics (numpy only; no statsmodels needed)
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


def p_from_t(t, df=None):
    t = abs(t)
    if sps is not None:
        return float(2 * (sps.t.sf(t, df) if df else sps.norm.sf(t)))
    return float(math.erfc(t / math.sqrt(2)))


def granger_x_to_y(y, x, p=GRANGER_P):
    n = len(y)
    rows = n - p
    Y = y[p:]
    own = np.column_stack([y[p - k:n - k] for k in range(1, p + 1)])
    ext = np.column_stack([x[p - k:n - k] for k in range(1, p + 1)])
    X0 = np.column_stack([np.ones(rows), own])
    X1 = np.column_stack([X0, ext])

    def rss(X):
        b = np.linalg.lstsq(X, Y, rcond=None)[0]
        r = Y - X @ b
        return float(r @ r)

    r0, r1 = rss(X0), rss(X1)
    dfn, dfd = p, rows - X1.shape[1]
    F = ((r0 - r1) / dfn) / (r1 / dfd)
    pval = float(sps.f.sf(F, dfn, dfd)) if sps is not None else float("nan")
    return float(F), pval


def cross_corr(y, x, lags):
    """corr(y_t, x_{t-k}); k>0 means the index leads USD."""
    out = []
    for k in lags:
        xs = x.shift(k)
        m = pd.concat([y, xs], axis=1).dropna()
        out.append(float(m.corr().iloc[0, 1]) if len(m) > 10 else np.nan)
    return np.array(out)


def analyze_link(usd, wri):
    cal = wri.reindex(pd.date_range(wri.index.min(), max(wri.index.max(), usd.index.max()))).ffill()
    df = pd.DataFrame({"usd": usd, "wri": cal.reindex(usd.index)}).dropna()
    df = df[df.index >= wri.index.min()]
    res = dict(n=len(df), df=df)
    if len(df) < MIN_OBS:
        res.update(ok=False)
        return res
    y = np.log(df["usd"]).diff()
    x = df["wri"].diff()
    d = pd.concat([y.rename("y"), x.rename("x")], axis=1).dropna()
    xc = cross_corr(d["y"], d["x"], LAGS)
    band = 1.96 / math.sqrt(len(d))
    # weekly (non-overlapping) robustness
    wk = df.resample("W").last().dropna()
    wy, wx = np.log(wk["usd"]).diff(), wk["wri"].diff()
    w = pd.concat([wy.rename("y"), wx.rename("x")], axis=1).dropna()
    w_c0 = float(w.corr().iloc[0, 1]) if len(w) > 12 else np.nan
    w_c1 = float(pd.concat([w["y"], w["x"].shift(1)], axis=1).dropna().corr().iloc[0, 1]) if len(w) > 12 else np.nan
    w_band = 1.96 / math.sqrt(max(len(w), 1))
    F, gp = granger_x_to_y(d["y"].values, d["x"].values)
    lead_idx = [i for i, k in enumerate(LAGS) if k >= 1]
    best_i = max(lead_idx, key=lambda i: abs(xc[i]) if not np.isnan(xc[i]) else -1)
    c0 = xc[LAGS.index(0)]
    lead_sig = abs(xc[best_i]) > band
    wk_lead_sig = (not np.isnan(w_c1)) and abs(w_c1) > w_band
    contemp_sig = abs(c0) > band
    spear = float(d.corr(method="spearman").iloc[0, 1])
    res.update(ok=True, d=d, xc=xc, band=band, best_lag=LAGS[best_i], best_corr=float(xc[best_i]),
               c0=float(c0), w_c0=w_c0, w_c1=w_c1, w_n=len(w), w_band=w_band, granger_F=F, granger_p=gp,
               lead_sig=bool(lead_sig), wk_lead_sig=bool(wk_lead_sig), contemp_sig=bool(contemp_sig), spearman0=spear)
    return res


def make_features(df):
    wri, lp = df["wri"].values, np.log(df["usd"].values)
    s_w = pd.Series(wri)
    f1 = (s_w - s_w.shift(MAIN_H)).values
    f2 = (s_w - s_w.rolling(20).mean()).values
    f3 = pd.Series(lp).diff(MAIN_H).values
    return np.column_stack([f1, f2, f3]), lp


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
    preds, bench, act = [], [], []
    for i in range(start, n - h):
        tr = [j for j in valid if j <= i - h and not np.isnan(y[j])]
        if len(tr) < 30:
            continue
        X = np.column_stack([np.ones(len(tr)), F[tr]])
        b = np.linalg.lstsq(X, y[tr], rcond=None)[0]
        preds.append(float(np.r_[1.0, F[i]] @ b))
        bench.append(float(np.mean(y[tr])))
        act.append(float(y[i]))
    if len(act) < 20:
        return None
    preds, bench, act = map(np.array, (preds, bench, act))
    sse_m, sse_b = ((act - preds) ** 2).sum(), ((act - bench) ** 2).sum()
    hit = float((np.sign(preds - bench) == np.sign(act - bench)).mean())
    k = int((np.sign(preds - bench) == np.sign(act - bench)).sum())
    pv = float(sps.binomtest(k, len(act), 0.5, alternative="greater").pvalue) if sps is not None else float("nan")
    return dict(r2=float(1 - sse_m / sse_b), hit=hit, hit_p=pv, n=len(act), rmse_m=float(math.sqrt(sse_m / len(act))),
                rmse_b=float(math.sqrt(sse_b / len(act))))


def forecast_models(df, use_index):
    F, lp = make_features(df)
    valid_rows = np.where(~np.isnan(F).any(axis=1))[0]
    last = len(lp) - 1
    p0 = float(df["usd"].iloc[-1])
    mus, qs, coefs = {}, {}, {}
    for h in FC_HORIZONS:
        y = direct_targets(lp, h)
        tr = [j for j in valid_rows if not np.isnan(y[j])]
        if use_index:
            X = np.column_stack([np.ones(len(tr)), F[tr]])
        else:
            X = np.ones((len(tr), 1))
        b, se, t, e = ols_hac(X, y[tr], max(h, 1))
        xl = np.r_[1.0, F[last]] if use_index else np.array([1.0])
        mus[h] = float(xl @ b)
        qs[h] = {q: float(np.percentile(e, q)) for q in (5, 25, 50, 75, 95)}
        coefs[h] = (b, se, t)
    fan = {q: np.array([p0 * math.exp(mus[h] + qs[h][q]) for h in FC_HORIZONS]) for q in (5, 25, 50, 75, 95)}
    # effect of +10pp WRI over last 5 observations on the MAIN_H-day forward return
    eff = None
    if use_index:
        b, se, t = coefs[MAIN_H]
        eff = dict(beta=float(b[1]), se=float(se[1]), t=float(t[1]), p=p_from_t(float(t[1])),
                   pct=float((math.exp(10 * b[1]) - 1) * 100),
                   lo=float((math.exp(10 * (b[1] - 1.96 * se[1])) - 1) * 100),
                   hi=float((math.exp(10 * (b[1] + 1.96 * se[1])) - 1) * 100))
    return dict(fan=fan, mus=mus, p0=p0, eff=eff)


# ---------------------------------------------------------------------------
# Demo data
# ---------------------------------------------------------------------------
def demo_markets(seed=3):
    rng = np.random.default_rng(seed)
    n = 260
    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=n)
    F = np.zeros(n)
    for t in range(1, n):
        F[t] = 0.97 * F[t - 1] + rng.normal(0, 0.18)
    cols, meta = {}, []
    names = [("Will the US strike Iran by {}?", "ESC"), ("Will the US invade Iran by {}?", "ESC"),
             ("US-Iran ceasefire by {}?", "DE"), ("Will Iran close the Strait of Hormuz by {}?", "ESC"),
             ("US troops in Iran by {}?", "ESC"), ("US-Iran deal by {}?", "DE"),
             ("Will Israel attack Iran by {}?", "ESC"), ("Will the US end military operations against Iran by {}?", "DE")]
    for i, (nm, kind) in enumerate(names):
        sign = 1 if kind == "ESC" else -1
        idio = np.cumsum(rng.normal(0, 0.12, n))
        z = -0.8 + sign * 0.9 * F + 0.5 * idio
        p = 1 / (1 + np.exp(-z))
        end = dates[-1] + pd.Timedelta(days=int(rng.integers(20, 200)))
        cols[i] = pd.Series(p, index=dates)
        meta.append(dict(q=nm.format(end.strftime("%b %d")), kind=kind, vol=float(rng.integers(50, 3000) * 1e3),
                         token=str(i), p_now=p[-1], end=end, closed=False, id=i))
    return pd.DataFrame(cols), meta


def demo_usd(idx, linked, seed=5):
    rng = np.random.default_rng(seed)
    x = idx.diff().fillna(0).values
    n = len(x)
    y = 0.0007 + rng.normal(0, 0.0065, n)
    if linked:
        y[1:] += 0.0011 * x[:-1] + 0.0006 * np.r_[0, x[:-2]]
    p = 60000 * np.exp(np.cumsum(y))
    dates = idx.index
    keep = dates.dayofweek < 5
    return pd.Series(p[keep], index=dates[keep], name="usd")


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def jalali_label(x, _pos=None):
    d = mdates.num2date(x)
    jy, jm, _ = g2j(d.year, d.month, d.day)
    return f"{jy % 100:02d}/{jm:02d}"


def style_ax(ax):
    ax.set_facecolor(BG)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, lw=0.7, alpha=0.9)


def card(ax, x, y, w, h, title, value, color=FG, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.018",
                                fc=PANEL, ec=GRID, lw=1.2, transform=ax.transAxes))
    ax.text(x + w / 2, y + h * 0.78, title, ha="center", va="center", color=MUTED, fontsize=10.5, transform=ax.transAxes)
    ax.text(x + w / 2, y + h * 0.40, value, ha="center", va="center", color=color, fontsize=17, fontweight="bold",
            transform=ax.transAxes)
    if sub:
        ax.text(x + w / 2, y + h * 0.11, sub, ha="center", va="center", color=MUTED, fontsize=8.5, transform=ax.transAxes)


def regime(v):
    if v >= 70:
        return "HIGH", RED
    if v >= 50:
        return "ELEVATED", AMBER
    if v >= 25:
        return "MODERATE", BLUE
    return "LOW", GREEN


def render(ctx, path):
    ix, link, fc, wf = ctx["ix"], ctx["link"], ctx["fc"], ctx["wf"]
    wri = ix["all"]["idx"]
    usd = ctx["usd"]
    cur = float(wri.iloc[-1])
    chg7 = float(cur - wri.iloc[-8]) if len(wri) > 8 else float("nan")
    reg, reg_col = regime(cur)

    fig = plt.figure(figsize=(12, 22), dpi=150, facecolor=BG)
    gs = GridSpec(6, 1, height_ratios=[3.3, 3.0, 2.4, 2.4, 3.1, 3.2], hspace=0.5, left=0.075, right=0.925,
                  top=0.965, bottom=0.04, figure=fig)
    # ----- header -----
    ax0 = fig.add_subplot(gs[0])
    ax0.axis("off")
    ax0.text(1.0, 0.985, "Polymarket War-Risk Index vs USD", ha="right", va="top", color=CYAN, fontsize=19,
             fontweight="bold", transform=ax0.transAxes)
    ax0.text(0.0, 0.985, "SAINVEST_", ha="left", va="top", color=FG, fontsize=15, fontweight="bold", transform=ax0.transAxes)
    ax0.text(1.0, 0.875, f"{ctx['n_markets']} Iran/US markets | data to {wri.index[-1].date()} | "
                         f"{link['n']} overlapping USD days", ha="right", va="top", color=MUTED, fontsize=10,
             transform=ax0.transAxes)
    cw, ch, gap = 0.232, 0.25, 0.022
    xs = [0.008 + i * (cw + gap) for i in range(4)]
    r1, r2, r3 = 0.56, 0.28, 0.0
    card(ax0, xs[0], r1, cw, ch, "War-Risk Index (0-100)", f"{cur:.1f}", reg_col, sub="market-implied")
    card(ax0, xs[1], r1, cw, ch, "7-day change", f"{chg7:+.1f} pp", RED if chg7 > 0 else GREEN)
    card(ax0, xs[2], r1, cw, ch, "Regime", reg, reg_col)
    card(ax0, xs[3], r1, cw, ch, "USD (Toman)", f"{float(usd.iloc[-1]):,.0f}", FG)
    if link["ok"]:
        card(ax0, xs[0], r2, cw, ch, "Corr dUSD vs dWRI (lag 0)", f"{link['c0']:+.2f}", CYAN, sub=f"+/-{link['band']:.2f} = 95% noise band")
        card(ax0, xs[1], r2, cw, ch, "Best lead corr (index leads)", f"{link['best_corr']:+.2f}",
             GREEN if link["lead_sig"] else MUTED, sub=f"lag {link['best_lag']}d | {'significant' if link['lead_sig'] else 'not significant'}")
        card(ax0, xs[2], r2, cw, ch, "Granger p (WRI -> USD)", f"{link['granger_p']:.3f}",
             GREEN if link["granger_p"] < 0.10 else RED, sub="<0.10 = predictive info")
        vcol = {"PREDICTIVE LINK": GREEN, "CONTEMPORANEOUS ONLY": AMBER, "FAILS OUT-OF-SAMPLE": AMBER}.get(ctx["verdict"], RED)
        card(ax0, xs[3], r2, cw, ch, "Verdict", ctx["verdict"].title(), vcol, sub="gate: Granger + lead corr + OOS")
    p5, p50, p95 = fc["fan"][5][MAIN_H - 1], fc["fan"][50][MAIN_H - 1], fc["fan"][95][MAIN_H - 1]
    card(ax0, xs[0], r3, cw, ch, f"Median USD +{MAIN_H}d", f"{p50:,.0f}",
         GREEN if p50 >= fc["p0"] else RED, sub=f"{(p50 / fc['p0'] - 1) * 100:+.1f}% | {'index model' if ctx['use_index'] else 'baseline'}")
    card(ax0, xs[1], r3, cw, ch, f"P5 - P95 (+{MAIN_H}d)", f"{p5 / 1000:,.0f}k-{p95 / 1000:,.0f}k", BLUE)
    if wf:
        card(ax0, xs[2], r3, cw, ch, "OOS R2 vs mean benchmark", f"{wf['r2'] * 100:+.1f}%", GREEN if wf["r2"] > 0 else RED,
             sub=f"walk-forward, n={wf['n']}")
        card(ax0, xs[3], r3, cw, ch, "OOS direction hit-rate", f"{wf['hit'] * 100:.0f}%", GREEN if wf["hit"] > 0.55 else MUTED,
             sub=f"p={wf['hit_p']:.2f}")
    else:
        card(ax0, xs[2], r3, cw, ch, "OOS R2", "n/a", MUTED, sub="not enough history")
        card(ax0, xs[3], r3, cw, ch, "OOS hit-rate", "n/a", MUTED)

    # ----- panel 1: WRI vs USD -----
    ax1 = fig.add_subplot(gs[1])
    style_ax(ax1)
    ax1.plot(wri.index, wri.values, color=RED, lw=2, label="War-Risk Index (left)")
    ax1.fill_between(wri.index, 0, wri.values, color=RED, alpha=0.12, lw=0)
    ax1.set_ylim(0, max(100, wri.max() * 1.05) if wri.max() > 60 else 100)
    ax1.set_ylabel("WRI", color=RED)
    ax1b = ax1.twinx()
    u = usd[usd.index >= wri.index.min()]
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

    # ----- panel 2: components -----
    ax2 = fig.add_subplot(gs[2])
    style_ax(ax2)
    if ix.get("esc") is not None:
        e = ix["esc"]["idx"]
        ax2.plot(e.index, e.values, color=AMBER, lw=1.8, label="Escalation markets (strike / invade / troops / Hormuz)")
    if ix.get("de") is not None:
        d_ = ix["de"]["idx"]
        ax2.plot(d_.index, d_.values, color=BLUE, lw=1.8, label="De-escalation failure (1 - ceasefire / deal odds)")
    ax2.set_ylim(0, 100)
    ax2.xaxis.set_major_formatter(FuncFormatter(jalali_label))
    ax2.set_title("Index components", color=FG, fontsize=12.5, loc="right", pad=10)
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=9, loc="upper left")

    # ----- panel 3: cross-correlation -----
    ax3 = fig.add_subplot(gs[3])
    style_ax(ax3)
    if link["ok"]:
        cols = [GREEN if (k >= 1 and abs(c) > link["band"]) else (AMBER if abs(c) > link["band"] else BLUE)
                for k, c in zip(LAGS, link["xc"])]
        ax3.bar(LAGS, link["xc"], color=cols, width=0.7)
        ax3.axhline(link["band"], color=RED, ls="--", lw=1)
        ax3.axhline(-link["band"], color=RED, ls="--", lw=1)
        ax3.axhline(0, color=MUTED, lw=0.8)
        ax3.set_xticks(LAGS)
        ax3.set_xlabel("lag k (days):  k > 0 -> index change leads USD return  |  k < 0 -> USD leads index", color=MUTED, fontsize=9)
        ax3.set_title(f"Cross-correlation: USD daily return vs WRI change  (weekly: lag0 {link['w_c0']:+.2f}, "
                      f"index-leads-1w {link['w_c1']:+.2f})", color=FG, fontsize=12, loc="right", pad=10)
    else:
        ax3.text(0.5, 0.5, "Not enough overlapping history yet", color=MUTED, ha="center", va="center", transform=ax3.transAxes)

    # ----- panel 4: forecast -----
    ax4 = fig.add_subplot(gs[4])
    style_ax(ax4)
    hist_n = 40
    hu = usd.iloc[-hist_n:]
    hx = np.arange(-len(hu) + 1, 1)
    ax4.plot(hx, hu.values, color=CYAN, lw=2.2, label="Actual USD")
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
    tag = "WRI-based direct forecast" if ctx["use_index"] else "baseline (no reliable WRI link)"
    ax4.set_title(f"USD forecast, next {len(FC_HORIZONS)} trading days - {tag}", color=FG, fontsize=12.5, loc="right", pad=10)
    ax4.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=FG, fontsize=9, loc="upper left", ncol=4)
    if fc["eff"]:
        e = fc["eff"]
        ax4.text(0.99, 0.04, f"+10pp WRI over 5d  ->  USD {e['pct']:+.1f}% next {MAIN_H}d  "
                             f"(95% CI {e['lo']:+.1f} .. {e['hi']:+.1f}%, p={e['p']:.2f})",
                 transform=ax4.transAxes, ha="right", va="bottom", color=FG, fontsize=9.5,
                 bbox=dict(boxstyle="round", fc=PANEL, ec=GRID))

    # ----- panel 5: market table -----
    ax5 = fig.add_subplot(gs[5])
    ax5.axis("off")
    ax5.set_title("Largest live markets in the basket", color=FG, fontsize=12.5, loc="right", pad=6)
    rows = ctx["table"]
    header = ["Market", "Type", "YES %", "7d chg pp", "Volume $M"]
    cells = [[r["q"][:62] + ("..." if len(r["q"]) > 62 else ""), "ESC" if r["kind"] == "ESC" else "DE",
              f"{r['p'] * 100:.0f}", f"{r['d7']:+.0f}", f"{r['vol'] / 1e6:.2f}"] for r in rows]
    if cells:
        tbl = ax5.table(cellText=cells, colLabels=header, loc="upper center", cellLoc="center",
                        colWidths=[0.58, 0.08, 0.1, 0.12, 0.12])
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
                    color = RED if v > 0 and cells[row - 1][1] == "ESC" else GREEN if v < 0 and cells[row - 1][1] == "ESC" else \
                        (GREEN if v > 0 else RED if v < 0 else FG)
                cell.set_text_props(color=color)
                if col == 0:
                    cell.set_text_props(ha="left")
    fig.text(0.5, 0.012, "Statistical analysis of prediction-market data; not investment advice  |  data: Polymarket, oxtapus (tgju)",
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
        rows.append(dict(q=m["q"], kind=m["kind"], p=p, d7=d7, vol=m["vol"]))
    rows.sort(key=lambda r: -r["vol"])
    return rows[:k]


def analyze(panel, meta, usd):
    ix = {"all": build_index(panel, meta), "esc": build_index(panel, meta, ("ESC",)),
          "de": build_index(panel, meta, ("DE",))}
    if ix["all"] is None:
        raise RuntimeError("could not build the index (too few markets / too little history)")
    return ix


def decide(usd, ix):
    wri = ix["all"]["idx"]
    link = analyze_link(usd, wri)
    wf, use_index, verdict = None, False, "INSUFFICIENT DATA"
    if link["ok"]:
        F, lp = make_features(link["df"])
        wf = walk_forward(F, lp)
        pred = (link["granger_p"] < 0.10) and (link["lead_sig"] or link["wk_lead_sig"])
        oos_ok = (wf is not None) and wf["r2"] > 0
        if pred and oos_ok:
            verdict, use_index = "PREDICTIVE LINK", True
        elif pred:
            verdict = "FAILS OUT-OF-SAMPLE"
        elif link["contemp_sig"]:
            verdict = "CONTEMPORANEOUS ONLY"
        else:
            verdict = "NO RELIABLE LINK"
    return link, wf, use_index, verdict


def build_caption(ctx):
    wri = ctx["ix"]["all"]["idx"]
    cur = float(wri.iloc[-1])
    chg7 = float(cur - wri.iloc[-8]) if len(wri) > 8 else 0.0
    reg = {"HIGH": "بالا", "ELEVATED": "افزایش‌یافته", "MODERATE": "متوسط", "LOW": "پایین"}[regime(cur)[0]]
    link, fc = ctx["link"], ctx["fc"]
    verdict_fa = {"PREDICTIVE LINK": "رابطه‌ی پیش‌بینی‌کننده تأیید شد",
                  "CONTEMPORANEOUS ONLY": "فقط همبستگی هم‌زمان (پیش‌بینی‌پذیر نیست)",
                  "FAILS OUT-OF-SAMPLE": "نشانه‌ی ضعیف؛ در آزمون خارج‌نمونه تأیید نشد",
                  "NO RELIABLE LINK": "رابطه‌ی معنادار نیست",
                  "INSUFFICIENT DATA": "داده‌ی هم‌پوشان کافی نیست"}[ctx["verdict"]]
    p5, p50, p95 = (fc["fan"][q][MAIN_H - 1] for q in (5, 50, 95))
    lines = [
        "⚔️ <b>شاخص ریسک جنگ (Polymarket) و دلار</b>",
        f"شاخص: <b>{cur:.0f}</b> از ۱۰۰ ({reg}) | تغییر هفتگی: <b>{chg7:+.1f}</b>",
        f"نتیجه: {verdict_fa}",
    ]
    if link["ok"]:
        lines.append(f"همبستگی همزمان: {link['c0']:+.2f} | Granger p: {link['granger_p']:.2f}")
    lines.append(f"دلار {MAIN_H} روز آینده ({'مدل شاخص' if ctx['use_index'] else 'مبنا'}): "
                 f"میانه {p50:,.0f} | بازه ۹۰٪: {p5:,.0f} تا {p95:,.0f}")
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
    if demo:
        panel, meta = demo_markets()
        ix = analyze(panel, meta, None)
        usd = demo_usd(ix["all"]["idx"], linked="--demo-null" not in sys.argv)
    else:
        markets = discover_markets()
        print(f"markets selected: {len(markets)}")
        for m in markets[:10]:
            print(f"  [{m['kind']}] ${m['vol']:,.0f}  {m['q']}")
        if len(markets) < 2:
            raise RuntimeError("fewer than 2 Iran/US war markets found; check keyword config / API response")
        panel, meta = build_panel(markets)
        ix = analyze(panel, meta, None)
        usd = fetch_usd()

    link, wf, use_index, verdict = decide(usd, ix)
    fc = forecast_models(link["df"], use_index) if link["ok"] else forecast_models(
        pd.DataFrame({"usd": usd, "wri": ix["all"]["idx"].reindex(usd.index).ffill().fillna(0)}), False)
    ctx = dict(ix=ix, link=link, wf=wf, use_index=use_index, verdict=verdict, fc=fc, usd=usd,
               table=live_table(panel, meta), n_markets=len(meta))
    render(ctx, OUT_PNG)
    caption = build_caption(ctx)
    print(caption)
    if link["ok"]:
        print(f"verdict={verdict} granger_p={link['granger_p']:.3f} best_lead={link['best_lag']}d corr={link['best_corr']:+.3f} "
              f"c0={link['c0']:+.3f} weekly_lead={link['w_c1']:+.3f} oos_r2={None if not wf else round(wf['r2'], 3)}")
    print("Image:", OUT_PNG)
    if not demo:
        send_photo(OUT_PNG, caption)
        print("Sent to Telegram.")


if __name__ == "__main__":
    main()
