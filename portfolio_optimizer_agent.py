"""
SAINVEST_ | Regression-Driven Probabilistic Portfolio Optimizer (1-month horizon)
=================================================================================
File: portfolio_optimizer_agent.py   (workflow: .github/workflows/portfolio_optimizer.yml)

Assets (6)
----------
  1) شاخص کل بورس (TEPIX)
  2) طلای ۱۸ عیار (هر گرم)
  3) دلار آزاد
  4) صندوق درآمد ثابت            -> assumption: FI_MONTHLY / month (tiny noise)
  5) موقعیت اهرمی ×4 روی شاخص کل -> path-dependent simulation (financing, fees, liquidation)
  6) موقعیت اهرمی ×4 روی طلا     -> path-dependent simulation (financing, fees, liquidation)

Data sources (tried in this order, first one with enough history wins)
----------------------------------------------------------------------
  A) env override  TEPIX_SLUG / GOLD18_SLUG / USD_SLUG   (TGJU slug via algotik_tse)
  B) algotik_tse   static slug candidates + AUTO-DISCOVERY from att.list_tgju_assets()
  C) oxtapus       (TSETMC daily_prices) – symbol candidates / env OX_TEPIX_SYMBOLS, OX_GOLD18_SYMBOLS
  D) Navasan API   (gold18 / usd only, if NAVASAN_API_KEY is set)
Whichever source/slug is used is printed in the log.  If an asset can't be loaded the error
lists the matching TGJU asset names so you can set the *_SLUG env var.

Pipeline
--------
  A. Regression layer (per market asset): degree-2 log-trend + residual sigma bands
     -> Z-score, percentile, AR(1) half-life of the residual.
  B. Expected 1M return: 5 models -> Regression+Analog, Kalman local-linear-trend (state space),
     2-state Gaussian regime-switching HMM (Baum-Welch), vol-scaled time-series momentum, EWMA drift.
     Walk-forward (expanding, out-of-sample) calibration gives every model a shrink factor and a
     skill-based weight; cross-model dispersion becomes parameter uncertainty inside the simulation.
     Relative value (asset/USD log-ratio regression) feeds Black-Litterman as relative views.
  C. Scenario engine: Filtered Historical Simulation (EWMA vol) + joint block bootstrap
     (keeps cross-asset correlation & vol clustering); PATHS are kept so leveraged positions
     are simulated day by day (financing cost, fees, margin-call liquidation).
  D. Allocation models (long-only, per-asset caps + a cap on total leveraged weight):
        Resampled Efficient Frontier (Michaud) max-Sharpe, Mean-CVaR (Rockafellar-Uryasev LP),
        Black-Litterman (risk-parity prior), Half-Kelly (growth-optimal), Equal Risk Contribution,
        Hierarchical Risk Parity, Maximum Diversification, Minimum Variance
     -> ensemble blend -> final 1-month weights.
  E. Telegram: 4 images + short Persian summary (no channel handle, by standing rule).

NOTE: FI_MONTHLY and all leverage parameters are USER ASSUMPTIONS, not market data.
Set DRY_RUN=1 to print everything and skip Telegram.
"""

import os
import re
import math
import warnings
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import scipy.optimize as sco
import scipy.sparse as sp
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform

try:
    import algotik_tse as att
except Exception:  # noqa
    att = None
try:
    import oxtapus as ox
except Exception:  # noqa
    ox = None

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================
DRY_RUN = bool(os.getenv("DRY_RUN"))
BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
CHAT_ID = os.environ.get("CHAT_ID", "")
if not DRY_RUN and (not BOT_TOKEN or not CHAT_ID):
    raise RuntimeError("BOT_TOKEN / CHAT_ID env vars are required (or set DRY_RUN=1)")
TEHRAN = ZoneInfo("Asia/Tehran")

LOOKBACK_ROWS = int(os.getenv("LOOKBACK_ROWS", "2500"))
MIN_ROWS = 250
H = 21                       # ~1 month of trading rows
N_SIMS = int(os.getenv("N_SIMS", "20000"))
BLOCK = 5
SEED = 2026

FI_MONTHLY = 0.03            # صندوق درآمد ثابت
FI_VOL = 0.002

# ---- leveraged positions (futures-style margin account) ----
LEVERAGE = 4.0
LEV_FINANCING_MONTHLY = FI_MONTHLY   # cost of the (L-1) borrowed notional per month (opportunity cost)
LEV_FEE_NOTIONAL = 0.002             # round-trip fee as share of notional
MAINT_RATIO = 0.10                   # liquidation when equity / notional <= 10%  (initial margin = 25%)
LIQ_FEE_NOTIONAL = 0.01              # extra loss on forced liquidation (share of notional)

ASSETS = ["TEPIX", "Gold18", "USD", "FixedIncome", "TEPIX_4x", "Gold18_4x"]
ASSETS_FA = {"TEPIX": "شاخص کل", "Gold18": "طلای ۱۸", "USD": "دلار", "FixedIncome": "درآمد ثابت",
             "TEPIX_4x": "شاخص کل ×۴", "Gold18_4x": "طلا ×۴"}
COLORS = {"TEPIX": "#38B6FF", "Gold18": "#F5C242", "USD": "#34D399", "FixedIncome": "#A78BFA",
          "TEPIX_4x": "#0EA5E9", "Gold18_4x": "#F97316"}
MAX_W = {"TEPIX": 0.50, "Gold18": 0.60, "USD": 0.60, "FixedIncome": 0.80,
         "TEPIX_4x": 0.25, "Gold18_4x": 0.25}
LEV_GROUP_CAP = 0.30         # total weight allowed in leveraged positions
N = len(ASSETS)
IDX = {a: i for i, a in enumerate(ASSETS)}
LEV_IDX = [IDX["TEPIX_4x"], IDX["Gold18_4x"]]
MARKET = ["TEPIX", "Gold18", "USD"]

# ---- data-source candidates ----
STATIC_SLUGS = {
    "TEPIX": ["bourse", "tepix", "tedpix", "tse-index", "tse"],
    "Gold18": ["geram18", "18ayar", "gold-18", "gold18"],
    "USD": ["dollar", "usd", "usd_sell"],
}
DISCOVER_KW = {"TEPIX": ["bourse", "tepix", "tedpix", "tse", "شاخص کل", "بورس"],
               "Gold18": ["geram18", "18ayar", "gold18", "gold-18", "18k", "طلای 18", "طلای ۱۸"],
               "USD": ["dollar", "usd", "دلار"]}
DISCOVER_BAD = {"TEPIX": ["dollar", "gold", "usd", "coin", "seke"],
                "Gold18": ["index", "ounce", "usd", "dollar", "coin", "seke", "silver", "نقره"],
                "USD": ["index", "gold", "coin", "seke", "ounce", "dxy", "bitcoin", "tether", "eur"]}
OX_SYMBOLS = {"TEPIX": os.getenv("OX_TEPIX_SYMBOLS", "شاخص کل").split(","),
              "Gold18": os.getenv("OX_GOLD18_SYMBOLS", "عیار").split(","),   # gold-fund proxy
              "USD": []}
NAVASAN_ITEM = {"Gold18": "18ayar", "USD": "usd_sell"}
# direct tgju.org slugs (same mechanism the TEPIX regression agent used); override with TGJU_<ASSET>_SLUG
TGJU_DIRECT = {"TEPIX": ["bourse", "tse_index", "tepix", "tedpix", "tse"],
               "Gold18": ["geram18"],
               "USD": ["price_dollar_rl"]}
TGJU_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                              "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                "Accept": "application/json, text/plain, */*", "Accept-Language": "fa-IR,fa;q=0.9,en;q=0.8",
                "Referer": "https://www.tgju.org/"}

ENSEMBLE = {"resampled_msr": 0.20, "black_litterman": 0.20, "mean_cvar": 0.20, "kelly_half": 0.10,
            "erc": 0.10, "hrp": 0.08, "max_div": 0.06, "min_var": 0.06}
METHOD_LABEL = {"resampled_msr": "Resampled MSR", "black_litterman": "Black-Litterman", "mean_cvar": "Mean-CVaR",
                "kelly_half": "Half-Kelly", "erc": "Risk Parity", "hrp": "HRP", "max_div": "Max Diversif.",
                "min_var": "Min Variance", "final": "FINAL"}

BG, FG, GRID = "#0B1220", "#E5E7EB", "#1F2A44"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "axes.edgecolor": GRID, "axes.labelcolor": FG, "text.color": FG,
                     "xtick.color": FG, "ytick.color": FG, "axes.grid": True,
                     "grid.color": GRID, "grid.alpha": 0.6, "font.size": 10})


# ============================================================
# DATA LAYER
# ============================================================
def _clean(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    s = s[s > 0]
    s.index = pd.to_datetime(s.index)
    return s[~s.index.duplicated(keep="last")].sort_index()


def try_algotik(slug):
    df = att.get_currency(name=slug, limit=LOOKBACK_ROWS, date_format="gregorian",
                          ascending=True, progress=False)
    if df is None or len(df) == 0:
        return None
    return _clean(df["Close"])


_FA_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹٫٬", "0123456789.,")
_DATE_RE = re.compile(r"(20\d\d)[/-](\d{1,2})[/-](\d{1,2})")


def _num(x):
    t = re.sub(r"<[^>]+>", "", str(x)).translate(_FA_DIGITS).replace(",", "").replace("\u066c", "").strip()
    try:
        return float(t)
    except ValueError:
        return None


def try_tgju_direct(slug):
    """tgju.org indicator history (rows: open, low, high, close, change, change%, date_gregorian, date_jalali)."""
    url = f"https://api.tgju.org/v1/market/indicator/summary-table-data/{slug}"
    data = None
    for params in ({"lang": "fa", "order_dir": "asc"}, None):
        r = requests.get(url, params=params, headers=TGJU_HEADERS, timeout=40)
        if r.status_code != 200:
            continue
        try:
            data = r.json().get("data")
        except Exception:  # noqa
            data = None
        if data:
            break
    if not data:
        return None
    dates, closes = [], []
    for row in data:
        cells = list(row.values()) if isinstance(row, dict) else list(row)
        d = None
        for c in cells:
            m = _DATE_RE.search(re.sub(r"<[^>]+>", "", str(c)).translate(_FA_DIGITS))
            if m:
                d = pd.Timestamp(int(m.group(1)), int(m.group(2)), int(m.group(3)))
                break
        nums = [_num(c) for c in cells[:4]]
        if d is None or len(nums) < 4 or nums[3] is None:
            continue
        dates.append(d)
        closes.append(nums[3])
    if not dates:
        return None
    return _clean(pd.Series(closes, index=dates))


def tgju_names():
    if att is None or not hasattr(att, "list_tgju_assets"):
        return []
    try:
        x = att.list_tgju_assets()
    except Exception as e:  # noqa
        print("list_tgju_assets failed:", e)
        return []
    names = []
    if isinstance(x, pd.DataFrame):
        for c in x.columns:
            names += [str(v) for v in x[c].dropna().tolist()]
        names += [str(i) for i in x.index]
    elif isinstance(x, dict):
        names += [str(k) for k in x.keys()] + [str(v) for v in x.values()]
    else:
        try:
            names += [str(v) for v in x]
        except TypeError:
            names += [str(x)]
    return list(dict.fromkeys(n.strip() for n in names if n and n.strip()))


def discover_slugs(asset, names):
    kws, bad = DISCOVER_KW[asset], DISCOVER_BAD[asset]
    out = []
    for n in names:
        low = n.lower()
        if any(k.lower() in low for k in kws) and not any(b in low for b in bad):
            out.append(n)
    return out[:10]


def try_oxtapus(symbols):
    if ox is None or not symbols:
        return None
    if not hasattr(ox, "daily_prices"):
        print("  installed oxtapus has no daily_prices (API differs by version) - skipping")
        return None
    end = datetime.now().date()
    start = end - timedelta(days=int(LOOKBACK_ROWS * 1.5))
    for sym in symbols:
        sym = sym.strip()
        if not sym:
            continue
        try:
            d = ox.daily_prices(symbols=[sym], start=str(start), end=str(end), progress=False)
            dd = d.select("trading_date", "close_price").to_dict(as_series=False)
            s = pd.Series(dd["close_price"], index=pd.to_datetime(dd["trading_date"]))
            s = _clean(s)
            if len(s) >= MIN_ROWS:
                print(f"  oxtapus symbol '{sym}' -> {len(s)} rows")
                return s
        except Exception as e:  # noqa
            print(f"  oxtapus '{sym}' failed: {e}")
    return None


def try_navasan(item):
    key = os.getenv("NAVASAN_API_KEY")
    if not key:
        return None
    end = int(datetime.utcnow().timestamp())
    start = int((datetime.utcnow() - timedelta(days=365 * 8)).timestamp())
    r = requests.get("http://api.navasan.tech/ohlcSearch/",
                     params={"api_key": key, "item": item, "start": start, "end": end}, timeout=30)
    r.raise_for_status()
    data = r.json()
    recs = list(data.values()) if isinstance(data, dict) else data
    df = pd.DataFrame(recs)
    df["ts"] = pd.to_datetime(pd.to_numeric(df["timestamp"], errors="coerce"), unit="s").dt.normalize()
    s = pd.Series(pd.to_numeric(df["close"], errors="coerce").values, index=df["ts"])
    return _clean(s)


_NAMES_CACHE = {}


def get_series(asset):
    tried = []

    def direct():
        env = os.getenv(f"TGJU_{asset.upper()}_SLUG") or os.getenv(f"{asset.upper()}_SLUG")
        for slug in list(dict.fromkeys(([env] if env else []) + TGJU_DIRECT[asset])):
            try:
                s = try_tgju_direct(slug)
                if s is not None and len(s) >= MIN_ROWS:
                    print(f"{asset}: tgju.org direct slug '{slug}' -> {len(s)} rows")
                    return s
                tried.append(f"tgju:{slug}")
                print(f"{asset}: tgju direct '{slug}' -> no/short data")
            except Exception as e:  # noqa
                tried.append(f"tgju:{slug}")
                print(f"{asset}: tgju direct '{slug}' failed: {str(e)[:110]}")
        return None

    def algotik():
        if att is None:
            return None
        env = os.getenv(f"{asset.upper()}_SLUG")
        if "names" not in _NAMES_CACHE:
            _NAMES_CACHE["names"] = tgju_names()
        disc = discover_slugs(asset, _NAMES_CACHE["names"])
        for slug in list(dict.fromkeys(([env] if env else []) + STATIC_SLUGS[asset] + disc)):
            try:
                s = try_algotik(slug)
                if s is not None and len(s) >= MIN_ROWS:
                    print(f"{asset}: algotik_tse slug '{slug}' -> {len(s)} rows")
                    return s
            except Exception as e:  # noqa
                tried.append(f"algotik:{slug}")
                print(f"{asset}: algotik slug '{slug}' failed: {str(e)[:90]}")
        return None

    order = (direct, algotik) if asset == "TEPIX" else (algotik, direct)
    for fn in order:
        s = fn()
        if s is not None:
            return s
    print(f"{asset}: trying oxtapus...")
    s = try_oxtapus(OX_SYMBOLS.get(asset, []))
    if s is not None:
        return s
    if asset in NAVASAN_ITEM:
        try:
            s = try_navasan(NAVASAN_ITEM[asset])
            if s is not None and len(s) >= MIN_ROWS:
                print(f"{asset}: Navasan '{NAVASAN_ITEM[asset]}' -> {len(s)} rows")
                return s
        except Exception as e:  # noqa
            print(f"{asset}: navasan failed: {e}")
    raise RuntimeError(f"No data for {asset}. Tried: {tried}. Set TGJU_{asset.upper()}_SLUG to the slug in the "
                       f"tgju.org/profile/<slug> page URL.")


def load_market():
    px = pd.concat({a: get_series(a) for a in MARKET}, axis=1, join="inner").dropna()
    if len(px) < MIN_ROWS:
        raise RuntimeError(f"Aligned history too short: {len(px)} rows")
    print(f"Aligned history: {len(px)} rows, {px.index[0].date()} -> {px.index[-1].date()}")
    return px


# ============================================================
# A. REGRESSION LAYER
# ============================================================
def regression_layer(s):
    t = (s.index - s.index[0]).days.values.astype(float)
    return _reg(t, np.log(s.values))


def _reg(t, y):
    poly = np.poly1d(np.polyfit(t, y, 2))
    trend = poly(t)
    resid = y - trend
    sd = resid.std(ddof=1)
    z = resid / sd
    x0, x1 = resid[:-1], resid[1:]
    b = float(np.cov(x0, x1)[0, 1] / np.var(x0, ddof=1))
    b = min(max(b, 0.0), 0.9995)
    halflife = (-math.log(2) / math.log(b)) if 0 < b < 1 else float("nan")
    n_back = min(250, len(t) - 1)
    drift_row = (trend[-1] - trend[-1 - n_back]) / n_back
    return {"t": t, "y": y, "trend": trend, "resid": resid, "sd": sd, "z": z,
            "z_now": float(z[-1]), "b": b, "halflife": halflife,
            "pctile": float((resid < resid[-1]).mean() * 100),
            "drift_H": float(drift_row * H)}


def analog_stats(reg, tol=0.4):
    y, z = reg["y"], reg["z"]
    fwd = y[H:] - y[:-H]
    mask = np.abs(z[:-H] - reg["z_now"]) <= tol
    r = fwd[mask]
    if len(r) < 15:
        return {"n": int(len(r)), "mean": None, "p_up": None}
    return {"n": int(len(r)), "mean": float(r.mean()), "p_up": float((r > 0).mean())}


def expected_log_return(reg, ana, k=40, cap=0.35):
    pull = -(1 - reg["b"] ** H) * reg["resid"][-1]
    structural = reg["drift_H"] + pull
    if ana["mean"] is None:
        mu, w = structural, 0.0
    else:
        w = ana["n"] / (ana["n"] + k)
        mu = w * ana["mean"] + (1 - w) * structural
    return float(np.clip(mu, -cap, cap)), float(w), float(structural)


# ============================================================
# A2. MULTI-MODEL VALUATION  (5 return models + walk-forward calibration + relative value)
# ============================================================
MODELS = ["reg", "kalman", "hmm", "mom", "drift"]
MODEL_LABEL = {"reg": "Regression + Analog", "kalman": "Kalman Trend (SSM)", "hmm": "Regime-Switch HMM",
               "mom": "Vol-Scaled Momentum", "drift": "EWMA Drift"}


def _kf(y, q_l, r, q_s):
    """Local-linear-trend Kalman filter (scalar form). Returns (neg loglik, level, slope)."""
    l, s = y[0], 0.0
    p11, p12, p22 = 1.0, 0.0, 1e-4
    nll = 0.0
    for yt in y[1:]:
        lp, sp_ = l + s, s
        a11 = p11 + 2 * p12 + p22 + q_l
        a12 = p12 + p22
        a22 = p22 + q_s
        f = a11 + r
        v = yt - lp
        k1, k2 = a11 / f, a12 / f
        l, s = lp + k1 * v, sp_ + k2 * v
        p11, p12, p22 = a11 - a11 * a11 / f, a12 - a11 * a12 / f, a22 - a12 * a12 / f
        nll += 0.5 * (math.log(f) + v * v / f)
    return nll, l, s


def kalman_fit(y):
    v = float(np.var(np.diff(y)))
    x0 = np.log([0.9 * v, 0.05 * v, 1e-4 * v])
    f = lambda x: _kf(y, *np.exp(np.clip(x, -40, 5)))[0]
    res = sco.minimize(f, x0, method="Nelder-Mead", options={"maxiter": 160, "xatol": 1e-2, "fatol": 1e-3})
    return np.exp(np.clip(res.x, -40, 5))


def kalman_forecast(y, params):
    _, lvl, slope = _kf(y, *params)
    return float(np.clip(slope * H, -0.35, 0.35)), float(y[-1] - lvl)


def _forward(r, par):
    mu, sd, A, pi = par
    B = np.exp(-0.5 * ((r[:, None] - mu) / sd) ** 2) / (sd * math.sqrt(2 * math.pi)) + 1e-300
    T = len(r)
    al0, al1, cs = [0.0] * T, [0.0] * T, [0.0] * T
    a0, a1 = pi[0] * B[0, 0], pi[1] * B[0, 1]
    c = a0 + a1
    al0[0], al1[0], cs[0] = a0 / c, a1 / c, c
    A00, A01, A10, A11 = A[0, 0], A[0, 1], A[1, 0], A[1, 1]
    b0l, b1l = B[:, 0].tolist(), B[:, 1].tolist()
    for t in range(1, T):
        p0, p1 = al0[t - 1], al1[t - 1]
        a0 = (p0 * A00 + p1 * A10) * b0l[t]
        a1 = (p0 * A01 + p1 * A11) * b1l[t]
        c = a0 + a1
        al0[t], al1[t], cs[t] = a0 / c, a1 / c, c
    return B, np.column_stack([al0, al1]), np.array(cs)


def hmm_fit(r, par=None, iters=25):
    """2-state Gaussian regime-switching model, Baum-Welch EM (own implementation)."""
    s = float(r.std())
    if par is None:
        par = (np.array([r.mean(), r.mean()]), np.array([0.6 * s, 1.7 * s]),
               np.array([[0.97, 0.03], [0.06, 0.94]]), np.array([0.5, 0.5]))
    mu, sd, A, pi = par
    T = len(r)
    for _ in range(iters):
        B, alpha, c = _forward(r, (mu, sd, A, pi))
        beta = np.ones((T, 2))
        b0l, b1l = beta[:, 0].tolist(), beta[:, 1].tolist()
        Bl0, Bl1, cl = B[:, 0].tolist(), B[:, 1].tolist(), c.tolist()
        for t in range(T - 2, -1, -1):
            n0, n1 = Bl0[t + 1] * b0l[t + 1], Bl1[t + 1] * b1l[t + 1]
            b0l[t] = (A[0, 0] * n0 + A[0, 1] * n1) / cl[t + 1]
            b1l[t] = (A[1, 0] * n0 + A[1, 1] * n1) / cl[t + 1]
        beta = np.column_stack([b0l, b1l])
        gamma = alpha * beta
        gamma /= gamma.sum(1, keepdims=True)
        nb = (B[1:] * beta[1:]) / c[1:, None]
        xi = A * (alpha[:-1].T @ nb)
        A = xi / xi.sum(1, keepdims=True)
        pi = gamma[0]
        g = gamma.sum(0)
        mu = (gamma * r[:, None]).sum(0) / g
        sd = np.maximum(np.sqrt((gamma * (r[:, None] - mu) ** 2).sum(0) / g), 1e-6)
    return mu, sd, A, pi


def hmm_forecast(r, par):
    mu, sd, A, pi = par
    _, alpha, _ = _forward(r, par)
    p = alpha[-1].copy()
    stress = int(np.argmax(sd))
    acc, p_st_h = 0.0, 0.0
    for _ in range(H):
        p = p @ A
        acc += float(p @ mu)
        p_st_h += p[stress]
    return (float(np.clip(acc, -0.35, 0.35)), float(alpha[-1][stress]), float(p_st_h / H),
            float(sd[stress] / sd[1 - stress]))


def momentum_forecast(y, sig_d):
    sigs = []
    for L in (21, 63, 126, 252):
        if len(y) > L + 1:
            ret = y[-1] - y[-1 - L]
            sigs.append(math.tanh(ret / (sig_d * math.sqrt(L) + 1e-12)))
    return float(np.mean(sigs)) * sig_d * math.sqrt(H) if sigs else 0.0


def drift_forecast(r, hl=250):
    w = 0.5 ** (np.arange(len(r))[::-1] / hl)
    return float(np.clip((w * r).sum() / w.sum() * H, -0.35, 0.35))


def sigma_next(r, sig):
    return float(math.sqrt(0.94 * sig[-1] ** 2 + 0.06 * r[-1] ** 2))


def model_forecasts(t, y, kpar, hpar, hiters=8):
    """Raw 1-month log-return forecasts of every model using only data in (t, y)."""
    r = np.diff(y)
    sig = ewma_sigma(r)
    sd_d = sigma_next(r, sig)
    reg = _reg(t, y)
    ana = analog_stats(reg)
    out = {"reg": expected_log_return(reg, ana)[0]}
    out["kalman"], _ = kalman_forecast(y, kpar)
    hp = hmm_fit(r, hpar, iters=hiters)
    out["hmm"], p_now, p_h, ratio = hmm_forecast(r, hp)
    out["mom"] = momentum_forecast(y, sd_d)
    out["drift"] = drift_forecast(r)
    return out, sd_d * math.sqrt(H), hp


def calibrate_models(px):
    """Walk-forward (expanding) out-of-sample test of all models; pooled across assets and
    normalised by sigma_H.  Gives per-model shrink factor beta and a skill-based weight."""
    n = len(px)
    t0 = max(400, int(0.3 * n))
    pts = list(range(t0, n - H, H))
    if len(pts) < 8:
        print("calibration: history too short -> equal weights, beta=1")
        return {"beta": {m: 1.0 for m in MODELS}, "r2": {m: float("nan") for m in MODELS},
                "ic": {m: float("nan") for m in MODELS}, "w": {m: 1 / len(MODELS) for m in MODELS},
                "n_obs": 0, "ok": False}
    F = {m: [] for m in MODELS}
    Rn = []
    for a in MARKET:
        s = px[a]
        t = (s.index - s.index[0]).days.values.astype(float)
        y = np.log(s.values)
        kpar = kalman_fit(y[:t0 + 1])
        hpar = hmm_fit(np.diff(y[:t0 + 1]), None, iters=30)
        for k in pts:
            f, sigH, hpar = model_forecasts(t[:k + 1], y[:k + 1], kpar, hpar)
            real = y[k + H] - y[k]
            for m in MODELS:
                F[m].append(f[m] / sigH)
            Rn.append(real / sigH)
    Rn = np.array(Rn)
    beta, r2, ic = {}, {}, {}
    for m in MODELS:
        f = np.array(F[m])
        b = float(np.clip((f @ Rn) / max(f @ f, 1e-12), 0.0, 1.5))
        beta[m] = b
        r2[m] = float(1 - np.sum((Rn - b * f) ** 2) / np.sum(Rn ** 2))
        ic[m] = float(np.corrcoef(f, Rn)[0, 1]) if f.std() > 0 else 0.0
    skill = np.array([max(r2[m], 0.0) + 0.01 for m in MODELS])
    w = 0.5 / len(MODELS) + 0.5 * skill / skill.sum()
    wd = dict(zip(MODELS, (w / w.sum()).tolist()))
    print("calibration obs:", len(Rn), {m: f"b={beta[m]:.2f} R2={r2[m]:+.3f} IC={ic[m]:+.2f} w={wd[m]:.2f}" for m in MODELS})
    return {"beta": beta, "r2": r2, "ic": ic, "w": wd, "n_obs": len(Rn), "ok": True}


def multi_model_view(px, cal):
    """Final per-asset forecasts: calibrated, skill-weighted model consensus + dispersion + regime info."""
    out = {}
    for a in MARKET:
        s = px[a]
        t = (s.index - s.index[0]).days.values.astype(float)
        y = np.log(s.values)
        r = np.diff(y)
        kpar = kalman_fit(y)
        hpar = hmm_fit(r, None, iters=40)
        f, sigH, hpar = model_forecasts(t, y, kpar, hpar, hiters=1)
        _, p_now, p_h, vol_ratio = hmm_forecast(r, hpar)
        fc = {m: cal["beta"][m] * f[m] for m in MODELS}
        w = np.array([cal["w"][m] for m in MODELS])
        v = np.array([fc[m] for m in MODELS])
        mu = float(np.clip(w @ v, -0.35, 0.35))
        disp = float(math.sqrt(w @ (v - mu) ** 2))
        agree = float(w[np.sign(v) == np.sign(mu)].sum()) if mu != 0 else 0.5
        out[a] = {"raw": f, "cal": fc, "mu": mu, "disp": disp, "agree": agree, "sigma_H": sigH,
                  "mu_sd": float(math.sqrt(disp ** 2 + (0.2 * sigH) ** 2)),
                  "p_stress": p_now, "p_stress_h": p_h, "vol_ratio": vol_ratio}
        print(a, f"consensus mu={mu:+.2%} disp={disp:.2%} agree={agree:.0%} stressP={p_now:.0%}",
              {m: f"{fc[m]:+.1%}" for m in MODELS})
    return out


def relative_value(px):
    """Mean-reversion of asset/USD (real, dollar-terms) price: Z and expected relative pull over H."""
    out = {}
    for a in ("TEPIX", "Gold18"):
        s = px[a] / px["USD"]
        t = (s.index - s.index[0]).days.values.astype(float)
        reg = _reg(t, np.log(s.values))
        out[a] = {"z": reg["z_now"], "pull": float(-(1 - reg["b"] ** H) * reg["resid"][-1]),
                  "pctile": reg["pctile"]}
        print(f"{a}/USD z={reg['z_now']:+.2f} pull={out[a]['pull']:+.2%}")
    return out


# ============================================================
# C. SCENARIO ENGINE (FHS + block bootstrap, path-aware leverage)
# ============================================================
def ewma_sigma(r, lam=0.94):
    v = np.empty(len(r))
    v[0] = np.var(r[:30]) if len(r) > 30 else np.var(r)
    for i in range(1, len(r)):
        v[i] = lam * v[i - 1] + (1 - lam) * r[i - 1] ** 2
    return np.sqrt(v)


def leveraged_return(cum_log, L=LEVERAGE):
    """cum_log: (S,H) cumulative log-returns of the underlying.
    Equity per 1 unit of capital; position notional = L.  Liquidated when equity/notional <= MAINT_RATIO."""
    S, T = cum_log.shape
    ratio = np.exp(cum_log)
    steps = np.arange(1, T + 1) / T
    fin = (L - 1) * LEV_FINANCING_MONTHLY * steps[None, :]
    equity = 1 + L * (ratio - 1) - fin - LEV_FEE_NOTIONAL * L
    notional = L * ratio
    liq = equity / notional <= MAINT_RATIO
    hit = liq.any(axis=1)
    first = np.argmax(liq, axis=1)
    rows = np.arange(S)
    eq_liq = equity[rows, first] - LIQ_FEE_NOTIONAL * notional[rows, first]
    final = np.where(hit, np.maximum(eq_liq, 0.0) - 1.0, equity[:, -1] - 1.0)
    final = np.maximum(final, -1.0)
    return final, hit


def simulate(px, mu_log, mu_sd):
    rng = np.random.default_rng(SEED)
    R = np.log(px[MARKET]).diff().dropna().values
    sig = np.column_stack([ewma_sigma(R[:, j]) for j in range(3)])
    Z = R / np.where(sig > 0, sig, np.nan)
    Z = np.nan_to_num(Z - np.nanmean(Z, axis=0))
    sigma_now = np.sqrt(0.94 * sig[-1] ** 2 + 0.06 * R[-1] ** 2)

    n = len(Z)
    nb = int(math.ceil(H / BLOCK))
    starts = rng.integers(0, n - BLOCK, size=(N_SIMS, nb))
    idx = (starts[..., None] + np.arange(BLOCK)).reshape(N_SIMS, -1)[:, :H]
    mu_vec = np.array([mu_log[c] for c in MARKET])
    sd_vec = np.array([mu_sd[c] for c in MARKET])
    mu_paths = mu_vec + sd_vec * rng.standard_normal((N_SIMS, 3))   # parameter (model) uncertainty per path
    log_paths = mu_paths[:, None, :] / H + Z[idx] * sigma_now        # (S,H,3)
    cum = log_paths.cumsum(axis=1)
    spot = np.exp(cum[:, -1, :]) - 1                       # TEPIX, Gold18, USD

    fi = FI_MONTHLY + FI_VOL * rng.standard_normal(N_SIMS)
    lev_t, hit_t = leveraged_return(cum[:, :, 0])
    lev_g, hit_g = leveraged_return(cum[:, :, 1])
    out = np.column_stack([spot[:, 0], spot[:, 1], spot[:, 2], fi, lev_t, lev_g])
    return out, sigma_now, {"TEPIX_4x": float(hit_t.mean()), "Gold18_4x": float(hit_g.mean())}


# ============================================================
# D. ALLOCATION MODELS
# ============================================================
CAPS = np.array([MAX_W[a] for a in ASSETS])
BOUNDS = [(0, c) for c in CAPS]
CONS = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},
        {"type": "ineq", "fun": lambda w: LEV_GROUP_CAP - np.sum(w[LEV_IDX])})
nonlev = np.array([i for i in range(N) if i not in LEV_IDX])
W0 = np.zeros(N)
W0[nonlev] = 1.0 / len(nonlev)
W0 = np.minimum(W0, CAPS)
W0 = W0 / W0.sum()


def project(w):
    """Project onto: 0<=w<=caps, sum=1, sum(leveraged)<=LEV_GROUP_CAP."""
    w = np.clip(np.asarray(w, float), 0, CAPS)
    for _ in range(200):
        lev = w[LEV_IDX].sum()
        if lev > LEV_GROUP_CAP + 1e-12:
            w[LEV_IDX] *= LEV_GROUP_CAP / lev
        gap = 1 - w.sum()
        if abs(gap) < 1e-12:
            if w[LEV_IDX].sum() <= LEV_GROUP_CAP + 1e-9:
                break
            continue
        if gap > 0:
            room = (CAPS - w)
            if w[LEV_IDX].sum() >= LEV_GROUP_CAP - 1e-12:
                room[LEV_IDX] = 0
            else:
                room[LEV_IDX] = np.minimum(room[LEV_IDX], 1e9)
        else:
            room = w.copy()
        if room.sum() <= 1e-15:
            break
        w = np.clip(w + gap * room / room.sum(), 0, CAPS)
    w = np.clip(w, 0, CAPS)
    return w / w.sum()


def max_sharpe(mu, cov, rf):
    def f(w):
        v = math.sqrt(max(w @ cov @ w, 1e-14))
        return -(w @ mu - rf) / v
    r = sco.minimize(f, W0, method="SLSQP", bounds=BOUNDS, constraints=CONS, options={"maxiter": 300})
    return project(r.x if r.success else W0)


def min_var(cov):
    r = sco.minimize(lambda w: w @ cov @ w, W0, method="SLSQP", bounds=BOUNDS, constraints=CONS)
    return project(r.x if r.success else W0)


def resampled_msr(sims, rf, n_res=120, sub=600, seed=11):
    rng = np.random.default_rng(seed)
    acc = np.zeros(N)
    for _ in range(n_res):
        s = sims[rng.integers(0, len(sims), size=sub)]
        acc += max_sharpe(s.mean(0), np.cov(s.T) + 1e-9 * np.eye(N), rf)
    return project(acc / n_res)


def erc(cov):
    c = float(np.mean(np.diag(cov)))

    def f(w):
        return 0.5 * w @ cov @ w - (c / N) * np.sum(np.log(np.maximum(w, 1e-9)))
    r = sco.minimize(f, W0, method="SLSQP", bounds=[(1e-6, cp) for cp in CAPS],
                     constraints=CONS, options={"maxiter": 400})
    return project(r.x if r.success else W0)


def hrp(cov):
    sd = np.sqrt(np.diag(cov))
    corr = np.clip(cov / np.outer(sd, sd), -1, 1)
    dist = np.sqrt(np.clip((1 - corr) / 2, 0, 1))
    np.fill_diagonal(dist, 0)
    order = list(leaves_list(linkage(squareform(dist, checks=False), "single")))
    w = pd.Series(1.0, index=order)
    clusters = [order]
    while clusters:
        clusters = [c[i:j] for c in clusters if len(c) > 1
                    for i, j in ((0, len(c) // 2), (len(c) // 2, len(c)))]
        for k in range(0, len(clusters), 2):
            a, b = clusters[k], clusters[k + 1]

            def cvar(items):
                sub = cov[np.ix_(items, items)]
                ivp = 1 / np.diag(sub)
                ivp /= ivp.sum()
                return float(ivp @ sub @ ivp)
            va, vb = cvar(a), cvar(b)
            alpha = 1 - va / (va + vb)
            w[a] *= alpha
            w[b] *= 1 - alpha
    out = np.zeros(N)
    out[w.index.values] = w.values
    return project(out / out.sum())


def mean_cvar(sims, beta=0.95, lam=0.6, S=3000, seed=5):
    """max  mu'w - lam * CVaR_beta(w)   (Rockafellar-Uryasev LP, sparse)"""
    rng = np.random.default_rng(seed)
    r = sims[rng.integers(0, len(sims), size=S)]
    mu = r.mean(0)
    c = np.concatenate([-mu, [lam], np.full(S, lam / ((1 - beta) * S))])
    A_ub = sp.hstack([sp.csr_matrix(-r), sp.csr_matrix(-np.ones((S, 1))), -sp.identity(S, format="csr")],
                     format="csr")
    row_lev = np.zeros(N + 1 + S)
    row_lev[LEV_IDX] = 1.0
    A_ub = sp.vstack([A_ub, sp.csr_matrix(row_lev[None, :])], format="csr")
    b_ub = np.concatenate([np.zeros(S), [LEV_GROUP_CAP]])
    A_eq = sp.csr_matrix(np.concatenate([np.ones(N), [0], np.zeros(S)])[None, :])
    bounds = BOUNDS + [(None, None)] + [(0, None)] * S
    res = sco.linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1], bounds=bounds, method="highs")
    return project(res.x[:N] if res.success else W0)


def max_div(cov):
    sd = np.sqrt(np.diag(cov))
    f = lambda w: -(w @ sd) / math.sqrt(max(w @ cov @ w, 1e-14))
    r = sco.minimize(f, W0, method="SLSQP", bounds=BOUNDS, constraints=CONS, options={"maxiter": 300})
    return project(r.x if r.success else W0)


def kelly_half(sims, S=8000, seed=9):
    """Growth-optimal (max E[log(1+w'r)]) on simulated paths, then half-Kelly toward fixed income."""
    rng = np.random.default_rng(seed)
    R = sims[rng.integers(0, len(sims), size=S)]

    def f(w):
        x = np.maximum(1 + R @ w, 1e-6)
        return -np.mean(np.log(x))

    def g(w):
        x = np.maximum(1 + R @ w, 1e-6)
        return -(R / x[:, None]).mean(0)
    r = sco.minimize(f, W0, jac=g, method="SLSQP", bounds=BOUNDS, constraints=CONS, options={"maxiter": 300})
    wk = project(r.x if r.success else W0)
    cash = np.zeros(N)
    cash[IDX["FixedIncome"]] = 1.0
    return project(0.5 * wk + 0.5 * cash)


def black_litterman(sims, view_mu, conf, rel, w_prior, rf, tau=0.05, sr_prior=0.30):
    """Black-Litterman with a risk-parity prior.
    Views: absolute (scenario-engine means; confidence from model agreement) + relative value vs USD."""
    cov = np.cov(sims.T) + 1e-9 * np.eye(N)
    sd_p = math.sqrt(w_prior @ cov @ w_prior)
    delta = sr_prior / sd_p
    pi = rf + delta * cov @ w_prior
    P = np.eye(N)
    Q = np.array(view_mu, float)
    c = np.array([conf[a] for a in ASSETS], float)
    rows, qs, cs = [P], [Q], [c]
    for a in ("TEPIX", "Gold18"):
        row = np.zeros((1, N))
        row[0, IDX[a]], row[0, IDX["USD"]] = 1.0, -1.0
        rows.append(row)
        qs.append(np.array([pi[IDX[a]] - pi[IDX["USD"]] + 0.5 * rel[a]["pull"]]))
        cs.append(np.array([0.35]))
    P, Q, c = np.vstack(rows), np.concatenate(qs), np.concatenate(cs)
    tS = tau * cov
    omega = np.array([(1 - ci) / ci * (P[k] @ tS @ P[k]) for k, ci in enumerate(c)])
    tS_inv = np.linalg.inv(tS)
    A = tS_inv + P.T @ np.diag(1 / omega) @ P
    mu_bl = np.linalg.solve(A, tS_inv @ pi + P.T @ np.diag(1 / omega) @ Q)
    cov_bl = cov + np.linalg.inv(A)
    return max_sharpe(mu_bl, cov_bl, rf), mu_bl, pi


def portfolio_stats(w, sims):
    pr = sims @ w
    var95 = -np.percentile(pr, 5)
    tail = pr[pr <= -var95]
    cvar95 = -tail.mean() if len(tail) else var95
    return {"mean": float(pr.mean()), "vol": float(pr.std()), "var95": float(var95),
            "cvar95": float(cvar95), "p_loss": float((pr < 0).mean()),
            "p_beat_fi": float((pr > FI_MONTHLY).mean()),
            "q10": float(np.percentile(pr, 10)), "q50": float(np.percentile(pr, 50)),
            "q90": float(np.percentile(pr, 90)),
            "sharpe": float((pr.mean() - FI_MONTHLY) / pr.std()) if pr.std() > 0 else float("nan"),
            "returns": pr}


def frontier(mu, cov, n=40):
    lo = float(min_var(cov) @ mu)
    A_ub = np.zeros((1, N))
    A_ub[0, LEV_IDX] = 1.0
    top = sco.linprog(-mu, A_ub=A_ub, b_ub=[LEV_GROUP_CAP], A_eq=np.ones((1, N)), b_eq=[1], bounds=BOUNDS)
    hi = float(top.x @ mu) if top.success else float(mu.max())
    pts = []
    for tgt in np.linspace(lo, hi, n):
        cons = CONS + ({"type": "eq", "fun": lambda w, t=tgt: w @ mu - t},)
        r = sco.minimize(lambda w: w @ cov @ w, W0, method="SLSQP", bounds=BOUNDS, constraints=cons)
        if r.success:
            pts.append((math.sqrt(max(r.fun, 0)), tgt))
    return np.array(pts)


# ============================================================
# E. CHARTS
# ============================================================
def pct(x, d=1):
    return f"{x * 100:+.{d}f}%"


def chart_regression(px, regs, path):
    fig, axes = plt.subplots(3, 1, figsize=(11, 12))
    names = {"TEPIX": "TEPIX (Tehran Stock Index)", "Gold18": "Gold 18k (per gram)", "USD": "USD (free market)"}
    for ax, a in zip(axes, MARKET):
        reg = regs[a]
        idx = px.index
        price, trend = np.exp(reg["y"]), np.exp(reg["trend"])
        ax.plot(idx, price, color=COLORS[a], lw=1.6, label="Price")
        ax.plot(idx, trend, color="white", lw=1.4, ls="--", label="Log-trend (poly-2)")
        for k, al in [(1, 0.18), (2, 0.10)]:
            ax.fill_between(idx, trend * np.exp(-k * reg["sd"]), trend * np.exp(k * reg["sd"]),
                            color=COLORS[a], alpha=al, lw=0)
        ax.set_yscale("log")
        ax.set_title(f"{names[a]}   |   Z = {reg['z_now']:+.2f}σ   |   percentile {reg['pctile']:.0f}%",
                     fontsize=12, color=COLORS[a], loc="left")
        ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("SAINVEST_  |  Regression Valuation (bands = ±1σ / ±2σ)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_frontier(mu, cov, methods, front, path):
    rng = np.random.default_rng(3)
    ws = np.array([project(w) for w in rng.dirichlet(np.ones(N), size=1500)])
    rets, vols = ws @ mu, np.sqrt(np.einsum("ij,jk,ik->i", ws, cov, ws))
    sh = (rets - FI_MONTHLY) / vols
    fig, ax = plt.subplots(figsize=(11, 7.5))
    sc = ax.scatter(vols * 100, rets * 100, c=sh, cmap="viridis", s=10, alpha=0.55)
    fig.colorbar(sc, ax=ax, pad=0.01).set_label("Sharpe (vs fixed income)")
    if len(front):
        ax.plot(front[:, 0] * 100, front[:, 1] * 100, color="#F5C242", lw=2.6, label="Efficient frontier")
    sd = np.sqrt(np.diag(cov))
    for i, a in enumerate(ASSETS):
        ax.scatter(sd[i] * 100, mu[i] * 100, s=130, color=COLORS[a], edgecolor="white", zorder=5)
        ax.annotate(a, (sd[i] * 100, mu[i] * 100), xytext=(6, 6), textcoords="offset points", fontsize=9)
    mk = {"resampled_msr": "^", "black_litterman": "o", "mean_cvar": "s", "kelly_half": "h", "erc": "D",
          "hrp": "v", "max_div": "X", "min_var": "P", "final": "*"}
    for m, w in methods.items():
        ax.scatter(np.sqrt(w @ cov @ w) * 100, (w @ mu) * 100, marker=mk[m],
                   s=420 if m == "final" else 110, color="#EF4444" if m == "final" else "white",
                   edgecolor="black", zorder=6, label=METHOD_LABEL[m])
    ax.set_xlabel("1-month volatility (%)")
    ax.set_ylabel("1-month expected return (%)")
    ax.set_title("SAINVEST_  |  Efficient Frontier & Model Portfolios (1M horizon)", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_allocation(methods, fs, sims, liq, path):
    fig = plt.figure(figsize=(12, 10.5))
    gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25)
    w = methods["final"]

    ax = fig.add_subplot(gs[0, 0])
    keep = [(a, x) for a, x in zip(ASSETS, w) if x > 0.005]
    wedges, _t = ax.pie([x for _, x in keep],
                        labels=[f"{a}\n{x * 100:.1f}%" if x >= 0.06 else "" for a, x in keep],
                        colors=[COLORS[a] for a, _ in keep], startangle=90, counterclock=False,
                        wedgeprops=dict(width=0.42, edgecolor=BG, linewidth=2),
                        textprops=dict(color=FG, fontsize=9))
    ax.legend(wedges, [f"{a}  {x * 100:.1f}%" for a, x in keep], frameon=False, fontsize=8,
              loc="upper center", bbox_to_anchor=(0.5, 0.02), ncol=2)
    lev_w = w[LEV_IDX].sum()
    ax.text(0, 0, f"Eff. exposure\n{(w[:3] .sum() + LEVERAGE * lev_w) * 100:.0f}%", ha="center", va="center",
            fontsize=9, color=FG)
    ax.set_title("Recommended 1-Month Allocation", fontweight="bold")
    ax.grid(False)

    ax = fig.add_subplot(gs[0, 1])
    order = ["resampled_msr", "black_litterman", "mean_cvar", "kelly_half", "erc", "hrp", "max_div", "min_var", "final"]
    bottom = np.zeros(len(order))
    for i, a in enumerate(ASSETS):
        vals = np.array([methods[m][i] for m in order]) * 100
        ax.bar([METHOD_LABEL[m] for m in order], vals, bottom=bottom, color=COLORS[a], label=a, edgecolor=BG)
        bottom += vals
    ax.set_ylim(0, 100)
    ax.set_title("Weights by Model", fontweight="bold")
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))

    ax = fig.add_subplot(gs[1, 0])
    pr = fs["returns"] * 100
    ax.hist(pr, bins=70, color="#38B6FF", alpha=0.85)
    ax.axvline(fs["mean"] * 100, color="white", ls="--", lw=1.2, label=f"Mean {fs['mean'] * 100:+.1f}%")
    ax.axvline(-fs["var95"] * 100, color="#EF4444", lw=1.5, label=f"VaR95 {-fs['var95'] * 100:+.1f}%")
    ax.axvline(FI_MONTHLY * 100, color="#A78BFA", lw=1.2, label=f"Fixed income {FI_MONTHLY * 100:.0f}%")
    ax.set_title("Simulated 1M Return Distribution (final portfolio)", fontweight="bold")
    ax.set_xlabel("%")
    ax.legend(frameon=False, fontsize=8)

    ax = fig.add_subplot(gs[1, 1])
    bp = ax.boxplot([sims[:, i] * 100 for i in range(N)], patch_artist=True,
                    showfliers=False, whis=(5, 95))
    ax.set_xticks(range(1, N + 1))
    ax.set_xticklabels(ASSETS)
    for patch, a in zip(bp["boxes"], ASSETS):
        patch.set_facecolor(COLORS[a])
        patch.set_alpha(0.8)
    for el in ["whiskers", "caps", "medians"]:
        for ln in bp[el]:
            ln.set_color(FG)
    ax.axhline(0, color="white", lw=0.8)
    ax.set_title(f"1M Return Range per Asset (5–95%)  |  liq. prob 4x: "
                 f"TEPIX {liq['TEPIX_4x'] * 100:.1f}% / Gold {liq['Gold18_4x'] * 100:.1f}%",
                 fontweight="bold", fontsize=9)
    ax.tick_params(axis="x", rotation=30, labelsize=7)

    fig.suptitle("SAINVEST_  |  Optimal Portfolio – 1 Month", fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def chart_models(mv, cal, rel, path):
    fig = plt.figure(figsize=(12, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.75)
    # 1) heatmap of calibrated forecasts
    ax = fig.add_subplot(gs[0, 0])
    rows = MODELS + ["consensus"]
    M = np.array([[mv[a]["cal"][m] * 100 for a in MARKET] for m in MODELS] + [[mv[a]["mu"] * 100 for a in MARKET]])
    lim = max(3.0, np.abs(M).max())
    im = ax.imshow(M, cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(3)); ax.set_xticklabels(MARKET)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels([MODEL_LABEL.get(m, "CONSENSUS") for m in rows], fontsize=9)
    for i in range(M.shape[0]):
        for j in range(3):
            ax.text(j, i, f"{M[i, j]:+.1f}%", ha="center", va="center", color="black", fontsize=10,
                    fontweight="bold" if i == len(rows) - 1 else "normal")
    ax.axhline(len(MODELS) - 0.5, color=FG, lw=1.5)
    ax.grid(False)
    ax.set_title("Calibrated 1M Expected Return by Model", fontweight="bold")
    # 2) OOS skill & weights
    ax = fig.add_subplot(gs[0, 1])
    r2 = [cal["r2"][m] * 100 if cal["ok"] else 0 for m in MODELS]
    bars = ax.barh([MODEL_LABEL[m] for m in MODELS], r2, color="#38B6FF", alpha=0.9)
    ax.axvline(0, color="white", lw=0.8)
    for b, m in zip(bars, MODELS):
        ax.text(max(b.get_width(), 0) + 0.1, b.get_y() + b.get_height() / 2,
                f"w={cal['w'][m] * 100:.0f}%  b={cal['beta'][m]:.2f}", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Out-of-sample R² (%)  — walk-forward")
    ax.set_title(f"Model Skill & Weight (n={cal['n_obs']} OOS forecasts)", fontweight="bold")
    # 3) regime stress
    ax = fig.add_subplot(gs[1, 0])
    x = np.arange(3)
    ax.bar(x - 0.18, [mv[a]["p_stress"] * 100 for a in MARKET], 0.36, color="#EF4444", label="Now")
    ax.bar(x + 0.18, [mv[a]["p_stress_h"] * 100 for a in MARKET], 0.36, color="#F59E0B", label="Avg next month")
    for i, a in enumerate(MARKET):
        ax.text(i, max(mv[a]["p_stress"], mv[a]["p_stress_h"]) * 100 + 2, f"vol ×{mv[a]['vol_ratio']:.1f}",
                ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(MARKET); ax.set_ylim(0, 115)
    ax.set_ylabel("%"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("High-Volatility Regime Probability (HMM)", fontweight="bold")
    # 4) relative value + agreement
    ax = fig.add_subplot(gs[1, 1])
    labs = ["TEPIX / USD", "Gold18 / USD"]
    hi_txt = max(abs(rel["TEPIX"]["z"]), abs(rel["Gold18"]["z"]), 1.5) + 0.5
    zs = [rel["TEPIX"]["z"], rel["Gold18"]["z"]]
    cols = ["#EF4444" if z > 1 else "#34D399" if z < -1 else "#9CA3AF" for z in zs]
    ax.bar(labs, zs, color=cols, width=0.45)
    ax.axhline(0, color="white", lw=0.8)
    for i, a in enumerate(("TEPIX", "Gold18")):
        ax.text(i, hi_txt, f"Z={zs[i]:+.2f}\npull {rel[a]['pull'] * 100:+.1f}%",
                ha="center", va="top", fontsize=9)
    lo, hi = min(zs + [-1.5]) - 0.7, max(zs + [1.5]) + 0.7
    ax.set_ylim(lo, hi)
    ax.set_title("Relative Value in Dollar Terms (Z of log ratio)\n"
                 "Agreement: " + "  |  ".join(f"{a} {mv[a]['agree'] * 100:.0f}%" for a in MARKET),
                 fontweight="bold", fontsize=10)
    fig.suptitle("SAINVEST_  |  Multi-Model Valuation", fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# TELEGRAM
# ============================================================
def tg_photo(path, caption):
    if DRY_RUN:
        print(f"[DRY_RUN] photo {path}: {caption[:80]!r}")
        return
    with open(path, "rb") as f:
        r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
                          data={"chat_id": CHAT_ID, "caption": caption[:1000], "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


def tg_text(text):
    if DRY_RUN:
        print("[DRY_RUN] text sent")
        return
    r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                      data={"chat_id": CHAT_ID, "text": text[:4000], "parse_mode": "HTML",
                            "disable_web_page_preview": True}, timeout=30)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


def z_label(z):
    if z >= 2: return "🔴🔴 خیلی گران"
    if z >= 1: return "🔴 گران"
    if z >= 0.5: return "🟠 کمی گران"
    if z > -0.5: return "⚪ نزدیک روند"
    if z > -1: return "🟢 کمی ارزان"
    if z > -2: return "🟢🟢 ارزان"
    return "🟢🟢🟢 خیلی ارزان"


# ============================================================
# MAIN
# ============================================================
def main():
    px = load_market()
    regs, anas = {}, {}
    for a in MARKET:
        regs[a] = regression_layer(px[a])
        anas[a] = analog_stats(regs[a])
        print(a, f"z={regs[a]['z_now']:+.2f}", anas[a])

    cal = calibrate_models(px)
    mv = multi_model_view(px, cal)
    rel = relative_value(px)
    mu_log = {a: mv[a]["mu"] for a in MARKET}
    mu_sd = {a: mv[a]["mu_sd"] for a in MARKET}

    sims, sigma_now, liq = simulate(px, mu_log, mu_sd)
    mu = sims.mean(0)
    cov = np.cov(sims.T) + 1e-9 * np.eye(N)

    w_erc = erc(cov)
    conf = {}
    for a in ASSETS:
        base = a.replace("_4x", "")
        conf[a] = 0.9 if a == "FixedIncome" else float(np.clip(0.15 + 0.65 * mv[base]["agree"], 0.2, 0.8))
    w_bl, mu_bl, pi_prior = black_litterman(sims, mu, conf, rel, w_erc, FI_MONTHLY)

    methods = {
        "resampled_msr": resampled_msr(sims, FI_MONTHLY),
        "black_litterman": w_bl,
        "mean_cvar": mean_cvar(sims),
        "kelly_half": kelly_half(sims),
        "erc": w_erc,
        "hrp": hrp(cov),
        "max_div": max_div(cov),
        "min_var": min_var(cov),
    }
    final = project(sum(ENSEMBLE[m] * methods[m] for m in ENSEMBLE))
    methods["final"] = final
    fs = portfolio_stats(final, sims)
    front = frontier(mu, cov)

    chart_regression(px, regs, "pf_regression.png")
    chart_models(mv, cal, rel, "pf_models.png")
    chart_frontier(mu, cov, methods, front, "pf_frontier.png")
    chart_allocation(methods, fs, sims, liq, "pf_allocation.png")

    now = datetime.now(TEHRAN).strftime("%Y-%m-%d")
    lev_w = float(final[LEV_IDX].sum())
    eff_exp = float(final[:3].sum() + LEVERAGE * lev_w)
    alloc_lines = "\n".join(f"▪️ {ASSETS_FA[a]}: <b>{x * 100:.0f}٪</b>"
                            for a, x in sorted(zip(ASSETS, final), key=lambda t: -t[1]) if x >= 0.005)

    tg_photo("pf_allocation.png",
             f"💼 <b>پرتفوی پیشنهادی یک‌ماهه</b> | {now}\n\n{alloc_lines}\n\n"
             f"بازده مورد انتظار: <b>{pct(fs['mean'])}</b> | VaR 95٪: {pct(-fs['var95'])}")
    tg_photo("pf_models.png",
             "🧠 <b>ارزش‌سنجی چندمدلی</b>\nمیانگین وزنی ۵ مدل؛ وزن هر مدل بر پایه عملکرد خارج‌از‌نمونه (Walk-Forward)")
    tg_photo("pf_regression.png",
             "📐 <b>ارزش‌گذاری رگرسیونی</b>\nفاصله قیمت از خط روند بلندمدت (باندهای ±۱ و ±۲ سیگما)")
    tg_photo("pf_frontier.png",
             "🎯 <b>مرز کارا و مدل‌های چینش</b>\n⭐ نقطه قرمز = ترکیب نهایی مدل‌ها")

    rows = []
    for a in MARKET:
        r, an, m = regs[a], anas[a], mv[a]
        pu = f"{an['p_up'] * 100:.0f}٪ (n={an['n']})" if an["p_up"] is not None else "نمونه کم"
        rows.append(f"<b>{ASSETS_FA[a]}</b>: {z_label(r['z_now'])} | Z={r['z_now']:+.2f}\n"
                    f"   اجماع مدل‌ها: {pct(m['mu'])} | هم‌جهتی مدل‌ها: {m['agree'] * 100:.0f}٪ | "
                    f"احتمال رژیم پرنوسان: {m['p_stress'] * 100:.0f}٪\n"
                    f"   بازده مورد انتظار سناریوها: {pct(sims[:, IDX[a]].mean())} | احتمال رشد در موارد مشابه: {pu}")
    cal_line = ("، ".join(f"{MODEL_LABEL[m].split(' (')[0]} {cal['w'][m] * 100:.0f}٪" for m in MODELS)
                if cal["ok"] else "وزن برابر (تاریخچه کوتاه)")
    rel_lines = "\n".join(
        f"• {ASSETS_FA[a]} به دلار: Z={rel[a]['z']:+.2f} (صدک {rel[a]['pctile']:.0f}) | بازگشت به میانگین {pct(rel[a]['pull'])}"
        for a in ("TEPIX", "Gold18"))
    txt = (
        f"📊 <b>جزئیات تحلیل | {now}</b>\n\n" + "\n".join(rows) + "\n\n"
        f"🔹 درآمد ثابت: {pct(FI_MONTHLY)} ماهانه (فرض ورودی)\n\n"
        f"🧠 <b>ارزش نسبی (به قیمت دلاری)</b>\n{rel_lines}\n"
        f"وزن مدل‌ها (بر اساس دقت خارج‌از‌نمونه): {cal_line}\n\n"
        f"⚡ <b>موقعیت‌های اهرمی ×{LEVERAGE:.0f}</b> (هزینه تأمین مالی {pct(LEV_FINANCING_MONTHLY)}/ماه روی بخش قرضی)\n"
        f"• شاخص کل ×۴: بازده مورد انتظار {pct(mu[IDX['TEPIX_4x']])} | احتمال لیکویید شدن در ۱ ماه: "
        f"{liq['TEPIX_4x'] * 100:.1f}٪\n"
        f"• طلا ×۴: بازده مورد انتظار {pct(mu[IDX['Gold18_4x']])} | احتمال لیکویید شدن در ۱ ماه: "
        f"{liq['Gold18_4x'] * 100:.1f}٪\n"
        f"• سقف مجموع وزن اهرمی: {LEV_GROUP_CAP * 100:.0f}٪ | وزن اهرمی پیشنهادی: {lev_w * 100:.0f}٪ "
        f"(مواجهه مؤثر پرتفوی ≈ {eff_exp * 100:.0f}٪ از سرمایه)\n\n"
        f"<b>ریسک و احتمالات پرتفوی نهایی (۱ ماه):</b>\n"
        f"• میانگین: {pct(fs['mean'])} | میانه: {pct(fs['q50'])}\n"
        f"• بازه ۱۰–۹۰٪: {pct(fs['q10'])} تا {pct(fs['q90'])}\n"
        f"• احتمال زیان: {fs['p_loss'] * 100:.0f}٪ | احتمال بهتر از درآمد ثابت: {fs['p_beat_fi'] * 100:.0f}٪\n"
        f"• VaR 95٪: {pct(-fs['var95'])} | CVaR 95٪: {pct(-fs['cvar95'])}\n"
        f"• نسبت شارپ ماهانه: {fs['sharpe']:.2f}\n\n"
        f"<b>مدل‌های ارزش‌سنجی:</b> رگرسیون+آنالوگ، فیلتر کالمن (روند حالت‌فضا)، رژیم‌سوئیچینگ HMM، مومنتوم نرمال‌شده با نوسان، "
        f"رانش EWMA؛ ترکیب با کالیبراسیون Walk-Forward و عدم‌قطعیت پارامتر در شبیه‌سازی.\n"
        f"<b>مدل‌های چینش:</b> Resampled Max-Sharpe، Black-Litterman (پرایور ریسک‌پریتی)، Mean-CVaR، نیم‌کلی، "
        f"Risk Parity، HRP، حداکثر تنوع، حداقل واریانس؛ وزن نهایی ترکیب وزنی این مدل‌هاست. "
        f"شبیه‌سازی مسیرمحور: FHS + Block Bootstrap ({N_SIMS:,} مسیر).\n\n"
        f"⚠️ بازده درآمد ثابت و پارامترهای اهرم (کارمزد، هزینه تأمین مالی، حد لیکویید) فرض ورودی است، نه داده بازار. "
        f"این گزارش تحلیل آماری است و توصیه سرمایه‌گذاری نیست."
    )
    print(txt)
    tg_text(txt)
    print("Done.")


if __name__ == "__main__":
    main()
