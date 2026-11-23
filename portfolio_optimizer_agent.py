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
  B. Expected 1M return: blend of mean-reversion/trend drift and analog-day forward return
     (shrunk by n/(n+k)).
  C. Scenario engine: Filtered Historical Simulation (EWMA vol) + joint block bootstrap
     (keeps cross-asset correlation & vol clustering); PATHS are kept so leveraged positions
     are simulated day by day (financing cost, fees, margin-call liquidation).
  D. Allocation models (long-only, per-asset caps + a cap on total leveraged weight):
        Resampled Efficient Frontier (Michaud) max-Sharpe, Mean-CVaR (Rockafellar-Uryasev LP),
        Equal Risk Contribution, Hierarchical Risk Parity, Minimum Variance
     -> ensemble blend -> final 1-month weights.
  E. Telegram: 3 images + short Persian summary (no channel handle, by standing rule).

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

ENSEMBLE = {"resampled_msr": 0.30, "mean_cvar": 0.25, "erc": 0.15, "hrp": 0.15, "min_var": 0.15}
METHOD_LABEL = {"resampled_msr": "Resampled MSR", "mean_cvar": "Mean-CVaR", "erc": "Risk Parity",
                "hrp": "HRP", "min_var": "Min Variance", "final": "FINAL"}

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
    y = np.log(s.values)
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


def simulate(px, mu_log):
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
    log_paths = mu_vec / H + Z[idx] * sigma_now            # (S,H,3)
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
    mk = {"resampled_msr": "^", "mean_cvar": "s", "erc": "D", "hrp": "v", "min_var": "P", "final": "*"}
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
    order = ["resampled_msr", "mean_cvar", "erc", "hrp", "min_var", "final"]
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
    regs, anas, mu_log = {}, {}, {}
    for a in MARKET:
        regs[a] = regression_layer(px[a])
        anas[a] = analog_stats(regs[a])
        mu_log[a], _, _ = expected_log_return(regs[a], anas[a])
        print(a, f"z={regs[a]['z_now']:+.2f}", anas[a], f"mu1m={mu_log[a]:+.3%}")

    sims, sigma_now, liq = simulate(px, mu_log)
    mu = sims.mean(0)
    cov = np.cov(sims.T) + 1e-9 * np.eye(N)

    methods = {
        "resampled_msr": resampled_msr(sims, FI_MONTHLY),
        "mean_cvar": mean_cvar(sims),
        "erc": erc(cov),
        "hrp": hrp(cov),
        "min_var": min_var(cov),
    }
    final = project(sum(ENSEMBLE[m] * methods[m] for m in ENSEMBLE))
    methods["final"] = final
    fs = portfolio_stats(final, sims)
    front = frontier(mu, cov)

    chart_regression(px, regs, "pf_regression.png")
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
    tg_photo("pf_regression.png",
             "📐 <b>ارزش‌گذاری رگرسیونی</b>\nفاصله قیمت از خط روند بلندمدت (باندهای ±۱ و ±۲ سیگما)")
    tg_photo("pf_frontier.png",
             "🎯 <b>مرز کارا و مدل‌های چینش</b>\n⭐ نقطه قرمز = ترکیب نهایی مدل‌ها")

    rows = []
    for a in MARKET:
        r, an = regs[a], anas[a]
        pu = f"{an['p_up'] * 100:.0f}٪ (n={an['n']})" if an["p_up"] is not None else "نمونه کم"
        rows.append(f"<b>{ASSETS_FA[a]}</b>: {z_label(r['z_now'])} | Z={r['z_now']:+.2f}\n"
                    f"   بازده مورد انتظار ۱ماه: {pct(sims[:, IDX[a]].mean())} | "
                    f"احتمال رشد در موارد مشابه: {pu}")
    txt = (
        f"📊 <b>جزئیات تحلیل | {now}</b>\n\n" + "\n".join(rows) + "\n\n"
        f"🔹 درآمد ثابت: {pct(FI_MONTHLY)} ماهانه (فرض ورودی)\n\n"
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
        f"<b>روش‌ها:</b> مرز کارای بازنمونه‌گیری‌شده، Mean-CVaR، پریتی ریسک، HRP و حداقل واریانس؛ "
        f"وزن نهایی ترکیب وزنی این مدل‌هاست. شبیه‌سازی مسیرمحور: Filtered Historical Simulation + Block Bootstrap "
        f"({N_SIMS:,} مسیر).\n\n"
        f"⚠️ بازده درآمد ثابت و پارامترهای اهرم (کارمزد، هزینه تأمین مالی، حد لیکویید) فرض ورودی است، نه داده بازار. "
        f"این گزارش تحلیل آماری است و توصیه سرمایه‌گذاری نیست."
    )
    print(txt)
    tg_text(txt)
    print("Done.")


if __name__ == "__main__":
    main()
