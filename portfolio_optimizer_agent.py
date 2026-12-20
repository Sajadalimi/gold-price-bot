"""
SA Invest | Regression-Driven Probabilistic Portfolio Optimizer (1-month horizon)  -- v2
=======================================================================================
File: portfolio_optimizer_agent.py   (workflow: .github/workflows/portfolio_optimizer.yml)

v2.5: (1) regime-dependent model weights: strong trend -> trend models (Kalman, HMM, momentum, drift) up, valuation
      models (exp-trend+analog, 200d-MA) down (valuation acts as a filter, not a driver);  (2) IC-gated forecast scale k
      (IC<=0 -> k=0.1);  (3) low-skill assets fall back to their LONG-RUN DRIFT (ANCHOR_SHRINK x EWMA drift, hl=500)
      instead of zero:  mu = k*consensus + (1-k)*anchor.
v2.4: per-asset risk-contribution cap REMOVED (risk share is only displayed; risk_cap() kept but unused).
v2.3: calendar-based back-test (30-day rebalances, FI accrues per calendar day, data gaps handled), back-test windows
      BT_WINDOWS (6 and 12 months), forecast diagnostics image (IC / hit-rate / bias per model & asset), per-asset
      forecast scale k (shrinks models that did not forecast an asset well), risk-contribution cap RC_CAP (default 45%).

v2.2: (a) WALK-FORWARD BACKTEST of the whole recommendation engine on the last BT_MONTHS (default 6) months, monthly
      rebalance, transaction cost + no-trade band, vs FI-only / equal-weight / buy&hold  -> pf_backtest.png
      (b) models imported from the other SA Invest agents: GJR-GARCH(1,1) + EWMA volatility ensemble
      (volatility_forecast_agent), global-gold (XAUUSD) multi-MA + analog model feeding Gold18 (daily_allocation_agent),
      Pring 6-stage intermarket-cycle overlay for gold & oil (pring_cycle_agent), risk-ratio grid search
      (Sharpe/Sortino/tail-shortfall; daily_allocation_agent) as a 13th allocation model.
      Env: BT_MONTHS, BT_COST (0.003 per traded notional), BT_BAND (0.05), BT_SIMS (3000).

v2.1: FIXED-INCOME FUNDS (asset 'FI') added as the 5th portfolio asset: risk-free, FI_MONTHLY (default 3%/month,
env FI_MONTHLY) with a tiny NAV noise (FI_VOL).  Weight 0..100% like every other asset.  Risk-parity style models
(ERC, HRP, Max-Diversification) are solved on the risky assets only (otherwise a near-zero-vol asset absorbs
everything); all other models see FI directly.  Black-Litterman gets a high-confidence view FI = FI_MONTHLY.

What changed in v2
------------------
 1) NO weight limits: every asset can take 0..100% (long-only, fully invested).
    Assets (3): TEPIX, Gold 18k, USD.  Fixed-income fund and leveraged positions were removed.
    Data window: from 1400/01/01 (2021-03-21) to today.  FI_MONTHLY stays only as the monthly benchmark / risk-free hurdle.
 2) Exponential-growth aware valuation (inflation / liquidity growth):
        exp   : ln P = a + b t         (constant exponential growth, full history)
        bic   : ln P = poly(t), degree 1..3 chosen by BIC   (growth rate may change over time)
        roll  : ln P = a + b t on the last ROLL_TREND rows  (adapts to the current inflation regime)
    Composite Z = mean of the three.  The analog (similar-Z) backtest now counts *independent
    episodes* (n_eff) instead of raw overlapping days.
 3) Distance from the 200-day moving average = new valuation yardstick (distance %, Z of the
    distance, percentile, 60-day rolling Z) AND a 6th return model ("ma200": mean-reversion of the
    log-distance, AR(1)); it is calibrated walk-forward like the other 5 models.
 3b) Extra valuation tools (from the other agents): rolling OUT-OF-SAMPLE fair value (USD vs Kara fund,
    Gold & TEPIX vs USD, no look-ahead) + ADF/OU half-life, Swing (adaptive RSI), Robust state, Jalali
    seasonality.  Composite cheap/expensive score = trend Z 30% + 200d-MA Z 25% + fair-value Z 35% + Swing 10%.
    Kara is used ONLY as a valuation driver for USD (not a portfolio asset).  Env: KARA_SYMBOLS.
 3c) OIL (Brent) added as the 4th asset.  Oil is analysed ONLY from the start of the 2026 Iran-US war
    (WAR_START, default 2026-02-28): same trend / 200d-MA / out-of-sample fair value (vs gold) / Swing / Robust
    analyses on the post-war window, plus the Virtual-Barrels engine (momentum, carry from the futures curve,
    value, conditional blending, reaction function) which enters oil's return consensus with weight VB_WEIGHT.
    Oil's portfolio return is in Toman terms (Brent USD x USD/Toman, OIL_IN_TOMAN=1).  Needs: yfinance.
 4) More allocation models (ensemble of 12): Resampled MSR, Black-Litterman, Mean-CVaR, Half-Kelly,
    ERC, HRP, Max-Diversification, Min-Variance  +  Mean-Variance-Skew (downside-risk), Sortino-max,
    Omega-max, Valuation-tilt (cheapness score).  Blend weights are fixed in ENSEMBLE.
 5) Telegram = IMAGES ONLY (no extra text):
        1. pf_portfolio.png  - ONLY the recommended portfolio + expected return
        2. pf_valuation.png  - trends (3 exponential specs) + 200-day-MA distance
        3. pf_models.png     - multi-model forecasts, skill, regime, relative value
        4. pf_frontier.png   - efficient frontier + weights by model
    Every image carries the SA Invest logo + name (put your logo at assets/sainvest_logo.png or set
    LOGO_PATH; otherwise a vector logo mark is drawn).

Data sources (first with enough history wins): TGJU direct / algotik_tse / oxtapus / Navasan.
Offline test:  python portfolio_optimizer_agent.py --demo     (synthetic data, no Telegram)

NOTE: FI_MONTHLY is a USER ASSUMPTION, not market data.
"""

import os
import re
import sys
import math
import itertools
import traceback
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
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter, LogLocator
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
try:
    import yfinance as yf
except Exception:  # noqa
    yf = None

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================
DEMO = "--demo" in sys.argv
DRY_RUN = bool(os.getenv("DRY_RUN")) or DEMO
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
MA_WIN = 200                 # distance-from-moving-average window
ROLL_TREND = int(os.getenv("ROLL_TREND_ROWS", "750"))   # rolling exponential-trend window (~3y)
K_EFF = 6.0                  # shrink: weight of analog mean = n_eff / (n_eff + K_EFF)

BT_MONTHS = int(os.getenv("BT_MONTHS", "6"))        # back-test length (months; 1 month = H rows)
BT_COST = float(os.getenv("BT_COST", "0.003"))      # cost per unit of traded notional (spread + fees)
BT_BAND = float(os.getenv("BT_BAND", "0.05"))       # no-trade band: skip rebalance if max |dw| < band
BT_SIMS = int(os.getenv("BT_SIMS", "3000"))         # scenario paths per back-test rebalance
BT_WINDOWS = [BT_MONTHS] + [k for k in sorted({int(x) for x in os.getenv("BT_WINDOWS", "6,12").split(",") if x.strip()}) if k != BT_MONTHS]
ANCHOR_SHRINK = float(os.getenv("ANCHOR_SHRINK", "0.5"))   # fraction of the long-run drift used as the fallback return
TREND_MODELS = ("kalman", "hmm", "mom", "drift")
VALUE_MODELS = ("reg", "ma200")
RC_CAP = float(os.getenv("RC_CAP", "0.45"))          # max share of portfolio RISK any single risky asset may carry
DATA_ASOF = {"d": None}                              # last market-data date, stamped on every image
OIL_CACHE = {}                                      # full (pre-war included) oil frame, used only by the back-test
XAU_WEIGHT = 0.20                                   # weight of the global-gold view in Gold18 consensus
PRING_WEIGHT = 0.40                                 # weight of the Pring-stage view in gold / oil consensus

BRAND = "SA Invest"
LOGO_PATH = os.getenv("LOGO_PATH", "assets/sainvest_logo.png")

FI_MONTHLY = float(os.getenv("FI_MONTHLY", "0.03"))   # fixed-income funds: risk-free monthly return (user assumption)
FI_VOL = float(os.getenv("FI_VOL", "0.0015"))          # tiny monthly NAV noise (keeps the covariance matrix invertible)
DATA_START = pd.Timestamp("2021-03-21")   # 1400/01/01 Jalali

MARKET = ["TEPIX", "Gold18", "USD"]          # Iranian-market assets (data from 1400)
ASSETS = MARKET + ["Oil"]                   # Oil = Brent, analysed only since the start of the 2026 war
ASSET_EN = {"TEPIX": "TEPIX (Stock Index)", "Gold18": "Gold 18k (gram)", "USD": "USD (Free Market)",
            "Oil": "Oil (Brent, Toman terms)", "FI": "Fixed-Income Funds"}
COLORS = {"TEPIX": "#38B6FF", "Gold18": "#F5C242", "USD": "#34D399", "Oil": "#F472B6", "FI": "#A78BFA"}
ALLOC = ASSETS + ["FI"]                     # allocation universe (risky assets + fixed-income funds)
N = len(ALLOC)
NR = len(ASSETS)                            # number of risky assets
IDX = {a: i for i, a in enumerate(ALLOC)}
# NO per-asset caps (long-only, fully invested)
CAPS = np.ones(N)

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
              "Gold18": os.getenv("OX_GOLD18_SYMBOLS", "عیار").split(","),
              "USD": []}
NAVASAN_ITEM = {"Gold18": "18ayar", "USD": "usd_sell"}
TGJU_DIRECT = {"TEPIX": ["bourse", "tse_index", "tepix", "tedpix", "tse"],
               "Gold18": ["geram18"],
               "USD": ["price_dollar_rl"]}
TGJU_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                              "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
                "Accept": "application/json, text/plain, */*", "Accept-Language": "fa-IR,fa;q=0.9,en;q=0.8",
                "Referer": "https://www.tgju.org/"}

ENSEMBLE = {"resampled_msr": 0.14, "black_litterman": 0.14, "mean_cvar": 0.14, "kelly_half": 0.08,
            "sortino": 0.10, "omega": 0.08, "mv_skew": 0.08, "val_tilt": 0.06,
            "erc": 0.06, "hrp": 0.04, "max_div": 0.04, "min_var": 0.04, "grid_score": 0.06}
METHOD_LABEL = {"resampled_msr": "Resampled MSR", "black_litterman": "Black-Litterman", "mean_cvar": "Mean-CVaR",
                "kelly_half": "Half-Kelly", "sortino": "Max Sortino", "omega": "Max Omega",
                "mv_skew": "Mean-Var-Skew", "val_tilt": "Valuation Tilt", "erc": "Risk Parity", "hrp": "HRP",
                "max_div": "Max Diversif.", "min_var": "Min Variance", "grid_score": "Risk-Ratio Grid", "final": "FINAL"}

_s = sum(ENSEMBLE.values())
ENSEMBLE = {k: v / _s for k, v in ENSEMBLE.items()}

BG, PANEL, FG, GRID, MUTED = "#0B1220", "#111A2E", "#E5E7EB", "#1F2A44", "#8A93A6"
ACCENT, GOLD, GREEN, RED, AMBER = "#38B6FF", "#F5C242", "#34D399", "#EF4444", "#F59E0B"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "axes.edgecolor": GRID, "axes.labelcolor": FG, "text.color": FG,
                     "xtick.color": FG, "ytick.color": FG, "axes.grid": True,
                     "grid.color": GRID, "grid.alpha": 0.6, "font.size": 10,
                     "font.family": "DejaVu Sans", "axes.unicode_minus": False})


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
    best = []          # every usable series found; the FRESHEST one wins if none is fresh enough

    def _fresh(x):
        return (datetime.now(TEHRAN).date() - x.index[-1].date()).days <= 4

    def direct():
        env = os.getenv(f"TGJU_{asset.upper()}_SLUG") or os.getenv(f"{asset.upper()}_SLUG")
        for slug in list(dict.fromkeys(([env] if env else []) + TGJU_DIRECT[asset])):
            try:
                s = try_tgju_direct(slug)
                if s is not None and len(s) >= MIN_ROWS:
                    print(f"{asset}: tgju.org direct slug '{slug}' -> {len(s)} rows, last {s.index[-1].date()}")
                    best.append(s)
                    if _fresh(s):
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
                    print(f"{asset}: algotik_tse slug '{slug}' -> {len(s)} rows, last {s.index[-1].date()}")
                    best.append(s)
                    if _fresh(s):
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
        best.append(s)
        if _fresh(s):
            return s
    if asset in NAVASAN_ITEM:
        try:
            s = try_navasan(NAVASAN_ITEM[asset])
            if s is not None and len(s) >= MIN_ROWS:
                print(f"{asset}: Navasan '{NAVASAN_ITEM[asset]}' -> {len(s)} rows, last {s.index[-1].date()}")
                best.append(s)
                if _fresh(s):
                    return s
        except Exception as e:  # noqa
            print(f"{asset}: navasan failed: {e}")
    if best:
        s = max(best, key=lambda x: x.index[-1])
        print(f"{asset}: no fresh source; using the freshest found (last {s.index[-1].date()})")
        return s
    raise RuntimeError(f"No data for {asset}. Tried: {tried}. Set TGJU_{asset.upper()}_SLUG to the slug in the "
                       f"tgju.org/profile/<slug> page URL.")


def load_market():
    raw = {a: get_series(a) for a in MARKET}
    for a, x in raw.items():
        print(f"  last row {a}: {x.index[-1].date()}")
    px = pd.concat(raw, axis=1, join="inner").dropna()
    px = px[px.index >= DATA_START]          # only data from 1400/01/01 onward
    if len(px) < MIN_ROWS:
        raise RuntimeError(f"Aligned history too short: {len(px)} rows")
    print(f"Aligned history: {len(px)} rows, {px.index[0].date()} -> {px.index[-1].date()}")
    return px


def demo_market(n=2300, seed=3):
    """Synthetic exponential-growth data (offline test of the whole pipeline)."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    common = rng.normal(0, 0.006, n)

    def path(mu, vol, start, beta):
        return start * np.exp(np.cumsum(mu + beta * common + rng.normal(0, vol, n)))
    return pd.DataFrame({"TEPIX": path(0.0009, 0.011, 1e5, 0.6), "Gold18": path(0.0010, 0.007, 1e6, 0.5),
                         "USD": path(0.0008, 0.005, 2e5, 0.5)}, index=idx)


# ============================================================
# A. VALUATION LAYER  (exponential-growth aware trends + 200-day MA distance)
# ============================================================
TREND_KINDS = ("exp", "bic", "roll")
TREND_LABEL = {"exp": "Exponential (full history)", "bic": "Log-poly (BIC degree)",
               "roll": f"Exponential ({ROLL_TREND}d rolling)"}


def _fit_kind(t, y, kind, roll=None):
    """Trend of ln(price) vs time.  exp: linear in log (constant exponential growth); bic: polynomial degree
    1..3 chosen by BIC (growth rate may drift); roll: linear in log on the last ROLL_TREND rows."""
    n = len(t)
    s0 = max(0, n - (roll or ROLL_TREND)) if kind == "roll" else 0
    tt, yy = t[s0:], y[s0:]
    tn = (tt - tt.mean()) / (tt.std() + 1e-12)
    if kind in ("exp", "roll"):
        deg, coef = 1, np.polyfit(tn, yy, 1)
    else:
        best = None
        for d in (1, 2, 3):
            c = np.polyfit(tn, yy, d)
            rss = float(np.sum((yy - np.polyval(c, tn)) ** 2))
            bic = len(yy) * math.log(rss / len(yy) + 1e-300) + (d + 1) * math.log(len(yy))
            if best is None or bic < best[0]:
                best = (bic, d, c)
        _, deg, coef = best
    trend = np.polyval(coef, tn)
    resid = yy - trend
    sd = float(resid.std(ddof=1))
    z = resid / sd
    x0, x1 = resid[:-1], resid[1:]
    b = float(np.cov(x0, x1)[0, 1] / np.var(x0, ddof=1))
    b = min(max(b, 0.0), 0.9995)
    halflife = (-math.log(2) / math.log(b)) if 0 < b < 1 else float("nan")
    n_back = min(250, len(tt) - 1)
    drift_row = (trend[-1] - trend[-1 - n_back]) / n_back
    return {"kind": kind, "deg": deg, "s0": s0, "t": tt, "y": yy, "trend": trend, "resid": resid, "sd": sd,
            "z": z, "z_now": float(z[-1]), "b": b, "halflife": halflife,
            "pctile": float((resid < resid[-1]).mean() * 100), "drift_H": float(drift_row * H)}


def regression_suite(t, y, roll=None):
    ks = {k: _fit_kind(t, y, k, roll) for k in TREND_KINDS}
    return {"k": ks, "z": float(np.mean([r["z_now"] for r in ks.values()])),
            "pctile": float(np.mean([r["pctile"] for r in ks.values()])),
            "pull": float(np.mean([-(1 - r["b"] ** H) * r["resid"][-1] for r in ks.values()]))}


def analog_stats(reg, tol=0.4):
    """Past times with similar Z -> forward 1M log-return.  n_eff = number of INDEPENDENT episodes."""
    y, z = reg["y"], reg["z"]
    fwd = y[H:] - y[:-H]
    pos = np.where(np.abs(z[:-H] - reg["z_now"]) <= tol)[0]
    if len(pos) < 15:
        return {"n": int(len(pos)), "n_eff": 0, "mean": None, "p_up": None}
    r = fwd[pos]
    n_eff = int(1 + (np.diff(pos) > H).sum())
    return {"n": int(len(pos)), "n_eff": n_eff, "mean": float(r.mean()), "p_up": float((r > 0).mean())}


def expected_log_return(reg, ana, cap=0.35):
    pull = -(1 - reg["b"] ** H) * reg["resid"][-1]
    structural = reg["drift_H"] + pull
    if ana["mean"] is None or ana["n_eff"] < 3:
        mu, w = structural, 0.0
    else:
        w = ana["n_eff"] / (ana["n_eff"] + K_EFF)
        mu = w * ana["mean"] + (1 - w) * structural
    return float(np.clip(mu, -cap, cap)), float(w), float(structural)


def ma_distance(y, minp=MA_WIN):
    """log-distance of price from its 200-day simple moving average (NaN until `minp` rows are available)."""
    p = pd.Series(np.exp(y - y.max()))
    return (np.log(p) - np.log(p.rolling(MA_WIN, min_periods=minp).mean())).values


def ma_forecast(y, minp=MA_WIN, min_len=150):
    """Mean-reversion of the log-distance from the 200d MA (AR(1) around its own mean)."""
    d = ma_distance(y, minp)
    d = d[~np.isnan(d)]
    if len(d) < min_len:
        return 0.0
    m = d.mean()
    x0, x1 = d[:-1] - m, d[1:] - m
    b = float(np.clip(np.cov(x0, x1)[0, 1] / np.var(x0, ddof=1), 0.0, 0.9995))
    return float(np.clip(-(1 - b ** H) * (d[-1] - m), -0.35, 0.35))


def valuation_metrics(s, minp=MA_WIN):
    """Distance from the 200d MA (%, Z, percentile) + 60d rolling Z of the log price."""
    sma = s.rolling(MA_WIN, min_periods=minp).mean()
    d = np.log(s / sma).dropna()
    lp = np.log(s)
    rz = (lp.iloc[-1] - lp.rolling(60).mean().iloc[-1]) / lp.rolling(60).std().iloc[-1]
    return {"sma": sma, "d": d, "dist": float((math.exp(d.iloc[-1]) - 1) * 100),
            "z": float((d.iloc[-1] - d.mean()) / d.std()),
            "pctile": float((d <= d.iloc[-1]).mean() * 100), "rz": float(rz),
            "mu_d": float(d.mean()), "sd_d": float(d.std())}


def zone_en(z):
    if z >= 2: return "VERY EXPENSIVE", RED
    if z >= 1: return "EXPENSIVE", AMBER
    if z > -1: return "FAIR", MUTED
    if z > -2: return "CHEAP", GREEN
    return "VERY CHEAP", GREEN


# ============================================================
# A2. MULTI-MODEL FORECASTS (6 return models + walk-forward calibration + relative value)
# ============================================================
MODELS = ["reg", "kalman", "hmm", "mom", "drift", "ma200"]
MODEL_LABEL = {"reg": "Exp-Trend + Analog", "kalman": "Kalman Trend (SSM)", "hmm": "Regime-Switch HMM",
               "mom": "Vol-Scaled Momentum", "drift": "EWMA Drift", "ma200": "200d-MA Reversion"}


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


def model_forecasts(t, y, kpar, hpar, hiters=8, short=False):
    """Raw 1-month log-return forecasts of every model using only data in (t, y)."""
    r = np.diff(y)
    sig = ewma_sigma(r)
    sd_d = sigma_next(r, sig)
    regs = [_fit_kind(t, y, k, OIL_ROLL_ROWS if short else None) for k in TREND_KINDS]
    out = {"reg": float(np.clip(np.mean([expected_log_return(g, analog_stats(g))[0] for g in regs]), -0.35, 0.35))}
    out["kalman"], _ = kalman_forecast(y, kpar)
    hp = hmm_fit(r, hpar, iters=hiters)
    out["hmm"], p_now, p_h, ratio = hmm_forecast(r, hp)
    out["mom"] = momentum_forecast(y, sd_d)
    out["drift"] = drift_forecast(r)
    out["ma200"] = ma_forecast(y, OIL_MA_MINP, 100) if short else ma_forecast(y)
    return out, sd_d * math.sqrt(H), hp


def calib_diag(recs, beta, wd):
    """Out-of-sample diagnostics of the (calibrated) forecasts per asset and per model + per-asset forecast scale k."""
    out = {"assets": {}, "asset_k": {}}

    def ic(x, y):
        return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")
    for a in MARKET:
        rr = [r for r in recs if r["a"] == a]
        if len(rr) < 12:
            continue
        real = np.array([r["real"] for r in rr])
        fm = {m: np.array([beta[m] * r["f"][m] for r in rr]) for m in MODELS}
        cons = sum(wd[m] * fm[m] for m in MODELS)
        slope = float(cons @ real / max(cons @ cons, 1e-12))
        n = len(rr)
        k_slope = (n * max(slope, 0.0) + 10 * 1.0) / (n + 10)           # shrunk calibration slope (never > 1)
        k_ic = float(np.clip(ic(cons, real) / 0.15, 0.0, 1.0)) if ic(cons, real) == ic(cons, real) else 0.0
        k = float(np.clip(min(k_slope, 0.1 + 0.9 * k_ic), 0.1, 1.0))      # IC<=0 -> 0.1 ; IC>=0.15 -> slope-limited
        out["assets"][a] = {"n": n, "cons": cons, "real": real, "ic": ic(cons, real),
                            "hit": float((np.sign(cons) == np.sign(real)).mean()),
                            "bias": float(cons.mean() - real.mean()), "rmse": float(np.sqrt(np.mean((cons - real) ** 2))),
                            "slope": slope, "k": k,
                            "model_ic": {m: ic(fm[m], real) for m in MODELS},
                            "model_bias": {m: float(fm[m].mean() - real.mean()) for m in MODELS}}
        out["asset_k"][a] = k
    return out


def calibrate_models(px, step=None):
    """Walk-forward (expanding) out-of-sample test of all models; pooled across assets and
    normalised by sigma_H.  Gives per-model shrink factor beta and a skill-based weight."""
    n = len(px)
    t0 = max(400, int(0.3 * n))
    pts = list(range(t0, n - H, step or H))
    if len(pts) < 8:
        print("calibration: history too short -> equal weights, beta=1")
        return {"beta": {m: 1.0 for m in MODELS}, "r2": {m: float("nan") for m in MODELS},
                "ic": {m: float("nan") for m in MODELS}, "w": {m: 1 / len(MODELS) for m in MODELS},
                "n_obs": 0, "ok": False, "diag": None, "asset_k": {}}
    F = {m: [] for m in MODELS}
    Rn = []
    recs = []
    for a in MARKET:
        s = px[a]
        t = (s.index - s.index[0]).days.values.astype(float)
        y = np.log(s.values)
        kpar = kalman_fit(y[:t0 + 1])
        hpar = hmm_fit(np.diff(y[:t0 + 1]), None, iters=30)
        for k in pts:
            f, sigH, hpar = model_forecasts(t[:k + 1], y[:k + 1], kpar, hpar)
            real = y[k + H] - y[k]
            recs.append({"a": a, "d": s.index[k], "f": {m: f[m] for m in MODELS}, "real": real})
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
    _diag = calib_diag(recs, beta, wd)
    print("calibration obs:", len(Rn), {m: f"b={beta[m]:.2f} R2={r2[m]:+.3f} IC={ic[m]:+.2f} w={wd[m]:.2f}" for m in MODELS})
    return {"beta": beta, "r2": r2, "ic": ic, "w": wd, "n_obs": len(Rn), "ok": True, "diag": _diag, "asset_k": _diag["asset_k"]}


def multi_model_view(series, cal, vb=None, ext=None):
    """Final per-asset forecasts: calibrated, skill-weighted model consensus + dispersion + regime info.
    Oil (short post-war sample) reuses the betas / skill weights calibrated on the Iranian assets and adds the
    Virtual-Barrels view with weight VB_WEIGHT."""
    out = {}
    for a in ASSETS:
        short = a == "Oil"
        s = series[a]
        t = (s.index - s.index[0]).days.values.astype(float)
        y = np.log(s.values)
        r = np.diff(y)
        kpar = kalman_fit(y)
        hpar = hmm_fit(r, None, iters=40)
        f, sigH, hpar = model_forecasts(t, y, kpar, hpar, hiters=1, short=short)
        _, p_now, p_h, vol_ratio = hmm_forecast(r, hpar)
        fc = {m: cal["beta"][m] * f[m] for m in MODELS}
        w = np.array([cal["w"][m] for m in MODELS])
        v = np.array([fc[m] for m in MODELS])
        L_ = min(126, len(y) - 1)
        tstat = (y[-1] - y[-1 - L_]) / (sigH / math.sqrt(H) * math.sqrt(L_) + 1e-12)
        g = float(np.clip(abs(tstat) - 1.0, -1.0, 1.0))                  # >0: strong trend regime, <0: range regime
        mult = np.array([1 + 0.5 * g if m in TREND_MODELS else 1 - 0.5 * g if m in VALUE_MODELS else 1.0 for m in MODELS])
        w = w * mult
        w = w / w.sum()
        if short and vb is not None:
            mu_vb = float(np.clip(vb["signal"] * 0.5 * sigH, -0.35, 0.35))     # half a sigma per unit of VB signal
            fc["vb"] = mu_vb
            f["vb"] = mu_vb
            w = np.append(w * (1 - VB_WEIGHT), VB_WEIGHT)
            v = np.append(v, mu_vb)
        k_a = cal.get("asset_k", {}).get(a, 1.0)
        anchor = float(ANCHOR_SHRINK * drift_forecast(r, hl=500)) if not short else 0.0
        mu = float(np.clip(k_a * (w @ v) + (1 - k_a) * anchor, -0.35, 0.35))
        disp = float(math.sqrt(w @ (v - mu) ** 2))
        agree = float(w[np.sign(v) == np.sign(mu)].sum()) if mu != 0 else 0.5
        print(f"  {a}: trend t-stat {tstat:+.2f} -> regime g={g:+.2f} | k={k_a:.2f} anchor={anchor:+.2%}")
        out[a] = {"raw": f, "cal": fc, "mu": mu, "disp": disp, "agree": agree, "sigma_H": sigH,
                  "mu_sd": float(math.sqrt(disp ** 2 + (0.2 * sigH) ** 2)),
                  "p_stress": p_now, "p_stress_h": p_h, "vol_ratio": vol_ratio}
        print(a, f"consensus mu={mu:+.2%} disp={disp:.2%} agree={agree:.0%} stressP={p_now:.0%}",
              {m: f"{x:+.1%}" for m, x in fc.items()})
    if ext:
        xv, pr = ext.get("xau"), ext.get("pring")
        if xv is not None:      # global gold (USD) view + USD consensus -> Gold18 in Toman terms
            _blend_extra(out["Gold18"], "xau", float(np.clip(xv["mu"] + out["USD"]["mu"], -0.35, 0.35)), XAU_WEIGHT)
        if pr is not None:      # stage-conditional excess return (shrunk) on top of the baseline consensus
            for a, k in (("Gold18", "gold"), ("Oil", "oil")):
                adj = pr["adj"].get(k)
                if adj is not None:
                    _blend_extra(out[a], "pring", out[a]["mu"] + adj, PRING_WEIGHT)
        for a in ("Gold18", "Oil"):
            print(a, f"after external views: mu={out[a]['mu']:+.2%} disp={out[a]['disp']:.2%}")
    return out


def _blend_extra(o, key, v, w):
    o["cal"][key] = v
    o["raw"][key] = v
    mu = float(np.clip((1 - w) * o["mu"] + w * v, -0.35, 0.35))
    o["disp"] = float(math.sqrt(o["disp"] ** 2 + w * (v - mu) ** 2))
    o["mu"] = mu
    o["mu_sd"] = float(math.sqrt(o["disp"] ** 2 + (0.2 * o["sigma_H"]) ** 2))


def relative_value(px):
    """Mean-reversion of asset/USD (dollar-terms) price using the 3 exponential trend specs."""
    out = {}
    for a in ("TEPIX", "Gold18"):
        s = px[a] / px["USD"]
        t = (s.index - s.index[0]).days.values.astype(float)
        su = regression_suite(t, np.log(s.values))
        out[a] = {"z": su["z"], "pull": su["pull"], "pctile": su["pctile"]}
        print(f"{a}/USD z={su['z']:+.2f} pull={su['pull']:+.2%}")
    return out


# ============================================================
# A4. OIL (Brent) - analysed ONLY from the start of the 2026 Iran-US war.
#     Virtual Barrels engine (momentum, carry, value, conditional blending, reaction function)
# ============================================================
WAR_START = pd.Timestamp(os.getenv("WAR_START", "2026-02-28"))     # first US-Israeli strikes on Iran
OIL_TICKER = os.getenv("OIL_TICKER", "BZ=F")                      # Brent front-month
OIL_CURVE_ROOTS = [r.strip() for r in os.getenv("OIL_CURVE_ROOTS", "BZ,CL").split(",") if r.strip()]
OIL_IN_TOMAN = os.getenv("OIL_IN_TOMAN", "1") == "1"              # portfolio return of oil = oil(USD) x USD/Toman
VB_WEIGHT = 0.30                                                   # weight of the Virtual-Barrels view in oil's consensus
OIL_ROLL_ROWS = 90                                                 # rolling exponential-trend window for the short oil sample
OIL_MA_MINP = 60
VB_TARGET_VOL, VB_MAX_LEV, VB_DEADBAND = 0.15, 1.5, 0.15
VB_HIGH_VOL_PCT, VB_HIGH_VOL_HAIRCUT = 0.90, 0.75
VB_MOM_LOOKBACKS = (21, 63, 126, 252)
MONTH_CODES = "FGHJKMNQUVXZ"


def _yf_close(df):
    if df is None or len(df) == 0:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if "Close" not in df.columns:
        return None
    s = df["Close"].dropna()
    if s.empty:
        return None
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    return s[~s.index.duplicated(keep="last")]


def yf_dl(ticker, period="2y"):
    if yf is None:
        return None
    try:
        return _yf_close(yf.download(ticker, period=period, interval="1d", auto_adjust=True, progress=False))
    except Exception as e:  # noqa
        print(f"[WARN] yfinance {ticker}: {e}")
        return None


def _oil_from_tgju(slugs):
    """Fallback source (no yfinance needed): tgju.org indicator history (USD)."""
    for slug in slugs:
        try:
            x = try_tgju_direct(slug)
            if x is not None and len(x) > 60:
                print(f"  oil data fallback: tgju '{slug}' -> {len(x)} rows")
                return x
        except Exception as e:  # noqa
            print(f"  tgju '{slug}' failed: {str(e)[:90]}")
    return None


def load_oil():
    """Brent (+gold, WTI, OVX, DXY), cut at WAR_START.  Sources: yfinance first, then tgju.org (Brent / gold ounce).
    Returns (df, curve contracts)."""
    tick = {"oil": OIL_TICKER, "gold": "GC=F", "wti": "CL=F", "ovx": "^OVX", "dxy": "DX-Y.NYB"}
    ser = {}
    if yf is None:
        print("[WARN] yfinance is not installed -> using tgju.org fallbacks (add `pip install yfinance` to the workflow)")
    for k, tk in tick.items():
        s_ = yf_dl(tk)
        if s_ is not None:
            ser[k] = s_
            print(f"  oil data {k}: {tk} ({len(s_)} rows)")
    if "oil" not in ser:
        env = os.getenv("OIL_TGJU_SLUG")
        x = _oil_from_tgju(([env] if env else []) + ["oil_brent", "brent", "oil_brent_fut"])
        if x is not None:
            ser["oil"] = x
    if "gold" not in ser:
        env = os.getenv("GOLD_OUNCE_TGJU_SLUG")
        x = _oil_from_tgju(([env] if env else []) + ["ons", "xauusd"])
        if x is not None:
            ser["gold"] = x
    if "oil" not in ser:
        raise RuntimeError("Brent data unavailable from yfinance and tgju.org. Install yfinance, or set OIL_TGJU_SLUG "
                           "to the slug in the tgju.org/profile/<slug> URL of Brent.")
    df = pd.DataFrame(ser).sort_index().ffill(limit=5)
    OIL_CACHE["full"] = df[df["oil"].notna()].copy()
    df = df[df["oil"].notna() & (df.index >= WAR_START)]
    df["oil"] = df["oil"].where(df["oil"] > 5).ffill()
    if len(df) < 80:
        raise RuntimeError(f"Oil history since {WAR_START.date()} too short: {len(df)} rows")
    print(f"Oil window: {len(df)} rows, {df.index[0].date()} -> {df.index[-1].date()}")
    contracts = []
    try:
        contracts = fetch_curve(df.index[-1]) if yf is not None else []
        print("  curve contracts:", [c["sym"] for c in contracts])
    except Exception as e:  # noqa
        print("[WARN] curve fetch failed:", e)
    return df, contracts


def fetch_curve(last_date, n=7):
    """Walk forward through monthly NYMEX contracts; the first contract with a fresh last bar is M1."""
    for root in OIL_CURVE_ROOTS:
        contracts = []
        y, m = last_date.year, last_date.month
        for i in range(0, n + 4):
            mm = m + i
            yy = y + (mm - 1) // 12
            mm = (mm - 1) % 12 + 1
            sym = f"{root}{MONTH_CODES[mm - 1]}{str(yy)[-2:]}.NYM"
            s = yf_dl(sym, period="1y")
            if s is None or (last_date - s.index[-1]).days > 4:
                continue
            contracts.append({"sym": sym, "year": yy, "month": mm, "px": s, "last": float(s.iloc[-1])})
            if len(contracts) == n:
                break
        if len(contracts) >= 2:
            return contracts
    return []


def demo_oil(seed=9):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(WAR_START - pd.Timedelta(days=400), pd.Timestamp.today().normalize())
    oil = 78 * np.exp(np.cumsum(rng.normal(0.0016, 0.022, len(idx))))
    gold = 5000 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, len(idx))))
    df = pd.DataFrame({"oil": oil, "gold": gold, "ovx": 55 + rng.normal(0, 4, len(idx))}, index=idx)
    OIL_CACHE["full"] = df.copy()
    df = df[df.index >= WAR_START + pd.Timedelta(days=2)]
    contracts = [{"sym": f"DEMO{i}", "year": 2027, "month": i + 1, "px": df["oil"] * (1 - 0.012 * i),
                  "last": float(df["oil"].iloc[-1] * (1 - 0.012 * i))} for i in range(6)]
    return df, contracts


def vb_realized_vol(px):
    r = np.log(px).diff()
    v20 = r.ewm(span=20, min_periods=15).std() * math.sqrt(252)
    v60 = r.ewm(span=60, min_periods=40).std() * math.sqrt(252)
    return np.maximum(v20, v60), v20, v60


def vb_momentum_series(px):
    """Average of tanh(vol-normalised return t-stat) across look-backs (only those available in the window)."""
    r = np.log(px).diff()
    vol_d = r.ewm(span=60, min_periods=40).std()
    parts = []
    for h in VB_MOM_LOOKBACKS:
        t = np.log(px / px.shift(h)) / (vol_d * math.sqrt(h))
        parts.append(np.tanh(t / 2.0))
    return pd.concat(parts, axis=1).mean(axis=1)


def _vb_z(series, minp=60):
    mu = series.expanding(min_periods=minp).mean()
    sd = series.expanding(min_periods=minp).std()
    return (series - mu) / sd


def vb_value_series(df):
    """Value pillar measured inside the post-war window: log-price Z and oil/gold ratio Z."""
    z_price = _vb_z(np.log(df["oil"]))
    comps = [-np.tanh(z_price / 2.0)]
    z_gold = None
    if "gold" in df.columns and df["gold"].notna().sum() > 80:
        z_gold = _vb_z(np.log(df["oil"] / df["gold"]))
        comps.append(-np.tanh(z_gold / 2.0))
    return pd.concat(comps, axis=1).mean(axis=1), z_price, z_gold


def _isnan(x):
    return x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x)


def vb_blend(mom, carry, cmom, value):
    """NON-linear conditional blending (no naive sum, so one event is not double counted)."""
    notes = []
    v = 0.0 if _isnan(value) else float(value)
    mom = 0.0 if _isnan(mom) else float(mom)
    if _isnan(carry):
        block = mom
    else:
        carry = float(carry)
        if mom * carry > 0:
            block = 0.5 * (mom + carry)
            notes.append("momentum & carry agree -> averaged (not added)")
        else:
            block = 0.25 * (mom + carry)
            notes.append("momentum vs carry conflict -> conviction halved")
        if not _isnan(cmom) and cmom * np.sign(block) > 0:
            block += 0.2 * float(cmom)
            notes.append("carry momentum (curve steepening) reinforces")
    if abs(v) > 0.6 and v * np.sign(block) < 0 and block != 0:
        block = 0.5 * block + 0.3 * v
        notes.append("extreme value against trend -> signal halved")
    else:
        block += 0.15 * v
    return float(np.clip(block, -1, 1)), notes


def vb_vol_percentile(vol):
    return vol.expanding(min_periods=60).apply(lambda x: (x <= x[-1]).mean(), raw=True)


def vb_reaction(sig, vol, vol_pct):
    """Reaction function: vol targeting, dead-band, high-vol haircut, leverage cap."""
    pos = float(sig) * VB_TARGET_VOL / float(vol)
    if abs(sig) < VB_DEADBAND:
        pos = 0.0
    if vol_pct >= VB_HIGH_VOL_PCT:
        pos *= VB_HIGH_VOL_HAIRCUT
    return float(np.clip(pos, -VB_MAX_LEV, VB_MAX_LEV))


def vb_curve_state(contracts):
    if len(contracts) < 2:
        return None
    c = contracts
    slope_1m = c[0]["last"] / c[1]["last"] - 1                    # > 0 backwardation
    slope_ann = slope_1m * 12
    hist = pd.concat([c[0]["px"], c[1]["px"]], axis=1, join="inner").dropna()
    cmom, delta = None, None
    if len(hist) > 25:
        sh = hist.iloc[:, 0] / hist.iloc[:, 1] - 1
        delta = float(sh.iloc[-1] - sh.iloc[-21])
        cmom = float(np.clip(delta / 0.015, -1, 1))
    return {"slope_1m": float(slope_1m), "slope_ann": float(slope_ann),
            "carry_sig": float(np.clip(slope_ann / 0.15, -1, 1)), "cmom": cmom, "delta20": delta}


def vb_compute(df, contracts):
    """Virtual-Barrels state of oil today (window = post-war data only)."""
    px = df["oil"]
    mom_s = vb_momentum_series(px)
    val_s, z_price, z_gold = vb_value_series(df)
    vol, v20, v60 = vb_realized_vol(px)
    vp = vb_vol_percentile(vol)
    mom = float(mom_s.dropna().iloc[-1]) if mom_s.notna().any() else 0.0
    value = float(val_s.dropna().iloc[-1]) if val_s.notna().any() else 0.0
    cs = vb_curve_state(contracts) if contracts else None
    carry = cs["carry_sig"] if cs else float("nan")
    cmom = cs["cmom"] if cs and cs["cmom"] is not None else float("nan")
    signal, notes = vb_blend(mom, carry, cmom, value)
    vol_now = float(vol.dropna().iloc[-1])
    vp_now = float(vp.dropna().iloc[-1]) if vp.notna().any() else 0.5
    position = vb_reaction(signal, vol_now, vp_now)
    out = {"price": float(px.iloc[-1]), "date": px.index[-1].date(), "mom": mom, "carry": cs, "value": value,
           "z_price": float(z_price.dropna().iloc[-1]) if z_price.notna().any() else None,
           "z_gold": float(z_gold.dropna().iloc[-1]) if z_gold is not None and z_gold.notna().any() else None,
           "signal": signal, "notes": notes, "vol": vol_now, "vol_pct": vp_now, "position": position,
           "raw_position": float(signal * VB_TARGET_VOL / vol_now),
           "mom_detail": {h: float(px.iloc[-1] / px.iloc[-1 - h] - 1) for h in VB_MOM_LOOKBACKS if len(px) > h + 1},
           "n_rows": len(px), "start": px.index[0].date()}
    for k, n in (("d1", 1), ("w1", 5), ("m1", 21)):
        out[k] = float(px.iloc[-1] / px.iloc[-1 - n] - 1) if len(px) > n else float("nan")
    if "ovx" in df.columns and df["ovx"].notna().sum() > 20:
        out["ovx"] = float(df["ovx"].dropna().iloc[-1])
    if "wti" in df.columns and df["wti"].notna().sum() > 20:
        out["bw"] = float(df["oil"].iloc[-1] - df["wti"].dropna().iloc[-1])
    return out


# ============================================================
# A3. EXTRA VALUATION TOOLS (ported from the other agents)
#     rolling out-of-sample fair value (+ADF/OU), Swing(RSI), Robust state machine, Jalali seasonality
# ============================================================
KARA_SYMBOLS = os.getenv("KARA_SYMBOLS", "کارا").split(",")      # Kara = fixed-income fund (valuation driver only)
ROLL_WINDOW = 480            # rolling regression window (~2 trading years)
MIN_HIST_FOR_THRESH = 120


def _parse_dates(values):
    """Gregorian or Jalali ('YYYY/MM/DD', int YYYYMMDD, date) -> DatetimeIndex."""
    out = []
    for v in values:
        try:
            if hasattr(v, "year") and hasattr(v, "month"):
                y, m, d = v.year, v.month, v.day
            else:
                txt = str(v).strip().replace("/", "-")[:10]
                if txt.isdigit() and len(txt) == 8:
                    y, m, d = int(txt[:4]), int(txt[4:6]), int(txt[6:8])
                else:
                    y, m, d = (int(p) for p in txt.split("-")[:3])
            if y < 1700:
                import jdatetime
                g = jdatetime.date(y, m, d).togregorian()
                out.append(pd.Timestamp(g.year, g.month, g.day))
            else:
                out.append(pd.Timestamp(y, m, d))
        except Exception:  # noqa
            out.append(pd.NaT)
    return pd.DatetimeIndex(out)


def fetch_kara():
    """Kara (fixed-income fund) close prices via oxtapus (tsetmc).  Used ONLY as a valuation driver for USD."""
    if ox is None:
        print("Kara: oxtapus not installed -> USD fair value vs Kara skipped")
        return None
    ns = getattr(ox, "tsetmc", None)
    fn = ns.daily_prices if ns is not None and hasattr(ns, "daily_prices") else getattr(ox, "daily_prices", None)
    if fn is None:
        print("Kara: oxtapus has no daily_prices -> skipped")
        return None
    for sym in [s.strip() for s in KARA_SYMBOLS if s.strip()]:
        for st in ("1400/01/01", "2021-03-21"):
            for kw in ({"progress": False}, {}):
                try:
                    res = fn([sym], start=st, **kw)
                    if hasattr(res, "data") and not hasattr(res, "to_dict"):
                        res = res.data
                    df = pd.DataFrame(res.to_dict(as_series=False))
                    cols = {str(c).lower(): c for c in df.columns}
                    ccol = next((cols[k] for k in ("close_price", "final_price", "last_price", "close") if k in cols), None)
                    dcol = next((cols[k] for k in ("trading_date", "date", "j_date", "jalali_date") if k in cols), None)
                    if ccol is None or dcol is None or df.empty:
                        continue
                    s = pd.Series(pd.to_numeric(df[ccol], errors="coerce").values, index=_parse_dates(df[dcol])).dropna()
                    s = _clean(s[~s.index.isna()])
                    if len(s) >= 250:
                        print(f"Kara '{sym}' -> {len(s)} rows ({s.index[0].date()} .. {s.index[-1].date()})")
                        return s
                except Exception as e:  # noqa
                    print(f"Kara '{sym}' failed: {type(e).__name__} {str(e)[:100]}")
    print("Kara: no data -> USD fair value vs Kara skipped")
    return None


def demo_kara(idx, seed=5):
    rng = np.random.default_rng(seed)
    return pd.Series(1000 * np.exp(np.cumsum(rng.normal(0.0011, 0.0006, len(idx)))), index=idx)


def rolling_fair_value(lnY, lnX, W):
    """ln Y = a + b ln X, re-estimated every day on the previous W rows only (no look-ahead)."""
    n = len(lnY)
    a_arr, b_arr, r2_arr, fair = (np.full(n, np.nan) for _ in range(4))
    for t in range(W, n):
        yw, xw = lnY[t - W:t], lnX[t - W:t]
        X = np.column_stack([np.ones(W), xw])
        coef, *_ = np.linalg.lstsq(X, yw, rcond=None)
        res = yw - X @ coef
        a_arr[t], b_arr[t] = coef
        r2_arr[t] = 1 - res.var() / yw.var() if yw.var() > 0 else np.nan
        fair[t] = coef[0] + coef[1] * lnX[t]
    return {"fair": fair, "e": lnY - fair, "b": b_arr, "r2": r2_arr}


def adf_test(x):
    x = np.asarray(x, float)
    try:
        from statsmodels.tsa.stattools import adfuller
        stat, p, _, _, crit, _ = adfuller(x, autolag="AIC")
        return {"stat": float(stat), "crit5": float(crit["5%"]), "stationary": bool(stat < crit["5%"])}
    except Exception:  # noqa
        dx = np.diff(x)
        y = dx[1:]
        X = np.column_stack([np.ones(len(y)), x[1:-1], dx[:-1]])
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        res = y - X @ coef
        s2 = res @ res / (len(y) - 3)
        se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
        stat = coef[1] / se
        return {"stat": float(stat), "crit5": -2.86, "stationary": bool(stat < -2.86)}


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
    return {"phi": phi_c, "mu": float(mu), "half_life": float(half), "sigma_eq": float(sig / np.sqrt(1 - phi_c ** 2))}


def fair_value_view(y_ser, x_ser, driver, min_rows=300, win=ROLL_WINDOW, min_oos=120):
    """Out-of-sample fair value of y given driver x (USD vs Kara; Gold & TEPIX vs USD)."""
    try:
        df = pd.concat([y_ser.rename("y"), x_ser.rename("x")], axis=1, join="inner").dropna()
        df = df[(df["y"] > 0) & (df["x"] > 0)]
        if len(df) < min_rows:
            print(f"fair value vs {driver}: only {len(df)} joint rows -> skipped")
            return None
        W = min(win, len(df) // 2)
        m = rolling_fair_value(np.log(df["y"].values), np.log(df["x"].values), W)
        e = m["e"]
        e_oos = e[W:]
        if len(e_oos) < min_oos:
            return None
        ou, adf = ou_fit(e_oos), adf_test(e_oos)
        z = float(np.clip((e[-1] - ou["mu"]) / ou["sigma_eq"], -4, 4))
        return {"driver": driver, "dates": df.index, "price": df["y"].values, "fair": np.exp(m["fair"]), "e": e, "W": W,
                "dev": float((math.exp(e[-1]) - 1) * 100), "z": z,
                "pctile": float((e_oos[:-1] <= e_oos[-1]).mean() * 100), "ou": ou, "adf": adf,
                "b": float(m["b"][-1]), "r2": float(m["r2"][-1]),
                "q_lo": float(np.percentile(e_oos, 10)), "q_hi": float(np.percentile(e_oos, 90)),
                "pull": float(-(1 - ou["phi"] ** H) * (e[-1] - ou["mu"]))}
    except Exception as ex:  # noqa
        print(f"fair value vs {driver} failed: {type(ex).__name__} {ex}")
        return None


def swing_last(close):
    """Swing.mq5: Wilder RSI(14) smoothed by an adaptive (efficiency-ratio) filter. Returns last value (0-100)."""
    c = np.asarray(close, float)
    N_ = len(c)
    if N_ < 21:
        return float("nan")
    b0 = np.full(N_, np.nan)
    b2, b3, b4 = np.zeros(N_), np.zeros(N_), np.zeros(N_)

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
    for i in range(15, N_):
        d = c[i] - c[i - 1]
        b3[i] = (b3[i - 1] * 13.0 + (d if d > 0.0 else 0.0)) / 14.0
        b4[i] = (b4[i - 1] * 13.0 + (-d if d < 0.0 else 0.0)) / 14.0
        b2[i] = rsi(i)
    b0[16] = b2[16]
    for i in range(17, N_):
        n_ = abs(b2[i] - b2[i - 1]) + abs(b2[i - 1] - b2[i - 2]) + abs(b2[i - 2] - b2[i - 3])
        e = abs(b2[i] - b2[i - 3]) / n_ if n_ != 0.0 else 0.0
        k = e * 0.7777777777777778 + 0.2222222222222222
        b0[i] = b0[i - 1] + k * k * (b2[i] - b0[i - 1])
    return float(b0[-1])


def robust_state(close_ser, period_seconds=86400, long_period=200):
    """Robust.mq5 state machine (close-only bars: High=Low=Close).  Returns bull/bear state, last flip date, stop."""
    c = close_ser.values[::-1].astype(float)
    h = l = c
    t = ((close_ser.index - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)).values[::-1]
    N_ = len(c)
    if N_ <= long_period + 15:
        return None
    nan = np.nan
    a7, a8 = np.full(N_, nan), np.full(N_, nan)
    a7[N_ - 8] = a8[N_ - 8] = c[N_ - 8]
    for i in range(N_ - 9, -1, -1):
        v = sum(abs(c[i + j] - c[i + j + 1]) for j in range(8))
        r = abs(c[i] - c[i + 8]) / v if v != 0.0 else 0.0
        k = r * 0.5333333333333333 + 0.1333333333333333
        a7[i] = c[i] * k * k + a7[i + 1] * (1.0 - k * k)
        k = r * 0.2 + 0.1333333333333333
        a8[i] = c[i] * k * k + a8[i + 1] * (1.0 - k * k)

    def tr(i):
        return max(h[i], c[i + 1]) - min(l[i], c[i + 1])

    def tr_ma(period):
        out = np.full(N_, nan)
        s = N_ - period - 1
        u = sum(tr(i) for i in range(N_ - 2, s - 1, -1))
        out[s] = u / period
        for i in range(s - 1, -1, -1):
            out[i] = out[i + 1] + (tr(i) - tr(i + period)) / period
        return out
    a10, a11 = tr_ma(14), tr_ma(long_period)

    def x0(i):
        if not np.isnan(a11[i]):
            return a11[i]
        return a10[i] if not np.isnan(a10[i]) else 0.0
    L = N_ - 15
    a6, a9 = np.zeros(N_), np.zeros(N_)
    for i in range(L, -1, -1):
        a6[i] = max(a7[i], a8[i]) + x0(i)
        a9[i] = min(a7[i], a8[i]) - x0(i)
    a0, a4 = np.full(N_, nan), np.full(N_, nan)
    q0, t0, last_ev = 0, 0, None
    for i in range(L, -1, -1):
        j = i + 1
        if q0 == 61:
            if c[j] < a4[j] - x0(j) * 0.1:
                a0[i] = a6[i]; q0 = 173; t0 = t[j]; last_ev = (j, "SELL")
            else:
                a0[i] = max(a7[i], a8[i])
                a4[i] = max(a4[j], a9[i]) if (t[i] - t0 > period_seconds) else a9[i]
        elif q0 == 173:
            if c[j] > a0[j] + x0(j) * 0.1:
                a0[i] = max(a7[i], a8[i]); a4[i] = a9[i]; q0 = 61; t0 = t[j]; last_ev = (j, "BUY")
            else:
                a0[i] = min(a0[j], a6[i]) if (t[i] - t0 > period_seconds) else a6[i]
        else:
            if c[j] > a6[j] + x0(j) * 0.1:
                a0[i] = max(a7[i], a8[i]); a4[i] = a9[i]; q0 = 61; t0 = t[j]; last_ev = (j, "BUY")
            elif c[j] < a9[j] - x0(j) * 0.1:
                a0[i] = a6[i]; q0 = 173; t0 = t[j]; last_ev = (j, "SELL")
    if q0 == 0:
        return {"state": "NONE", "since": None, "stop": None}
    stop = float(a4[0] if q0 == 61 else a0[0])
    since = close_ser.index[N_ - 1 - last_ev[0]] if last_ev else None
    return {"state": "BULL" if q0 == 61 else "BEAR", "since": since, "stop": stop}


def seasonality_next(s):
    """Jalali-month seasonality: excess return (month minus that year's average month) of the NEXT month.
    Informational only - with data since 1400 each month has only ~5 observations."""
    try:
        import jdatetime
    except Exception:  # noqa
        return None
    try:
        jd = [jdatetime.date.fromgregorian(date=ts.date()) for ts in s.index]
        df = pd.DataFrame({"c": s.values, "jy": [d.year for d in jd], "jm": [d.month for d in jd]})
        m = df.groupby(["jy", "jm"])["c"].last().reset_index()
        tj = jdatetime.date.fromgregorian(date=datetime.now(TEHRAN).date())
        m = m[~((m["jy"] == tj.year) & (m["jm"] == tj.month))].reset_index(drop=True)
        m["period"] = m["jy"] * 12 + m["jm"] - 1
        m["ret"] = np.log(m["c"]).diff()
        m.loc[m["period"].diff() != 1, "ret"] = np.nan
        m = m.dropna(subset=["ret"])
        cnt = m.groupby("jy")["ret"].transform("count")
        ym = m.groupby("jy")["ret"].transform("mean")
        m = m[cnt >= 10].copy()
        m["ex"] = m["ret"] - ym[m.index]
        nxt = tj.month % 12 + 1
        x = m.loc[m["jm"] == nxt, "ex"].values
        if len(x) < 4:
            return None
        return {"month": nxt, "mean": float((math.exp(x.mean()) - 1) * 100), "win": float((x > 0).mean() * 100), "n": int(len(x))}
    except Exception as e:  # noqa
        print("seasonality failed:", e)
        return None


def composite_score(S, V, F, sw):
    """Cheap/expensive score (positive = expensive): trend Z, 200d-MA Z, out-of-sample fair-value Z, Swing."""
    parts = [(S["z"], 0.30), (V["z"], 0.25)]
    if F is not None:
        parts.append((F["z"], 0.35))
    if sw == sw:
        parts.append(((sw - 50.0) / 15.0, 0.10))
    wsum = sum(w for _, w in parts)
    return float(np.clip(sum(z * w for z, w in parts) / wsum, -4, 4))


# ============================================================
# B2. MODELS IMPORTED FROM THE OTHER AGENTS
#     GJR-GARCH vol ensemble | global-gold multi-MA analog | Pring intermarket cycle | risk-ratio grid
# ============================================================
def _gjr_s2(x, p, v0):
    om, al, ga, be = p
    s2 = np.empty(len(x))
    s2[0] = v0
    for i in range(1, len(x)):
        e = x[i - 1]
        s2[i] = om + (al + (ga if e < 0 else 0.0)) * e * e + be * s2[i - 1]
    return s2


def gjr_forecast(r, h=H):
    """GJR-GARCH(1,1) (QMLE, scaled returns) -> average daily sigma over the next h rows (leverage effect included)."""
    r = np.asarray(r, float)
    r = r - r.mean()
    sc = r.std()
    x = np.clip(r / sc, -8, 8)

    def nll(th):
        om, al, ga, be = th
        if om <= 1e-8 or al < 0 or be < 0 or al + ga < 0 or al + 0.5 * ga + be >= 0.9995:
            return 1e10
        s2 = _gjr_s2(x, th, 1.0)
        return 0.5 * float(np.sum(np.log(s2) + x * x / s2))
    x0 = np.array([0.05, 0.05, 0.05, 0.88])
    res = sco.minimize(nll, x0, method="Nelder-Mead", options={"maxiter": 260, "xatol": 1e-3, "fatol": 1e-3})
    th = res.x if res.fun < 1e9 else x0
    om, al, ga, be = th
    s2 = _gjr_s2(x, th, 1.0)
    e = x[-1]
    s2n = om + (al + (ga if e < 0 else 0.0)) * e * e + be * s2[-1]
    pers = al + 0.5 * ga + be
    unc = om / max(1 - pers, 1e-6)
    avg = unc + (s2n - unc) * (1 - pers ** h) / (h * max(1 - pers, 1e-6))
    return float(math.sqrt(max(avg, 1e-10)) * sc)


def vol_ensemble(r, ewma_s):
    """Equal-variance blend of RiskMetrics EWMA and GJR-GARCH (term-structure average over the horizon)."""
    try:
        g = gjr_forecast(r)
        g = float(np.clip(g, 0.6 * ewma_s, 1.8 * ewma_s))
    except Exception as e:  # noqa
        print("GJR-GARCH failed:", e)
        return float(ewma_s)
    return float(math.sqrt(0.5 * ewma_s ** 2 + 0.5 * g ** 2))


def xau_ma_forecast(xau, tol=0.4):
    """Global gold (USD): composite Z of the log-distance to SMA20/50/100/200 + EMA20/50 (expanding stats shifted 1 day),
    analog-day forward 1M return (only analogs whose forward return has RESOLVED), shrunk toward the unconditional drift."""
    p = xau.dropna()
    p = p[p > 0]
    if len(p) < 600:
        return None
    lp = np.log(p)
    ds = [lp - np.log(p.rolling(n).mean()) for n in (20, 50, 100, 200)]
    ds += [lp - np.log(p.ewm(span=n, adjust=False).mean()) for n in (20, 50)]
    D = pd.concat(ds, axis=1).dropna()
    mu_ = D.expanding(min_periods=250).mean().shift(1)
    sd_ = D.expanding(min_periods=250).std().shift(1)
    Z = ((D - mu_) / sd_).mean(axis=1).dropna()
    y = lp.reindex(Z.index).values
    z = Z.values
    fwd = y[H:] - y[:-H]
    zz = z[:-H]
    z_now = float(z[-1])
    pos = np.where(np.abs(zz - z_now) <= tol)[0]
    if len(pos) < 15:
        return None
    r = fwd[pos]
    n_eff = int(1 + (np.diff(pos) > H).sum())
    w = n_eff / (n_eff + K_EFF)
    mu = float(np.clip(w * r.mean() + (1 - w) * fwd.mean(), -0.25, 0.25))
    return {"z": z_now, "mean": float(r.mean()), "mu": mu, "n_eff": n_eff, "p_up": float((r > 0).mean())}


def _month_end(s):
    try:
        return s.resample("ME").last().dropna()
    except Exception:  # noqa
        return s.resample("M").last().dropna()


def _trend_state(m, win=10, confirm=2):
    """Up/down trend of a monthly series vs its 10-month MA; a flip must persist `confirm` months (Pring)."""
    ma = m.rolling(win).mean()
    up, ok = (m > ma).values, ma.notna().values
    out, cur = np.full(len(m), np.nan), None
    for i in range(len(m)):
        if not ok[i]:
            continue
        if cur is None:
            cur = bool(up[i])
        elif bool(up[i]) != cur and i >= confirm - 1 and all(bool(up[j]) == bool(up[i]) for j in range(i - confirm + 1, i + 1)):
            cur = bool(up[i])
        out[i] = float(cur)
    return pd.Series(out, index=m.index)


_PRING = {(1, 0, 0): 1, (1, 1, 0): 2, (1, 1, 1): 3, (0, 1, 1): 4, (0, 0, 1): 5, (0, 0, 0): 6}


def pring_overlay(data):
    """Martin Pring 6-stage intermarket cycle (bonds / stocks / commodities).  Returns the current stage and the
    SHRUNK stage-conditional excess 1M return of gold and oil (historical mean in this stage - overall mean)."""
    need = ("bonds", "stocks", "comm")
    if any(k not in data or len(data[k]) < 400 for k in need):
        return None
    M = {k: _month_end(v.dropna()).iloc[:-1] for k, v in data.items() if len(v.dropna()) > 60}   # drop partial month
    st = pd.concat({k: _trend_state(M[k]) for k in need}, axis=1).dropna()
    if len(st) < 36:
        return None
    stage = pd.Series([_PRING.get(tuple(int(v) for v in row), 0) for row in st.values], index=st.index)
    cur = int(stage.iloc[-1])
    adj = {}
    for key, name in (("xau", "gold"), ("oil", "oil")):
        if key not in M:
            adj[name] = None
            continue
        fwd = M[key].pct_change().shift(-1).reindex(stage.index).dropna()
        stg = stage.reindex(fwd.index)
        n = int((stg == cur).sum())
        adj[name] = 0.0 if cur == 0 or n < 6 else float((fwd[stg == cur].mean() - fwd.mean()) * n / (n + 12))
    return {"stage": cur, "n": int((stage == cur).sum()), "adj": adj, "asof": stage.index[-1].date()}


def load_ext_data():
    """Global series for the extra models (yfinance): gold, bonds, stocks, commodities, Brent (long history)."""
    d = {}
    for k, tks in {"xau": ["GC=F"], "bonds": ["TLT", "IEF"], "stocks": ["^GSPC"], "comm": ["DBC", "GSG"],
                   "oil": ["BZ=F", "CL=F"]}.items():
        for tk in tks:
            x = yf_dl(tk, period="max")
            if x is not None and len(x) > 300:
                d[k] = x
                print(f"  ext data {k}: {tk} ({len(x)} rows from {x.index[0].date()})")
                break
    return d


def demo_ext_data(seed=17):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=5200)

    def rw(mu, vol, start):
        return pd.Series(start * np.exp(np.cumsum(rng.normal(mu, vol, len(idx)))), index=idx)
    return {"xau": rw(0.0004, 0.01, 1500), "bonds": rw(0.0001, 0.006, 90), "stocks": rw(0.0004, 0.011, 3000),
            "comm": rw(0.0001, 0.01, 25), "oil": rw(0.0002, 0.02, 60)}


def ext_views(data, asof=None):
    """Extra model views using only data up to `asof` (None = all data)."""
    if not data:
        return {"xau": None, "pring": None}
    cut = (lambda x: x) if asof is None else (lambda x: x[x.index <= asof])
    out = {"xau": None, "pring": None}
    try:
        if "xau" in data:
            out["xau"] = xau_ma_forecast(cut(data["xau"]))
    except Exception as e:  # noqa
        print("xau model failed:", e)
    try:
        out["pring"] = pring_overlay({k: cut(v) for k, v in data.items()})
    except Exception as e:  # noqa
        print("pring failed:", e)
    return out


def grid_score(sims, rf, step=0.1, S=4000, seed=31):
    """Risk-ratio grid search (daily_allocation_agent): every weight combination on a 10% simplex grid is scored by the
    equal-weight average of min-max-normalised Sharpe, Sortino and (mean - rf) / expected shortfall below the hurdle."""
    k = int(round(1 / step))
    W = np.array([list(c) + [k - sum(c)] for c in itertools.product(range(k + 1), repeat=N - 1) if sum(c) <= k],
                 float) / k
    rng = np.random.default_rng(seed)
    PR = sims[rng.integers(0, len(sims), size=min(S, len(sims)))] @ W.T
    mean, sd = PR.mean(0), PR.std(0)
    sharpe = (mean - rf) / np.maximum(sd, 0.005)
    dd = np.sqrt(np.mean(np.minimum(PR - rf, 0.0) ** 2, axis=0))
    sortino = (mean - rf) / np.maximum(dd, 0.003)
    short = np.maximum(rf - PR, 0.0).mean(0)
    calm = (mean - rf) / np.maximum(short, 0.002)

    def mm(x):
        return (x - x.min()) / (x.max() - x.min() + 1e-12)
    return project(W[int(np.argmax(mm(sharpe) + mm(sortino) + mm(calm)))])


# ============================================================
# C. SCENARIO ENGINE (FHS + block bootstrap)
# ============================================================
def ewma_sigma(r, lam=0.94):
    v = np.empty(len(r))
    v[0] = np.var(r[:30]) if len(r) > 30 else np.var(r)
    for i in range(1, len(r)):
        v[i] = lam * v[i - 1] + (1 - lam) * r[i - 1] ** 2
    return np.sqrt(v)


def simulate(px, mu_log, mu_sd, oil, n_sims=None):
    """FHS + block bootstrap for the 3 Iranian assets (history since 1400).  Oil shocks come ONLY from the post-war
    window: z_oil = shrunk regression on the 3 Iranian shocks (keeps the cross-asset link) + bootstrapped residual
    blocks of oil.  Oil's portfolio return is in Toman terms (USD path added) when OIL_IN_TOMAN."""
    n_sims = n_sims or N_SIMS
    rng = np.random.default_rng(SEED)
    lr = np.log(px[MARKET]).diff().dropna()
    R = lr.values
    sig = np.column_stack([ewma_sigma(R[:, j]) for j in range(3)])
    Z = R / np.where(sig > 0, sig, np.nan)
    Z = np.nan_to_num(Z - np.nanmean(Z, axis=0))
    sigma_ewma = np.sqrt(0.94 * sig[-1] ** 2 + 0.06 * R[-1] ** 2)
    sigma_now = np.array([vol_ensemble(R[:, j], sigma_ewma[j]) for j in range(3)])   # EWMA + GJR-GARCH

    n = len(Z)
    nb = int(math.ceil(H / BLOCK))
    starts = rng.integers(0, n - BLOCK, size=(n_sims, nb))
    idx = (starts[..., None] + np.arange(BLOCK)).reshape(n_sims, -1)[:, :H]
    mu_vec = np.array([mu_log[c] for c in MARKET])
    sd_vec = np.array([mu_sd[c] for c in MARKET])
    mu_paths = mu_vec + sd_vec * rng.standard_normal((n_sims, 3))   # parameter (model) uncertainty per path
    log_paths = mu_paths[:, None, :] / H + Z[idx] * sigma_now        # (S,H,3)
    cum = log_paths.cumsum(axis=1)
    spot = np.exp(cum[:, -1, :]) - 1

    # ---- oil (post-war window only) ----
    ro = np.log(oil.reindex(lr.index, method="ffill")).diff()
    mask = ((lr.index >= oil.index[0]) & ro.notna().values)          # window of the oil series itself
    rows = np.where(mask)[0]
    aligned = len(rows) >= 30
    if aligned:
        r_o = ro.values[rows]
    else:                                                              # too few shared trading days: own returns, no link
        r_o = np.log(oil).diff().dropna().values[-120:]
    sig_o = ewma_sigma(r_o)
    z_o = np.nan_to_num(r_o / np.where(sig_o > 0, sig_o, np.nan))
    z_o = z_o - z_o.mean()
    sigma_o_now = float(np.sqrt(0.94 * sig_o[-1] ** 2 + 0.06 * r_o[-1] ** 2))
    if aligned and len(rows) >= 60:
        X = Z[rows]
        beta, *_ = np.linalg.lstsq(X, z_o, rcond=None)
        beta = 0.7 * beta                                              # shrink: short, noisy sample
    else:
        beta = np.zeros(3)
    e_o = z_o - Z[rows] @ beta if aligned else z_o
    n_o = len(e_o)
    starts_o = rng.integers(0, max(n_o - BLOCK, 1), size=(n_sims, nb))
    idx_o = np.minimum((starts_o[..., None] + np.arange(BLOCK)).reshape(n_sims, -1)[:, :H], n_o - 1)
    mu_o = mu_log["Oil"] + mu_sd["Oil"] * rng.standard_normal(n_sims)
    lp_o = mu_o[:, None] / H + (Z[idx] @ beta + e_o[idx_o]) * sigma_o_now
    cum_o = lp_o.cumsum(axis=1)
    end_o = cum_o[:, -1] + (cum[:, -1, 2] if OIL_IN_TOMAN else 0.0)
    fi = FI_MONTHLY + FI_VOL * rng.standard_normal(n_sims)          # fixed-income funds: risk-free carry
    out = np.column_stack([spot[:, 0], spot[:, 1], spot[:, 2], np.exp(end_o) - 1, fi])
    return out, sigma_now, {}


# ============================================================
# D. ALLOCATION MODELS  (long-only, fully invested, NO per-asset caps)
# ============================================================
BOUNDS = [(0.0, 1.0)] * N
CONS = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
W0 = np.full(N, 1.0 / N)


def project(w):
    w = np.clip(np.asarray(w, float), 0, None)
    s = w.sum()
    return w / s if s > 1e-12 else np.full(len(w), 1.0 / len(w))


def _solve(f, jac=None, bounds=None, maxiter=300, n=None):
    n = n or N
    w0 = np.full(n, 1.0 / n)
    bounds = bounds or [(0.0, 1.0)] * n
    r = sco.minimize(f, w0, jac=jac, method="SLSQP", bounds=bounds, constraints=CONS, options={"maxiter": maxiter})
    return project(r.x if r.success else w0)


def max_sharpe(mu, cov, rf):
    def f(w):
        v = math.sqrt(max(w @ cov @ w, 1e-14))
        return -(w @ mu - rf) / v
    return _solve(f)


def min_var(cov):
    return _solve(lambda w: w @ cov @ w)


def resampled_msr(sims, rf, n_res=120, sub=600, seed=11):
    rng = np.random.default_rng(seed)
    acc = np.zeros(N)
    for _ in range(n_res):
        s = sims[rng.integers(0, len(sims), size=sub)]
        acc += max_sharpe(s.mean(0), np.cov(s.T) + 1e-9 * np.eye(N), rf)
    return project(acc / n_res)


def erc(cov):
    n = len(cov)
    w0 = np.full(n, 1.0 / n)
    c = float(np.mean(np.diag(cov)))

    def f(w):
        return 0.5 * w @ cov @ w - (c / n) * np.sum(np.log(np.maximum(w, 1e-9)))
    r = sco.minimize(f, w0, method="SLSQP", bounds=[(1e-6, 1.0)] * n, constraints=CONS, options={"maxiter": 400})
    return project(r.x if r.success else w0)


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
    out = np.zeros(len(cov))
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
    A_eq = sp.csr_matrix(np.concatenate([np.ones(N), [0], np.zeros(S)])[None, :])
    bounds = BOUNDS + [(None, None)] + [(0, None)] * S
    res = sco.linprog(c, A_ub=A_ub, b_ub=np.zeros(S), A_eq=A_eq, b_eq=[1], bounds=bounds, method="highs")
    return project(res.x[:N] if res.success else W0)


def max_div(cov):
    sd = np.sqrt(np.diag(cov))
    return _solve(lambda w: -(w @ sd) / math.sqrt(max(w @ cov @ w, 1e-14)), n=len(cov))


def on_risky(fn, cov):
    """Solve a risk-based model on the risky assets only; fixed-income funds get 0 in that model."""
    w = np.zeros(N)
    w[:NR] = fn(cov[:NR, :NR])
    return w


def kelly_half(sims, S=8000, seed=9):
    """Growth-optimal (max E[log(1+w'r)]) on simulated paths, then half-Kelly blended with min-variance."""
    rng = np.random.default_rng(seed)
    R = sims[rng.integers(0, len(sims), size=S)]

    def f(w):
        return -np.mean(np.log(np.maximum(1 + R @ w, 1e-6)))

    def g(w):
        x = np.maximum(1 + R @ w, 1e-6)
        return -(R / x[:, None]).mean(0)
    wk = _solve(f, jac=g)
    return project(0.5 * wk + 0.5 * min_var(np.cov(sims.T) + 1e-9 * np.eye(N)))


def max_sortino(sims, rf, S=6000, seed=21):
    """max (E[r]-rf) / downside deviation (target = monthly benchmark)."""
    rng = np.random.default_rng(seed)
    R = sims[rng.integers(0, len(sims), size=S)]

    def f(w):
        pr = R @ w
        dd = math.sqrt(max(np.mean(np.minimum(pr - rf, 0.0) ** 2), 1e-14))
        return -(pr.mean() - rf) / dd
    return _solve(f)


def max_omega(sims, rf, S=6000, seed=23):
    """max Omega ratio  E[(r-rf)+] / E[(rf-r)+]  (uses the whole distribution, not just mean/variance)."""
    rng = np.random.default_rng(seed)
    R = sims[rng.integers(0, len(sims), size=S)]

    def f(w):
        ex = R @ w - rf
        return -np.mean(np.maximum(ex, 0)) / max(np.mean(np.maximum(-ex, 0)), 1e-9)
    return _solve(f)


def mv_skew(sims, rf, lam_sk=0.5, S=6000, seed=25):
    """Mean-variance-skewness utility: max mu - 0.5*gamma*var + lam*skew-term (rewards right tail, punishes left)."""
    rng = np.random.default_rng(seed)
    R = sims[rng.integers(0, len(sims), size=S)]
    gamma = 3.0

    def f(w):
        pr = R @ w
        m, sd = pr.mean(), max(pr.std(), 1e-9)
        sk = np.mean(((pr - m) / sd) ** 3)
        return -(m - 0.5 * gamma * sd ** 2 + lam_sk * sd * np.clip(sk, -3, 3) * 0.1)
    return _solve(f)


def valuation_tilt(vals, mv, sims, rf):
    """Tilt toward assets that are CHEAP on the composite valuation score (trend Z + 200d-MA Z) and whose
    model consensus is positive; risk-scaled (divide by volatility)."""
    sd = sims.std(0) + 1e-9
    raw = np.zeros(N)
    for a in ASSETS:
        edge = max(mv[a]["mu"] - rf, 0.0)          # only the expected return ABOVE the fixed-income hurdle counts
        tilt = math.exp(-vals[a]["score"]) * (1.0 + edge / max(mv[a]["sigma_H"], 1e-6))
        raw[IDX[a]] = tilt / sd[IDX[a]]
    raw[IDX["FI"]] = 1.0 / float(np.median(sd[:NR]))   # neutral anchor for the risk-free asset
    return project(raw)


def black_litterman(sims, view_mu, conf, rel, w_prior, rf, tau=0.05, sr_prior=0.30):
    """Black-Litterman with a risk-parity prior.
    Views: absolute (scenario-engine means; confidence from model agreement) + relative value vs USD."""
    cov = np.cov(sims.T) + 1e-9 * np.eye(N)
    sd_p = math.sqrt(w_prior @ cov @ w_prior)
    delta = sr_prior / sd_p
    pi = rf + delta * cov @ w_prior
    P = np.eye(N)
    Q = np.array(view_mu, float)
    c = np.array([conf[a] for a in ALLOC], float)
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


def risk_contrib(w, cov):
    v = float(w @ cov @ w)
    return w * (cov @ w) / max(v, 1e-14)


def risk_cap(w, cov, cap=None, iters=80):
    """Cap the share of portfolio risk (among risky assets) any one asset may carry.  The excess weight of an
    over-cap asset is moved half to fixed income and half to the risky assets with the lowest risk share."""
    cap = cap or RC_CAP
    w = np.asarray(w, float).copy()
    fi = IDX["FI"]

    def share(w_):
        rc = risk_contrib(w_, cov)[:NR]
        return rc / rc.sum() if abs(rc.sum()) > 1e-12 else np.zeros(NR)
    for _ in range(iters):
        sh = share(w)
        i = int(np.argmax(sh))
        if sh[i] <= cap + 0.01 or w[i] < 1e-4:
            break
        new = w[i] * math.sqrt(cap / sh[i])
        freed = w[i] - new
        w[i] = new
        w[fi] += 0.5 * freed
        others = [j for j in range(NR) if j != i]
        deficit = np.array([max(cap - sh[j], 0.0) + 0.02 for j in others])
        w[others] += 0.5 * freed * deficit / deficit.sum()
    return project(w), share(w)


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
    hi = float(mu.max())
    pts = []
    for tgt in np.linspace(lo, hi, n):
        cons = CONS + ({"type": "eq", "fun": lambda w, t=tgt: w @ mu - t},)
        r = sco.minimize(lambda w: w @ cov @ w, W0, method="SLSQP", bounds=BOUNDS, constraints=cons)
        if r.success:
            pts.append((math.sqrt(max(r.fun, 0)), tgt))
    return np.array(pts)


# ============================================================
# E. CHARTS  (every image carries the SA Invest logo + name)
# ============================================================
def pct(x, d=1):
    return f"{x * 100:+.{d}f}%"


def brand_header(fig, title, y0=0.935):
    """SA Invest logo (assets/sainvest_logo.png if present, else vector mark) + name + title + rule."""
    x_txt, used_img = 0.075, False
    if os.path.exists(LOGO_PATH):
        try:
            img = plt.imread(LOGO_PATH)
            axl = fig.add_axes([0.02, y0 - 0.008, 0.09, 0.05])
            axl.imshow(img)
            axl.axis("off")
            x_txt, used_img = 0.125, True
        except Exception as e:  # noqa
            print("logo load failed:", e)
    if not used_img:
        fig.patches.append(FancyBboxPatch((0.022, y0 - 0.004), 0.034, 0.034,
                                          boxstyle="round,pad=0,rounding_size=0.006", transform=fig.transFigure,
                                          fc=GOLD, ec="none", zorder=5))
        fig.text(0.039, y0 + 0.013, "SA", ha="center", va="center", color=BG, fontsize=13,
                 fontweight="bold", zorder=6)
    fig.text(x_txt, y0 + 0.013, BRAND, ha="left", va="center", color=FG, fontsize=17, fontweight="bold")
    fig.text(0.978, y0 + 0.013, title, ha="right", va="center", color=ACCENT, fontsize=13, fontweight="bold")
    d_ = DATA_ASOF["d"]
    if d_ is not None:
        stale = (datetime.now(TEHRAN).date() - d_.date()).days > 5
        fig.text(0.978, y0 - 0.006, f"market data as of {d_:%Y-%m-%d}" + ("  (STALE?)" if stale else ""),
                 ha="right", va="center", color=AMBER if stale else MUTED, fontsize=7.5)
    fig.add_artist(Line2D([0.02, 0.978], [y0 - 0.014] * 2, transform=fig.transFigure, color=GRID, lw=1.2))


def card(ax, x, y, w, h, title, value, color=FG, sub=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.02",
                                fc=PANEL, ec=GRID, lw=1.2, transform=ax.transAxes))
    ax.text(x + w / 2, y + h * 0.80, title, ha="center", va="center", color=MUTED, fontsize=9.5, transform=ax.transAxes)
    ax.text(x + w / 2, y + h * 0.46, value, ha="center", va="center", color=color, fontsize=22,
            fontweight="bold", transform=ax.transAxes)
    if sub:
        ax.text(x + w / 2, y + h * 0.15, sub, ha="center", va="center", color=MUTED, fontsize=8.5,
                transform=ax.transAxes)


def chart_portfolio(w, fs, mu_assets, liq, path, rc=None):
    """ONLY the recommended portfolio and its expected return."""
    fig = plt.figure(figsize=(12, 9.4))
    brand_header(fig, "Recommended Portfolio  |  1-Month Horizon")
    ax = fig.add_axes([0.03, 0.34, 0.45, 0.54])
    ax.set_facecolor(BG)
    ax.grid(False)
    keep = [(a, x) for a, x in sorted(zip(ALLOC, w), key=lambda t: -t[1]) if x > 0.005]
    ax.pie([x for _, x in keep], colors=[COLORS[a] for a, _ in keep], startangle=90, counterclock=False,
           wedgeprops=dict(width=0.40, edgecolor=BG, linewidth=2.5),
           labels=[f"{x * 100:.0f}%" if x >= 0.04 else "" for _, x in keep], labeldistance=1.08,
           textprops=dict(color=FG, fontsize=12, fontweight="bold"))
    ax.text(0, 0.10, pct(fs["mean"]), ha="center", va="center", fontsize=26, fontweight="bold",
            color=GREEN if fs["mean"] >= 0 else RED)
    ax.text(0, -0.16, "expected return (1M)", ha="center", va="center", fontsize=10, color=MUTED)

    axc = fig.add_axes([0.50, 0.40, 0.47, 0.48])
    axc.axis("off")
    cw, ch, gx, gy = 0.46, 0.46, 0.03, 0.08
    card(axc, 0.015, ch + gy, cw, ch, "EXPECTED RETURN (1M)", pct(fs["mean"]), GREEN if fs["mean"] >= 0 else RED,
         sub=f"FI funds {pct(FI_MONTHLY, 0)}/month")
    card(axc, cw + gx, ch + gy, cw, ch, "MEDIAN OUTCOME (1M)", pct(fs["q50"]), ACCENT, sub="50th percentile")
    card(axc, 0.015, 0.0, cw, ch, "LIKELY RANGE (P10 / P90)", f"{fs['q10'] * 100:+.0f}% / {fs['q90'] * 100:+.0f}%", FG,
         sub=f"VaR95 {pct(-fs['var95'], 0)}")
    card(axc, cw + gx, 0.0, cw, ch, "PROB. BEATING FI FUNDS", f"{fs['p_beat_fi'] * 100:.0f}%", GOLD,
         sub=f"prob. of loss {fs['p_loss'] * 100:.0f}%")

    axt = fig.add_axes([0.03, 0.10, 0.94, 0.22])
    axt.axis("off")
    rows, tot = [], 0.0
    for a, x in keep:
        c = x * mu_assets[IDX[a]]
        tot += c
        rk = "-" if rc is None or a == "FI" else f"{rc[IDX[a]] * 100:.0f}%"
        rows.append([ASSET_EN[a], f"{x * 100:.1f}%", pct(mu_assets[IDX[a]]), pct(c, 2), rk])
    rows.append(["PORTFOLIO", "100%", pct(fs["mean"]), pct(fs["mean"], 2), "100%"])
    tb = axt.table(cellText=rows, colLabels=["Asset", "Weight", "Expected 1M return", "Contribution", "Risk share"],
                   loc="center", cellLoc="center", colWidths=[0.30, 0.14, 0.22, 0.18, 0.16])
    tb.auto_set_font_size(False)
    tb.set_fontsize(10.5)
    tb.scale(1, 1.55)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_facecolor(PANEL)
            cell.set_text_props(color=GOLD, fontweight="bold")
        else:
            cell.set_facecolor(BG)
            cell.set_text_props(color=FG)
            if r - 1 < len(keep) and c == 0:
                cell.set_text_props(color=COLORS[keep[r - 1][0]], fontweight="bold")
            if r == len(rows):
                cell.set_facecolor(PANEL)
                cell.set_text_props(color=GREEN if fs["mean"] >= 0 else RED, fontweight="bold")
    fig.text(0.5, 0.012, "Model-based statistical output, not investment advice. Fixed-income funds return (monthly) is an input assumption. Oil = Brent (USD) x USD/Toman.",
             ha="center", fontsize=8, color=MUTED)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _human(v, _=None):
    if v >= 1e9: return f"{v / 1e9:g}B"
    if v >= 1e6: return f"{v / 1e6:g}M"
    if v >= 1e3: return f"{v / 1e3:g}K"
    return f"{v:g}"


def chart_fairvalue(fvs, vals, suites, extras, path):
    """Scorecard (cheap / expensive per asset) + rolling out-of-sample fair-value panels."""
    fig = plt.figure(figsize=(13, 22))
    brand_header(fig, "Cheap / Expensive Scorecard  |  Out-of-Sample Fair Value", y0=0.967)
    axs = fig.add_axes([0.03, 0.855, 0.94, 0.10])
    axs.axis("off")
    cols = ["Asset", "Verdict", "Score", "Trend Z", "200d-MA dist (Z)", "Fair-value dev (pctile)",
            "Half-life", "ADF", "Swing", "Robust", "Season (next mo.)", "VB signal (pos.)"]
    rows, vcols = [], []
    for a in ASSETS:
        V, F, X = vals[a], fvs.get(a), extras[a]
        verdict, vc = zone_en(V["score"])
        vcols.append(vc)
        fv = f"{F['dev']:+.1f}% ({F['pctile']:.0f})" if F else "-"
        hl = (f"{F['ou']['half_life']:.0f}d" if np.isfinite(F["ou"]["half_life"]) else "inf") if F else "-"
        adf = ("mean-rev" if F["adf"]["stationary"] else "not stat.") if F else "-"
        rb = X["robust"]
        rbt = "-" if not rb or rb["state"] == "NONE" else rb["state"] + (f" {rb['since']:%y-%m-%d}" if rb["since"] is not None else "")
        se = X["season"]
        sea = f"{se['mean']:+.1f}% ({se['win']:.0f}% up, n={se['n']})" if se else "-"
        rows.append([a, verdict, f"{V['score']:+.2f}", f"{suites[a]['z']:+.2f}", f"{V['dist']:+.1f}% ({V['z']:+.2f})",
                     fv, hl, adf, f"{X['swing']:.0f}" if X["swing"] == X["swing"] else "-", rbt, sea,
                     (f"{X['vb']['signal']:+.2f} ({X['vb']['position'] * 100:+.0f}%)" if X.get("vb") else "-")])
    tb = axs.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center",
                   colWidths=[0.06, 0.10, 0.05, 0.06, 0.11, 0.12, 0.06, 0.07, 0.05, 0.10, 0.11, 0.11])
    tb.auto_set_font_size(False)
    tb.set_fontsize(7.5)
    tb.scale(1, 2.4)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_facecolor(PANEL)
            cell.set_text_props(color=GOLD, fontweight="bold")
        else:
            cell.set_facecolor(BG)
            cell.set_text_props(color=FG)
            if c == 0:
                cell.set_text_props(color=COLORS[ASSETS[r - 1]], fontweight="bold")
            if c in (1, 2):
                cell.set_text_props(color=vcols[r - 1], fontweight="bold")
    gs = GridSpec(4, 2, figure=fig, width_ratios=[2.6, 1.3], hspace=0.34, wspace=0.13,
                  left=0.06, right=0.975, top=0.83, bottom=0.03)
    thou = FuncFormatter(_human)
    for i, a in enumerate(ASSETS):
        F = fvs.get(a)
        ax = fig.add_subplot(gs[i, 0])
        ax2 = fig.add_subplot(gs[i, 1])
        if F is None:
            ax.text(0.5, 0.5, f"{a}: fair value unavailable (driver data missing)", ha="center", color=MUTED,
                    transform=ax.transAxes)
            ax2.axis("off")
            continue
        n = len(F["dates"])
        s0 = max(F["W"], n - 900)
        dt = F["dates"][s0:]
        price, fair = F["price"][s0:], F["fair"][s0:]
        up, lo = fair * math.exp(F["q_hi"]), fair * math.exp(F["q_lo"])
        ax.fill_between(dt, lo, up, color=ACCENT, alpha=0.08, lw=0)
        ax.plot(dt, up, color=RED, lw=1, ls=":", alpha=0.7)
        ax.plot(dt, lo, color=GREEN, lw=1, ls=":", alpha=0.7)
        ax.fill_between(dt, up, np.maximum(price, up), color=RED, alpha=0.35, lw=0)
        ax.fill_between(dt, lo, np.minimum(price, lo), color=GREEN, alpha=0.35, lw=0)
        ax.plot(dt, fair, color=AMBER, lw=1.6, ls="--", label=f"Fair value (rolling OLS vs {F['driver']})")
        ax.plot(dt, price, color=COLORS[a], lw=2, label=a)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5), numticks=14))
        ax.yaxis.set_major_formatter(thou)
        ax.yaxis.set_minor_formatter(NullFormatter())
        zone, zc = zone_en(vals[a]["score"])
        ax.set_title(f"{a} vs {F['driver']}  |  deviation {F['dev']:+.1f}%  |  pctile {F['pctile']:.0f}  |  beta {F['b']:.2f}  R2 {F['r2']:.2f}",
                     fontsize=10.5, color=zc, loc="left", fontweight="bold")
        ax.legend(loc="upper left", frameon=False, fontsize=8)
        dev = (np.exp(F["e"][s0:]) - 1) * 100
        ax2.fill_between(dt, 0, dev, where=dev >= 0, color=RED, alpha=0.3, lw=0)
        ax2.fill_between(dt, 0, dev, where=dev < 0, color=GREEN, alpha=0.3, lw=0)
        ax2.plot(dt, dev, color=ACCENT, lw=1.2)
        for q, col, lab in ((F["q_hi"], RED, "P90"), (F["q_lo"], GREEN, "P10")):
            lv = (math.exp(q) - 1) * 100
            ax2.axhline(lv, color=col, ls="--", lw=0.9)
            ax2.text(dt[0], lv, f" {lab} {lv:+.0f}%", color=col, fontsize=8, va="bottom")
        ax2.axhline(0, color=MUTED, lw=1)
        ax2.scatter([dt[-1]], [dev[-1]], color=zc, s=55, zorder=5)
        ax2.set_title("Deviation from fair value (%)", fontsize=10, loc="left")
        ax2.tick_params(axis="x", labelsize=8, rotation=20)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def chart_valuation(series, suites, vals, path):
    fig = plt.figure(figsize=(13, 20))
    brand_header(fig, "Valuation  |  Exponential Trends + 200-Day MA Distance", y0=0.963)
    gs = GridSpec(4, 2, figure=fig, width_ratios=[2.6, 1.3], hspace=0.34, wspace=0.13,
                  left=0.06, right=0.975, top=0.935, bottom=0.04)
    thou = FuncFormatter(_human)
    for i, a in enumerate(ASSETS):
        S, V = suites[a], vals[a]
        idx = series[a].index
        zone, zc = zone_en(V["score"])
        ax = fig.add_subplot(gs[i, 0])
        bic, ex, ro = S["k"]["bic"], S["k"]["exp"], S["k"]["roll"]
        tr = np.exp(bic["trend"])
        for k, al in ((1, 0.17), (2, 0.08)):
            ax.fill_between(idx, tr * np.exp(-k * bic["sd"]), tr * np.exp(k * bic["sd"]), color=COLORS[a], alpha=al, lw=0)
        ax.plot(idx, series[a].values, color=COLORS[a], lw=1.6, label="Price" + (" (Brent, USD)" if a == "Oil" else ""))
        ax.plot(idx, tr, color="white", lw=1.3, ls="--", label=f"Log-poly trend (deg {bic['deg']}, BIC) +-1/2 sigma")
        ax.plot(idx, np.exp(ex["trend"]), color="#9CA3AF", lw=1.0, ls=":", label="Exponential trend (full history)")
        ax.plot(idx[ro["s0"]:], np.exp(ro["trend"]), color=GREEN, lw=1.3, ls="-.", label=f"Exponential trend ({len(ro['y'])}-row window)")
        ax.plot(idx, V["sma"].values, color=AMBER, lw=1.4, label="200-day MA")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(thou)
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{a}{' (since war start)' if a == 'Oil' else ''}   |   {zone}   |   trend Z {S['z']:+.2f}   |   200d-MA dist {V['dist']:+.1f}% (Z {V['z']:+.2f})",
                     fontsize=11.5, color=zc, loc="left", fontweight="bold")
        ax.legend(loc="upper left", frameon=False, fontsize=7.5)

        ax2 = fig.add_subplot(gs[i, 1])
        n_show = min(900, len(V["d"]))
        dd = V["d"].iloc[-n_show:]
        dist = (np.exp(dd.values) - 1) * 100
        ax2.fill_between(dd.index, 0, dist, where=dist >= 0, color=RED, alpha=0.28, lw=0)
        ax2.fill_between(dd.index, 0, dist, where=dist < 0, color=GREEN, alpha=0.28, lw=0)
        ax2.plot(dd.index, dist, color=ACCENT, lw=1.2)
        for k, col in ((2, RED), (1, AMBER), (-1, AMBER), (-2, GREEN)):
            lv = (math.exp(V["mu_d"] + k * V["sd_d"]) - 1) * 100
            ax2.axhline(lv, color=col, ls="--", lw=0.9, alpha=0.8)
            ax2.text(dd.index[0], lv, f" {k:+d}s {lv:+.0f}%", color=col, fontsize=7.5, va="bottom")
        ax2.axhline(0, color=MUTED, lw=1)
        ax2.scatter([dd.index[-1]], [dist[-1]], color=zc, s=55, zorder=5)
        ax2.set_title(f"Distance from 200d MA (%)  |  pctile {V['pctile']:.0f}  |  60d Z {V['rz']:+.2f}",
                      fontsize=10, loc="left")
        ax2.tick_params(axis="x", labelsize=8, rotation=20)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def chart_frontier(mu, cov, methods, front, path):
    rng = np.random.default_rng(3)
    ws = np.array([project(w) for w in rng.dirichlet(np.ones(N), size=1500)])
    rets, vols = ws @ mu, np.sqrt(np.einsum("ij,jk,ik->i", ws, cov, ws))
    sh = (rets - FI_MONTHLY) / vols
    fig = plt.figure(figsize=(16, 8))
    brand_header(fig, "Efficient Frontier & Model Portfolios  |  1M", y0=0.915)
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.7, 1], wspace=0.22, left=0.06, right=0.975, top=0.86, bottom=0.14)
    ax = fig.add_subplot(gs[0, 0])
    sc = ax.scatter(vols * 100, rets * 100, c=sh, cmap="viridis", s=10, alpha=0.55)
    fig.colorbar(sc, ax=ax, pad=0.01).set_label("Sharpe (vs benchmark)")
    if len(front):
        ax.plot(front[:, 0] * 100, front[:, 1] * 100, color=GOLD, lw=2.6, label="Efficient frontier")
    sd = np.sqrt(np.diag(cov))
    for i, a in enumerate(ALLOC):
        ax.scatter(sd[i] * 100, mu[i] * 100, s=130, color=COLORS[a], edgecolor="white", zorder=5)
        ax.annotate(a, (sd[i] * 100, mu[i] * 100), xytext=(6, 6), textcoords="offset points", fontsize=9)
    mk = {"resampled_msr": "^", "black_litterman": "o", "mean_cvar": "s", "kelly_half": "h", "erc": "D",
          "hrp": "v", "max_div": "X", "min_var": "P", "sortino": "<", "omega": ">", "mv_skew": "p",
          "val_tilt": "d", "grid_score": "8", "final": "*"}
    for m, w in methods.items():
        ax.scatter(np.sqrt(w @ cov @ w) * 100, (w @ mu) * 100, marker=mk[m],
                   s=420 if m == "final" else 100, color=RED if m == "final" else "white",
                   edgecolor="black", zorder=6, label=METHOD_LABEL[m])
    ax.set_xlabel("1-month volatility (%)")
    ax.set_ylabel("1-month expected return (%)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right", ncol=2)

    ax = fig.add_subplot(gs[0, 1])
    order = list(ENSEMBLE.keys()) + ["final"]
    bottom = np.zeros(len(order))
    for i, a in enumerate(ALLOC):
        vals = np.array([methods[m][i] for m in order]) * 100
        ax.bar([METHOD_LABEL[m] for m in order], vals, bottom=bottom, color=COLORS[a], label=a, edgecolor=BG)
        bottom += vals
    ax.set_ylim(0, 100)
    ax.set_title("Weights by Model (%)", fontweight="bold", fontsize=11)
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.30))
    fig.savefig(path, dpi=140)
    plt.close(fig)


def chart_models(mv, cal, rel, vals, path, ext=None):
    fig = plt.figure(figsize=(13.5, 10.8))
    brand_header(fig, "Multi-Model Valuation & Forecast", y0=0.945)
    gs = GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.85, left=0.12, right=0.97, top=0.88, bottom=0.07)
    A = len(ASSETS)
    ax = fig.add_subplot(gs[0, 0])
    rows = MODELS + ["vb", "xau", "pring", "consensus"]
    M = np.array([[mv[a]["cal"].get(m, np.nan) * 100 for a in ASSETS] for m in MODELS]
                 + [[mv[a]["cal"].get(k, np.nan) * 100 for a in ASSETS] for k in ("vb", "xau", "pring")]
                 + [[mv[a]["mu"] * 100 for a in ASSETS]])
    lim = max(3.0, np.nanmax(np.abs(M)))
    ax.imshow(M, cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(A)); ax.set_xticklabels(ASSETS, fontsize=9)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([MODEL_LABEL.get(m, {"vb": "Virtual Barrels (oil)", "xau": "Global Gold + USD", "pring": "Pring Cycle Overlay"}.get(m, "CONSENSUS")) for m in rows], fontsize=9)
    for i in range(M.shape[0]):
        for j in range(A):
            txt = "-" if np.isnan(M[i, j]) else f"{M[i, j]:+.1f}%"
            ax.text(j, i, txt, ha="center", va="center", color="black" if not np.isnan(M[i, j]) else MUTED,
                    fontsize=10, fontweight="bold" if i == len(rows) - 1 else "normal")
    ax.axhline(len(MODELS) + 0.5, color=FG, lw=1.5)
    ax.grid(False)
    ax.set_title("Calibrated 1M Expected Return by Model", fontweight="bold", fontsize=11)

    ax = fig.add_subplot(gs[0, 1])
    r2 = [cal["r2"][m] * 100 if cal["ok"] else 0 for m in MODELS]
    bars = ax.barh([MODEL_LABEL[m] for m in MODELS], r2, color=ACCENT, alpha=0.9)
    ax.axvline(0, color="white", lw=0.8)
    for b, m in zip(bars, MODELS):
        ax.text(max(b.get_width(), 0) + 0.1, b.get_y() + b.get_height() / 2,
                f"w={cal['w'][m] * 100:.0f}%  b={cal['beta'][m]:.2f}", va="center", fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Out-of-sample R2 (%) - walk-forward (Iranian assets)")
    ax.set_title(f"Model Skill & Weight (n={cal['n_obs']})", fontweight="bold", fontsize=11)

    ax = fig.add_subplot(gs[1, 0])
    x = np.arange(A)
    ax.bar(x - 0.18, [mv[a]["p_stress"] * 100 for a in ASSETS], 0.36, color=RED, label="Now")
    ax.bar(x + 0.18, [mv[a]["p_stress_h"] * 100 for a in ASSETS], 0.36, color=AMBER, label="Avg next month")
    for i, a in enumerate(ASSETS):
        ax.text(i, max(mv[a]["p_stress"], mv[a]["p_stress_h"]) * 100 + 2, f"vol x{mv[a]['vol_ratio']:.1f}",
                ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(ASSETS, fontsize=9); ax.set_ylim(0, 115)
    ax.set_ylabel("%"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("High-Volatility Regime Probability (HMM)", fontweight="bold", fontsize=11)

    ax = fig.add_subplot(gs[1, 1])
    labs = ["TEPIX/USD", "Gold18/USD", "TEPIX\n200d-MA Z", "Gold18\n200d-MA Z", "USD\n200d-MA Z", "Oil\n200d-MA Z"]
    zs = [rel["TEPIX"]["z"], rel["Gold18"]["z"], vals["TEPIX"]["z"], vals["Gold18"]["z"], vals["USD"]["z"], vals["Oil"]["z"]]
    cols = [RED if z > 1 else GREEN if z < -1 else "#9CA3AF" for z in zs]
    ax.bar(labs, zs, color=cols, width=0.55)
    ax.axhline(0, color="white", lw=0.8)
    lo, hi = min(zs + [-1.5]) - 0.9, max(zs + [1.5]) + 0.9
    ax.set_ylim(lo, hi)
    for i, z in enumerate(zs):
        ax.text(i, z + (0.12 if z >= 0 else -0.12), f"{z:+.2f}", ha="center", va="bottom" if z >= 0 else "top", fontsize=9)
    ax.tick_params(axis="x", labelsize=7.5)
    ax.set_title("Relative Value (USD terms) & 200d-MA Z", fontweight="bold", fontsize=11)
    if ext:
        bits, x, p = [], ext.get("xau"), ext.get("pring")
        if x:
            bits.append(f"Global gold: multi-MA Z {x['z']:+.2f}, analog mean {x['mean'] * 100:+.1f}% (n_eff {x['n_eff']}) -> Gold18 = XAU + USD view")
        if p:
            bits.append(f"Pring stage {p['stage']} ({p['n']} months in history): gold {(p['adj'].get('gold') or 0) * 100:+.2f}%  oil {(p['adj'].get('oil') or 0) * 100:+.2f}%")
        if bits:
            fig.text(0.12, 0.02, "   |   ".join(bits), fontsize=8, color=MUTED)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def chart_oil(oil_df, vb, contracts, vals_oil, path):
    """Oil (Brent) since the start of the war: price + MAs, curve, Virtual-Barrels pillars, reaction function."""
    fig = plt.figure(figsize=(13, 10.5))
    brand_header(fig, f"Oil (Brent)  |  Virtual Barrels Engine  |  since {WAR_START.date()}", y0=0.945)
    gs = GridSpec(2, 2, figure=fig, hspace=0.38, wspace=0.18, left=0.07, right=0.97, top=0.88, bottom=0.07)
    oil = oil_df["oil"]
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(oil.index, oil.values, color=COLORS["Oil"], lw=1.8, label="Brent (USD)")
    ax.plot(vals_oil["sma"].index, vals_oil["sma"].values, color=AMBER, lw=1.3, label="200d MA (min 60 rows)")
    ax.plot(oil.index, oil.rolling(50, min_periods=20).mean(), color="#9CA3AF", lw=1.0, ls=":", label="50d MA")
    ax.axvline(WAR_START, color=RED, ls="--", lw=1)
    ax.set_title(f"Brent since war start  |  last {vb['price']:.1f}  ({vb['d1'] * 100:+.1f}% d | {vb['m1'] * 100:+.1f}% m)",
                 fontsize=11, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.tick_params(axis="x", labelsize=8, rotation=20)

    ax = fig.add_subplot(gs[0, 1])
    if contracts:
        labs = [f"{c['year'] % 100:02d}-{c['month']:02d}" for c in contracts]
        ax.bar(labs, [c["last"] for c in contracts], color=ACCENT, alpha=0.85)
        lo = min(c["last"] for c in contracts)
        hi = max(c["last"] for c in contracts)
        ax.set_ylim(lo - (hi - lo) * 0.6 - 0.5, hi + (hi - lo) * 0.3 + 0.5)
        cs = vb["carry"]
        st = "BACKWARDATION" if cs["slope_ann"] > 0.03 else "CONTANGO" if cs["slope_ann"] < -0.03 else "FLAT"
        ax.set_title(f"Futures curve  |  {st}  |  M1-M2 {cs['slope_1m'] * 100:+.2f}% ({cs['slope_ann'] * 100:+.0f}% ann.)",
                     fontsize=11, fontweight="bold", loc="left")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "Futures curve unavailable (carry pillar skipped)", ha="center", color=MUTED, transform=ax.transAxes)

    ax = fig.add_subplot(gs[1, 0])
    carry = vb["carry"]["carry_sig"] if vb["carry"] else np.nan
    cmom = vb["carry"]["cmom"] if vb["carry"] and vb["carry"]["cmom"] is not None else np.nan
    names = ["Momentum", "Carry", "Carry mom.", "Value", "BLEND"]
    vals_ = [vb["mom"], carry, cmom, vb["value"], vb["signal"]]
    cols = [(GREEN if v >= 0 else RED) if not np.isnan(v) else MUTED for v in vals_]
    ax.barh(names, [0 if np.isnan(v) else v for v in vals_], color=cols, alpha=0.9)
    ax.axvline(0, color="white", lw=0.8)
    ax.set_xlim(-1.1, 1.1)
    for i, v in enumerate(vals_):
        ax.text(0.02 if (np.isnan(v) or v < 0) else v + 0.03, i, "n/a" if np.isnan(v) else f"{v:+.2f}", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_title("Three pillars -> non-linear blend", fontsize=11, fontweight="bold", loc="left")

    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    zp = f"{vb['z_price']:+.1f}" if vb["z_price"] is not None else "n/a"
    zg = f"{vb['z_gold']:+.1f}" if vb["z_gold"] is not None else "n/a"
    cards = [("VOLATILITY (ann.)", f"{vb['vol'] * 100:.0f}%", AMBER, f"percentile {vb['vol_pct'] * 100:.0f} (post-war)"),
             ("RAW SIZE (vol target 15%)", f"{vb['raw_position'] * 100:+.0f}%", FG, "signal x target / vol"),
             ("REACTION-FUNCTION POSITION", f"{vb['position'] * 100:+.0f}%", GREEN if vb["position"] >= 0 else RED,
              "dead-band, high-vol haircut, cap 1.5x"),
             ("VALUE Z (post-war window)", f"{zp} / {zg}", ACCENT, "price Z / oil-gold Z")]
    for k, (tt, vv, cc, sub) in enumerate(cards):
        card(ax, (k % 2) * 0.52, 0.52 - (k // 2) * 0.5, 0.48, 0.44, tt, vv, cc, sub=sub)
    note = "; ".join(vb["notes"]) if vb["notes"] else "no blending rule fired"
    fig.text(0.07, 0.025, f"Rules fired: {note}   |   sample: {vb['n_rows']} rows since {vb['start']}", fontsize=8.5, color=MUTED)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def chart_backtest(bt, path):
    """Walk-forward back-test: equity curves, monthly returns, weight history, metrics table."""
    fig = plt.figure(figsize=(13.5, 14.5))
    brand_header(fig, f"Walk-Forward Backtest  |  last {bt['K']} months  |  {bt['n_reb']} rebalances (30d)", y0=0.962)
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1.5, 1.0, 0.85], hspace=0.34, wspace=0.16,
                  left=0.07, right=0.97, top=0.925, bottom=0.05)
    sty = {"Model": (GOLD, 3.0, "-"), "Fixed-Income only": (COLORS["FI"], 1.8, "--"), "Equal-weight (5)": (MUTED, 1.6, "-"),
           "TEPIX (B&H)": (COLORS["TEPIX"], 1.0, ":"), "Gold18 (B&H)": (COLORS["Gold18"], 1.0, ":"), "USD (B&H)": (COLORS["USD"], 1.0, ":")}
    ax = fig.add_subplot(gs[0, :])
    for name, nav in bt["navs"].items():
        c, lw, ls = sty[name]
        ax.plot(nav.index, (nav.values - 1) * 100, color=c, lw=lw, ls=ls, label=f"{name}  {(nav.iloc[-1] - 1) * 100:+.1f}%")
    for d in bt["reb_dates"]:
        ax.axvline(d, color=GRID, lw=0.8, ls=":")
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel("cumulative return (%)")
    ax.set_title("Out-of-sample equity curves (net of costs)", fontsize=11.5, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncol=2)
    ax.tick_params(axis="x", labelsize=8, rotation=15)

    ax = fig.add_subplot(gs[1, 0])
    labs = [f"{d:%y-%m-%d}" for d in bt["reb_dates"]]
    x = np.arange(len(labs))
    for k, (nm, col) in enumerate((("Model", GOLD), ("Fixed-Income only", COLORS["FI"]), ("Equal-weight (5)", MUTED))):
        v = np.array(bt["period"][nm]) * 100
        ax.bar(x + (k - 1) * 0.27, v, 0.27, color=col, label=nm)
        if nm == "Model":
            for xi, vi in zip(x, v):
                ax.text(xi - 0.27, vi + (0.3 if vi >= 0 else -0.3), f"{vi:+.1f}", ha="center", va="bottom" if vi >= 0 else "top", fontsize=8)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(labs, fontsize=7, rotation=45, ha="right")
    ax.set_title("Monthly period return (%)", fontsize=11, fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=7.5)

    ax = fig.add_subplot(gs[1, 1])
    W = np.array(bt["w_hist"] + ([bt["w_now"]] if bt.get("w_now") is not None else [])) * 100
    labs2 = labs + (["now"] if bt.get("w_now") is not None else [])
    bot = np.zeros(len(W))
    for i, a in enumerate(ALLOC):
        ax.bar(labs2, W[:, i], bottom=bot, color=COLORS[a], label=a, edgecolor=BG)
        bot += W[:, i]
    ax.set_ylim(0, 100)
    ax.set_title("Portfolio weights at each rebalance (%)", fontsize=11, fontweight="bold", loc="left")
    ax.tick_params(axis="x", labelsize=7, rotation=45)
    ax.legend(frameon=False, fontsize=7, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.12))

    axt = fig.add_subplot(gs[2, :])
    axt.axis("off")
    cols = ["Strategy", "Return", "Max DD", "Sharpe vs FI", "Vol (ann.)", "Periods > FI", "Turnover", "Costs"]
    rows = []
    for nm, m in bt["metrics"].items():
        rows.append([nm, f"{m['ret'] * 100:+.1f}%", f"{m['dd'] * 100:.1f}%",
                     f"{m['sharpe']:.2f}" if m["sharpe"] == m["sharpe"] else "-", f"{m['vol'] * 100:.0f}%",
                     f"{m['hit'] * 100:.0f}%" if m.get("hit") is not None else "-",
                     f"{m['turn']:.2f}" if m.get("turn") is not None else "-",
                     f"{m['cost'] * 100:.2f}%" if m.get("cost") is not None else "-"])
    tb = axt.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center",
                   colWidths=[0.22, 0.10, 0.10, 0.13, 0.11, 0.12, 0.11, 0.11])
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    tb.scale(1, 1.9)
    names = list(bt["metrics"].keys())
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_facecolor(PANEL)
            cell.set_text_props(color=GOLD, fontweight="bold")
        else:
            cell.set_facecolor(PANEL if names[r - 1] == "Model" else BG)
            cell.set_text_props(color=sty[names[r - 1]][0] if c == 0 else FG,
                                fontweight="bold" if (c == 0 or names[r - 1] == "Model") else "normal")
    fig.text(0.5, 0.018, f"Walk-forward, no look-ahead: every model is re-estimated with data up to each rebalance date (calibration uses data before the window). "
                         f"Cost {BT_COST * 100:.1f}% per traded notional, no-trade band {BT_BAND * 100:.0f}%. Oil carry pillar not used; oil before the war uses a trailing 120-row window. Not investment advice.",
             ha="center", fontsize=7.5, color=MUTED, wrap=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def chart_diagnostics(cal, path):
    """Forecast diagnostics: calibrated consensus vs realised 1M return (walk-forward), IC / bias by model."""
    D = cal.get("diag") if cal else None
    if not D or not D["assets"]:
        print("diagnostics: not enough calibration data -> skipped")
        return False
    A = [a for a in MARKET if a in D["assets"]]
    fig = plt.figure(figsize=(14, 12.5))
    brand_header(fig, "Forecast Diagnostics  |  walk-forward, 1M horizon", y0=0.957)
    gs = GridSpec(3, 6, figure=fig, height_ratios=[1.15, 1.0, 0.7], hspace=0.42, wspace=0.9,
                  left=0.15, right=0.975, top=0.92, bottom=0.05)
    for i, a in enumerate(A):
        d = D["assets"][a]
        ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
        x, y = d["cons"] * 100, d["real"] * 100
        ax.scatter(x, y, s=22, color=COLORS[a], alpha=0.8, edgecolor="none")
        lim = max(np.abs(x).max(), np.abs(y).max()) * 1.1
        ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.9, ls=":", label="perfect")
        ax.plot([-lim, lim], [-lim * d["slope"], lim * d["slope"]], color=GOLD, lw=1.6, label=f"fit (slope {d['slope']:.2f})")
        ax.axhline(0, color=GRID, lw=0.8)
        ax.axvline(0, color=GRID, lw=0.8)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("forecast (%)")
        if i == 0:
            ax.set_ylabel("realised (%)")
        ax.set_title(f"{a}  |  IC {d['ic']:+.2f}  |  hit {d['hit'] * 100:.0f}%  |  bias {d['bias'] * 100:+.1f}pp",
                     fontsize=10, fontweight="bold", loc="left", color=COLORS[a])
        ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    for col, (key, ttl, cmap) in enumerate((("model_ic", "Information coefficient by model", "RdYlGn"),
                                            ("model_bias", "Bias: mean forecast - mean realised (pp)  [red = over-forecast]", "RdYlGn_r"))):
        ax = fig.add_subplot(gs[1, 3 * col:3 * col + 3])
        scale = 100 if key == "model_bias" else 1
        M = np.array([[D["assets"][a][key][m] * scale for a in A] for m in MODELS])
        lim = max(np.nanmax(np.abs(M)), 0.3 if key == "model_ic" else 0.5)
        ax.imshow(M, cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(A)))
        ax.set_xticklabels(A, fontsize=9)
        ax.set_yticks(range(len(MODELS)))
        ax.set_yticklabels([MODEL_LABEL[m] for m in MODELS] if col == 0 else [""] * len(MODELS), fontsize=9)
        for r_ in range(M.shape[0]):
            for c_ in range(M.shape[1]):
                ax.text(c_, r_, "-" if np.isnan(M[r_, c_]) else (f"{M[r_, c_]:+.2f}" if key == "model_ic" else f"{M[r_, c_]:+.1f}"),
                        ha="center", va="center", color="black", fontsize=10)
        ax.grid(False)
        ax.set_title(ttl, fontsize=10.5, fontweight="bold", loc="left")
    axt = fig.add_subplot(gs[2, :])
    axt.axis("off")
    rows = [[a, str(D["assets"][a]["n"]), f"{D['assets'][a]['ic']:+.2f}", f"{D['assets'][a]['hit'] * 100:.0f}%",
             f"{D['assets'][a]['bias'] * 100:+.2f}", f"{D['assets'][a]['rmse'] * 100:.2f}", f"{D['assets'][a]['slope']:.2f}",
             f"{D['assets'][a]['k']:.2f}"] for a in A]
    tb = axt.table(cellText=rows, colLabels=["Asset", "n (1M obs)", "IC", "Hit rate", "Bias (pp)", "RMSE (pp)", "Slope", "Forecast scale k applied"],
                   loc="center", cellLoc="center", colWidths=[0.12, 0.12, 0.10, 0.10, 0.12, 0.12, 0.10, 0.22])
    tb.auto_set_font_size(False)
    tb.set_fontsize(10)
    tb.scale(1, 1.9)
    for (r, c), cell in tb.get_celld().items():
        cell.set_edgecolor(GRID)
        if r == 0:
            cell.set_facecolor(PANEL)
            cell.set_text_props(color=GOLD, fontweight="bold")
        else:
            cell.set_facecolor(BG)
            cell.set_text_props(color=COLORS[A[r - 1]] if c == 0 else FG, fontweight="bold" if c == 0 else "normal")
    fig.text(0.5, 0.015, "Forecasts are walk-forward (each uses only past data); model scale betas are fitted on the pooled sample, so IC is "
                         "mildly optimistic. k<1 shrinks the consensus of an asset the models forecast poorly. Oil excluded (short sample).",
             ha="center", fontsize=7.5, color=MUTED)
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return True


# ============================================================
# TELEGRAM  (images only - no extra text)
# ============================================================
def tg_photo(path, caption=""):
    if DRY_RUN:
        print(f"[DRY_RUN] photo {path}")
        return
    data = {"chat_id": CHAT_ID}
    if caption:
        data.update({"caption": caption[:1000], "parse_mode": "HTML"})
    with open(path, "rb") as f:
        r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto", data=data,
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


# ============================================================
# PIPELINE (one recommendation from data up to the last row) + BACKTEST ENGINE
# ============================================================
def run_pipeline(px, oil_df, contracts, cal, ext, kara, n_sims=None, fast=False, verbose=True):
    """Full recommendation engine on data in (px, oil_df).  fast=True (used inside the back-test) skips the slow
    descriptive extras (Swing / Robust / seasonality / frontier) and lowers the Monte-Carlo size."""
    oil = oil_df["oil"]
    series = {a: px[a] for a in MARKET}
    series["Oil"] = oil
    suites, vals = {}, {}
    for a in ASSETS:
        s_ = series[a]
        t = (s_.index - s_.index[0]).days.values.astype(float)
        short = a == "Oil"
        suites[a] = regression_suite(t, np.log(s_.values), OIL_ROLL_ROWS if short else None)
        vals[a] = valuation_metrics(s_, OIL_MA_MINP if short else MA_WIN)
    fvs = {"USD": fair_value_view(px["USD"], kara, "Kara fund") if kara is not None else None,
           "Gold18": fair_value_view(px["Gold18"], px["USD"], "USD"),
           "TEPIX": fair_value_view(px["TEPIX"], px["USD"], "USD"),
           "Oil": fair_value_view(oil, oil_df["gold"], "Gold", min_rows=120, win=100, min_oos=50)
           if "gold" in oil_df.columns else None}
    vb = vb_compute(oil_df, contracts)
    extras = {}
    for a in ASSETS:
        short = a == "Oil"
        if fast:
            sw, rb, se = float("nan"), None, None
        else:
            sw = swing_last(series[a].values)
            try:
                rb = robust_state(series[a], long_period=100) if short else robust_state(series[a])
            except Exception as e:  # noqa
                print("robust failed:", e)
                rb = None
            se = None if short else seasonality_next(series[a])
        extras[a] = {"swing": sw, "robust": rb, "season": se, "vb": vb if short else None}
        vals[a]["score"] = composite_score(suites[a], vals[a], fvs.get(a), sw)
        F = fvs.get(a)
        if verbose:
            print(a, f"trend Z={suites[a]['z']:+.2f} | 200d-MA dist={vals[a]['dist']:+.1f}% Z={vals[a]['z']:+.2f}"
                     + (f" | fair-value dev={F['dev']:+.1f}% Z={F['z']:+.2f} pctile={F['pctile']:.0f}" if F else " | fair-value n/a")
                     + f" | SCORE={vals[a]['score']:+.2f} ({zone_en(vals[a]['score'])[0]})")
    mv = multi_model_view(series, cal, vb, ext)
    rel = relative_value(px)
    for a in ("TEPIX", "Gold18"):
        F = fvs.get(a)
        if F:
            rel[a]["pull"] = 0.5 * rel[a]["pull"] + 0.5 * F["pull"]
            rel[a]["z"] = 0.5 * rel[a]["z"] + 0.5 * F["z"]
    mu_log = {a: mv[a]["mu"] for a in ASSETS}
    mu_sd = {a: mv[a]["mu_sd"] for a in ASSETS}
    sims, sigma_now, liq = simulate(px, mu_log, mu_sd, oil, n_sims)
    mu = sims.mean(0)
    cov = np.cov(sims.T) + 1e-9 * np.eye(N)
    w_erc = on_risky(erc, cov)
    conf = {a: float(np.clip(0.15 + 0.65 * mv[a]["agree"], 0.2, 0.8)) for a in ASSETS}
    conf["FI"] = 0.95
    w_bl, mu_bl, pi_prior = black_litterman(sims, mu, conf, rel, w_erc, FI_MONTHLY)
    methods = {
        "resampled_msr": resampled_msr(sims, FI_MONTHLY, n_res=40 if fast else 120),
        "black_litterman": w_bl,
        "mean_cvar": mean_cvar(sims),
        "kelly_half": kelly_half(sims),
        "sortino": max_sortino(sims, FI_MONTHLY),
        "omega": max_omega(sims, FI_MONTHLY),
        "mv_skew": mv_skew(sims, FI_MONTHLY),
        "val_tilt": valuation_tilt(vals, mv, sims, FI_MONTHLY),
        "erc": w_erc,
        "hrp": on_risky(hrp, cov),
        "max_div": on_risky(max_div, cov),
        "min_var": min_var(cov),
        "grid_score": grid_score(sims, FI_MONTHLY, S=2500 if fast else 4000),
    }
    final = project(sum(ENSEMBLE[m] * methods[m] for m in ENSEMBLE))
    _rc = risk_contrib(final, cov)[:NR]                      # risk share per risky asset (display only, NO cap)
    rc = np.append(_rc / _rc.sum() if _rc.sum() > 1e-12 else _rc, 0.0)
    methods["final"] = final
    fs = portfolio_stats(final, sims)
    front = np.zeros((0, 2)) if fast else frontier(mu, cov)
    return {"rc": rc, "final": final, "fs": fs, "mu": mu, "cov": cov, "methods": methods, "front": front, "series": series,
            "suites": suites, "vals": vals, "fvs": fvs, "extras": extras, "vb": vb, "mv": mv, "rel": rel,
            "liq": liq, "oil_df": oil_df, "contracts": contracts}


def _nav_engine(ret, reb, targets, cost, band):
    """Daily NAV of a rebalanced strategy.  Start: 100% fixed income.  Weights drift between rebalances; a rebalance
    is skipped if the largest weight change is below `band`; cost = cost x traded notional."""
    n, R = len(ret), ret.values
    nav, w = 1.0, np.zeros(N)
    w[IDX["FI"]] = 1.0
    navs, dates, turn, wh, costs = [1.0], [ret.index[reb[0]]], [], [], 0.0
    for k, t in enumerate(reb):
        tgt = np.asarray(targets[k], float)
        if k > 0 and np.max(np.abs(tgt - w)) < band:
            tgt = w.copy()
        tr = float(np.abs(tgt - w).sum())
        c = cost * tr
        nav *= (1 - c)
        costs += c
        turn.append(tr)
        w = tgt.copy()
        wh.append(w.copy())
        end = reb[k + 1] if k + 1 < len(reb) else n - 1
        for j in range(t + 1, end + 1):
            g = 1.0 + R[j]
            v = float(w @ g)
            nav *= v
            w = w * g / v
            navs.append(nav)
            dates.append(ret.index[j])
    navs[0] = 1.0 - cost * turn[0]
    return pd.Series(navs, index=dates), turn, costs, wh


def _oil_at(oil_df, d):
    """Oil window visible at date d: post-war rows if >= 60, otherwise a trailing 120-row window (pre-war dates)."""
    o = oil_df[oil_df.index <= d]
    if len(o) >= 60:
        return o
    full = OIL_CACHE.get("full")
    if full is None:
        raise RuntimeError(f"oil history too short at {d.date()}: {len(o)} rows")
    o = full[full.index <= d].iloc[-120:]
    if len(o) < 60:
        raise RuntimeError(f"oil history too short at {d.date()}: {len(o)} rows")
    return o


def backtest(px, oil_df, kara, ext_data, K=None):
    """Walk-forward back-test of the WHOLE engine over the last K months, rebalanced every 30 CALENDAR days.
    Rebalance dates that fall into a data gap collapse onto the same trading row (duplicates dropped)."""
    K = K or BT_MONTHS
    n = len(px)
    start = px.index[-1] - pd.Timedelta(days=30 * K)
    reb = []
    for k in range(K):
        t = int(px.index.searchsorted(start + pd.Timedelta(days=30 * k), side="right")) - 1
        if t >= 450 and (not reb or t > reb[-1]):
            reb.append(t)
    if len(reb) < 2:
        print(f"backtest {K}m: history too short -> skipped")
        return None
    first = reb[0]
    print(f"\n=== BACKTEST {K}m: {px.index[first].date()} -> {px.index[-1].date()} | {len(reb)} rebalances | cost {BT_COST:.2%} | band {BT_BAND:.0%}")
    cal_bt = calibrate_models(px.iloc[:first + 1], step=2 * H)
    lr = np.log(px[MARKET]).diff().fillna(0)
    oil_src = OIL_CACHE.get("full", oil_df)["oil"]
    oil_full = oil_src.reindex(px.index.union(oil_src.index)).ffill().reindex(px.index)
    ro = np.log(oil_full).diff().fillna(0)
    days = pd.Series(px.index).diff().dt.days.fillna(1).clip(lower=1).values.astype(float)
    ret = pd.DataFrame(index=px.index)
    for a in MARKET:
        ret[a] = np.expm1(lr[a])
    ret["Oil"] = np.expm1(ro + lr["USD"] if OIL_IN_TOMAN else ro)
    ret["FI"] = (1 + FI_MONTHLY) ** (days / 30.0) - 1          # accrues per CALENDAR day
    ret = ret[ALLOC]
    fi_only = np.zeros(N)
    fi_only[IDX["FI"]] = 1.0
    targets, w_prev = [], fi_only
    for t in reb:
        d = px.index[t]
        try:
            oil_t = _oil_at(oil_df, d)
            ext_t = ext_views(ext_data, d) if ext_data else None
            kara_t = kara[kara.index <= d] if kara is not None else None
            r = run_pipeline(px.iloc[:t + 1], oil_t, [], cal_bt, ext_t, kara_t, n_sims=BT_SIMS, fast=True, verbose=False)
            w = r["final"]
            print(f"  {d.date()}: " + "  ".join(f"{a} {x * 100:.0f}%" for a, x in zip(ALLOC, w)))
        except Exception as e:  # noqa
            print(f"  {d.date()}: pipeline failed ({type(e).__name__}: {str(e)[:100]}) -> keeping previous weights")
            traceback.print_exc()
            w = w_prev
        targets.append(w)
        w_prev = w
    nr = len(reb)
    nav_m, turn, cost_m, wh = _nav_engine(ret, reb, targets, BT_COST, BT_BAND)
    nav_fi, _, _, _ = _nav_engine(ret, reb, [fi_only] * nr, 0.0, 0.0)
    nav_ew, turn_ew, cost_ew, _ = _nav_engine(ret, reb, [np.full(N, 1.0 / N)] * nr, BT_COST, 0.0)
    navs = {"Model": nav_m, "Fixed-Income only": nav_fi, "Equal-weight (5)": nav_ew}
    for a, nm in (("TEPIX", "TEPIX (B&H)"), ("Gold18", "Gold18 (B&H)"), ("USD", "USD (B&H)")):
        navs[nm] = (px[a] / px[a].iloc[first]).iloc[first:]
    gd = pd.Series(days, index=px.index)
    fi_r = pd.Series(ret["FI"].values, index=px.index)
    bounds = [px.index[t] for t in reb] + [px.index[-1]]
    thr = (1 + FI_MONTHLY) ** (np.diff([b.value for b in bounds]) / 86400e9 / 30.0) - 1
    extra = {"Model": (turn, cost_m), "Equal-weight (5)": (turn_ew, cost_ew)}
    metrics, period = {}, {}
    for nm, nav in navs.items():
        r_ = nav.pct_change().dropna()
        keep = gd.reindex(r_.index) <= 7                       # exclude data-gap rows from vol / Sharpe
        r2, ex = r_[keep], (r_ - fi_r.reindex(r_.index))[keep]
        yrs = max(gd.reindex(r2.index).sum() / 365.0, 1e-6)
        ann = math.sqrt(len(r2) / yrs)
        pr = nav.reindex(bounds).pct_change().dropna().values
        period[nm] = pr
        metrics[nm] = {"ret": float(nav.iloc[-1] - 1), "dd": float((nav / nav.cummax() - 1).min()),
                       "sharpe": float(ex.mean() / ex.std() * ann) if ex.std() > 0 else float("nan"),
                       "vol": float(r2.std() * ann),
                       "hit": float((pr > thr).mean()) if nm in extra else None,
                       "turn": float(np.mean(extra[nm][0])) if nm in extra else None,
                       "cost": float(extra[nm][1]) if nm in extra else None}
    for nm, m in metrics.items():
        print(f"  {nm:20s} ret {m['ret'] * 100:+6.1f}%  maxDD {m['dd'] * 100:6.1f}%  Sharpe {m['sharpe']:+.2f}")
    return {"K": K, "n_reb": nr, "navs": navs, "metrics": metrics, "period": period,
            "reb_dates": [px.index[t] for t in reb], "w_hist": wh, "w_now": None}


# ============================================================
# MAIN
# ============================================================
def main():
    px = demo_market() if DEMO else load_market()
    px = px[px.index >= DATA_START]
    DATA_ASOF["d"] = px.index[-1]
    lag = (datetime.now(TEHRAN).date() - px.index[-1].date()).days
    print(f"Market data last date: {px.index[-1].date()} ({lag} days old)" + ("  <-- STALE, check data source" if lag > 5 else ""))
    oil_df, contracts = demo_oil() if DEMO else load_oil()
    kara = demo_kara(px.index) if DEMO else fetch_kara()
    ext_data = demo_ext_data() if DEMO else load_ext_data()
    ext = ext_views(ext_data)
    if ext.get("xau"):
        print(f"XAU model: Z={ext['xau']['z']:+.2f} mu={ext['xau']['mu']:+.2%} n_eff={ext['xau']['n_eff']}")
    if ext.get("pring"):
        print(f"Pring: stage {ext['pring']['stage']} adj={ext['pring']['adj']}")

    cal = calibrate_models(px)
    print("per-asset forecast scale k:", {a: round(k, 2) for a, k in cal.get("asset_k", {}).items()})
    R = run_pipeline(px, oil_df, contracts, cal, ext, kara)
    final, fs, mu = R["final"], R["fs"], R["mu"]

    chart_portfolio(final, fs, mu, R["liq"], "pf_portfolio.png", rc=R["rc"])
    out = ["pf_portfolio.png"]
    for K in BT_WINDOWS:
        try:
            bt = backtest(px, oil_df, kara, ext_data, K)
            if bt:
                bt["w_now"] = final
                fn = "pf_backtest.png" if K == BT_MONTHS else f"pf_backtest_{K}m.png"
                chart_backtest(bt, fn)
                out.append(fn)
        except Exception as e:  # noqa
            print(f"backtest {K}m failed:", type(e).__name__, e)
            traceback.print_exc()
    chart_fairvalue(R["fvs"], R["vals"], R["suites"], R["extras"], "pf_fairvalue.png")
    chart_valuation(R["series"], R["suites"], R["vals"], "pf_valuation.png")
    chart_oil(oil_df, R["vb"], contracts, R["vals"]["Oil"], "pf_oil.png")
    chart_models(R["mv"], cal, R["rel"], R["vals"], "pf_models.png", ext)
    chart_frontier(mu, R["cov"], R["methods"], R["front"], "pf_frontier.png")
    out += ["pf_fairvalue.png", "pf_valuation.png", "pf_oil.png", "pf_models.png"]
    if chart_diagnostics(cal, "pf_diagnostics.png"):
        out.append("pf_diagnostics.png")
    out.append("pf_frontier.png")

    rcs = R["rc"]
    for a, x in sorted(zip(ALLOC, final), key=lambda t: -t[1]):
        print(f"  {a:12s} {x * 100:5.1f}%   exp 1M {mu[IDX[a]] * 100:+.1f}%" + (f"   risk share {rcs[IDX[a]] * 100:.0f}%" if a != "FI" else ""))
    print(f"Portfolio expected 1M return {fs['mean'] * 100:+.1f}% | median {fs['q50'] * 100:+.1f}% | "
          f"VaR95 {fs['var95'] * 100:.1f}% | P(beat FI funds) {fs['p_beat_fi'] * 100:.0f}%")
    for p in out:
        tg_photo(p)
    print("Done.")


if __name__ == "__main__":
    main()
