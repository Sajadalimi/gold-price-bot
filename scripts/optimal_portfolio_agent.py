"""
SAINVEST_ | Optimal Portfolio Agent
====================================
Runs daily (before 12:00 Tehran time). Independently fetches its own
historical data for:
    1) USD/IRR   (Navasan API)
    2) Gold 18k  (Navasan API, symbol: geram18)
    3) Fixed-Income Fund (صندوق درآمد ثابت) -> deterministic, ~40% annual,
       modeled as the risk-free asset (near-zero volatility).

Expected-return estimation upgrade:
    Instead of a single analytic annualized mean, expected return/vol for
    USD & Gold are estimated via BLOCK-BOOTSTRAP MONTE CARLO simulation
    (preserves autocorrelation & volatility clustering unlike naive iid
    bootstrap), giving a full distribution -> point estimate + 90% CI.

Extra professional statistical diagnostics:
    - 20-day moving-average deviation (% distance + z-score) as a
      mean-reversion signal, consistent with the MA-deviation approach
      used elsewhere in the SAINVEST_ agent suite.
    - Jarque-Bera normality test
    - Ljung-Box autocorrelation test (iid assumption check)
    - Augmented Dickey-Fuller stationarity test
    - Bootstrap confidence interval on the realized Sharpe ratio

It then:
    - Derives the tangency (max-Sharpe) portfolio of USD+Gold using the
      Monte-Carlo expected returns/vols and the fixed-income fund as the
      risk-free rate.
    - Sizes the allocation between [tangency portfolio] and [risk-free
      fixed-income fund] using the Kelly Criterion (full & half Kelly).
    - Computes a full risk-ratio suite: Sharpe, Sortino, Calmar, VaR95,
      CVaR95, Max Drawdown.
    - Runs an 8-year historical backtest of the final recommended
      portfolio vs. 100%-USD / 100%-Gold / 100%-FixedIncome benchmarks.
    - Sends a Persian-language summary + chart(s) to Telegram.

NOTE ON NAVASAN SYMBOL KEYS:
    The exact `item=` symbol keys below (`usd_sell`, `geram18`) follow
    Navasan's commonly-documented naming convention. Cross-check these
    against the symbol keys already used in your existing 18k-gold and
    USD/IRR agents in this repo before the first run, and adjust
    NAVASAN_USD_SYMBOL / NAVASAN_GOLD18_SYMBOL below if they differ.

NOTE ON QUOTA (NAVASAN_API_KEY, 120 req/month total across all agents):
    History is fetched ONCE via ohlcSearch (1 request per asset) and
    cached to CSV in the repo. Every subsequent run only appends the
    latest day (1 request per asset/day). Budget for this agent: ~2
    requests on first run, then ~2/day (~60/month) if run daily -- check
    this against usage from your other Navasan-based agents so you don't
    exceed the 120/month cap.
"""

import os
import datetime as dt
from pathlib import Path

import jdatetime
import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats as sstats
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]
NAVASAN_API_KEY = os.environ["NAVASAN_API_KEY"]

NAVASAN_USD_SYMBOL = "usd_sell"     # confirmed valid symbol on this Navasan account
NAVASAN_GOLD18_SYMBOL = "18ayar"    # corrected: confirmed valid symbol (was "geram18", which doesn't exist)

LOOKBACK_YEARS = 8
FIXED_INCOME_ANNUAL_RETURN = 0.40   # صندوق درآمد ثابت, ~risk-free
TRADING_DAYS_PER_YEAR = 365         # Iranian FX/gold market trades every calendar day

MA_WINDOW = 20                      # 20-day moving average, matches existing SAINVEST_ MA-deviation agents
MC_SIMS = 10_000                    # Monte Carlo paths
MC_HORIZON_DAYS = 365               # 1-year forward horizon
MC_BLOCK_SIZE = 20                  # block-bootstrap block length (preserves autocorrelation/vol clustering)

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)
USD_CACHE = DATA_DIR / "usd_irr_history.csv"
GOLD_CACHE = DATA_DIR / "gold18_history.csv"

TODAY = dt.date.today()
START_DATE = TODAY - dt.timedelta(days=365 * LOOKBACK_YEARS)

NAVASAN_LATEST_URL = "http://api.navasan.tech/latest/"
NAVASAN_HISTORY_URL = "http://api.navasan.tech/ohlcSearch/"


# ----------------------------------------------------------------------------
# DATA FETCH (Navasan, quota-aware caching)
# ----------------------------------------------------------------------------
def _load_cache(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"]).set_index("date")
    return pd.DataFrame(columns=["price"]).astype({"price": float})


def _save_cache(df: pd.DataFrame, path: Path):
    df.reset_index().rename(columns={"index": "date"}).to_csv(path, index=False)


class NavasanSymbolError(Exception):
    """Raised when a configured Navasan symbol key doesn't exist on this account."""
    pass


def _discover_available_symbols() -> list:
    """Hit /latest/ (cheap, always works) and return the real symbol keys
    available on this Navasan account -- used to build a helpful error
    message when a configured symbol name is wrong."""
    try:
        r = requests.get(NAVASAN_LATEST_URL, params={"api_key": NAVASAN_API_KEY}, timeout=15)
        r.raise_for_status()
        raw = r.json()
        if isinstance(raw, dict):
            return sorted(raw.keys())
    except Exception:
        pass
    return []


def fetch_navasan_full_history(symbol: str) -> pd.DataFrame:
    params = {
        "api_key": NAVASAN_API_KEY,
        "item": symbol,
        # Navasan's ohlcSearch expects Jalali (Persian) calendar dates, e.g. "1398-05-17"
        "start": jdatetime.date.fromgregorian(date=START_DATE).strftime("%Y-%m-%d"),
        "end": jdatetime.date.fromgregorian(date=TODAY).strftime("%Y-%m-%d"),
    }
    r = requests.get(NAVASAN_HISTORY_URL, params=params, timeout=30)
    r.raise_for_status()
    raw = r.json()

    if isinstance(raw, dict) and "error" in raw:
        raise NavasanSymbolError(f"Navasan API error for symbol '{symbol}': {raw['error']}")

    def _num(v):
        try:
            return float(str(v).replace(",", ""))
        except (TypeError, ValueError):
            return None

    rows = []

    # Schema A: top-level list of {date/day/time, open/high/low/close/value}
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            date_val = entry.get("date") or entry.get("day") or entry.get("time")
            price_val = entry.get("close") or entry.get("value") or entry.get("price")
            if date_val is not None and _num(price_val) is not None:
                rows.append({"date": date_val, "price": _num(price_val)})

    # Schema B: dict keyed by symbol -> list of records (as originally assumed)
    elif isinstance(raw, dict) and isinstance(raw.get(symbol), list):
        for entry in raw[symbol]:
            if not isinstance(entry, dict):
                continue
            date_val = entry.get("date") or entry.get("day") or entry.get("time")
            price_val = entry.get("close") or entry.get("value") or entry.get("price")
            if date_val is not None and _num(price_val) is not None:
                rows.append({"date": date_val, "price": _num(price_val)})

    # Schema C: dict keyed directly by date string -> {open/high/low/close/value} or scalar
    elif isinstance(raw, dict):
        for date_val, entry in raw.items():
            if isinstance(entry, dict):
                price_val = entry.get("close") or entry.get("value") or entry.get("price")
            else:
                price_val = entry
            n = _num(price_val)
            if n is not None:
                rows.append({"date": date_val, "price": n})

    if not rows:
        if isinstance(raw, dict):
            sample_key = next(iter(raw), None)
            structure_info = (f"dict with {len(raw)} keys, e.g. {list(raw.keys())[:5]}; "
                               f"sample value for '{sample_key}': {repr(raw.get(sample_key))[:300]}")
        elif isinstance(raw, list):
            structure_info = f"list with {len(raw)} items; first item: {repr(raw[0])[:300] if raw else 'EMPTY LIST'}"
        else:
            structure_info = f"unexpected top-level type {type(raw)}: {repr(raw)[:300]}"
        raise NavasanSymbolError(
            f"Could not parse any history rows for symbol '{symbol}' from {NAVASAN_HISTORY_URL}. "
            f"Raw response structure: {structure_info}"
        )

    df = pd.DataFrame(rows)
    df["price"] = df["price"].astype(str).str.replace(",", "").astype(float)

    def _jalali_to_gregorian(s):
        s = str(s).strip()
        try:
            y, m, d = (int(x) for x in s.split("-"))
            return jdatetime.date(y, m, d).togregorian()
        except (ValueError, TypeError):
            return pd.NaT  # already-Gregorian or unparseable -> let pd.to_datetime try next

    converted = df["date"].apply(_jalali_to_gregorian)
    if converted.notna().all():
        df["date"] = pd.to_datetime(converted)
    else:
        # Fallback: dates weren't Jalali after all (schema-dependent) -> parse directly
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    return df.set_index("date").sort_index()


def fetch_navasan_latest(symbol: str) -> float:
    r = requests.get(NAVASAN_LATEST_URL, params={"api_key": NAVASAN_API_KEY}, timeout=15)
    r.raise_for_status()
    raw = r.json()
    if symbol not in raw:
        available = sorted(raw.keys()) if isinstance(raw, dict) else []
        raise NavasanSymbolError(
            f"Symbol '{symbol}' not found in /latest/ response. "
            f"Symbols available on this account: {available}"
        )
    entry = raw[symbol]
    val = entry["value"] if isinstance(entry, dict) else entry
    return float(str(val).replace(",", ""))


def get_asset_history(symbol: str, cache_path: Path) -> pd.DataFrame:
    df = _load_cache(cache_path)
    if df.empty or (TODAY - df.index.max().date()).days > 3:
        df = fetch_navasan_full_history(symbol)
    if df.empty or df.index.max().date() < TODAY:
        df.loc[pd.Timestamp(TODAY)] = fetch_navasan_latest(symbol)
        df = df.sort_index()
    _save_cache(df, cache_path)
    return df


# ----------------------------------------------------------------------------
# BASIC STATS
# ----------------------------------------------------------------------------
def log_returns(series: pd.Series) -> pd.Series:
    return np.log(series / series.shift(1)).dropna()


def annualize_vol(daily_std: float) -> float:
    return daily_std * np.sqrt(TRADING_DAYS_PER_YEAR)


def var_cvar(returns: pd.Series, conf: float = 0.95):
    var = -np.percentile(returns, (1 - conf) * 100)
    cvar = -returns[returns <= -var].mean()
    return var, cvar


def max_drawdown(equity_curve: pd.Series) -> float:
    running_max = equity_curve.cummax()
    return (equity_curve / running_max - 1).min()


def sortino_ratio(returns: pd.Series, rf_daily: float) -> float:
    downside = returns[returns < rf_daily] - rf_daily
    downside_dev = np.sqrt((downside ** 2).mean()) * np.sqrt(TRADING_DAYS_PER_YEAR)
    excess_ann = (1 + returns.mean() - rf_daily) ** TRADING_DAYS_PER_YEAR - 1
    return excess_ann / downside_dev if downside_dev > 0 else np.nan


def sharpe_ratio(ann_return: float, ann_vol: float, rf: float) -> float:
    return (ann_return - rf) / ann_vol if ann_vol > 0 else np.nan


def calmar_ratio(cagr: float, mdd: float) -> float:
    return cagr / abs(mdd) if mdd != 0 else np.nan


# ----------------------------------------------------------------------------
# MONTE CARLO (block-bootstrap) EXPECTED RETURN ESTIMATION
# ----------------------------------------------------------------------------
def block_bootstrap_mc(returns: np.ndarray, n_sims=MC_SIMS, horizon=MC_HORIZON_DAYS,
                        block_size=MC_BLOCK_SIZE, seed=42):
    """
    Simulate `n_sims` forward paths of length `horizon` by resampling
    contiguous blocks of historical daily log-returns (moving-block
    bootstrap). This preserves autocorrelation & volatility clustering,
    unlike plain iid resampling. Returns array of simulated cumulative
    (simple) annual returns, shape (n_sims,).
    """
    rng = np.random.default_rng(seed)
    n = len(returns)
    n_blocks = int(np.ceil(horizon / block_size))
    starts = rng.integers(0, n - block_size, size=(n_sims, n_blocks))
    # gather blocks -> (n_sims, n_blocks, block_size) -> flatten -> trim to horizon
    paths = returns[starts[..., None] + np.arange(block_size)]
    paths = paths.reshape(n_sims, -1)[:, :horizon]
    cum_log = paths.sum(axis=1)
    cum_simple = np.exp(cum_log) - 1
    return cum_simple


def monte_carlo_expected_stats(returns: pd.Series):
    sims = block_bootstrap_mc(returns.values)
    mu_mc = float(np.mean(sims))
    vol_mc = float(np.std(sims))
    ci_low, ci_high = np.percentile(sims, [5, 95])
    return {
        "mu": mu_mc, "vol": vol_mc,
        "ci_low": float(ci_low), "ci_high": float(ci_high),
        "prob_positive": float((sims > 0).mean()),
    }


# ----------------------------------------------------------------------------
# 20-DAY MOVING AVERAGE DEVIATION (mean-reversion signal)
# ----------------------------------------------------------------------------
def ma_deviation(price: pd.Series, window=MA_WINDOW):
    ma = price.rolling(window).mean()
    pct_dev = (price - ma) / ma * 100
    z = (pct_dev - pct_dev.rolling(window * 5, min_periods=window).mean()) / \
        pct_dev.rolling(window * 5, min_periods=window).std()
    return float(pct_dev.iloc[-1]), float(z.iloc[-1])


# ----------------------------------------------------------------------------
# PROFESSIONAL STATISTICAL DIAGNOSTICS
# ----------------------------------------------------------------------------
def diagnostics(returns: pd.Series) -> dict:
    jb_stat, jb_p = sstats.jarque_bera(returns)
    lb = acorr_ljungbox(returns, lags=[10], return_df=True)
    lb_p = float(lb["lb_pvalue"].iloc[0])
    adf_stat, adf_p, *_ = adfuller(returns, autolag="AIC")
    return {
        "jb_p": float(jb_p), "normal": jb_p > 0.05,
        "lb_p": lb_p, "iid": lb_p > 0.05,
        "adf_p": float(adf_p), "stationary": adf_p < 0.05,
    }


def bootstrap_sharpe_ci(returns: pd.Series, rf_daily: float, n_boot=2000, seed=7):
    rng = np.random.default_rng(seed)
    r = returns.values
    n = len(r)
    sharpes = []
    for _ in range(n_boot):
        sample = rng.choice(r, size=n, replace=True)
        ann_ret = (1 + sample.mean()) ** TRADING_DAYS_PER_YEAR - 1
        ann_vol = sample.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        rf_ann = (1 + rf_daily) ** TRADING_DAYS_PER_YEAR - 1
        sharpes.append((ann_ret - rf_ann) / ann_vol if ann_vol > 0 else np.nan)
    sharpes = np.array(sharpes)
    return float(np.nanpercentile(sharpes, 5)), float(np.nanpercentile(sharpes, 95))


# ----------------------------------------------------------------------------
# TANGENCY PORTFOLIO & KELLY SIZING
# ----------------------------------------------------------------------------
def tangency_weights(mu_usd, mu_gold, var_usd, var_gold, cov, rf):
    exu, exg = mu_usd - rf, mu_gold - rf
    num = exu * var_gold - exg * cov
    den = exu * var_gold + exg * var_usd - (exu + exg) * cov
    w_usd = float(np.clip(num / den, 0, 1))
    return w_usd, 1 - w_usd


def portfolio_stats(w_usd, w_gold, mu_usd, mu_gold, var_usd, var_gold, cov):
    ret = w_usd * mu_usd + w_gold * mu_gold
    var = (w_usd ** 2) * var_usd + (w_gold ** 2) * var_gold + 2 * w_usd * w_gold * cov
    return ret, np.sqrt(var)


def kelly_fraction(port_ret, port_vol, rf):
    if port_vol == 0:
        return 0.0
    return float(np.clip((port_ret - rf) / (port_vol ** 2), 0, 1))


# ----------------------------------------------------------------------------
# BACKTEST
# ----------------------------------------------------------------------------
def run_backtest(usd_ret, gold_ret, fi_daily, w_usd_final, w_gold_final, w_fi_final):
    aligned = pd.concat({"usd": usd_ret, "gold": gold_ret}, axis=1).dropna()
    aligned["fi"] = fi_daily
    port = (aligned["usd"] * w_usd_final + aligned["gold"] * w_gold_final + aligned["fi"] * w_fi_final)
    curves = pd.DataFrame({
        "Recommended Portfolio": (1 + port).cumprod(),
        "100% USD": (1 + aligned["usd"]).cumprod(),
        "100% Gold 18k": (1 + aligned["gold"]).cumprod(),
        "100% Fixed Income": (1 + aligned["fi"]).cumprod(),
    })
    return curves, port


def make_backtest_chart(curves: pd.DataFrame, path: Path):
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    for col in curves.columns:
        ax.plot(curves.index, curves[col], label=col, linewidth=1.8)
    ax.set_yscale("log")
    ax.set_title("SAINVEST_ | Optimal Portfolio Backtest (8Y)", fontsize=13)
    ax.set_ylabel("Growth of 1 (log scale)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_mc_chart(usd_sims, gold_sims, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=150)
    axes[0].hist(usd_sims * 100, bins=60, color="#38B6FF", alpha=0.85)
    axes[0].axvline(np.mean(usd_sims) * 100, color="white", linestyle="--", linewidth=1)
    axes[0].set_title("USD | MC 1Y Return Distribution (%)", fontsize=10)
    axes[1].hist(gold_sims * 100, bins=60, color="#F5C242", alpha=0.85)
    axes[1].axvline(np.mean(gold_sims) * 100, color="white", linestyle="--", linewidth=1)
    axes[1].set_title("Gold18k | MC 1Y Return Distribution (%)", fontsize=10)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ----------------------------------------------------------------------------
# TELEGRAM
# ----------------------------------------------------------------------------
def send_telegram_message(text: str):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    for i in range(0, len(text), 4000):
        requests.post(url, data={"chat_id": CHAT_ID, "text": text[i:i + 4000], "parse_mode": "HTML"}, timeout=20)


def send_telegram_photo(path: Path, caption: str = ""):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        requests.post(url, data={"chat_id": CHAT_ID, "caption": caption[:1024]}, files={"photo": f}, timeout=30)


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def main():
    usd_hist = get_asset_history(NAVASAN_USD_SYMBOL, USD_CACHE)["price"]
    gold_hist = get_asset_history(NAVASAN_GOLD18_SYMBOL, GOLD_CACHE)["price"]

    usd_r = log_returns(usd_hist)
    gold_r = log_returns(gold_hist)
    aligned = pd.concat({"usd": usd_r, "gold": gold_r}, axis=1).dropna()

    corr = aligned["usd"].corr(aligned["gold"])

    # --- Monte Carlo expected return/vol (block-bootstrap, 1Y horizon) ---
    mc_usd = monte_carlo_expected_stats(aligned["usd"])
    mc_gold = monte_carlo_expected_stats(aligned["gold"])
    mu_usd, vol_usd = mc_usd["mu"], mc_usd["vol"]
    mu_gold, vol_gold = mc_gold["mu"], mc_gold["vol"]
    var_usd_ann, var_gold_ann = vol_usd ** 2, vol_gold ** 2
    cov_ann = corr * vol_usd * vol_gold

    # --- 20-day MA deviation signal ---
    usd_dev_pct, usd_dev_z = ma_deviation(usd_hist)
    gold_dev_pct, gold_dev_z = ma_deviation(gold_hist)

    # --- Professional statistical diagnostics ---
    diag_usd = diagnostics(aligned["usd"])
    diag_gold = diagnostics(aligned["gold"])

    rf = FIXED_INCOME_ANNUAL_RETURN
    rf_daily = (1 + rf) ** (1 / TRADING_DAYS_PER_YEAR) - 1
    fi_daily_series = pd.Series(rf_daily, index=aligned.index)

    sharpe_ci_usd = bootstrap_sharpe_ci(aligned["usd"], rf_daily)
    sharpe_ci_gold = bootstrap_sharpe_ci(aligned["gold"], rf_daily)

    # --- Tangency portfolio using MC-derived mu/vol ---
    w_usd_tan, w_gold_tan = tangency_weights(mu_usd, mu_gold, var_usd_ann, var_gold_ann, cov_ann, rf)
    tan_ret, tan_vol = portfolio_stats(w_usd_tan, w_gold_tan, mu_usd, mu_gold, var_usd_ann, var_gold_ann, cov_ann)
    tan_sharpe = sharpe_ratio(tan_ret, tan_vol, rf)

    # --- Kelly sizing ---
    f_full = kelly_fraction(tan_ret, tan_vol, rf)
    f_half = f_full / 2

    def final_weights(f):
        return {"usd": f * w_usd_tan, "gold": f * w_gold_tan, "fi": 1 - f}

    full_kelly_w = final_weights(f_full)
    half_kelly_w = final_weights(f_half)

    # --- Backtest (half-Kelly, recommended) ---
    curves, port_daily = run_backtest(aligned["usd"], aligned["gold"], fi_daily_series,
                                       half_kelly_w["usd"], half_kelly_w["gold"], half_kelly_w["fi"])
    n_years = (aligned.index[-1] - aligned.index[0]).days / 365
    cagr = curves["Recommended Portfolio"].iloc[-1] ** (1 / n_years) - 1
    mdd = max_drawdown(curves["Recommended Portfolio"])
    sortino = sortino_ratio(port_daily, rf_daily)
    calmar = calmar_ratio(cagr, mdd)
    var95, cvar95 = var_cvar(port_daily)
    port_ann_vol = annualize_vol(port_daily.std())
    port_ann_ret = (1 + port_daily.mean()) ** TRADING_DAYS_PER_YEAR - 1
    port_sharpe = sharpe_ratio(port_ann_ret, port_ann_vol, rf)
    skew_u, kurt_u = aligned["usd"].skew(), aligned["usd"].kurt()
    skew_g, kurt_g = aligned["gold"].skew(), aligned["gold"].kurt()

    backtest_chart = DATA_DIR / "backtest_chart.png"
    mc_chart = DATA_DIR / "mc_chart.png"
    make_backtest_chart(curves, backtest_chart)
    mc_usd_sims = block_bootstrap_mc(aligned["usd"].values)
    mc_gold_sims = block_bootstrap_mc(aligned["gold"].values)
    make_mc_chart(mc_usd_sims, mc_gold_sims, mc_chart)

    def flag(ok, yes="✅", no="⚠️"):
        return yes if ok else no

    msg = f"""📊 <b>SAINVEST_ | پرتفوی بهینه روزانه</b>
🗓 {TODAY.strftime('%Y-%m-%d')}

<b>پیشنهاد تخصیص (Half-Kelly، محافظه‌کارانه‌تر):</b>
💵 دلار: {half_kelly_w['usd']*100:.1f}٪
🥇 طلای ۱۸ عیار: {half_kelly_w['gold']*100:.1f}٪
🏦 صندوق درآمد ثابت (۴۰٪ بدون ریسک): {half_kelly_w['fi']*100:.1f}٪

<b>حالت تهاجمی (Full-Kelly):</b>
دلار {full_kelly_w['usd']*100:.1f}٪ | طلا {full_kelly_w['gold']*100:.1f}٪ | صندوق {full_kelly_w['fi']*100:.1f}٪

<b>سبد ریسکی بهینه (دلار+طلا، حداکثر شارپ):</b>
دلار {w_usd_tan*100:.1f}٪ / طلا {w_gold_tan*100:.1f}٪ — بازده مورد انتظار {tan_ret*100:.1f}٪، نوسان {tan_vol*100:.1f}٪، شارپ {tan_sharpe:.2f}

<b>🎲 بازده مورد انتظار (مونت‌کارلو، Block-Bootstrap، افق ۱ ساله، {MC_SIMS:,} مسیر):</b>
دلار: {mc_usd['mu']*100:.1f}٪ (۹۰٪ CI: {mc_usd['ci_low']*100:.1f}٪ تا {mc_usd['ci_high']*100:.1f}٪) | احتمال بازده مثبت: {mc_usd['prob_positive']*100:.0f}٪
طلا: {mc_gold['mu']*100:.1f}٪ (۹۰٪ CI: {mc_gold['ci_low']*100:.1f}٪ تا {mc_gold['ci_high']*100:.1f}٪) | احتمال بازده مثبت: {mc_gold['prob_positive']*100:.0f}٪

<b>📏 فاصله از میانگین متحرک ۲۰ روزه:</b>
دلار: {usd_dev_pct:+.2f}٪ (z-score: {usd_dev_z:+.2f})
طلا: {gold_dev_pct:+.2f}٪ (z-score: {gold_dev_z:+.2f})
(|z|>2 یعنی انحراف قابل توجه از میانگین کوتاه‌مدت و احتمال بازگشت به میانگین)

<b>📐 تشخیص‌های آماری حرفه‌ای:</b>
دلار → نرمالیته (JB p={diag_usd['jb_p']:.3f}) {flag(diag_usd['normal'])} | استقلال بازده‌ها (Ljung-Box p={diag_usd['lb_p']:.3f}) {flag(diag_usd['iid'])} | مانایی (ADF p={diag_usd['adf_p']:.3f}) {flag(diag_usd['stationary'])}
طلا → نرمالیته (JB p={diag_gold['jb_p']:.3f}) {flag(diag_gold['normal'])} | استقلال بازده‌ها (Ljung-Box p={diag_gold['lb_p']:.3f}) {flag(diag_gold['iid'])} | مانایی (ADF p={diag_gold['adf_p']:.3f}) {flag(diag_gold['stationary'])}
چولگی/کشیدگی → دلار: {skew_u:.2f}/{kurt_u:.2f} | طلا: {skew_g:.2f}/{kurt_g:.2f}
شارپ با فاصله اطمینان بوت‌استرپ (۹۰٪) → دلار: [{sharpe_ci_usd[0]:.2f}, {sharpe_ci_usd[1]:.2f}] | طلا: [{sharpe_ci_gold[0]:.2f}, {sharpe_ci_gold[1]:.2f}]

<b>همبستگی دلار-طلا:</b> {corr:.2f}

<b>📉 نسبت‌های ریسک پرتفوی پیشنهادی (Half-Kelly):</b>
Sharpe: {port_sharpe:.2f} | Sortino: {sortino:.2f} | Calmar: {calmar:.2f}
VaR 95٪ (روزانه): {var95*100:.2f}٪ | CVaR 95٪: {cvar95*100:.2f}٪ | حداکثر افت (MDD): {mdd*100:.1f}٪

<b>🕰 بک‌تست {LOOKBACK_YEARS} ساله:</b>
CAGR پرتفوی پیشنهادی: {cagr*100:.1f}٪ | رشد کل: {curves['Recommended Portfolio'].iloc[-1]:.2f}x
(مقایسه با ۱۰۰٪ دلار / ۱۰۰٪ طلا / ۱۰۰٪ صندوق در نمودار پیوست)

⚠️ این تحلیل آماری صرفاً جهت اطلاع‌رسانی است و توصیه سرمایه‌گذاری قطعی نیست.
"""
    send_telegram_message(msg)
    send_telegram_photo(backtest_chart, caption="بک‌تست ۸ ساله | SAINVEST_")
    send_telegram_photo(mc_chart, caption="توزیع مونت‌کارلو بازده ۱ ساله | SAINVEST_")


if __name__ == "__main__":
    main()
