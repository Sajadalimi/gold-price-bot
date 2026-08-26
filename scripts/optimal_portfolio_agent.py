"""
SAINVEST_ | Optimal Portfolio Agent (3-Month Forward Recommendation)
=======================================================================
Runs daily (before 12:00 Tehran time). Independently fetches its own
historical data for:
    1) USD/IRR   (Navasan API, symbol: usd_sell)
    2) Gold 18k  (Navasan API, symbol: 18ayar)
    3) Fixed-Income Fund (صندوق درآمد ثابت) -> deterministic, ~40% annual,
       modeled as the risk-free asset (near-zero volatility).

CORE METHODOLOGY (3-month forward outlook):
    Naive trend-extrapolation (plain historical-mean / momentum-based
    forecasting) systematically over/understates expected return when an
    asset is currently far from its fair-value trend -- e.g. after a hot
    run, naive extrapolation keeps assuming the same pace continues. To
    correct this "خطای محاسباتی روند" the agent:

      1. Fits an OLS trend-regression of log(price) vs. time over the
         trailing ~2 years -> long-run drift (slope) + residual series.
      2. Fits an AR(1) mean-reversion model on those residuals -> speed
         of reversion (phi) and current deviation from fair value.
      3. Produces a regression/mean-reversion point forecast for the
         3-month log return: drift*h + (phi**h - 1) * current_deviation.
         (This pulls the forecast down when price is stretched above its
         trend, and up when stretched below it.)
      4. Runs a block-bootstrap MONTE CARLO simulation (10,000 paths,
         90-day horizon) to get the *empirical shape* (vol, skew, tails)
         of 3-month outcomes, then RE-CENTERS that distribution on the
         regression/mean-reversion point forecast from step 3 -- so the
         final expected-return/probability estimates are trend-bias-
         corrected while still reflecting realistic historical volatility.
      5. Cross-checks both of the above against a purely EMPIRICAL
         historical-backtest distribution of realized rolling 3-month
         returns (no model assumptions at all), including a bucketed
         mean-reversion backtest (does |deviation from trend| historically
         predict the sign of the next 3-month move?).

    The 20-day MA deviation and Jarque-Bera / Ljung-Box / ADF diagnostics
    from the earlier version are retained as supporting statistical
    checks.

It then:
    - Derives the tangency (max-Sharpe) 3-month portfolio of USD+Gold
      using the corrected 3-month expected returns/vols and the
      fixed-income fund as the risk-free rate.
    - Sizes the allocation between [tangency portfolio] and [risk-free
      fixed-income fund] using the Kelly Criterion (full & half Kelly).
    - Computes a full risk-ratio suite: Sharpe, Sortino, Calmar, VaR95,
      CVaR95, Max Drawdown.
    - Runs an 8-year historical backtest of the recommended static
      allocation vs. 100%-USD / 100%-Gold / 100%-FixedIncome benchmarks.
    - Sends a Persian-language summary + charts to Telegram.

NOTE ON NAVASAN DATES: ohlcSearch requires Jalali (Persian) calendar
dates for start/end, and returns dates in Jalali too -- both are
converted via `jdatetime`.

NOTE ON QUOTA (NAVASAN_API_KEY, 120 req/month across all agents):
History is cached to CSV; only ~1 request/asset/day after the first run.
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
NAVASAN_GOLD18_SYMBOL = "18ayar"    # confirmed valid symbol on this Navasan account

LOOKBACK_YEARS = 8
FIXED_INCOME_ANNUAL_RETURN = 0.40   # صندوق درآمد ثابت, ~risk-free
TRADING_DAYS_PER_YEAR = 365         # Iranian FX/gold market trades every calendar day

MA_WINDOW = 20                      # short-term MA deviation signal
TREND_LOOKBACK_DAYS = 504           # ~2 years, for the fair-value trend regression
FORECAST_HORIZON_DAYS = 90          # <<< 3-month forward outlook (the ask)
MC_SIMS = 10_000                    # Monte Carlo paths
MC_BLOCK_SIZE = 15                  # block-bootstrap block length (preserves autocorrelation/vol clustering)

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)
USD_CACHE = DATA_DIR / "usd_irr_history.csv"
GOLD_CACHE = DATA_DIR / "gold18_history.csv"

TODAY = dt.date.today()
START_DATE = TODAY - dt.timedelta(days=365 * LOOKBACK_YEARS)

NAVASAN_LATEST_URL = "http://api.navasan.tech/latest/"
NAVASAN_HISTORY_URL = "http://api.navasan.tech/ohlcSearch/"


# ----------------------------------------------------------------------------
# DATA FETCH (Navasan, quota-aware caching, Jalali<->Gregorian handling)
# ----------------------------------------------------------------------------
class NavasanSymbolError(Exception):
    pass


def _load_cache(path: Path) -> pd.DataFrame:
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"]).set_index("date")
    return pd.DataFrame(columns=["price"]).astype({"price": float})


def _save_cache(df: pd.DataFrame, path: Path):
    df.reset_index().rename(columns={"index": "date"}).to_csv(path, index=False)


def _discover_available_symbols() -> list:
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
    if isinstance(raw, list):
        for entry in raw:
            if not isinstance(entry, dict):
                continue
            date_val = entry.get("date") or entry.get("day") or entry.get("time")
            price_val = entry.get("close") or entry.get("value") or entry.get("price")
            if date_val is not None and _num(price_val) is not None:
                rows.append({"date": date_val, "price": _num(price_val)})
    elif isinstance(raw, dict) and isinstance(raw.get(symbol), list):
        for entry in raw[symbol]:
            if not isinstance(entry, dict):
                continue
            date_val = entry.get("date") or entry.get("day") or entry.get("time")
            price_val = entry.get("close") or entry.get("value") or entry.get("price")
            if date_val is not None and _num(price_val) is not None:
                rows.append({"date": date_val, "price": _num(price_val)})
    elif isinstance(raw, dict):
        for date_val, entry in raw.items():
            price_val = entry.get("close") if isinstance(entry, dict) else entry
            n = _num(price_val)
            if n is not None:
                rows.append({"date": date_val, "price": n})

    if not rows:
        if isinstance(raw, dict):
            sample_key = next(iter(raw), None)
            structure_info = (f"dict with {len(raw)} keys, e.g. {list(raw.keys())[:5]}; "
                               f"sample value: {repr(raw.get(sample_key))[:300]}")
        elif isinstance(raw, list):
            structure_info = f"list with {len(raw)} items; first: {repr(raw[0])[:300] if raw else 'EMPTY'}"
        else:
            structure_info = f"type {type(raw)}: {repr(raw)[:300]}"
        raise NavasanSymbolError(
            f"Could not parse history rows for '{symbol}'. Raw structure: {structure_info}")

    df = pd.DataFrame(rows)
    df["price"] = df["price"].astype(str).str.replace(",", "").astype(float)

    def _jalali_to_gregorian(s):
        try:
            y, m, d = (int(x) for x in str(s).strip().split("-"))
            return jdatetime.date(y, m, d).togregorian()
        except (ValueError, TypeError):
            return pd.NaT

    converted = df["date"].apply(_jalali_to_gregorian)
    df["date"] = pd.to_datetime(converted) if converted.notna().all() else pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    return df.set_index("date").sort_index()


def fetch_navasan_latest(symbol: str) -> float:
    r = requests.get(NAVASAN_LATEST_URL, params={"api_key": NAVASAN_API_KEY}, timeout=15)
    r.raise_for_status()
    raw = r.json()
    if symbol not in raw:
        raise NavasanSymbolError(
            f"Symbol '{symbol}' not in /latest/. Available: {sorted(raw.keys()) if isinstance(raw, dict) else []}")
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
# BASIC STATS / RISK RATIOS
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
# TREND / FAIR-VALUE REGRESSION + AR(1) MEAN-REVERSION (trend-bias correction)
# ----------------------------------------------------------------------------
def fit_trend_and_reversion(price: pd.Series, lookback=TREND_LOOKBACK_DAYS):
    """
    OLS fair-value trend: log(price) ~ a + b*t  over trailing `lookback` days.
    AR(1) on residuals: e_t = phi * e_{t-1} + eps  ->  reversion speed `phi`.
    Returns slope (daily log-drift), phi, and current deviation e_t from trend.
    """
    seg = np.log(price.iloc[-lookback:].values)
    t = np.arange(len(seg))
    b, a = np.polyfit(t, seg, 1)  # slope, intercept
    fitted = a + b * t
    resid = seg - fitted
    e_t, e_tm1 = resid[1:], resid[:-1]
    phi = float(np.polyfit(e_tm1, e_t, 1)[0])
    phi = float(np.clip(phi, -0.999, 0.999))
    current_dev = float(resid[-1])
    return {"slope_daily": float(b), "phi": phi, "current_dev": current_dev, "resid_std": float(resid.std())}


def regression_forecast_return(trend: dict, horizon=FORECAST_HORIZON_DAYS) -> float:
    """Trend-bias-corrected point forecast for the log return over `horizon` days."""
    slope, phi, dev = trend["slope_daily"], trend["phi"], trend["current_dev"]
    return slope * horizon + (phi ** horizon - 1) * dev


# ----------------------------------------------------------------------------
# MONTE CARLO (block-bootstrap), recentered on the regression forecast
# ----------------------------------------------------------------------------
def block_bootstrap_log_paths(returns: np.ndarray, n_sims=MC_SIMS, horizon=FORECAST_HORIZON_DAYS,
                               block_size=MC_BLOCK_SIZE, seed=42):
    rng = np.random.default_rng(seed)
    n = len(returns)
    n_blocks = int(np.ceil(horizon / block_size))
    starts = rng.integers(0, n - block_size, size=(n_sims, n_blocks))
    paths = returns[starts[..., None] + np.arange(block_size)]
    paths = paths.reshape(n_sims, -1)[:, :horizon]
    return paths.sum(axis=1)  # cumulative LOG return per simulated path


def mc_corrected_stats(returns: pd.Series, trend: dict, horizon=FORECAST_HORIZON_DAYS):
    """
    Empirical shape from block-bootstrap MC, re-centered on the trend/mean-
    reversion regression forecast so today's momentum doesn't bias the mean.
    """
    raw_log_sims = block_bootstrap_log_paths(returns.values, horizon=horizon)
    raw_mu_log = float(raw_log_sims.mean())
    target_mu_log = regression_forecast_return(trend, horizon)
    shift = target_mu_log - raw_mu_log
    corrected_log_sims = raw_log_sims + shift
    corrected_simple = np.exp(corrected_log_sims) - 1
    raw_simple = np.exp(raw_log_sims) - 1
    ci_low, ci_high = np.percentile(corrected_simple, [5, 95])
    return {
        "mu_raw_mc": float(np.mean(raw_simple)),          # naive, trend-extrapolated (for comparison)
        "mu_corrected": float(np.mean(corrected_simple)), # trend-bias-corrected (used for portfolio construction)
        "vol_corrected": float(np.std(corrected_simple)),
        "ci_low": float(ci_low), "ci_high": float(ci_high),
        "prob_positive": float((corrected_simple > 0).mean()),
        "prob_negative": float((corrected_simple < 0).mean()),
        "sims": corrected_simple,
    }


# ----------------------------------------------------------------------------
# EMPIRICAL HISTORICAL CROSS-CHECK (rolling realized 3-month returns)
# ----------------------------------------------------------------------------
def empirical_rolling_stats(price: pd.Series, horizon=FORECAST_HORIZON_DAYS):
    fwd = (price.shift(-horizon) / price - 1).dropna()
    var95, cvar95 = var_cvar(fwd, 0.95)
    return {
        "mean": float(fwd.mean()), "std": float(fwd.std()),
        "prob_positive": float((fwd > 0).mean()),
        "var95": var95, "cvar95": cvar95,
        "worst": float(fwd.min()), "best": float(fwd.max()), "n_obs": int(len(fwd)),
    }


def mean_reversion_backtest(price: pd.Series, horizon=FORECAST_HORIZON_DAYS, ma_window=60):
    """Historically, does being far above/below the trailing MA predict the
    sign of the subsequent `horizon`-day return? Bucketed backtest."""
    ma = price.rolling(ma_window).mean()
    dev = (price - ma) / ma
    z = (dev - dev.rolling(ma_window * 3, min_periods=ma_window).mean()) / \
        dev.rolling(ma_window * 3, min_periods=ma_window).std()
    fwd = price.shift(-horizon) / price - 1
    df = pd.concat({"z": z, "fwd": fwd}, axis=1).dropna()

    buckets = {
        "بالای میانگین (z>1)": df[df["z"] > 1]["fwd"],
        "نزدیک میانگین (-1<z<1)": df[(df["z"] >= -1) & (df["z"] <= 1)]["fwd"],
        "زیر میانگین (z<-1)": df[df["z"] < -1]["fwd"],
    }
    bucket_means = {k: float(v.mean()) if len(v) else np.nan for k, v in buckets.items()}

    extreme = df[df["z"].abs() > 1]
    hit = (np.sign(extreme["fwd"]) == -np.sign(extreme["z"])).mean() if len(extreme) else np.nan
    return {"bucket_means": bucket_means, "hit_rate": float(hit) if not np.isnan(hit) else None,
            "n_extreme": int(len(extreme))}


# ----------------------------------------------------------------------------
# 20-DAY MOVING AVERAGE DEVIATION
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
    return {"jb_p": float(jb_p), "normal": jb_p > 0.05,
            "lb_p": lb_p, "iid": lb_p > 0.05,
            "adf_p": float(adf_p), "stationary": adf_p < 0.05}


def bootstrap_sharpe_ci(returns: pd.Series, rf_daily: float, n_boot=2000, seed=7):
    rng = np.random.default_rng(seed)
    r = returns.values
    n = len(r)
    sharpes = []
    rf_ann = (1 + rf_daily) ** TRADING_DAYS_PER_YEAR - 1
    for _ in range(n_boot):
        sample = rng.choice(r, size=n, replace=True)
        ann_ret = (1 + sample.mean()) ** TRADING_DAYS_PER_YEAR - 1
        ann_vol = sample.std() * np.sqrt(TRADING_DAYS_PER_YEAR)
        sharpes.append((ann_ret - rf_ann) / ann_vol if ann_vol > 0 else np.nan)
    sharpes = np.array(sharpes)
    return float(np.nanpercentile(sharpes, 5)), float(np.nanpercentile(sharpes, 95))


# ----------------------------------------------------------------------------
# TANGENCY PORTFOLIO & KELLY SIZING (3-month horizon)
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
# BACKTEST (static recommended weights applied over full 8Y history)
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
    ax.set_title("SAINVEST_ | Recommended Portfolio Backtest (8Y)", fontsize=13)
    ax.set_ylabel("Growth of 1 (log scale)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_mc_chart(usd_res, gold_res, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=150)
    axes[0].hist(usd_res["sims"] * 100, bins=60, color="#38B6FF", alpha=0.85, label="Corrected")
    axes[0].axvline(usd_res["mu_corrected"] * 100, color="white", linestyle="--", linewidth=1.2)
    axes[0].axvline(usd_res["mu_raw_mc"] * 100, color="#FF6B6B", linestyle=":", linewidth=1.2, label="Raw MC (trend)")
    axes[0].set_title("USD | 3M Return Distribution (%)", fontsize=10)
    axes[0].legend(fontsize=7)
    axes[1].hist(gold_res["sims"] * 100, bins=60, color="#F5C242", alpha=0.85, label="Corrected")
    axes[1].axvline(gold_res["mu_corrected"] * 100, color="white", linestyle="--", linewidth=1.2)
    axes[1].axvline(gold_res["mu_raw_mc"] * 100, color="#FF6B6B", linestyle=":", linewidth=1.2, label="Raw MC (trend)")
    axes[1].set_title("Gold18k | 3M Return Distribution (%)", fontsize=10)
    axes[1].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def make_reversion_chart(usd_bt, gold_bt, path: Path):
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    labels = list(usd_bt["bucket_means"].keys())
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, [usd_bt["bucket_means"][k] * 100 for k in labels], w, label="USD", color="#38B6FF")
    ax.bar(x + w / 2, [gold_bt["bucket_means"][k] * 100 for k in labels], w, label="Gold18k", color="#F5C242")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_ylabel("Avg forward 3M return (%)")
    ax.set_title("Mean-Reversion Backtest: forward 3M return by MA-deviation bucket", fontsize=10)
    ax.legend()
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

    # --- Trend / fair-value regression + AR(1) mean-reversion (trend-bias fix) ---
    trend_usd = fit_trend_and_reversion(usd_hist)
    trend_gold = fit_trend_and_reversion(gold_hist)

    # --- 3-month Monte Carlo, recentered on the regression forecast ---
    mc_usd = mc_corrected_stats(aligned["usd"], trend_usd)
    mc_gold = mc_corrected_stats(aligned["gold"], trend_gold)

    # --- Empirical historical cross-check (rolling realized 3M returns) ---
    emp_usd = empirical_rolling_stats(usd_hist)
    emp_gold = empirical_rolling_stats(gold_hist)

    # --- Mean-reversion bucket backtest ---
    revbt_usd = mean_reversion_backtest(usd_hist)
    revbt_gold = mean_reversion_backtest(gold_hist)

    # --- 20-day MA deviation signal ---
    usd_dev_pct, usd_dev_z = ma_deviation(usd_hist)
    gold_dev_pct, gold_dev_z = ma_deviation(gold_hist)

    # --- Diagnostics ---
    diag_usd = diagnostics(aligned["usd"])
    diag_gold = diagnostics(aligned["gold"])

    rf_annual = FIXED_INCOME_ANNUAL_RETURN
    rf_daily = (1 + rf_annual) ** (1 / TRADING_DAYS_PER_YEAR) - 1
    rf_3m = (1 + rf_annual) ** (FORECAST_HORIZON_DAYS / 365) - 1
    fi_daily_series = pd.Series(rf_daily, index=aligned.index)

    sharpe_ci_usd = bootstrap_sharpe_ci(aligned["usd"], rf_daily)
    sharpe_ci_gold = bootstrap_sharpe_ci(aligned["gold"], rf_daily)

    # --- Tangency portfolio using CORRECTED 3-month mu/vol ---
    mu_usd_3m, vol_usd_3m = mc_usd["mu_corrected"], mc_usd["vol_corrected"]
    mu_gold_3m, vol_gold_3m = mc_gold["mu_corrected"], mc_gold["vol_corrected"]
    var_usd_3m, var_gold_3m = vol_usd_3m ** 2, vol_gold_3m ** 2
    cov_3m = corr * vol_usd_3m * vol_gold_3m

    w_usd_tan, w_gold_tan = tangency_weights(mu_usd_3m, mu_gold_3m, var_usd_3m, var_gold_3m, cov_3m, rf_3m)
    tan_ret, tan_vol = portfolio_stats(w_usd_tan, w_gold_tan, mu_usd_3m, mu_gold_3m, var_usd_3m, var_gold_3m, cov_3m)
    tan_sharpe_3m = sharpe_ratio(tan_ret, tan_vol, rf_3m)

    f_full = kelly_fraction(tan_ret, tan_vol, rf_3m)
    f_half = f_full / 2

    def final_weights(f):
        return {"usd": f * w_usd_tan, "gold": f * w_gold_tan, "fi": 1 - f}

    full_kelly_w = final_weights(f_full)
    half_kelly_w = final_weights(f_half)

    # --- Backtest (half-Kelly recommended weights, applied over full 8Y history) ---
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
    port_sharpe = sharpe_ratio(port_ann_ret, port_ann_vol, rf_annual)
    skew_u, kurt_u = aligned["usd"].skew(), aligned["usd"].kurt()
    skew_g, kurt_g = aligned["gold"].skew(), aligned["gold"].kurt()

    backtest_chart = DATA_DIR / "backtest_chart.png"
    mc_chart = DATA_DIR / "mc_chart.png"
    reversion_chart = DATA_DIR / "mean_reversion_backtest.png"
    make_backtest_chart(curves, backtest_chart)
    make_mc_chart(mc_usd, mc_gold, mc_chart)
    make_reversion_chart(revbt_usd, revbt_gold, reversion_chart)

    def flag(ok, yes="✅", no="⚠️"):
        return yes if ok else no

    def hit_txt(h):
        return f"{h*100:.0f}٪" if h is not None else "داده کافی نیست"

    msg = f"""📊 <b>SAINVEST_ | پرتفوی پیشنهادی ۳ ماه آینده</b>
🗓 {TODAY.strftime('%Y-%m-%d')}

<b>پیشنهاد تخصیص (Half-Kelly، محافظه‌کارانه‌تر):</b>
💵 دلار: {half_kelly_w['usd']*100:.1f}٪
🥇 طلای ۱۸ عیار: {half_kelly_w['gold']*100:.1f}٪
🏦 صندوق درآمد ثابت (۴۰٪ بدون ریسک): {half_kelly_w['fi']*100:.1f}٪

<b>حالت تهاجمی (Full-Kelly):</b>
دلار {full_kelly_w['usd']*100:.1f}٪ | طلا {full_kelly_w['gold']*100:.1f}٪ | صندوق {full_kelly_w['fi']*100:.1f}٪

<b>سبد ریسکی بهینه ۳ ماهه (دلار+طلا، حداکثر شارپ):</b>
دلار {w_usd_tan*100:.1f}٪ / طلا {w_gold_tan*100:.1f}٪ — بازده مورد انتظار ۳ ماهه (تصحیح‌شده) {tan_ret*100:.1f}٪، نوسان {tan_vol*100:.1f}٪، شارپ {tan_sharpe_3m:.2f}

<b>🎯 بازده مورد انتظار ۳ ماهه (مونت‌کارلوی تصحیح‌شده با روند/بازگشت به میانگین):</b>
دلار: {mu_usd_3m*100:+.1f}٪ (۹۰٪ CI: {mc_usd['ci_low']*100:+.1f}٪ تا {mc_usd['ci_high']*100:+.1f}٪) | احتمال صعود: {mc_usd['prob_positive']*100:.0f}٪ | احتمال نزول: {mc_usd['prob_negative']*100:.0f}٪
   (بدون تصحیح روند، مونت‌کارلوی خام {mc_usd['mu_raw_mc']*100:+.1f}٪ می‌داد — تفاوت = اثر تصحیح fair-value)
طلا: {mu_gold_3m*100:+.1f}٪ (۹۰٪ CI: {mc_gold['ci_low']*100:+.1f}٪ تا {mc_gold['ci_high']*100:+.1f}٪) | احتمال صعود: {mc_gold['prob_positive']*100:.0f}٪ | احتمال نزول: {mc_gold['prob_negative']*100:.0f}٪
   (بدون تصحیح روند، مونت‌کارلوی خام {mc_gold['mu_raw_mc']*100:+.1f}٪ می‌داد)

<b>📐 مدل رگرسیون Fair-Value + بازگشت به میانگین (AR1):</b>
دلار → سرعت بازگشت (phi): {trend_usd['phi']:.2f} | انحراف فعلی از روند: {trend_usd['current_dev']*100:+.1f}٪
طلا → سرعت بازگشت (phi): {trend_gold['phi']:.2f} | انحراف فعلی از روند: {trend_gold['current_dev']*100:+.1f}٪

<b>📏 فاصله از میانگین متحرک ۲۰ روزه:</b>
دلار: {usd_dev_pct:+.2f}٪ (z: {usd_dev_z:+.2f}) | طلا: {gold_dev_pct:+.2f}٪ (z: {gold_dev_z:+.2f})

<b>🕰 بک‌تست تاریخی بازده واقعی ۳ ماهه ({emp_usd['n_obs']} مشاهده):</b>
دلار → میانگین واقعی: {emp_usd['mean']*100:+.1f}٪ | احتمال صعود تاریخی: {emp_usd['prob_positive']*100:.0f}٪ | بدترین/بهترین: {emp_usd['worst']*100:.0f}٪ / {emp_usd['best']*100:.0f}٪ | VaR95: {emp_usd['var95']*100:.1f}٪
طلا → میانگین واقعی: {emp_gold['mean']*100:+.1f}٪ | احتمال صعود تاریخی: {emp_gold['prob_positive']*100:.0f}٪ | بدترین/بهترین: {emp_gold['worst']*100:.0f}٪ / {emp_gold['best']*100:.0f}٪ | VaR95: {emp_gold['var95']*100:.1f}٪

<b>🔁 بک‌تست بازگشت به میانگین (نرخ اصابت پیش‌بینی جهت، وقتی |z|>1):</b>
دلار: {hit_txt(revbt_usd['hit_rate'])} از {revbt_usd['n_extreme']} مورد | طلا: {hit_txt(revbt_gold['hit_rate'])} از {revbt_gold['n_extreme']} مورد

<b>📐 تشخیص‌های آماری:</b>
دلار → نرمالیته(p={diag_usd['jb_p']:.3f}){flag(diag_usd['normal'])} استقلال(p={diag_usd['lb_p']:.3f}){flag(diag_usd['iid'])} مانایی(p={diag_usd['adf_p']:.3f}){flag(diag_usd['stationary'])} | چولگی/کشیدگی: {skew_u:.2f}/{kurt_u:.2f}
طلا → نرمالیته(p={diag_gold['jb_p']:.3f}){flag(diag_gold['normal'])} استقلال(p={diag_gold['lb_p']:.3f}){flag(diag_gold['iid'])} مانایی(p={diag_gold['adf_p']:.3f}){flag(diag_gold['stationary'])} | چولگی/کشیدگی: {skew_g:.2f}/{kurt_g:.2f}
شارپ سالانه با CI بوت‌استرپ ۹۰٪ → دلار: [{sharpe_ci_usd[0]:.2f},{sharpe_ci_usd[1]:.2f}] | طلا: [{sharpe_ci_gold[0]:.2f},{sharpe_ci_gold[1]:.2f}]

<b>همبستگی دلار-طلا:</b> {corr:.2f}

<b>📉 نسبت‌های ریسک پرتفوی پیشنهادی:</b>
Sharpe: {port_sharpe:.2f} | Sortino: {sortino:.2f} | Calmar: {calmar:.2f}
VaR95 (روزانه): {var95*100:.2f}٪ | CVaR95: {cvar95*100:.2f}٪ | حداکثر افت تاریخی (MDD): {mdd*100:.1f}٪

<b>بک‌تست {LOOKBACK_YEARS} ساله همین تخصیص:</b> CAGR {cagr*100:.1f}٪ | رشد کل {curves['Recommended Portfolio'].iloc[-1]:.2f}x

⚠️ این تحلیل آماری صرفاً جهت اطلاع‌رسانی است و توصیه سرمایه‌گذاری قطعی نیست.
"""
    send_telegram_message(msg)
    send_telegram_photo(backtest_chart, caption="بک‌تست ۸ ساله تخصیص پیشنهادی | SAINVEST_")
    send_telegram_photo(mc_chart, caption="توزیع مونت‌کارلوی ۳ ماهه (تصحیح‌شده) | SAINVEST_")
    send_telegram_photo(reversion_chart, caption="بک‌تست بازگشت به میانگین | SAINVEST_")


if __name__ == "__main__":
    main()
