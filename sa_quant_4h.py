"""
SA QUANT 1D — ایجنت تحلیل روزانه طلا / نقره / نفت (Mean-Reversion + Trend Breakout روی مرکز ثقل و باندهای انحراف معیار ±1σ ±2σ ±3σ)

اجرا در GitHub Actions با سکرت‌های BOT_TOKEN و CHAT_ID.
متغیرهای محیطی اختیاری:
  SEND_MODE   = always (پیش‌فرض: گزارش روزانه همه دارایی‌ها) | signals (فقط سیگنال فعال)
  DRY_RUN     = 1  → فقط ذخیره فایل‌ها، بدون ارسال به تلگرام
  OPTUNA_TRIALS, WF_TRIALS, COST_BPS_PER_SIDE, SLIPPAGE_BPS_PER_SIDE
"""
import os
import html
import json
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import optuna
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import requests
import arabic_reshaper
from bidi.algorithm import get_display

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "reports"
OUT.mkdir(exist_ok=True)

ASSETS = {
    "GOLD": {"ticker": "GC=F", "name": "طلا"},
    "SILVER": {"ticker": "SI=F", "name": "نقره"},
    "OIL": {"ticker": "CL=F", "name": "نفت خام WTI"},
}

# ---------------------------------------------------------------- تنظیمات
HISTORY_PERIOD = "10y"
BAR_HOURS = 24
BAND_LEVELS = (1, 2, 3)          # باندها در فاصله ±1σ ، ±2σ ، ±3σ از مرکز
TRAIN_RATIO = 0.70
CONTEXT_BARS = 450               # کندل‌های قبل از دوره تست برای گرم‌شدن اندیکاتورها (باید از warm-up بیشتر باشد)
MIN_BARS = 800
OPTUNA_TRIALS = int(os.getenv("OPTUNA_TRIALS", "60"))
WF_TRIALS = int(os.getenv("WF_TRIALS", "20"))
COST_BPS_PER_SIDE = float(os.getenv("COST_BPS_PER_SIDE", "2.0"))
SLIPPAGE_BPS_PER_SIDE = float(os.getenv("SLIPPAGE_BPS_PER_SIDE", "1.0"))
MIN_TRAIN_TRADES = 20
MIN_OOS_TRADES = 6
MAX_SIGNAL_AGE_H = 40.0          # سیگنال قدیمی‌تر از این (مثلاً آخر هفته) معتبر نیست
SEND_MODE = os.getenv("SEND_MODE", "always").lower()
DRY_RUN = os.getenv("DRY_RUN", "0") == "1"

TRADE_COLS = [
    "entry_time", "exit_time", "direction", "entry", "exit", "stop", "target",
    "gross_return", "net_return", "R_multiple", "exit_reason", "signal_type",
]


# ---------------------------------------------------------------- داده
def normalize_yf_columns(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).title() for c in df.columns]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Yahoo Finance columns missing: {missing}")
    return df[needed].copy()


def download_daily(ticker, retries=3):
    last_err = None
    for attempt in range(retries):
        try:
            raw = yf.download(
                ticker, period=HISTORY_PERIOD, interval="1d",
                auto_adjust=False, progress=False, threads=False
            )
            if raw is not None and not raw.empty:
                return raw
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"No Yahoo Finance data for {ticker} after {retries} tries: {last_err}")


def clean_daily(raw):
    """کندل روزانه؛ ایندکس = تاریخ شروع کندل (UTC)."""
    raw = normalize_yf_columns(raw).dropna(subset=["Open", "High", "Low", "Close"])
    raw = raw[(raw[["Open", "High", "Low", "Close"]] > 0).all(axis=1) & (raw["High"] >= raw["Low"])]
    raw.index = pd.to_datetime(raw.index)
    raw.index = raw.index.tz_localize("UTC") if raw.index.tz is None else raw.index.tz_convert("UTC")
    raw.index = raw.index.normalize()
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()
    return raw.astype(float)


def fetch_data(ticker):
    bars = clean_daily(download_daily(ticker))

    # فقط کندل‌های کاملاً بسته‌شده: کندل امروز (UTC) هنوز در حال شکل‌گیری است
    today = pd.Timestamp.now(tz="UTC").normalize()
    bars = bars.loc[bars.index < today]

    if len(bars) < MIN_BARS:
        raise RuntimeError(
            f"Only {len(bars)} completed daily bars for {ticker}; need >= {MIN_BARS} for reliable optimization."
        )
    return bars


# ---------------------------------------------------------------- اندیکاتورها
def warmup_bars(p):
    return int(2 * max(int(p["center_len"]), int(p["atr_len"]), int(p["trend_len"])))


def calc_indicators(df, p):
    x = df.copy()
    length = int(p["center_len"])
    atr_len = int(p["atr_len"])
    trend_len = int(p["trend_len"])
    rev_k = float(p["rev_k"])
    trend_k = float(p["trend_k"])

    close = x["Close"]
    # مرکز ثقل = میانگین متحرک ساده؛ فاصله باندها = انحراف معیار قیمت در همان پنجره
    x["center"] = close.rolling(length).mean()
    x["sd"] = close.rolling(length).std(ddof=0)
    for k in BAND_LEVELS:
        x[f"u{k}"] = x["center"] + k * x["sd"]
        x[f"l{k}"] = x["center"] - k * x["sd"]

    prev_close = close.shift(1)
    tr = pd.concat([
        x["High"] - x["Low"],
        (x["High"] - prev_close).abs(),
        (x["Low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    x["atr"] = tr.ewm(alpha=1 / atr_len, adjust=False).mean()     # فقط برای حد ضرر / اندازه ریسک

    x["trend"] = close.ewm(span=trend_len, adjust=False).mean()
    x["trend_slope"] = x["trend"].diff(3)
    x["zscore"] = (close - x["center"]) / x["sd"].replace(0, np.nan)   # فاصله از مرکز بر حسب σ

    up_rev, lo_rev = x["center"] + rev_k * x["sd"], x["center"] - rev_k * x["sd"]
    up_trd, lo_trd = x["center"] + trend_k * x["sd"], x["center"] - trend_k * x["sd"]

    # فقط پس از گرم‌شدن اندیکاتورها سیگنال معتبر است
    valid = pd.Series(np.arange(len(x)) >= warmup_bars(p), index=x.index)

    # زیرسیستم بازگشتی: لمس باند ±rev_k σ و بسته‌شدن مجدد داخل باند با کندل تأییدکننده
    rev_long = valid & (x["Low"] <= lo_rev) & (close > lo_rev) & (close > x["Open"])
    rev_short = valid & (x["High"] >= up_rev) & (close < up_rev) & (close < x["Open"])

    # زیرسیستم روندی: عبور close از باند ±trend_k σ هم‌جهت با شیب روند
    trend_long = valid & (close > up_trd) & (prev_close <= up_trd.shift(1)) & (x["trend_slope"] > 0)
    trend_short = valid & (close < lo_trd) & (prev_close >= lo_trd.shift(1)) & (x["trend_slope"] < 0)

    x["signal"] = 0
    x.loc[rev_long, "signal"] = 1
    x.loc[rev_short, "signal"] = -1
    x.loc[trend_long, "signal"] = 1       # سیگنال روندی اولویت دارد
    x.loc[trend_short, "signal"] = -1
    x["signal_type"] = np.select(
        [(trend_long | trend_short).values, (rev_long | rev_short).values],
        ["TREND_BREAKOUT", "MEAN_REVERSION"], default="NONE",
    )
    return x


# ---------------------------------------------------------------- بک‌تست
def backtest(df, p, cost_bps=COST_BPS_PER_SIDE, slippage_bps=SLIPPAGE_BPS_PER_SIDE):
    """
    ورود: open کندل بعد از کندل سیگنال. خروج: حد ضرر / حد سود / خروج زمانی.
    اگر در یک کندل هر دو لمس شوند، حد ضرر فرض می‌شود. گپ‌ها با قیمت open پر می‌شوند.
    معاملاتی که قبل از پایان داده به نتیجه نرسیده‌اند ثبت نمی‌شوند (عدم سوگیری).
    """
    x = calc_indicators(df, p)
    n = len(x)
    O = x["Open"].to_numpy(float)
    H = x["High"].to_numpy(float)
    L = x["Low"].to_numpy(float)
    C = x["Close"].to_numpy(float)
    sigs = x["signal"].to_numpy(int)
    atrs = x["atr"].to_numpy(float)
    stypes = x["signal_type"].to_numpy(str)
    idx = x.index

    round_trip_cost = 2 * (cost_bps + slippage_bps) / 10000.0
    max_hold = int(p.get("max_hold", 15))
    sl_atr = float(p["sl_atr"])
    rr = float(p["rr"])

    trades = []
    i = 1
    while i < n:
        s = int(sigs[i - 1])
        atr = atrs[i - 1]
        if s == 0 or not np.isfinite(atr) or atr <= 0:
            i += 1
            continue

        entry = O[i]
        sl_dist = sl_atr * atr
        stop = entry - s * sl_dist
        target = entry + s * rr * sl_dist

        exit_i, exit_price, reason = None, None, "TIME_EXIT"
        for j in range(i, min(i + max_hold, n - 1) + 1):
            if s == 1:
                if L[j] <= stop:
                    exit_i, exit_price, reason = j, min(stop, O[j]), "STOP"
                    break
                if H[j] >= target:
                    exit_i, exit_price, reason = j, max(target, O[j]), "TARGET"
                    break
            else:
                if H[j] >= stop:
                    exit_i, exit_price, reason = j, max(stop, O[j]), "STOP"
                    break
                if L[j] <= target:
                    exit_i, exit_price, reason = j, min(target, O[j]), "TARGET"
                    break

        if exit_i is None:
            if i + max_hold > n - 1:      # هنوز فرصت max_hold کامل نشده → معامله ناتمام
                break
            exit_i, exit_price = i + max_hold, C[i + max_hold]

        gross = s * (exit_price - entry) / entry
        net = gross - round_trip_cost
        trades.append({
            "entry_time": idx[i], "exit_time": idx[exit_i],
            "direction": "LONG" if s == 1 else "SHORT",
            "entry": entry, "exit": float(exit_price), "stop": stop, "target": target,
            "gross_return": gross, "net_return": net,
            "R_multiple": net / (sl_dist / entry),
            "exit_reason": reason, "signal_type": str(stypes[i - 1]),
        })
        i = exit_i + 1

    return pd.DataFrame(trades, columns=TRADE_COLS), x


def span_years(df):
    if len(df) < 2:
        return 0.0
    return max((df.index[-1] - df.index[0]).total_seconds() / (365.25 * 86400), 1e-9)


def performance_metrics(trades, years=None):
    empty = {
        "trades": 0, "win_rate": np.nan, "profit_factor": 0.0, "expectancy": 0.0,
        "avg_R": 0.0, "sharpe": 0.0, "sortino": 0.0, "max_drawdown": 0.0, "net_return": 0.0,
    }
    if trades is None or trades.empty:
        return empty

    r = trades["net_return"].astype(float).to_numpy()
    wins = r[r > 0].sum()
    losses = abs(r[r < 0].sum())
    pf = wins / losses if losses > 0 else (10.0 if wins > 0 else 0.0)
    pf = min(float(pf), 10.0)

    equity = np.concatenate([[1.0], np.cumprod(1 + r)])
    dd = equity / np.maximum.accumulate(equity) - 1

    # Sharpe روی بازده هر معامله، سالانه‌شده با تعداد معامله در سال (نه sqrt(252))
    per_year = len(r) / years if years and years > 0 else float(len(r))
    std = r.std(ddof=1) if len(r) > 1 else 0.0
    downside = np.sqrt(np.mean(np.minimum(r, 0.0) ** 2))
    sharpe = r.mean() / std * np.sqrt(per_year) if std > 0 else 0.0
    sortino = r.mean() / downside * np.sqrt(per_year) if downside > 0 else 0.0

    return {
        "trades": int(len(r)),
        "win_rate": float((r > 0).mean()),
        "profit_factor": pf,
        "expectancy": float(r.mean()),
        "avg_R": float(trades["R_multiple"].mean()),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": float(abs(dd.min())),
        "net_return": float(equity[-1] - 1),
    }


# ---------------------------------------------------------------- بهینه‌سازی
def objective_factory(train):
    years = span_years(train)

    def objective(trial):
        p = {
            "center_len": trial.suggest_int("center_len", 10, 80, step=5),
            "atr_len": trial.suggest_int("atr_len", 10, 25),
            "trend_len": trial.suggest_int("trend_len", 30, 200, step=10),
            "rev_k": trial.suggest_categorical("rev_k", [2, 3]),       # باند بازگشتی: ±2σ یا ±3σ
            "trend_k": trial.suggest_categorical("trend_k", [1, 2]),   # باند شکست روندی: ±1σ یا ±2σ
            "sl_atr": trial.suggest_float("sl_atr", 1.0, 3.5),
            "rr": trial.suggest_float("rr", 0.8, 3.2),
            "max_hold": trial.suggest_int("max_hold", 5, 30, step=5),
        }
        trades, _ = backtest(train, p)
        m = performance_metrics(trades, years)
        if m["trades"] < MIN_TRAIN_TRADES:
            return -5.0

        pf_score = min(m["profit_factor"], 3.0)
        dd_penalty = min(m["max_drawdown"], 0.80)
        score = (
            0.40 * np.tanh(m["sharpe"] / 2.0)
            + 0.30 * np.tanh(pf_score - 1.0)
            + 0.20 * np.tanh(m["expectancy"] * 100)
            - 0.35 * dd_penalty
        )
        if m["profit_factor"] < 1.0:
            score -= 0.5
        return float(score)

    return objective


def optimize_params(data, trials=OPTUNA_TRIALS, seed=42):
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective_factory(data), n_trials=trials, show_progress_bar=False)
    return study.best_params, float(study.best_value)


def score_on_holdout(train, test, params):
    """معیارهای خارج از نمونه؛ فقط معاملاتی که ورودشان داخل دوره تست است."""
    context = pd.concat([train.tail(CONTEXT_BARS), test])
    trades, _ = backtest(context, params)
    trades = trades[trades["entry_time"] >= test.index[0]].reset_index(drop=True)
    return performance_metrics(trades, span_years(test))


def walk_forward_test(data, folds=3):
    """Expanding-window: هر فولد فقط با گذشته خودش بهینه می‌شود."""
    n = len(data)
    first_train = int(n * 0.50)
    fold_size = max(1, (n - first_train) // folds)
    rows = []
    for k in range(folds):
        train_end = first_train + k * fold_size
        test_end = n if k == folds - 1 else min(n, train_end + fold_size)
        if train_end < 500 or test_end - train_end < 60:
            continue
        train, test = data.iloc[:train_end], data.iloc[train_end:test_end]
        try:
            p, _ = optimize_params(train, trials=WF_TRIALS, seed=100 + k)
            rows.append({"fold": k + 1, **score_on_holdout(train, test, p)})
        except Exception as exc:  # noqa: BLE001
            print(f"Walk-forward fold {k + 1} failed: {exc}")
    return pd.DataFrame(rows)


def wf_summary(wf):
    if wf is None or wf.empty:
        return {"folds": 0, "positive": 0, "median_pf": np.nan, "trades": 0}
    return {
        "folds": int(len(wf)),
        "positive": int((wf["expectancy"] > 0).sum()),
        "median_pf": float(wf["profit_factor"].median()),
        "trades": int(wf["trades"].sum()),
    }


def validate_model(oos, wfs):
    reasons = []
    if oos["trades"] < MIN_OOS_TRADES:
        reasons.append(f"تعداد معاملات خارج از نمونه کم است ({oos['trades']})")
    if oos["profit_factor"] <= 1.0:
        reasons.append("Profit Factor خارج از نمونه ≤ 1")
    if oos["expectancy"] <= 0:
        reasons.append("امید ریاضی خارج از نمونه منفی")
    if wfs["folds"] and wfs["positive"] / wfs["folds"] < 0.5:
        reasons.append("کمتر از نیمی از فولدهای Walk-Forward سودده‌اند")
    return len(reasons) == 0, reasons


# ---------------------------------------------------------------- سیگنال فعلی
NO_SIGNAL = {
    "side": "NO TRADE", "entry_low": np.nan, "entry_high": np.nan, "stop": np.nan,
    "target1": np.nan, "target2": np.nan, "confidence": 0, "signal_type": "NONE", "note": "",
}


def latest_signal(ind, params, bar_end, now):
    row = ind.iloc[-1]
    signal = int(row["signal"])
    if signal == 0:
        return dict(NO_SIGNAL)

    age_h = (now - bar_end).total_seconds() / 3600.0
    if age_h > MAX_SIGNAL_AGE_H:
        return {**NO_SIGNAL, "note": f"آخرین کندل {age_h:.0f} ساعت پیش بسته شده (بازار بسته/داده قدیمی)"}

    close = float(row["Close"])
    atr = float(row["atr"])
    sl_dist = float(params["sl_atr"]) * atr          # دقیقاً مطابق بک‌تست
    tp_dist = float(params["rr"]) * sl_dist

    slope_agrees = (row["trend_slope"] > 0) if signal == 1 else (row["trend_slope"] < 0)
    band_clear = abs(float(row["zscore"])) >= 0.5
    confidence = 5 + int(slope_agrees) * 2 + int(band_clear)
    return {
        "side": "BUY" if signal == 1 else "SELL",
        "entry_low": close - 0.10 * atr, "entry_high": close + 0.10 * atr,
        "stop": close - signal * sl_dist,
        "target1": close + signal * tp_dist,
        "target2": close + signal * 1.5 * tp_dist,
        "confidence": min(confidence, 8),
        "signal_type": str(row["signal_type"]), "note": "",
    }


# ---------------------------------------------------------------- نمودار
def setup_fonts():
    avail = {f.name for f in font_manager.fontManager.ttflist}
    for name in ["Vazirmatn", "Vazir", "Noto Naskh Arabic", "Noto Sans Arabic", "DejaVu Sans"]:
        if name in avail:
            plt.rcParams["font.family"] = name
            return name
    return "DejaVu Sans"


def shape_arabic(text):
    """شکل‌دهی متن فارسی برای Matplotlib."""
    try:
        return get_display(arabic_reshaper.reshape(str(text)))
    except Exception:  # noqa: BLE001
        return str(text)


def fmt_price(v):
    return "—" if v is None or not np.isfinite(v) else f"{v:,.2f}"


def fmt_pct(v):
    return "N/A" if v is None or not np.isfinite(v) else f"{v:.1%}"


def band_position(z):
    """موقعیت قیمت نسبت به باندهای ±1σ ±2σ ±3σ."""
    if not np.isfinite(z):
        return "نامشخص"
    a = abs(z)
    sign = "+" if z >= 0 else "-"
    if a < 1:
        return f"بین مرکز و {sign}1σ"
    if a < 2:
        return f"بین {sign}1σ و {sign}2σ"
    if a < 3:
        return f"بین {sign}2σ و {sign}3σ"
    return f"فراتر از {sign}3σ"


def fmt_pf(v):
    return ">10" if v >= 10 else f"{v:.2f}"


CREAM, INK, GRID = "#FBF7EE", "#1F2933", "#D8D2C4"
UP, DOWN, GOLD, BLUE = "#2E8B6E", "#C0453A", "#B8860B", "#2F5D8C"


def create_chart(asset, ind, signal, oos, wfs, ok, reasons, params, out_path):
    setup_fonts()
    view = ind.tail(130).copy()
    m = len(view)
    xs = np.arange(m)

    fig = plt.figure(figsize=(15, 12.5), facecolor=CREAM)
    gs = fig.add_gridspec(3, 1, height_ratios=[5.2, 1.5, 2.1], hspace=0.12)
    ax = fig.add_subplot(gs[0])
    axz = fig.add_subplot(gs[1], sharex=ax)
    axt = fig.add_subplot(gs[2])
    for a in (ax, axz, axt):
        a.set_facecolor(CREAM)

    o, h, l, c = (view[k].to_numpy(float) for k in ("Open", "High", "Low", "Close"))
    for k in range(m):
        col = UP if c[k] >= o[k] else DOWN
        ax.vlines(xs[k], l[k], h[k], color=col, linewidth=0.9)
        body_h = max(abs(c[k] - o[k]), abs(c[k]) * 0.00005)
        ax.add_patch(Rectangle((xs[k] - 0.3, min(o[k], c[k])), 0.6, body_h,
                               facecolor=col, edgecolor=col, linewidth=0.7))

    ax.plot(xs, view["center"], color=BLUE, linewidth=1.7, label="Center (SMA)")
    styles = {1: ("-", 1.1, 0.16), 2: ("--", 1.0, 0.10), 3: (":", 1.0, 0.06)}
    prev_u, prev_l = view["center"].to_numpy(float), view["center"].to_numpy(float)
    for k in BAND_LEVELS:
        ls, lw, al = styles.get(k, ("-", 0.8, 0.05))
        u, lo = view[f"u{k}"].to_numpy(float), view[f"l{k}"].to_numpy(float)
        ax.plot(xs, u, color=GOLD, linestyle=ls, linewidth=lw, label=f"±{k}σ" if k else None)
        ax.plot(xs, lo, color=GOLD, linestyle=ls, linewidth=lw)
        ax.fill_between(xs, prev_u, u, color=GOLD, alpha=al)
        ax.fill_between(xs, lo, prev_l, color=GOLD, alpha=al)
        prev_u, prev_l = u, lo

    sig = view["signal"].to_numpy(int)
    buy, sell = np.where(sig == 1)[0], np.where(sig == -1)[0]
    if len(buy):
        ax.scatter(buy, l[buy] * 0.9985, marker="^", s=70, color=UP, label="BUY", zorder=5)
    if len(sell):
        ax.scatter(sell, h[sell] * 1.0015, marker="v", s=70, color=DOWN, label="SELL", zorder=5)

    if signal["side"] != "NO TRADE":
        for key, col, ls in (("stop", DOWN, ":"), ("target1", UP, ":"), ("target2", UP, "-.")):
            ax.hlines(signal[key], m - 20, m + 2, color=col, linestyle=ls, linewidth=1.2)

    ax.set_title(f"SA QUANT | {asset['ticker']} | 1D", fontsize=15, weight="bold", color=INK)
    ax.set_ylabel("Price", color=INK)
    ax.grid(alpha=0.35, color=GRID)
    ax.legend(loc="upper left", ncol=5, fontsize=8, facecolor=CREAM)
    ax.tick_params(labelbottom=False)

    axz.plot(xs, view["zscore"].to_numpy(float), color=BLUE, linewidth=1.0)
    for lvl in (0, *BAND_LEVELS, *[-k for k in BAND_LEVELS]):
        axz.axhline(lvl, color=INK, linestyle="-" if lvl == 0 else "--", linewidth=0.7, alpha=0.6)
    axz.set_ylabel("Z-score (σ)", color=INK, fontsize=9)
    axz.grid(alpha=0.35, color=GRID)
    step = max(1, m // 10)
    axz.set_xticks(xs[::step])
    axz.set_xticklabels([t.strftime("%d %b\n%Y") for t in view.index[::step]], fontsize=8)
    axz.set_xlim(-1, m + 3)

    last = ind.iloc[-1]
    side = signal["side"]
    status = "سیگنال خرید" if side == "BUY" else "سیگنال فروش" if side == "SELL" else "بدون موقعیت معتبر"
    lines = [
        f"{asset['name']} | وضعیت: {status} | نوع: {signal['signal_type']} | Confidence: {signal['confidence']}/8",
        f"قیمت بسته‌شدن روزانه: {fmt_price(float(last['Close']))} | ATR: {fmt_price(float(last['atr']))} | σ: {fmt_price(float(last['sd']))}",
        f"موقعیت قیمت: {band_position(float(last['zscore']))} | Z = {float(last['zscore']):+.2f}",
        f"باندها: +1σ={fmt_price(float(last['u1']))} | +2σ={fmt_price(float(last['u2']))} | +3σ={fmt_price(float(last['u3']))} || "
        f"-1σ={fmt_price(float(last['l1']))} | -2σ={fmt_price(float(last['l2']))} | -3σ={fmt_price(float(last['l3']))}",
        f"ناحیه ورود مرجع: {fmt_price(signal['entry_low'])} تا {fmt_price(signal['entry_high'])}",
        f"حد ضرر: {fmt_price(signal['stop'])} | هدف ۱: {fmt_price(signal['target1'])} | هدف ۲: {fmt_price(signal['target2'])}",
        f"OOS trades: {oos['trades']} | Win rate: {fmt_pct(oos['win_rate'])} | PF: {fmt_pf(oos['profit_factor'])} | "
        f"Sharpe: {oos['sharpe']:.2f} | Max DD: {fmt_pct(oos['max_drawdown'])}",
        f"Walk-Forward: {wfs['positive']}/{wfs['folds']} فولد سودده | median PF: "
        f"{'N/A' if not np.isfinite(wfs['median_pf']) else fmt_pf(wfs['median_pf'])}",
        f"پارامترها: SMA/σ={params['center_len']} | ATR={params['atr_len']} | Reversal=±{params['rev_k']}σ | Breakout=±{params['trend_k']}σ | "
        f"SL={params['sl_atr']:.2f} ATR | RR={params['rr']:.2f} | MaxHold={params['max_hold']}",
        "اعتبار مدل: " + ("تأیید شد ✓" if ok else "ضعیف ✗ — " + "؛ ".join(reasons)),
    ]
    if signal.get("note"):
        lines.append("توجه: " + signal["note"])
    lines.append("Confidence امتیاز قواعدی است نه احتمال موفقیت؛ ناحیه ورود مرجع تحلیلی است. توصیه سرمایه‌گذاری نیست.")

    axt.axis("off")
    axt.text(0.99, 0.98, "\n".join(shape_arabic(s) for s in lines), va="top", ha="right",
             fontsize=10.5, linespacing=1.7, color=INK, transform=axt.transAxes)
    fig.subplots_adjust(top=0.94, bottom=0.04, left=0.07, right=0.97)
    fig.savefig(out_path, dpi=150, facecolor=CREAM, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- تلگرام
def telegram_creds():
    token = os.getenv("BOT_TOKEN") or os.getenv("TELEGRAM_TOKEN")
    chat_id = os.getenv("CHAT_ID") or os.getenv("TELEGRAM_CHAT_ID")
    return token, chat_id


def _telegram_post(method, retries=3, **kwargs):
    token, chat_id = telegram_creds()
    if not token or not chat_id:
        raise RuntimeError("Missing BOT_TOKEN / CHAT_ID")
    url = f"https://api.telegram.org/bot{token}/{method}"
    for attempt in range(retries):
        resp = requests.post(url, timeout=60, **kwargs)
        if resp.status_code == 429:
            time.sleep(int(resp.json().get("parameters", {}).get("retry_after", 5)) + 1)
            continue
        resp.raise_for_status()
        payload = resp.json()
        if not payload.get("ok"):
            raise RuntimeError(f"Telegram API error: {payload}")
        return payload
    raise RuntimeError("Telegram rate limit: retries exhausted")


def telegram_send_photo(photo_path, caption):
    _, chat_id = telegram_creds()
    with open(photo_path, "rb") as f:
        _telegram_post("sendPhoto", data={"chat_id": chat_id, "caption": caption[:1024]}, files={"photo": f})


def telegram_send_message(text):
    _, chat_id = telegram_creds()
    _telegram_post("sendMessage", data={"chat_id": chat_id, "text": text[:4000], "parse_mode": "HTML"})


# ---------------------------------------------------------------- اجرا
def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (pd.Timestamp, datetime)):
        return str(o)
    return str(o)


def run_asset(asset_key, asset):
    print(f"\n=== {asset_key} / {asset['ticker']} ===")
    data = fetch_data(asset["ticker"])
    now = pd.Timestamp.now(tz="UTC")
    bar_end = data.index[-1] + pd.Timedelta(hours=BAR_HOURS)

    split = int(len(data) * TRAIN_RATIO)
    train, test = data.iloc[:split], data.iloc[split:]

    params, train_score = optimize_params(train, trials=OPTUNA_TRIALS, seed=42)
    train_ok = train_score > -4.0                      # -5 یعنی هیچ پارامتری به حداقل معامله نرسیده
    oos = score_on_holdout(train, test, params)

    wf = walk_forward_test(data, folds=3)
    wfs = wf_summary(wf)
    ok, reasons = validate_model(oos, wfs)
    if not train_ok:
        ok, reasons = False, ["بهینه‌سازی به حداقل تعداد معامله نرسید"] + reasons

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    key = asset_key.lower()
    if not wf.empty:
        wf.to_csv(OUT / f"{key}_walk_forward.csv", index=False)

    full_ind = calc_indicators(data, params)
    signal = latest_signal(full_ind, params, bar_end, now)
    if not train_ok:
        signal = {**NO_SIGNAL, "note": "پارامتر معتبری پیدا نشد"}

    chart_path = OUT / f"{key}_{stamp}.png"
    create_chart(asset, full_ind, signal, oos, wfs, ok, reasons, params, chart_path)

    summary = {
        "asset": asset_key, "ticker": asset["ticker"], "bars": len(data),
        "last_bar_start_utc": str(data.index[-1]), "last_bar_end_utc": str(bar_end),
        "params": params, "train_objective": train_score,
        "oos_metrics": oos, "walk_forward": wf.to_dict(orient="records"), "wf_summary": wfs,
        "model_valid": ok, "invalid_reasons": reasons, "signal": signal,
    }
    with open(OUT / f"{key}_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=_jsonable)

    side_fa = {"BUY": "خرید", "SELL": "فروش", "NO TRADE": "بدون معامله"}[signal["side"]]
    caption = (
        f"SA QUANT | {asset['name']} ({asset['ticker']})\n"
        f"وضعیت: {side_fa} | تایم‌فریم: روزانه | نوع: {signal['signal_type']}\n"
        f"قیمت آخرین کندل بسته‌شده: {fmt_price(float(full_ind['Close'].iloc[-1]))}\n"
        f"موقعیت قیمت: {band_position(float(full_ind['zscore'].iloc[-1]))} (Z={float(full_ind['zscore'].iloc[-1]):+.2f})\n"
        f"ورود مرجع: {fmt_price(signal['entry_low'])} – {fmt_price(signal['entry_high'])}\n"
        f"حد ضرر: {fmt_price(signal['stop'])} | هدف ۱: {fmt_price(signal['target1'])} | هدف ۲: {fmt_price(signal['target2'])}\n"
        f"بک‌تست خارج از نمونه: PF={fmt_pf(oos['profit_factor'])} | Win={fmt_pct(oos['win_rate'])} | "
        f"Trades={oos['trades']} | MaxDD={fmt_pct(oos['max_drawdown'])}\n"
        f"اعتبار مدل: {'تأیید شد' if ok else 'ضعیف (با احتیاط)'}\n"
        "اعداد مربوط به آزمون تاریخی‌اند؛ سیگنال تضمین سود نیست."
    )

    should_send = SEND_MODE == "always" or signal["side"] != "NO TRADE"
    if should_send and not DRY_RUN:
        telegram_send_photo(chart_path, caption)
    else:
        print(f"Not sent (mode={SEND_MODE}, side={signal['side']}, dry_run={DRY_RUN})")
    summary["sent"] = bool(should_send and not DRY_RUN)
    return summary


def main():
    token, chat_id = telegram_creds()
    if not DRY_RUN and (not token or not chat_id):
        raise RuntimeError("Set BOT_TOKEN and CHAT_ID in GitHub Secrets")

    results, errors = [], []
    for key, asset in ASSETS.items():
        try:
            results.append(run_asset(key, asset))
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{key}: {type(exc).__name__}: {exc}")
            print(errors[-1])

    if errors and not DRY_RUN:
        try:
            telegram_send_message(
                "<b>SA QUANT - خطا در اجرا</b>\n" + "\n".join(html.escape(e) for e in errors)
            )
        except Exception as exc:  # noqa: BLE001
            print(f"Could not send error message: {exc}")
    if not results:
        raise RuntimeError("No asset report was generated. Check Actions logs.")

    sent = sum(1 for r in results if r["sent"])
    print(f"Completed {len(results)} asset reports, {sent} sent to Telegram.")


if __name__ == "__main__":
    main()
