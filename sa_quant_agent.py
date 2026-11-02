import os
import json
import math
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
import matplotlib.dates as mdates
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

TIMEFRAME = "4h"
HISTORY_PERIOD = "730d"       # محدودیت تاریخی intraday در Yahoo Finance
BAR_INTERVAL = "1h"
TRAIN_RATIO = 0.70
OPTUNA_TRIALS = int(os.getenv("OPTUNA_TRIALS", "35"))
WF_TRIALS = int(os.getenv("WF_TRIALS", "12"))
COST_BPS_PER_SIDE = float(os.getenv("COST_BPS_PER_SIDE", "2.0"))
SLIPPAGE_BPS_PER_SIDE = float(os.getenv("SLIPPAGE_BPS_PER_SIDE", "1.0"))
MIN_TRAIN_TRADES = 12
MIN_OOS_TRADES = 5


def normalize_yf_columns(df):
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.columns = [str(c).title() for c in df.columns]
    needed = ["Open", "High", "Low", "Close", "Volume"]
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Yahoo Finance columns missing: {missing}")
    return df[needed].copy()


def fetch_data(ticker):
    raw = yf.download(
        ticker, period=HISTORY_PERIOD, interval=BAR_INTERVAL,
        auto_adjust=False, progress=False, threads=False
    )
    if raw is None or raw.empty:
        raise RuntimeError(f"No Yahoo Finance data returned for {ticker}")

    raw = normalize_yf_columns(raw).dropna(subset=["Open", "High", "Low", "Close"])
    if raw.index.tz is None:
        raw.index = raw.index.tz_localize("UTC")
    else:
        raw.index = raw.index.tz_convert("UTC")

    # Build 4-hour candles from hourly bars.
    bars = raw.resample("4h", label="right", closed="right", origin="start_day").agg({
        "Open": "first", "High": "max", "Low": "min",
        "Close": "last", "Volume": "sum"
    }).dropna(subset=["Open", "High", "Low", "Close"])

    # Keep only completed 4-hour buckets; avoid using a still-forming candle.
    now = pd.Timestamp.now(tz="UTC")
    completed_boundary = now.floor("4h")
    bars = bars.loc[bars.index <= completed_boundary]
    bars = bars[~bars.index.duplicated(keep="last")]

    if len(bars) < 300:
        raise RuntimeError(
            f"Only {len(bars)} completed 4H bars for {ticker}; "
            "not enough data for reliable optimization."
        )
    return bars.astype(float)


def calc_indicators(df, p):
    x = df.copy()
    length = int(p["center_len"])
    atr_len = int(p["atr_len"])
    trend_len = int(p["trend_len"])
    mult = float(p["band_mult"])

    x["center"] = x["Close"].ewm(span=length, adjust=False).mean()

    prev_close = x["Close"].shift(1)
    tr = pd.concat([
        x["High"] - x["Low"],
        (x["High"] - prev_close).abs(),
        (x["Low"] - prev_close).abs()
    ], axis=1).max(axis=1)
    x["atr"] = tr.ewm(alpha=1 / atr_len, adjust=False).mean()

    x["upper"] = x["center"] + mult * x["atr"]
    x["lower"] = x["center"] - mult * x["atr"]
    x["trend"] = x["Close"].ewm(span=trend_len, adjust=False).mean()
    x["trend_slope"] = x["trend"].diff(3)
    x["zscore"] = (x["Close"] - x["center"]) / x["atr"].replace(0, np.nan)

    # Reversal subsystem: price probes a band and closes back inside.
    rev_long = (
        (x["Low"] <= x["lower"]) &
        (x["Close"] > x["lower"]) &
        (x["Close"] > x["Open"])
    )
    rev_short = (
        (x["High"] >= x["upper"]) &
        (x["Close"] < x["upper"]) &
        (x["Close"] < x["Open"])
    )

    # Trend subsystem: close crosses an outer band in the direction of trend.
    prev_upper = x["upper"].shift(1)
    prev_lower = x["lower"].shift(1)
    trend_long = (
        (x["Close"] > x["upper"]) &
        (x["Close"].shift(1) <= prev_upper) &
        (x["trend_slope"] > 0)
    )
    trend_short = (
        (x["Close"] < x["lower"]) &
        (x["Close"].shift(1) >= prev_lower) &
        (x["trend_slope"] < 0)
    )

    x["signal"] = 0
    x.loc[rev_long, "signal"] = 1
    x.loc[rev_short, "signal"] = -1
    x.loc[trend_long, "signal"] = 1
    x.loc[trend_short, "signal"] = -1
    x["signal_type"] = np.select(
        [trend_long | trend_short, rev_long | rev_short],
        ["TREND_BREAKOUT", "MEAN_REVERSION"], default="NONE"
    )
    return x


def backtest(df, p, cost_bps=COST_BPS_PER_SIDE, slippage_bps=SLIPPAGE_BPS_PER_SIDE):
    x = calc_indicators(df, p).dropna(
        subset=["center", "atr", "upper", "lower", "trend_slope"]
    ).copy()
    trades = []
    i = 1
    round_trip_cost = 2 * (cost_bps + slippage_bps) / 10000.0
    max_hold = int(p.get("max_hold", 24))

    while i < len(x) - 1:
        sig = int(x["signal"].iloc[i - 1])
        if sig == 0:
            i += 1
            continue

        entry_i = i
        entry = float(x["Open"].iloc[entry_i])
        atr = float(x["atr"].iloc[entry_i - 1])
        if not np.isfinite(atr) or atr <= 0:
            i += 1
            continue

        sl_dist = float(p["sl_atr"]) * atr
        tp_dist = float(p["rr"]) * sl_dist
        stop = entry - sig * sl_dist
        target = entry + sig * tp_dist

        exit_i = None
        exit_price = None
        reason = "TIME_EXIT"
        last_i = min(entry_i + max_hold, len(x) - 1)

        for j in range(entry_i, last_i + 1):
            hi = float(x["High"].iloc[j])
            lo = float(x["Low"].iloc[j])
            # Conservative assumption: if SL and TP are touched in one bar,
            # assume the stop was hit first.
            if sig == 1:
                if lo <= stop:
                    exit_i, exit_price, reason = j, stop, "STOP"
                    break
                if hi >= target:
                    exit_i, exit_price, reason = j, target, "TARGET"
                    break
            else:
                if hi >= stop:
                    exit_i, exit_price, reason = j, stop, "STOP"
                    break
                if lo <= target:
                    exit_i, exit_price, reason = j, target, "TARGET"
                    break

        if exit_i is None:
            exit_i = last_i
            exit_price = float(x["Close"].iloc[exit_i])

        gross_ret = sig * (exit_price - entry) / entry
        net_ret = gross_ret - round_trip_cost
        trades.append({
            "entry_time": x.index[entry_i],
            "exit_time": x.index[exit_i],
            "direction": "LONG" if sig == 1 else "SHORT",
            "entry": entry,
            "exit": float(exit_price),
            "stop": stop,
            "target": target,
            "gross_return": gross_ret,
            "net_return": net_ret,
            "R_multiple": net_ret / (sl_dist / entry),
            "exit_reason": reason,
            "signal_type": str(x["signal_type"].iloc[entry_i - 1])
        })
        i = exit_i + 1

    t = pd.DataFrame(trades)
    return t, x


def performance_metrics(trades):
    if trades.empty:
        return {
            "trades": 0, "win_rate": np.nan, "profit_factor": 0.0,
            "expectancy": 0.0, "sharpe": 0.0, "sortino": 0.0,
            "max_drawdown": 0.0, "net_return": 0.0
        }

    r = trades["net_return"].astype(float)
    wins = r[r > 0].sum()
    losses = abs(r[r < 0].sum())
    pf = wins / losses if losses > 0 else (99.0 if wins > 0 else 0.0)
    equity = (1 + r).cumprod()
    dd = equity / equity.cummax() - 1
    std = r.std(ddof=1)
    downside = r[r < 0].std(ddof=1)
    sharpe = (r.mean() / std * np.sqrt(252)) if std and np.isfinite(std) else 0.0
    sortino = (r.mean() / downside * np.sqrt(252)) if downside and np.isfinite(downside) else 0.0

    return {
        "trades": int(len(r)),
        "win_rate": float((r > 0).mean()),
        "profit_factor": float(pf),
        "expectancy": float(r.mean()),
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": float(abs(dd.min())),
        "net_return": float(equity.iloc[-1] - 1)
    }


def objective_factory(train):
    def objective(trial):
        p = {
            "center_len": trial.suggest_int("center_len", 18, 80, step=2),
            "atr_len": trial.suggest_int("atr_len", 10, 35),
            "trend_len": trial.suggest_int("trend_len", 30, 120, step=5),
            "band_mult": trial.suggest_float("band_mult", 0.8, 3.0),
            "sl_atr": trial.suggest_float("sl_atr", 1.0, 3.5),
            "rr": trial.suggest_float("rr", 0.8, 3.2),
            "max_hold": trial.suggest_int("max_hold", 8, 36, step=4),
        }
        trades, _ = backtest(train, p)
        m = performance_metrics(trades)
        if m["trades"] < MIN_TRAIN_TRADES:
            return -5.0

        # Robust, capped objective: avoid selecting extreme PF from tiny samples.
        pf_score = min(m["profit_factor"], 3.0)
        dd_penalty = min(m["max_drawdown"], 0.80)
        score = (
            0.40 * np.tanh(m["sharpe"] / 2.0) +
            0.30 * np.tanh((pf_score - 1.0)) +
            0.20 * np.tanh(m["expectancy"] * 100) -
            0.35 * dd_penalty
        )
        if m["profit_factor"] < 1.0:
            score -= 0.5
        return float(score)

    return objective


def optimize_params(data, trials=OPTUNA_TRIALS, seed=42):
    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed)
    )
    study.optimize(objective_factory(data), n_trials=trials, show_progress_bar=False)
    return study.best_params, float(study.best_value)


def walk_forward_test(data, folds=3):
    # Expanding-window validation: each fold is optimized only on its past.
    n = len(data)
    first_train = int(n * 0.50)
    remaining = n - first_train
    fold_size = max(1, remaining // folds)
    fold_results = []

    for k in range(folds):
        train_end = first_train + k * fold_size
        test_end = n if k == folds - 1 else min(n, train_end + fold_size)
        if train_end < 180 or test_end - train_end < 30:
            continue
        train = data.iloc[:train_end]
        test = data.iloc[train_end:test_end]
        try:
            p, _ = optimize_params(train, trials=WF_TRIALS, seed=100 + k)
            context = pd.concat([train.tail(200), test])
            trades, _ = backtest(context, p)
            trades = trades[trades["entry_time"] >= test.index[0]].reset_index(drop=True) if not trades.empty else trades
            m = performance_metrics(trades)
            fold_results.append({"fold": k + 1, **m})
        except Exception as e:
            print(f"Walk-forward fold {k+1} failed: {e}")

    return pd.DataFrame(fold_results)


def latest_signal(ind):
    row = ind.iloc[-1]
    signal = int(row["signal"])
    close = float(row["Close"])
    atr = float(row["atr"])
    if signal == 0:
        return {
            "side": "NO TRADE", "entry_low": np.nan, "entry_high": np.nan,
            "stop": np.nan, "target1": np.nan, "target2": np.nan,
            "confidence": 0, "signal_type": "NONE"
        }

    # Price zone is a reference zone around the last closed candle close.
    entry_low = close - 0.10 * atr
    entry_high = close + 0.10 * atr
    stop = close - signal * 1.5 * atr
    target1 = close + signal * 1.5 * atr
    target2 = close + signal * 2.5 * atr

    slope_agrees = (row["trend_slope"] > 0) if signal == 1 else (row["trend_slope"] < 0)
    band_clear = abs(row["zscore"]) >= 0.5
    confidence = 5 + int(slope_agrees) * 2 + int(band_clear)
    return {
        "side": "BUY" if signal == 1 else "SELL",
        "entry_low": entry_low, "entry_high": entry_high,
        "stop": stop, "target1": target1, "target2": target2,
        "confidence": min(confidence, 8),
        "signal_type": str(row["signal_type"])
    }


def shape_arabic(text):
    """Shape Persian/Arabic text for Matplotlib rendering."""
    try:
        return get_display(arabic_reshaper.reshape(str(text)))
    except Exception:
        return str(text)


def fmt_price(v):
    return "—" if not np.isfinite(v) else f"{v:,.2f}"


def create_chart(asset_key, asset, ind, signal, oos_metrics, params, out_path):
    view = ind.tail(180).copy()
    fig = plt.figure(figsize=(15, 11), constrained_layout=False)
    gs = fig.add_gridspec(3, 1, height_ratios=[5.2, 1.5, 1.8], hspace=0.08)
    ax = fig.add_subplot(gs[0])
    axz = fig.add_subplot(gs[1], sharex=ax)
    axt = fig.add_subplot(gs[2])

    dates = mdates.date2num(view.index.to_pydatetime())
    if len(dates) > 1:
        width = (dates[1] - dates[0]) * 0.62
    else:
        width = 0.025

    for d, (_, r) in zip(dates, view.iterrows()):
        o, h, l, c = map(float, [r["Open"], r["High"], r["Low"], r["Close"]])
        up = c >= o
        ax.vlines(d, l, h, linewidth=0.8)
        body_low = min(o, c)
        body_h = max(abs(c - o), max(abs(c), 1) * 0.00005)
        rect = Rectangle((d - width / 2, body_low), width, body_h,
                         fill=up, linewidth=0.7)
        ax.add_patch(rect)

    ax.plot(view.index, view["center"], linewidth=1.5, label="Adaptive Center")
    ax.plot(view.index, view["upper"], linestyle="--", linewidth=0.9, label="Upper Layer")
    ax.plot(view.index, view["lower"], linestyle="--", linewidth=0.9, label="Lower Layer")
    ax.fill_between(view.index, view["lower"].values, view["upper"].values, alpha=0.08)

    buys = view[view["signal"] == 1]
    sells = view[view["signal"] == -1]
    if not buys.empty:
        ax.scatter(buys.index, buys["Low"] * 0.999, marker="^", s=65, label="BUY", zorder=5)
    if not sells.empty:
        ax.scatter(sells.index, sells["High"] * 1.001, marker="v", s=65, label="SELL", zorder=5)

    ax.set_title(f"SA QUANT | {asset['name']} ({asset['ticker']}) | 4H", fontsize=15, weight="bold")
    ax.set_ylabel("Price")
    ax.grid(alpha=0.2)
    ax.legend(loc="upper left", ncol=4, fontsize=8)
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))

    axz.plot(view.index, view["zscore"], linewidth=1.0, label="Distance / ATR (Z)")
    axz.axhline(0, linewidth=0.8)
    axz.axhline(1, linestyle="--", linewidth=0.7)
    axz.axhline(-1, linestyle="--", linewidth=0.7)
    axz.set_ylabel("Z-score")
    axz.grid(alpha=0.2)
    axz.legend(loc="upper left", fontsize=8)

    axz.tick_params(labelbottom=False)
    ax.tick_params(labelbottom=False)

    side = signal["side"]
    last = ind.iloc[-1]
    status = "سیگنال خرید" if side == "BUY" else "سیگنال فروش" if side == "SELL" else "بدون موقعیت معتبر"
    info = [
        f"وضعیت: {status}    |    نوع: {signal['signal_type']}    |    Confidence: {signal['confidence']}/8",
        f"قیمت آخرین کندل بسته‌شده: {fmt_price(float(last['Close']))}    |    ATR: {fmt_price(float(last['atr']))}",
        f"ناحیه ورود مرجع: {fmt_price(signal['entry_low'])} تا {fmt_price(signal['entry_high'])}",
        f"حد ضرر: {fmt_price(signal['stop'])}    |    هدف ۱: {fmt_price(signal['target1'])}    |    هدف ۲: {fmt_price(signal['target2'])}",
        f"OOS trades: {oos_metrics['trades']}    |    Win rate: {oos_metrics['win_rate']:.1%}" if np.isfinite(oos_metrics["win_rate"]) else f"OOS trades: {oos_metrics['trades']}    |    Win rate: N/A",
        f"Profit Factor: {oos_metrics['profit_factor']:.2f}    |    Sharpe: {oos_metrics['sharpe']:.2f}    |    Max DD: {oos_metrics['max_drawdown']:.1%}",
        f"پارامترها: Center={params['center_len']} | ATR={params['atr_len']} | Band={params['band_mult']:.2f} | SL={params['sl_atr']:.2f} ATR | RR={params['rr']:.2f}",
        "توجه: Confidence امتیاز قواعدی است، نه احتمال آماری موفقیت. محدوده ورود، مرجع تحلیلی است نه تضمین اجرا."
    ]
    axt.axis("off")
    axt.text(0.01, 0.98, "\n".join(info), va="top", ha="left",
             fontsize=10.5, linespacing=1.6, family="DejaVu Sans")
    fig.subplots_adjust(top=0.94, bottom=0.04, left=0.07, right=0.97)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def telegram_send_photo(photo_path, caption):
    token = os.getenv("TELEGRAM_TOKEN") or os.getenv("BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID")
    if not token or not chat_id:
        raise RuntimeError("Missing TELEGRAM_TOKEN/BOT_TOKEN or TELEGRAM_CHAT_ID/CHAT_ID")

    url = f"https://api.telegram.org/bot{token}/sendPhoto"
    with open(photo_path, "rb") as f:
        response = requests.post(
            url, data={"chat_id": chat_id, "caption": caption[:1024]},
            files={"photo": f}, timeout=60
        )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("ok"):
        raise RuntimeError(f"Telegram API error: {payload}")


def telegram_send_message(text):
    token = os.getenv("TELEGRAM_TOKEN") or os.getenv("BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID")
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    response = requests.post(
        url, data={"chat_id": chat_id, "text": text, "parse_mode": "HTML"},
        timeout=60
    )
    response.raise_for_status()
    payload = response.json()
    if not payload.get("ok"):
        raise RuntimeError(f"Telegram API error: {payload}")


def run_asset(asset_key, asset):
    print(f"\n=== {asset_key} / {asset['ticker']} ===")
    data = fetch_data(asset["ticker"])
    split = int(len(data) * TRAIN_RATIO)
    train, test = data.iloc[:split], data.iloc[split:]

    params, train_score = optimize_params(train, trials=OPTUNA_TRIALS, seed=42)
    # Evaluate once on untouched holdout data.
    # Keep prior bars as indicator warm-up, but score only trades entered in the holdout.
    test_context = pd.concat([train.tail(200), test])
    oos_trades, _ = backtest(test_context, params)
    oos_trades = oos_trades[oos_trades["entry_time"] >= test.index[0]].reset_index(drop=True) if not oos_trades.empty else oos_trades
    oos = performance_metrics(oos_trades)

    # Expanding walk-forward validation, separately optimized per fold.
    wf = walk_forward_test(data, folds=3)
    if not wf.empty:
        wf.to_csv(OUT / f"{asset_key.lower()}_walk_forward.csv", index=False)

    full_ind = calc_indicators(data, params)
    signal = latest_signal(full_ind)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M")
    chart_path = OUT / f"{asset_key.lower()}_{stamp}.png"
    create_chart(asset_key, asset, full_ind, signal, oos, params, chart_path)

    summary = {
        "asset": asset_key,
        "ticker": asset["ticker"],
        "bars": len(data),
        "last_bar_utc": str(data.index[-1]),
        "params": params,
        "train_objective": train_score,
        "oos_metrics": oos,
        "signal": signal,
        "walk_forward": wf.to_dict(orient="records") if not wf.empty else []
    }
    with open(OUT / f"{asset_key.lower()}_{stamp}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, default=str)

    side_fa = {"BUY": "خرید", "SELL": "فروش", "NO TRADE": "بدون معامله"}[signal["side"]]
    caption = (
        f"SA QUANT | {asset['name']} ({asset['ticker']})\n"
        f"وضعیت: {side_fa} | تایم‌فریم: 4H\n"
        f"قیمت بسته‌شدن: {fmt_price(float(full_ind['Close'].iloc[-1]))}\n"
        f"نوع سیگنال: {signal['signal_type']}\n"
        f"بک‌تست خارج از نمونه: PF={oos['profit_factor']:.2f} | "
        f"Win Rate={oos['win_rate']:.1%} | Trades={oos['trades']}\n"
        f"حداکثر افت آزمون: {oos['max_drawdown']:.1%}\n"
        "اعداد عملکرد مربوط به آزمون تاریخی‌اند؛ سیگنال تضمین سود نیست."
    )
    telegram_send_photo(chart_path, caption)

    return summary


def main():
    token = os.getenv("TELEGRAM_TOKEN") or os.getenv("BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID") or os.getenv("CHAT_ID")
    if not token or not chat_id:
        raise RuntimeError("Set TELEGRAM_TOKEN and TELEGRAM_CHAT_ID in GitHub Secrets")

    all_results = []
    errors = []
    for key, asset in ASSETS.items():
        try:
            result = run_asset(key, asset)
            all_results.append(result)
        except Exception as exc:
            errors.append(f"{key}: {type(exc).__name__}: {exc}")
            print(errors[-1])

    if errors:
        telegram_send_message(
            "<b>SA QUANT - خطا در اجرای روزانه</b>\n" +
            "\n".join(errors)
        )
    if not all_results:
        raise RuntimeError("No asset report was generated. Check Actions logs.")

    print(f"Completed {len(all_results)} asset reports.")


if __name__ == "__main__":
    main()
