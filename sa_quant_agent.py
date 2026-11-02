
# ============================================================
# SA QUANT COMMODITY AGENT
# Gold | Silver | WTI Crude Oil
# 4H Strategy | Optuna | OOS | Walk Forward | Telegram
# ============================================================

import os
import json
import warnings
import html
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import yfinance as yf
import optuna
import requests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.patches import Rectangle

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

ASSETS = {
    "GOLD": {
        "ticker": "GC=F",
        "name": "GOLD",
        "emoji": "🥇"
    },
    "SILVER": {
        "ticker": "SI=F",
        "name": "SILVER",
        "emoji": "🥈"
    },
    "OIL": {
        "ticker": "CL=F",
        "name": "WTI CRUDE OIL",
        "emoji": "🛢"
    }
}

HISTORY_PERIOD = "730d"
DATA_INTERVAL = "1h"

OPTUNA_TRIALS = int(os.getenv("OPTUNA_TRIALS", "35"))
WF_TRIALS = int(os.getenv("WF_TRIALS", "12"))

TRAIN_RATIO = 0.70
WF_FOLDS = 3

MIN_DATA_BARS = 300
MIN_TRAIN_TRADES = 12
MIN_OOS_TRADES = 5

# Cost assumptions per side, expressed in basis points.
COST_BPS_PER_SIDE = float(
    os.getenv("COST_BPS_PER_SIDE", "2.0")
)

SLIPPAGE_BPS_PER_SIDE = float(
    os.getenv("SLIPPAGE_BPS_PER_SIDE", "1.0")
)

RANDOM_SEED = 42


# ============================================================
# 2. TELEGRAM
# ============================================================

def get_telegram_credentials():

    token = os.getenv("BOT_TOKEN")
    chat_id = os.getenv("CHAT_ID")

    if not token or not chat_id:
        raise RuntimeError(
            "BOT_TOKEN or CHAT_ID is missing. "
            "Check GitHub Repository Secrets."
        )

    return token, chat_id


def telegram_send_message(message):

    token, chat_id = get_telegram_credentials()

    url = f"https://api.telegram.org/bot{token}/sendMessage"

    response = requests.post(
        url,
        data={
            "chat_id": chat_id,
            "text": message[:4096],
            "parse_mode": "HTML"
        },
        timeout=45
    )

    response.raise_for_status()

    result = response.json()

    if not result.get("ok"):
        raise RuntimeError(str(result))


def telegram_send_photo(photo_path, caption):

    token, chat_id = get_telegram_credentials()

    url = f"https://api.telegram.org/bot{token}/sendPhoto"

    with open(photo_path, "rb") as photo:

        response = requests.post(
            url,
            data={
                "chat_id": chat_id,
                "caption": caption[:1024]
            },
            files={"photo": photo},
            timeout=60
        )

    response.raise_for_status()

    result = response.json()

    if not result.get("ok"):
        raise RuntimeError(str(result))


# ============================================================
# 3. DATA DOWNLOAD AND 4H RESAMPLING
# ============================================================

def download_data(ticker):

    print(f"Downloading {ticker}...")

    raw = yf.download(
        ticker,
        period=HISTORY_PERIOD,
        interval=DATA_INTERVAL,
        auto_adjust=False,
        progress=False,
        threads=False
    )

    if raw is None or raw.empty:
        raise RuntimeError(
            f"No data returned for {ticker}"
        )

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw.columns = [
        str(col).title() for col in raw.columns
    ]

    required = [
        "Open", "High", "Low", "Close", "Volume"
    ]

    missing = [
        col for col in required
        if col not in raw.columns
    ]

    if missing:
        raise RuntimeError(
            f"Missing columns: {missing}"
        )

    raw = raw[required].copy()

    raw = raw.dropna(
        subset=["Open", "High", "Low", "Close"]
    )

    if raw.index.tz is None:
        raw.index = raw.index.tz_localize("UTC")
    else:
        raw.index = raw.index.tz_convert("UTC")

    raw = raw.sort_index()

    # Yahoo 1H timestamps are treated as bar-start timestamps.
    # Left-closed / right-labeled bins create 4H bars.

    data = raw.resample(
        "4h",
        label="right",
        closed="left",
        origin="start_day"
    ).agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum"
    })

    data = data.dropna(
        subset=["Open", "High", "Low", "Close"]
    )

    # Keep only bars whose closing boundary has been reached
    # by the latest downloaded hourly timestamp.

    latest_hour = raw.index.max()

    data = data.loc[
        data.index <= latest_hour
    ].copy()

    data = data[
        ~data.index.duplicated(keep="last")
    ]

    if len(data) < MIN_DATA_BARS:
        raise RuntimeError(
            f"Insufficient data: {len(data)} bars"
        )

    return data.astype(float)


# ============================================================
# 4. INDICATOR ENGINE
# ============================================================

def calculate_indicators(data, params):

    x = data.copy()

    center_len = int(params["center_len"])
    atr_len = int(params["atr_len"])
    trend_len = int(params["trend_len"])

    band_mult = float(params["band_mult"])

    # Adaptive center

    x["center"] = x["Close"].ewm(
        span=center_len,
        adjust=False
    ).mean()

    # ATR

    previous_close = x["Close"].shift(1)

    tr = pd.concat(
        [
            x["High"] - x["Low"],
            (x["High"] - previous_close).abs(),
            (x["Low"] - previous_close).abs()
        ],
        axis=1
    ).max(axis=1)

    x["atr"] = tr.ewm(
        alpha=1 / atr_len,
        adjust=False
    ).mean()

    # Volatility bands

    x["upper"] = (
        x["center"] + band_mult * x["atr"]
    )

    x["lower"] = (
        x["center"] - band_mult * x["atr"]
    )

    # Trend

    x["trend"] = x["Close"].ewm(
        span=trend_len,
        adjust=False
    ).mean()

    x["trend_slope"] = x["trend"].diff(3)

    # Normalized deviation

    x["zscore"] = (
        (x["Close"] - x["center"]) /
        x["atr"].replace(0, np.nan)
    )

    # Mean reversion conditions

    reversal_long = (
        (x["Low"] <= x["lower"]) &
        (x["Close"] > x["lower"]) &
        (x["Close"] > x["Open"])
    )

    reversal_short = (
        (x["High"] >= x["upper"]) &
        (x["Close"] < x["upper"]) &
        (x["Close"] < x["Open"])
    )

    # Trend breakout conditions

    previous_upper = x["upper"].shift(1)
    previous_lower = x["lower"].shift(1)

    breakout_long = (
        (x["Close"] > x["upper"]) &
        (x["Close"].shift(1) <= previous_upper) &
        (x["trend_slope"] > 0)
    )

    breakout_short = (
        (x["Close"] < x["lower"]) &
        (x["Close"].shift(1) >= previous_lower) &
        (x["trend_slope"] < 0)
    )

    x["signal"] = 0

    x.loc[reversal_long, "signal"] = 1
    x.loc[reversal_short, "signal"] = -1

    x.loc[breakout_long, "signal"] = 1
    x.loc[breakout_short, "signal"] = -1

    x["signal_type"] = np.select(
        [
            breakout_long | breakout_short,
            reversal_long | reversal_short
        ],
        [
            "TREND BREAKOUT",
            "MEAN REVERSION"
        ],
        default="NONE"
    )

    return x


# ============================================================
# 5. BACKTEST ENGINE
# ============================================================

def run_backtest(
    data,
    params,
    start_time=None
):

    x = calculate_indicators(
        data,
        params
    )

    x = x.dropna(
        subset=[
            "center",
            "atr",
            "upper",
            "lower",
            "trend_slope"
        ]
    ).copy()

    trades = []

    round_trip_cost = (
        2 * (
            COST_BPS_PER_SIDE +
            SLIPPAGE_BPS_PER_SIDE
        ) / 10000
    )

    max_hold = int(params["max_hold"])

    if start_time is not None:

        start_position = x.index.searchsorted(
            pd.Timestamp(start_time)
        )

        i = max(1, int(start_position))

    else:
        i = 1

    while i < len(x) - 1:

        # Signal is generated at previous candle close.
        # Entry is at current candle open.

        signal = int(x["signal"].iloc[i - 1])

        if signal == 0:
            i += 1
            continue

        entry_i = i

        entry = float(x["Open"].iloc[entry_i])

        atr = float(x["atr"].iloc[entry_i - 1])

        if not np.isfinite(atr) or atr <= 0:
            i += 1
            continue

        sl_distance = float(params["sl_atr"]) * atr

        tp_distance = (
            float(params["rr"]) * sl_distance
        )

        stop = entry - signal * sl_distance

        target = entry + signal * tp_distance

        exit_i = None
        exit_price = None
        exit_reason = "TIME EXIT"

        last_i = min(
            entry_i + max_hold,
            len(x) - 1
        )

        for j in range(entry_i, last_i + 1):

            high = float(x["High"].iloc[j])
            low = float(x["Low"].iloc[j])

            # Conservative assumption:
            # If SL and TP are both touched in one candle,
            # assume SL was executed first.

            if signal == 1:

                if low <= stop:
                    exit_i = j
                    exit_price = stop
                    exit_reason = "STOP LOSS"
                    break

                if high >= target:
                    exit_i = j
                    exit_price = target
                    exit_reason = "TAKE PROFIT"
                    break

            else:

                if high >= stop:
                    exit_i = j
                    exit_price = stop
                    exit_reason = "STOP LOSS"
                    break

                if low <= target:
                    exit_i = j
                    exit_price = target
                    exit_reason = "TAKE PROFIT"
                    break

        if exit_i is None:

            exit_i = last_i

            exit_price = float(
                x["Close"].iloc[exit_i]
            )

        gross_return = (
            signal * (exit_price - entry) / entry
        )

        net_return = (
            gross_return - round_trip_cost
        )

        risk_fraction = sl_distance / entry

        r_multiple = (
            net_return / risk_fraction
            if risk_fraction > 0
            else 0
        )

        trades.append({

            "entry_time": x.index[entry_i],
            "exit_time": x.index[exit_i],

            "direction": (
                "LONG" if signal == 1 else "SHORT"
            ),

            "entry": entry,
            "exit": float(exit_price),

            "stop": float(stop),
            "target": float(target),

            "gross_return": float(gross_return),
            "net_return": float(net_return),

            "R_multiple": float(r_multiple),

            "exit_reason": exit_reason,

            "signal_type": str(
                x["signal_type"].iloc[entry_i - 1]
            )
        })

        # One position at a time.

        i = exit_i + 1

    return pd.DataFrame(trades), x


# ============================================================
# 6. PERFORMANCE METRICS
# ============================================================

def calculate_metrics(trades):

    if trades.empty:

        return {
            "trades": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "expectancy": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown": 0.0,
            "net_return": 0.0
        }

    returns = trades["net_return"].astype(float)

    wins = returns[returns > 0].sum()

    losses = abs(
        returns[returns < 0].sum()
    )

    if losses > 0:
        profit_factor = wins / losses
    elif wins > 0:
        profit_factor = 99.0
    else:
        profit_factor = 0.0

    equity = (1 + returns).cumprod()

    drawdown = (
        equity / equity.cummax()
    ) - 1

    std = returns.std(ddof=1)

    sharpe = (
        returns.mean() / std
        if pd.notna(std) and std > 0
        else 0.0
    )

    # Downside deviation using all returns,
    # with positive returns assigned zero downside.

    downside = np.minimum(
        returns.to_numpy(),
        0
    )

    downside_deviation = np.sqrt(
        np.mean(downside ** 2)
    )

    sortino = (
        returns.mean() / downside_deviation
        if downside_deviation > 0
        else 0.0
    )

    return {

        "trades": int(len(returns)),

        "win_rate": float(
            (returns > 0).mean()
        ),

        "profit_factor": float(profit_factor),

        "expectancy": float(
            returns.mean()
        ),

        # Per-trade ratios; not annualized.
        "sharpe": float(sharpe),

        "sortino": float(sortino),

        "max_drawdown": float(
            abs(drawdown.min())
        ),

        "net_return": float(
            equity.iloc[-1] - 1
        )
    }


# ============================================================
# 7. OPTUNA PARAMETER OPTIMIZATION
# ============================================================

def objective_factory(train_data):

    def objective(trial):

        params = {

            "center_len": trial.suggest_int(
                "center_len", 18, 80, step=2
            ),

            "atr_len": trial.suggest_int(
                "atr_len", 10, 35
            ),

            "trend_len": trial.suggest_int(
                "trend_len", 30, 120, step=5
            ),

            "band_mult": trial.suggest_float(
                "band_mult", 0.8, 3.0
            ),

            "sl_atr": trial.suggest_float(
                "sl_atr", 1.0, 3.5
            ),

            "rr": trial.suggest_float(
                "rr", 0.8, 3.2
            ),

            "max_hold": trial.suggest_int(
                "max_hold", 8, 36, step=4
            )
        }

        trades, _ = run_backtest(
            train_data,
            params
        )

        metrics = calculate_metrics(trades)

        if metrics["trades"] < MIN_TRAIN_TRADES:
            return -5.0

        pf = min(
            metrics["profit_factor"],
            3.0
        )

        dd = min(
            metrics["max_drawdown"],
            0.80
        )

        score = (
            0.40 * np.tanh(
                metrics["sharpe"] / 2
            )
            +
            0.30 * np.tanh(pf - 1)
            +
            0.20 * np.tanh(
                metrics["expectancy"] * 100
            )
            -
            0.35 * dd
        )

        if metrics["profit_factor"] < 1:
            score -= 0.5

        return float(score)

    return objective


def optimize_parameters(
    data,
    trials=OPTUNA_TRIALS,
    seed=RANDOM_SEED
):

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(
            seed=seed
        )
    )

    study.optimize(
        objective_factory(data),
        n_trials=trials,
        show_progress_bar=False
    )

    return (
        study.best_params,
        float(study.best_value)
    )


# ============================================================
# 8. WALK-FORWARD VALIDATION
# ============================================================

def walk_forward_validation(
    data,
    folds=WF_FOLDS
):

    n = len(data)

    first_train = int(n * 0.50)

    remaining = n - first_train

    fold_size = max(
        1,
        remaining // folds
    )

    results = []

    for fold in range(folds):

        train_end = (
            first_train + fold * fold_size
        )

        test_end = (
            n
            if fold == folds - 1
            else min(
                n,
                train_end + fold_size
            )
        )

        if train_end < 180:
            continue

        if test_end - train_end < 30:
            continue

        train = data.iloc[:train_end]

        test = data.iloc[train_end:test_end]

        try:

            params, _ = optimize_parameters(
                train,
                trials=WF_TRIALS,
                seed=100 + fold
            )

            # Keep historical context for indicators,
            # but only execute trades in the test period.

            context = pd.concat([
                train.tail(200),
                test
            ])

            trades, _ = run_backtest(
                context,
                params,
                start_time=test.index[0]
            )

            metrics = calculate_metrics(trades)

            results.append({
                "fold": fold + 1,
                **metrics
            })

        except Exception as exc:

            print(
                f"WF fold {fold + 1} failed: {exc}"
            )

    return pd.DataFrame(results)


# ============================================================
# 9. LATEST SIGNAL
# ============================================================

def get_latest_signal(indicators):

    row = indicators.iloc[-1]

    signal = int(row["signal"])

    close = float(row["Close"])
    atr = float(row["atr"])

    if signal == 0:

        return {
            "side": "NO TRADE",
            "entry_low": np.nan,
            "entry_high": np.nan,
            "stop": np.nan,
            "target1": np.nan,
            "target2": np.nan,
            "confidence": 0,
            "signal_type": "NONE"
        }

    entry_low = close - 0.10 * atr
    entry_high = close + 0.10 * atr

    sl_distance = 1.5 * atr

    stop = close - signal * sl_distance

    target1 = close + signal * 1.5 * atr

    target2 = close + signal * 2.5 * atr

    slope_agrees = (
        row["trend_slope"] > 0
        if signal == 1
        else row["trend_slope"] < 0
    )

    band_clear = abs(row["zscore"]) >= 0.5

    confidence = (
        5
        + 2 * int(slope_agrees)
        + int(band_clear)
    )

    return {

        "side": (
            "BUY" if signal == 1 else "SELL"
        ),

        "entry_low": float(entry_low),
        "entry_high": float(entry_high),

        "stop": float(stop),

        "target1": float(target1),
        "target2": float(target2),

        "confidence": min(
            confidence,
            8
        ),

        "signal_type": str(
            row["signal_type"]
        )
    }


# ============================================================
# 10. CHART GENERATION
# ============================================================

def create_chart(
    asset_key,
    asset,
    indicators,
    signal,
    oos_metrics,
    params
):

    view = indicators.tail(180).copy()

    fig = plt.figure(
        figsize=(15, 11)
    )

    grid = fig.add_gridspec(
        3,
        1,
        height_ratios=[5, 1.5, 1.8],
        hspace=0.12
    )

    ax = fig.add_subplot(grid[0])

    ax_z = fig.add_subplot(
        grid[1],
        sharex=ax
    )

    ax_stats = fig.add_subplot(grid[2])

    dates = mdates.date2num(
        view.index.to_pydatetime()
    )

    if len(dates) > 1:
        width = (
            dates[1] - dates[0]
        ) * 0.62
    else:
        width = 0.02

    # Candlesticks

    for date, (_, row) in zip(
        dates,
        view.iterrows()
    ):

        open_price = float(row["Open"])
        high_price = float(row["High"])
        low_price = float(row["Low"])
        close_price = float(row["Close"])

        bullish = close_price >= open_price

        candle_color = (
            "green" if bullish else "red"
        )

        ax.vlines(
            date,
            low_price,
            high_price,
            color=candle_color,
            linewidth=0.8
        )

        body_bottom = min(
            open_price,
            close_price
        )

        body_height = max(
            abs(close_price - open_price),
            abs(close_price) * 0.00005
        )

        rect = Rectangle(
            (
                date - width / 2,
                body_bottom
            ),
            width,
            body_height,
            facecolor=candle_color,
            edgecolor=candle_color,
            alpha=0.75
        )

        ax.add_patch(rect)

    # Indicator lines

    ax.plot(
        view.index,
        view["center"],
        label="Adaptive Center",
        linewidth=1.4
    )

    ax.plot(
        view.index,
        view["upper"],
        linestyle="--",
        alpha=0.7,
        label="Upper Band"
    )

    ax.plot(
        view.index,
        view["lower"],
        linestyle="--",
        alpha=0.7,
        label="Lower Band"
    )

    ax.plot(
        view.index,
        view["trend"],
        linewidth=1.3,
        label="Trend"
    )

    # Latest signal levels

    if signal["side"] != "NO TRADE":

        ax.axhline(
            signal["stop"],
            linestyle=":",
            color="red",
            label="Stop Loss"
        )

        ax.axhline(
            signal["target1"],
            linestyle=":",
            color="green",
            label="Target 1"
        )

        ax.axhline(
            signal["target2"],
            linestyle=":",
            color="blue",
            label="Target 2"
        )

    ax.set_title(
        f"SA QUANT | {asset['name']} | 4H",
        fontsize=15,
        fontweight="bold"
    )

    ax.set_ylabel("Price")

    ax.legend(
        loc="upper left",
        fontsize=8,
        ncol=3
    )

    ax.grid(
        alpha=0.2
    )

    # Z-score panel

    ax_z.plot(
        view.index,
        view["zscore"],
        label="Normalized Deviation"
    )

    ax_z.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    ax_z.axhline(
        2,
        color="red",
        linestyle="--",
        alpha=0.5
    )

    ax_z.axhline(
        -2,
        color="green",
        linestyle="--",
        alpha=0.5
    )

    ax_z.set_ylabel("Z-score")

    ax_z.grid(alpha=0.2)

    # Performance panel

    ax_stats.axis("off")

    stats_text = (
        f"OOS TRADES: {oos_metrics['trades']}\n"
        f"WIN RATE: {oos_metrics['win_rate']:.1%}\n"
        f"PROFIT FACTOR: {oos_metrics['profit_factor']:.2f}\n"
        f"NET RETURN: {oos_metrics['net_return']:.2%}\n"
        f"MAX DRAWDOWN: {oos_metrics['max_drawdown']:.2%}\n"
        f"PER-TRADE SHARPE: {oos_metrics['sharpe']:.2f}\n"
        f"OPTIMIZED PARAMETERS: {json.dumps(params)}"
    )

    ax_stats.text(
        0.02,
        0.95,
        stats_text,
        va="top",
        ha="left",
        fontsize=9,
        family="monospace"
    )

    ax_z.xaxis.set_major_formatter(
        mdates.DateFormatter("%Y-%m-%d")
    )

    plt.setp(
        ax.get_xticklabels(),
        visible=False
    )

    fig.autofmt_xdate()

    fig.suptitle(
        "SA FINANCIAL | QUANTITATIVE COMMODITY SYSTEM",
        fontsize=17,
        fontweight="bold"
    )

    output_path = (
        REPORT_DIR /
        f"{asset_key}_{datetime.now(timezone.utc):%Y%m%d_%H%M}.png"
    )

    fig.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    plt.close(fig)

    return output_path


# ============================================================
# 11. REPORT GENERATION
# ============================================================

def create_telegram_report(
    asset,
    signal,
    train_metrics,
    oos_metrics,
    wf_results,
    last_price,
    best_score
):

    side = signal["side"]

    if side == "BUY":
        side_text = "🟢 BUY"
    elif side == "SELL":
        side_text = "🔴 SELL"
    else:
        side_text = "⚪ NO TRADE"

    if signal["side"] == "NO TRADE":

        trade_levels = (
            "No active signal on the latest completed candle."
        )

    else:

        trade_levels = (
            f"Entry zone: "
            f"{signal['entry_low']:,.2f} - "
            f"{signal['entry_high']:,.2f}\n"
            f"Stop Loss: {signal['stop']:,.2f}\n"
            f"Target 1: {signal['target1']:,.2f}\n"
            f"Target 2: {signal['target2']:,.2f}\n"
            f"Confidence score: "
            f"{signal['confidence']}/8\n"
            f"Signal type: {signal['signal_type']}"
        )

    if not wf_results.empty:

        wf_avg_return = (
            wf_results["net_return"].mean()
        )

        wf_avg_pf = (
            wf_results["profit_factor"].mean()
        )

        wf_text = (
            f"WF folds: {len(wf_results)}\n"
            f"WF average return: {wf_avg_return:.2%}\n"
            f"WF average PF: {wf_avg_pf:.2f}"
        )

    else:

        wf_text = "Walk-forward: insufficient results"

    report = f"""
<b>SA QUANT COMMODITY REPORT</b>

{asset['emoji']} <b>{asset['name']}</b>
Timeframe: 4H

<b>Latest Market Price</b>
{last_price:,.2f}

<b>Latest Signal</b>
{side_text}

{trade_levels}

<b>Out-of-Sample Performance</b>
Trades: {oos_metrics['trades']}
Win Rate: {oos_metrics['win_rate']:.1%}
Profit Factor: {oos_metrics['profit_factor']:.2f}
Net Return: {oos_metrics['net_return']:.2%}
Max Drawdown: {oos_metrics['max_drawdown']:.2%}
Per-trade Sharpe: {oos_metrics['sharpe']:.2f}

<b>Training Performance</b>
Trades: {train_metrics['trades']}
Win Rate: {train_metrics['win_rate']:.1%}
Profit Factor: {train_metrics['profit_factor']:.2f}

<b>Walk Forward</b>
{wf_text}

Optimization Score: {best_score:.4f}

<i>Signal is based on the latest completed 4H candle.
Execution, if any, is assumed at the next candle open.
This is a quantitative research report, not investment advice.</i>
"""

    return report.strip()


# ============================================================
# 12. ASSET PROCESSING
# ============================================================

def process_asset(asset_key, asset):

    print("\n" + "=" * 60)

    print(
        f"PROCESSING {asset['name']}"
    )

    print("=" * 60)

    # Download

    data = download_data(
        asset["ticker"]
    )

    # Chronological train / test split

    split = int(
        len(data) * TRAIN_RATIO
    )

    train = data.iloc[:split].copy()

    test = data.iloc[split:].copy()

    if len(train) < 180 or len(test) < 40:
        raise RuntimeError(
            "Insufficient train/test observations."
        )

    print(
        f"Data bars: {len(data)} | "
        f"Train: {len(train)} | "
        f"Test: {len(test)}"
    )

    # Optimize using training data only

    print("Starting Optuna optimization...")

    best_params, best_score = optimize_parameters(
        train,
        trials=OPTUNA_TRIALS
    )

    print("Best parameters:")
    print(best_params)

    # Training metrics

    train_trades, _ = run_backtest(
        train,
        best_params
    )

    train_metrics = calculate_metrics(
        train_trades
    )

    # Out-of-sample test

    print("Running out-of-sample test...")

    test_context = pd.concat([
        train.tail(200),
        test
    ])

    oos_trades, _ = run_backtest(
        test_context,
        best_params,
        start_time=test.index[0]
    )

    oos_metrics = calculate_metrics(
        oos_trades
    )

    # Walk-forward validation

    print("Running walk-forward validation...")

    wf_results = walk_forward_validation(
        data,
        folds=WF_FOLDS
    )

    # Current indicator and signal

    full_indicators = calculate_indicators(
        data,
        best_params
    )

    full_indicators = full_indicators.dropna(
        subset=[
            "center",
            "atr",
            "upper",
            "lower",
            "trend_slope"
        ]
    )

    signal = get_latest_signal(
        full_indicators
    )

    last_price = float(
        full_indicators["Close"].iloc[-1]
    )

    # Chart

    chart_path = create_chart(
        asset_key=asset_key,
        asset=asset,
        indicators=full_indicators,
        signal=signal,
        oos_metrics=oos_metrics,
        params=best_params
    )

    # Telegram report

    report = create_telegram_report(
        asset=asset,
        signal=signal,
        train_metrics=train_metrics,
        oos_metrics=oos_metrics,
        wf_results=wf_results,
        last_price=last_price,
        best_score=best_score
    )

    telegram_send_photo(
        chart_path,
        report
    )

    # Save trades and results

    prefix = (
        REPORT_DIR /
        f"{asset_key}_{datetime.now(timezone.utc):%Y%m%d_%H%M}"
    )

    train_trades.to_csv(
        f"{prefix}_train_trades.csv",
        index=False
    )

    oos_trades.to_csv(
        f"{prefix}_oos_trades.csv",
        index=False
    )

    wf_results.to_csv(
        f"{prefix}_walk_forward.csv",
        index=False
    )

    result = {

        "asset": asset_key,

        "ticker": asset["ticker"],

        "timestamp_utc": datetime.now(
            timezone.utc
        ).isoformat(),

        "last_price": last_price,

        "signal": signal,

        "best_params": best_params,

        "optimization_score": best_score,

        "train_metrics": train_metrics,

        "oos_metrics": oos_metrics,

        "walk_forward": (
            wf_results.to_dict("records")
        )
    }

    with open(
        f"{prefix}_result.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            result,
            file,
            ensure_ascii=False,
            indent=4,
            default=str
        )

    print(
        f"{asset_key} completed successfully."
    )

    return result


# ============================================================
# 13. MAIN
# ============================================================

def main():

    print("=" * 60)

    print("SA QUANT COMMODITY AGENT STARTED")

    print(
        datetime.now(timezone.utc).isoformat()
    )

    print("=" * 60)

    # Validate credentials before processing.

    get_telegram_credentials()

    successful = []
    failures = []

    for asset_key, asset in ASSETS.items():

        try:

            result = process_asset(
                asset_key,
                asset
            )

            successful.append(result)

        except Exception as exc:

            error = (
                f"{asset_key}: "
                f"{type(exc).__name__}: {exc}"
            )

            print("ERROR:", error)

            failures.append(error)

    # Summary message

    summary = [
        "<b>SA QUANT SYSTEM SUMMARY</b>",
        "",
        f"Successful assets: {len(successful)}",
        f"Failed assets: {len(failures)}",
        ""
    ]

    for result in successful:

        signal = result["signal"]

        summary.append(
            f"<b>{html.escape(result['asset'])}</b>"
        )

        summary.append(
            f"Price: {result['last_price']:,.2f}"
        )

        summary.append(
            f"Signal: {html.escape(signal['side'])}"
        )

        summary.append(
            f"OOS Return: "
            f"{result['oos_metrics']['net_return']:.2%}"
        )

        summary.append("")

    if failures:

        summary.append("<b>Errors</b>")

        for error in failures:

            summary.append(
                html.escape(error[:500])
            )

    telegram_send_message(
        "\n".join(summary)[:4000]
    )

    print("\nSYSTEM FINISHED")

    if failures and not successful:
        raise RuntimeError(
            "All asset processes failed."
        )


# ============================================================
# ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()
