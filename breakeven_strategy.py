# -*- coding: utf-8 -*-

"""
XAUUSD Back To Breakeven Strategy Agent

Data source:
    Yahoo Finance Gold Futures (GC=F) used as a proxy for XAUUSD.

Strategy:
    Breakout -> Pullback -> Entry

Entry models:
    Setup 1: Limit on breakout close / breakeven
    Setup 2: Stop above/below pullback candle
    Setup 3: Market after pullback candle close
    Setup 4: Limit on broken key level
    Setup 5: Stop above/below breakout candle
    Setup 6: Market after price action confirmation

Risk model:
    Initial balance: $10,000
    Risk per trade: 10%
    Move stop to breakeven after +1R
    Main target: +2R

Telegram environment variables:
    BOT_TOKEN
    CHAT_ID
"""

import os
import json
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf


# ============================================================
# CONFIGURATION
# ============================================================

SYMBOL = "GC=F"

INITIAL_BALANCE = 10000.0

RISK_PERCENT = 0.10

LOOKBACK_STRUCTURE = 20

MIN_BREAKOUT_BODY_RATIO = 0.55

PULLBACK_TOLERANCE_RATIO = 0.30

STOP_BUFFER = 0.10

NY_SESSION_START = "09:30"

NY_SESSION_END = "16:00"

HISTORY_FILE = "strategy_history.json"

BOT_TOKEN = os.getenv("BOT_TOKEN")

CHAT_ID = os.getenv("CHAT_ID")

NY_TZ = ZoneInfo("America/New_York")


# ============================================================
# TELEGRAM
# ============================================================

def send_telegram_message(message):
    """
    Send a message to Telegram.
    Telegram has message size limitations,
    so long reports are split into chunks.
    """

    if not BOT_TOKEN:
        print("ERROR: BOT_TOKEN is not set.")
        return

    if not CHAT_ID:
        print("ERROR: CHAT_ID is not set.")
        return

    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"

    max_length = 3900

    chunks = []

    current_chunk = ""

    for line in message.split("\n"):
        if len(current_chunk) + len(line) + 1 > max_length:
            if current_chunk:
                chunks.append(current_chunk)
            current_chunk = line
        else:
            current_chunk += line + "\n"

    if current_chunk:
        chunks.append(current_chunk)

    for chunk in chunks:
        payload = {
            "chat_id": CHAT_ID,
            "text": chunk,
            "parse_mode": "HTML",
            "disable_web_page_preview": True
        }

        try:
            response = requests.post(
                url,
                json=payload,
                timeout=30
            )

            if response.status_code != 200:
                print("Telegram API Error:")
                print(response.status_code)
                print(response.text)

        except Exception as error:
            print("Telegram Exception:")
            print(error)


# ============================================================
# DOWNLOAD DATA
# ============================================================

def download_data():
    """
    Download recent 1-minute Gold Futures data.

    Yahoo Finance limits intraday history,
    therefore period is limited to recent days.
    """

    print("Downloading market data...")

    data = yf.download(
        SYMBOL,
        period="7d",
        interval="1m",
        progress=False,
        auto_adjust=False,
        prepost=False,
        threads=False
    )

    if data is None or data.empty:
        raise RuntimeError("No market data received from Yahoo Finance.")

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    required_columns = ["Open", "High", "Low", "Close"]

    for column in required_columns:
        if column not in data.columns:
            raise RuntimeError(
                f"Required column not found: {column}"
            )

    data = data.dropna(subset=required_columns)

    data.index = pd.to_datetime(data.index)

    if data.index.tz is None:
        data.index = data.index.tz_localize("UTC")

    data.index = data.index.tz_convert(NY_TZ)

    print(f"Downloaded rows: {len(data)}")

    return data


# ============================================================
# FIND LAST COMPLETED TRADING DAY
# ============================================================

def get_last_completed_day(data):
    """
    Finds the latest date available in the downloaded dataset
    that is earlier than today's New York date.

    This avoids problems on weekends and Mondays.
    """

    if data.empty:
        return None, None

    today_ny = datetime.now(NY_TZ).date()

    available_dates = sorted(
        pd.Series(data.index.date).unique()
    )

    completed_dates = [
        item
        for item in available_dates
        if item < today_ny
    ]

    if not completed_dates:
        completed_dates = available_dates[:-1]

    if not completed_dates:
        return None, None

    target_date = completed_dates[-1]

    day_data = data[
        data.index.date == target_date
    ].copy()

    return target_date, day_data


# ============================================================
# FILTER NEW YORK SESSION
# ============================================================

def filter_ny_session(data):

    if data.empty:
        return data.copy()

    session_data = data.between_time(
        NY_SESSION_START,
        NY_SESSION_END
    ).copy()

    return session_data


# ============================================================
# RESAMPLE TO 5 MINUTES
# ============================================================

def resample_to_5_minutes(data):

    if data.empty:
        return data.copy()

    result = data.resample("5min").agg(
        {
            "Open": "first",
            "High": "max",
            "Low": "min",
            "Close": "last",
            "Volume": "sum"
        }
    )

    result = result.dropna(
        subset=["Open", "High", "Low", "Close"]
    )

    return result


# ============================================================
# CANDLE METRICS
# ============================================================

def candle_body_ratio(candle):

    candle_range = float(
        candle["High"] - candle["Low"]
    )

    if candle_range <= 0:
        return 0.0

    body = abs(
        float(candle["Close"] - candle["Open"])
    )

    return body / candle_range


def is_bullish(candle):
    return candle["Close"] > candle["Open"]


def is_bearish(candle):
    return candle["Close"] < candle["Open"]


# ============================================================
# DETECT BREAKOUTS
# ============================================================

def detect_breakouts(data):

    breakouts = []

    if len(data) <= LOOKBACK_STRUCTURE:
        return breakouts

    for i in range(
        LOOKBACK_STRUCTURE,
        len(data)
    ):

        current = data.iloc[i]

        previous = data.iloc[
            i - LOOKBACK_STRUCTURE:i
        ]

        resistance = float(
            previous["High"].max()
        )

        support = float(
            previous["Low"].min()
        )

        body_ratio = candle_body_ratio(
            current
        )

        # ---------------- LONG BREAKOUT ----------------

        if (
            current["Close"] > resistance
            and is_bullish(current)
            and body_ratio >= MIN_BREAKOUT_BODY_RATIO
        ):

            breakouts.append(
                {
                    "direction": "LONG",
                    "time": data.index[i],
                    "key_level": resistance,
                    "breakout_open": float(current["Open"]),
                    "breakout_high": float(current["High"]),
                    "breakout_low": float(current["Low"]),
                    "breakout_close": float(current["Close"]),
                    "body_ratio": float(body_ratio)
                }
            )

        # ---------------- SHORT BREAKOUT ----------------

        elif (
            current["Close"] < support
            and is_bearish(current)
            and body_ratio >= MIN_BREAKOUT_BODY_RATIO
        ):

            breakouts.append(
                {
                    "direction": "SHORT",
                    "time": data.index[i],
                    "key_level": support,
                    "breakout_open": float(current["Open"]),
                    "breakout_high": float(current["High"]),
                    "breakout_low": float(current["Low"]),
                    "breakout_close": float(current["Close"]),
                    "body_ratio": float(body_ratio)
                }
            )

    return breakouts


# ============================================================
# FIND FIRST VALID PULLBACK
# ============================================================

def find_pullback(data, breakout):

    future_data = data[
        data.index > breakout["time"]
    ]

    if future_data.empty:
        return None

    breakout_range = abs(
        breakout["breakout_high"]
        - breakout["breakout_low"]
    )

    tolerance = (
        breakout_range
        * PULLBACK_TOLERANCE_RATIO
    )

    direction = breakout["direction"]

    key_level = breakout["key_level"]

    breakout_close = breakout["breakout_close"]

    for timestamp, candle in future_data.iterrows():

        if direction == "LONG":

            touches_key_level = (
                candle["Low"]
                <= key_level + tolerance
            )

            touches_breakeven = (
                candle["Low"]
                <= breakout_close + tolerance
            )

            if (
                touches_key_level
                or touches_breakeven
            ):

                return {
                    "time": timestamp,
                    "open": float(candle["Open"]),
                    "high": float(candle["High"]),
                    "low": float(candle["Low"]),
                    "close": float(candle["Close"])
                }

        elif direction == "SHORT":

            touches_key_level = (
                candle["High"]
                >= key_level - tolerance
            )

            touches_breakeven = (
                candle["High"]
                >= breakout_close - tolerance
            )

            if (
                touches_key_level
                or touches_breakeven
            ):

                return {
                    "time": timestamp,
                    "open": float(candle["Open"]),
                    "high": float(candle["High"]),
                    "low": float(candle["Low"]),
                    "close": float(candle["Close"])
                }

    return None


# ============================================================
# PRICE ACTION CONFIRMATION
# ============================================================

def has_price_action_confirmation(
    direction,
    pullback
):

    candle_range = (
        pullback["high"]
        - pullback["low"]
    )

    if candle_range <= 0:
        return False

    body = abs(
        pullback["close"]
        - pullback["open"]
    )

    ratio = body / candle_range

    if direction == "LONG":

        return (
            pullback["close"] > pullback["open"]
            and ratio >= MIN_BREAKOUT_BODY_RATIO
        )

    if direction == "SHORT":

        return (
            pullback["close"] < pullback["open"]
            and ratio >= MIN_BREAKOUT_BODY_RATIO
        )

    return False


# ============================================================
# ENTRY PRICE
# ============================================================

def get_entry_price(
    setup,
    direction,
    breakout,
    pullback
):

    if direction == "LONG":

        if setup == 1:
            return breakout["breakout_close"]

        if setup == 2:
            return pullback["high"]

        if setup == 3:
            return pullback["close"]

        if setup == 4:
            return breakout["key_level"]

        if setup == 5:
            return breakout["breakout_high"]

        if setup == 6:
            return pullback["close"]

    elif direction == "SHORT":

        if setup == 1:
            return breakout["breakout_close"]

        if setup == 2:
            return pullback["low"]

        if setup == 3:
            return pullback["close"]

        if setup == 4:
            return breakout["key_level"]

        if setup == 5:
            return breakout["breakout_low"]

        if setup == 6:
            return pullback["close"]

    return None


# ============================================================
# STOP LOSS
# ============================================================

def get_stop_loss(
    direction,
    breakout,
    pullback
):

    if direction == "LONG":

        stop = min(
            breakout["breakout_low"],
            pullback["low"]
        )

        return stop - STOP_BUFFER

    if direction == "SHORT":

        stop = max(
            breakout["breakout_high"],
            pullback["high"]
        )

        return stop + STOP_BUFFER

    return None


# ============================================================
# CHECK PENDING ORDER TRIGGER
# ============================================================

def is_entry_triggered(
    setup,
    direction,
    entry,
    candle
):

    if setup in [3, 6]:
        return True

    if direction == "LONG":

        if setup in [1, 4]:
            return candle["Low"] <= entry

        if setup in [2, 5]:
            return candle["High"] >= entry

    elif direction == "SHORT":

        if setup in [1, 4]:
            return candle["High"] >= entry

        if setup in [2, 5]:
            return candle["Low"] <= entry

    return False


# ============================================================
# SIMULATE TRADE
# ============================================================

def simulate_trade(
    data,
    breakout,
    pullback,
    setup
):

    direction = breakout["direction"]

    # Setup 6 requires confirmation

    if setup == 6:

        if not has_price_action_confirmation(
            direction,
            pullback
        ):
            return None

    entry = get_entry_price(
        setup,
        direction,
        breakout,
        pullback
    )

    stop_loss = get_stop_loss(
        direction,
        breakout,
        pullback
    )

    if entry is None or stop_loss is None:
        return None

    risk_distance = abs(
        entry - stop_loss
    )

    if risk_distance <= 0:
        return None

    # Validate direction

    if direction == "LONG":

        if stop_loss >= entry:
            return None

        target_1r = entry + risk_distance

        target_2r = entry + (
            2 * risk_distance
        )

        target_3r = entry + (
            3 * risk_distance
        )

    else:

        if stop_loss <= entry:
            return None

        target_1r = entry - risk_distance

        target_2r = entry - (
            2 * risk_distance
        )

        target_3r = entry - (
            3 * risk_distance
        )

    future_data = data[
        data.index > pullback["time"]
    ]

    if future_data.empty:
        return None

    entry_triggered = False

    entry_time = None

    breakeven_active = False

    exit_price = None

    exit_time = None

    status = None

    max_favorable = 0.0

    max_adverse = 0.0

    # Market entry

    if setup in [3, 6]:

        entry_triggered = True

        entry_time = pullback["time"]

    # --------------------------------------------------------
    # LOOP THROUGH FUTURE CANDLES
    # --------------------------------------------------------

    for timestamp, candle in future_data.iterrows():

        high = float(candle["High"])

        low = float(candle["Low"])

        # Wait for pending entry

        if not entry_triggered:

            if is_entry_triggered(
                setup,
                direction,
                entry,
                candle
            ):

                entry_triggered = True

                entry_time = timestamp

            else:
                continue

        # ----------------------------------------------------
        # LONG
        # ----------------------------------------------------

        if direction == "LONG":

            favorable = high - entry

            adverse = entry - low

            max_favorable = max(
                max_favorable,
                favorable
            )

            max_adverse = max(
                max_adverse,
                adverse
            )

            # Conservative assumption:
            # Stop loss checked first before BE activation

            if not breakeven_active:

                if low <= stop_loss:

                    exit_price = stop_loss
                    exit_time = timestamp
                    status = "LOSS"

                    break

            # Activate breakeven after 1R

            if high >= target_1r:

                breakeven_active = True

            # After BE activation

            if breakeven_active:

                # Check TP2 first if reached

                if high >= target_2r:

                    exit_price = target_2r
                    exit_time = timestamp
                    status = "WIN_2R"

                    break

                # Breakeven

                if low <= entry:

                    exit_price = entry
                    exit_time = timestamp
                    status = "BREAKEVEN"

                    break

        # ----------------------------------------------------
        # SHORT
        # ----------------------------------------------------

        elif direction == "SHORT":

            favorable = entry - low

            adverse = high - entry

            max_favorable = max(
                max_favorable,
                favorable
            )

            max_adverse = max(
                max_adverse,
                adverse
            )

            if not breakeven_active:

                if high >= stop_loss:

                    exit_price = stop_loss
                    exit_time = timestamp
                    status = "LOSS"

                    break

            # Activate BE after 1R

            if low <= target_1r:

                breakeven_active = True

            if breakeven_active:

                # TP2

                if low <= target_2r:

                    exit_price = target_2r
                    exit_time = timestamp
                    status = "WIN_2R"

                    break

                # Breakeven

                if high >= entry:

                    exit_price = entry
                    exit_time = timestamp
                    status = "BREAKEVEN"

                    break

    # --------------------------------------------------------
    # IF ENTRY NEVER TRIGGERED
    # --------------------------------------------------------

    if not entry_triggered:
        return None

    # --------------------------------------------------------
    # SESSION CLOSE EXIT
    # --------------------------------------------------------

    if exit_price is None:

        last_candle = future_data.iloc[-1]

        exit_price = float(
            last_candle["Close"]
        )

        exit_time = future_data.index[-1]

        status = "SESSION_CLOSE"

    # --------------------------------------------------------
    # CALCULATE RESULT
    # --------------------------------------------------------

    if direction == "LONG":

        pnl_price = exit_price - entry

    else:

        pnl_price = entry - exit_price

    r_multiple = pnl_price / risk_distance

    return {
        "setup": int(setup),
        "direction": direction,
        "breakout_time": str(breakout["time"]),
        "pullback_time": str(pullback["time"]),
        "entry_time": str(entry_time),
        "exit_time": str(exit_time),
        "entry": round(float(entry), 2),
        "stop_loss": round(float(stop_loss), 2),
        "target_1r": round(float(target_1r), 2),
        "target_2r": round(float(target_2r), 2),
        "target_3r": round(float(target_3r), 2),
        "exit": round(float(exit_price), 2),
        "risk_distance": round(
            float(risk_distance),
            4
        ),
        "status": status,
        "r_multiple": round(
            float(r_multiple),
            3
        ),
        "mfe_r": round(
            float(
                max_favorable
                / risk_distance
            ),
            3
        ),
        "mae_r": round(
            float(
                max_adverse
                / risk_distance
            ),
            3
        )
    }


# ============================================================
# RUN STRATEGY
# ============================================================

def run_strategy(data):

    all_breakouts = detect_breakouts(data)

    print(
        f"Breakouts detected: {len(all_breakouts)}"
    )

    trades = []

    for breakout in all_breakouts:

        pullback = find_pullback(
            data,
            breakout
        )

        if pullback is None:
            continue

        for setup in range(1, 7):

            trade = simulate_trade(
                data,
                breakout,
                pullback,
                setup
            )

            if trade is not None:
                trades.append(trade)

    return trades


# ============================================================
# PERFORMANCE ANALYSIS
# ============================================================

def calculate_statistics(trades):

    if not trades:

        return {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "breakevens": 0,
            "win_rate": 0.0,
            "average_r": 0.0,
            "total_r": 0.0,
            "profit_factor": 0.0,
            "expectancy": 0.0,
            "average_mfe": 0.0,
            "average_mae": 0.0
        }

    results = pd.DataFrame(trades)

    total_trades = len(results)

    wins = len(
        results[
            results["r_multiple"] > 0
        ]
    )

    losses = len(
        results[
            results["r_multiple"] < 0
        ]
    )

    breakevens = len(
        results[
            results["r_multiple"] == 0
        ]
    )

    win_rate = (
        wins / total_trades
    ) * 100

    total_r = float(
        results["r_multiple"].sum()
    )

    average_r = float(
        results["r_multiple"].mean()
    )

    gross_profit = float(
        results.loc[
            results["r_multiple"] > 0,
            "r_multiple"
        ].sum()
    )

    gross_loss = abs(
        float(
            results.loc[
                results["r_multiple"] < 0,
                "r_multiple"
            ].sum()
        )
    )

    if gross_loss > 0:

        profit_factor = (
            gross_profit / gross_loss
        )

    else:

        profit_factor = (
            999.0
            if gross_profit > 0
            else 0.0
        )

    average_mfe = float(
        results["mfe_r"].mean()
    )

    average_mae = float(
        results["mae_r"].mean()
    )

    return {
        "trades": int(total_trades),
        "wins": int(wins),
        "losses": int(losses),
        "breakevens": int(breakevens),
        "win_rate": round(win_rate, 2),
        "average_r": round(average_r, 3),
        "total_r": round(total_r, 3),
        "profit_factor": round(
            profit_factor,
            3
        ),
        "expectancy": round(
            average_r,
            3
        ),
        "average_mfe": round(
            average_mfe,
            3
        ),
        "average_mae": round(
            average_mae,
            3
        )
    }


# ============================================================
# ANALYZE EACH SETUP SEPARATELY
# ============================================================

def analyze_setups(trades):

    results = {}

    for setup_number in range(1, 7):

        setup_trades = [
            trade
            for trade in trades
            if trade["setup"] == setup_number
        ]

        results[str(setup_number)] = (
            calculate_statistics(
                setup_trades
            )
        )

    return results


# ============================================================
# EQUITY CURVE
# ============================================================

def calculate_equity(trades):

    balance = INITIAL_BALANCE

    peak_balance = balance

    max_drawdown = 0.0

    equity_curve = [balance]

    for trade in trades:

        risk_amount = (
            balance
            * RISK_PERCENT
        )

        pnl = (
            risk_amount
            * trade["r_multiple"]
        )

        balance += pnl

        equity_curve.append(balance)

        if balance > peak_balance:
            peak_balance = balance

        drawdown = (
            (
                peak_balance - balance
            )
            / peak_balance
        ) * 100

        max_drawdown = max(
            max_drawdown,
            drawdown
        )

    total_return = (
        (
            balance / INITIAL_BALANCE
        ) - 1
    ) * 100

    return {
        "final_balance": round(balance, 2),
        "total_return": round(
            total_return,
            2
        ),
        "max_drawdown": round(
            max_drawdown,
            2
        )
    }


# ============================================================
# LOAD HISTORY
# ============================================================

def load_history():

    if not os.path.exists(HISTORY_FILE):
        return []

    try:

        with open(
            HISTORY_FILE,
            "r",
            encoding="utf-8"
        ) as file:

            history = json.load(file)

        if isinstance(history, list):
            return history

        return []

    except Exception as error:

        print(
            "History load error:"
        )

        print(error)

        return []


# ============================================================
# SAVE HISTORY
# ============================================================

def save_history(history):

    with open(
        HISTORY_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            history,
            file,
            ensure_ascii=False,
            indent=2
        )


# ============================================================
# GET ALL HISTORICAL TRADES FOR A SETUP
# ============================================================

def get_historical_setup_trades(
    history,
    setup_number
):

    trades = []

    for day in history:

        day_trades = day.get(
            "trades",
            []
        )

        for trade in day_trades:

            if trade.get("setup") == setup_number:
                trades.append(trade)

    return trades


# ============================================================
# FORMAT NUMBER
# ============================================================

def fmt(value, decimals=2):

    try:
        return f"{float(value):,.{decimals}f}"
    except Exception:
        return str(value)


# ============================================================
# GENERATE REPORT
# ============================================================

def generate_report(
    trading_date,
    trades,
    setup_statistics,
    history
):

    lines = []

    lines.append(
        "📊 <b>XAUUSD BACK TO BREAKEVEN REPORT</b>"
    )

    lines.append("")

    lines.append(
        f"📅 Trading Day: {trading_date}"
    )

    lines.append(
        "━━━━━━━━━━━━━━━━━━━━"
    )

    lines.append(
        "💰 <b>ACCOUNT CONFIGURATION</b>"
    )

    lines.append(
        f"Initial Balance: ${fmt(INITIAL_BALANCE, 0)}"
    )

    lines.append(
        f"Risk Per Trade: {RISK_PERCENT * 100:.0f}%"
    )

    lines.append(
        "Breakeven Activation: +1R"
    )

    lines.append(
        "Main Target: +2R"
    )

    lines.append(
        "Timeframe: 5 Minutes"
    )

    lines.append(
        "Session: New York"
    )

    lines.append(
        "━━━━━━━━━━━━━━━━━━━━"
    )

    lines.append(
        "📈 <b>DAILY SUMMARY</b>"
    )

    total_statistics = calculate_statistics(
        trades
    )

    lines.append(
        f"Total Trades: {total_statistics['trades']}"
    )

    lines.append(
        f"Winning Trades: {total_statistics['wins']}"
    )

    lines.append(
        f"Losing Trades: {total_statistics['losses']}"
    )

    lines.append(
        f"Breakeven Trades: {total_statistics['breakevens']}"
    )

    lines.append(
        f"Win Rate: {total_statistics['win_rate']:.2f}%"
    )

    lines.append(
        f"Total R: {total_statistics['total_r']:.3f}R"
    )

    lines.append(
        f"Average R: {total_statistics['average_r']:.3f}R"
    )

    lines.append(
        f"Profit Factor: {total_statistics['profit_factor']:.3f}"
    )

    lines.append(
        f"Average MFE: {total_statistics['average_mfe']:.3f}R"
    )

    lines.append(
        f"Average MAE: {total_statistics['average_mae']:.3f}R"
    )

    lines.append(
        "━━━━━━━━━━━━━━━━━━━━"
    )

    lines.append(
        "🧠 <b>6 ENTRY MODELS - DAILY RESULTS</b>"
    )

    setup_names = {
        1: "Limit on Breakout Close",
        2: "Stop Above Pullback",
        3: "Market After Pullback",
        4: "Limit on Key Level",
        5: "Stop on Breakout Candle",
        6: "Market with PA Confirmation"
    }

    for setup_number in range(1, 7):

        stats = setup_statistics.get(
            str(setup_number),
            calculate_statistics([])
        )

        lines.append("")

        lines.append(
            f"<b>Setup {setup_number}</b>"
        )

        lines.append(
            setup_names[setup_number]
        )

        lines.append(
            f"Trades: {stats['trades']}"
        )

        lines.append(
            f"Win Rate: {stats['win_rate']:.2f}%"
        )

        lines.append(
            f"Total R: {stats['total_r']:.3f}R"
        )

        lines.append(
            f"Average R: {stats['average_r']:.3f}R"
        )

        lines.append(
            f"Profit Factor: {stats['profit_factor']:.3f}"
        )

    lines.append(
        "━━━━━━━━━━━━━━━━━━━━"
    )

    lines.append(
        "📊 <b>HISTORICAL PERFORMANCE BY SETUP</b>"
    )

    for setup_number in range(1, 7):

        historical_trades = (
            get_historical_setup_trades(
                history,
                setup_number
            )
        )

        historical_stats = (
            calculate_statistics(
                historical_trades
            )
        )

        equity = calculate_equity(
            historical_trades
        )

        lines.append("")

        lines.append(
            f"<b>Setup {setup_number} Historical</b>"
        )

        lines.append(
            f"Trades: {historical_stats['trades']}"
        )

        lines.append(
            f"Win Rate: {historical_stats['win_rate']:.2f}%"
        )

        lines.append(
            f"Total R: {historical_stats['total_r']:.2f}R"
        )

        lines.append(
            f"Average R: {historical_stats['average_r']:.3f}R"
        )

        lines.append(
            f"Profit Factor: {historical_stats['profit_factor']:.3f}"
        )

        lines.append(
            f"Simulated Balance: ${fmt(equity['final_balance'])}"
        )

        lines.append(
            f"Return: {equity['total_return']:.2f}%"
        )

        lines.append(
            f"Max Drawdown: {equity['max_drawdown']:.2f}%"
        )

    lines.append(
        "━━━━━━━━━━━━━━━━━━━━"
    )

    lines.append(
        "📋 <b>DAILY TRADE DETAILS</b>"
    )

    if not trades:

        lines.append("")

        lines.append(
            "No valid trades were generated."
        )

    else:

        for index, trade in enumerate(
            trades,
            start=1
        ):

            lines.append("")

            if trade["r_multiple"] > 0:
                result_icon = "🟢"
            elif trade["r_multiple"] < 0:
                result_icon = "🔴"
            else:
                result_icon = "⚪"

            lines.append(
                f"{result_icon} <b>Trade {index}</b>"
            )

            lines.append(
                f"Setup: {trade['setup']}"
            )

            lines.append(
                f"Direction: {trade['direction']}"
            )

            lines.append(
                f"Entry: {trade['entry']}"
            )

            lines.append(
                f"SL: {trade['stop_loss']}"
            )

            lines.append(
                f"TP 1R: {trade['target_1r']}"
            )

            lines.append(
                f"TP 2R: {trade['target_2r']}"
            )

            lines.append(
                f"Exit: {trade['exit']}"
            )

            lines.append(
                f"Result: {trade['r_multiple']}R"
            )

            lines.append(
                f"Status: {trade['status']}"
            )

            lines.append(
                f"MFE: {trade['mfe_r']}R"
            )

            lines.append(
                f"MAE: {trade['mae_r']}R"
            )

    lines.append(
        "━━━━━━━━━━━━━━━━━━━━"
    )

    lines.append(
        "⚠️ <b>IMPORTANT</b>"
    )

    lines.append(
        "10% risk per trade is extremely aggressive."
    )

    lines.append(
        "This agent is designed for statistical validation."
    )

    return "\n".join(lines)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("XAUUSD BACK TO BREAKEVEN AGENT")
    print("=" * 60)

    try:

        # ----------------------------------------------------
        # DOWNLOAD
        # ----------------------------------------------------

        data = download_data()

        # ----------------------------------------------------
        # FIND LAST COMPLETED DAY
        # ----------------------------------------------------

        trading_date, day_data = (
            get_last_completed_day(
                data
            )
        )

        if trading_date is None:

            raise RuntimeError(
                "Could not determine a completed trading day."
            )

        print(
            f"Selected trading date: {trading_date}"
        )

        print(
            f"Rows before session filter: {len(day_data)}"
        )

        # ----------------------------------------------------
        # FILTER NY SESSION
        # ----------------------------------------------------

        session_data = filter_ny_session(
            day_data
        )

        print(
            f"NY session rows: {len(session_data)}"
        )

        # ----------------------------------------------------
        # RESAMPLE
        # ----------------------------------------------------

        data_5m = resample_to_5_minutes(
            session_data
        )

        print(
            f"5 minute candles: {len(data_5m)}"
        )

        # ----------------------------------------------------
        # RUN STRATEGY
        # ----------------------------------------------------

        trades = []

        if not data_5m.empty:

            trades = run_strategy(
                data_5m
            )

        print(
            f"Total trades: {len(trades)}"
        )

        # ----------------------------------------------------
        # DAILY STATISTICS
        # ----------------------------------------------------

        setup_statistics = analyze_setups(
            trades
        )

        # ----------------------------------------------------
        # LOAD HISTORY
        # ----------------------------------------------------

        history = load_history()

        # Remove duplicate date

        history = [
            item
            for item in history
            if item.get("date") != str(trading_date)
        ]

        # Add current day

        history.append(
            {
                "date": str(trading_date),
                "trades": trades,
                "setup_statistics": setup_statistics
            }
        )

        # Sort history

        history = sorted(
            history,
            key=lambda item: item.get(
                "date",
                ""
            )
        )

        # ----------------------------------------------------
        # SAVE HISTORY
        # ----------------------------------------------------

        save_history(
            history
        )

        # ----------------------------------------------------
        # GENERATE REPORT
        # ----------------------------------------------------

        report = generate_report(
            trading_date=trading_date,
            trades=trades,
            setup_statistics=setup_statistics,
            history=history
        )

        print("")
        print(report)

        # ----------------------------------------------------
        # SEND TELEGRAM
        # ----------------------------------------------------

        send_telegram_message(
            report
        )

        print("")
        print("Process completed successfully.")

    except Exception as error:

        error_message = (
            "❌ <b>XAUUSD AGENT ERROR</b>\n\n"
            f"<b>Error:</b> {type(error).__name__}\n"
            f"<b>Message:</b> {str(error)}"
        )

        print(error_message)

        send_telegram_message(
            error_message
        )

        raise


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":
    main()
