# -- coding: utf-8 --

"""
XAUUSD BACK TO BREAKEVEN STRATEGY AGENT

Strategy:
Back To Breakeven / Breakout Pullback
...

Strategy:
Back To Breakeven / Breakout Pullback

Market:
Gold Futures (GC=F) as XAUUSD proxy

Data:
1-minute data
Resampled to 5-minute candles for structure detection

Session:
New York Session
09:30 -> 16:00 America/New_York

Entry Models:
Setup 1 -> Limit on Breakout Close / Breakeven
Setup 2 -> Stop above/below Pullback Candle
Setup 3 -> Market after Pullback Candle Close
Setup 4 -> Limit on Key Broken Level
Setup 5 -> Stop on Breakout Candle High/Low
Setup 6 -> Market after Price Action Confirmation

Risk Management:
Initial Balance: $10,000
Risk Per Trade: 10%
TP1 = 1R -> Move SL to Breakeven
TP2 = 2R -> Main Exit
TP3 = 3R -> Statistical Reference

Telegram:
BOT_TOKEN
CHAT_ID

======================================================================
“””

import os
import json
import requests
import pandas as pd
import numpy as np
import yfinance as yf

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

=====================================================================

CONFIGURATION

=====================================================================

INITIAL_BALANCE = 10000.0

RISK_PERCENT = 0.10

LOOKBACK_STRUCTURE = 20

BODY_STRENGTH = 0.55

NY_SESSION_START = “09:30”

NY_SESSION_END = “16:00”

STOP_BUFFER = 0.10

PULLBACK_TOLERANCE_PERCENT = 0.30

DATA_FILE = “strategy_history.json”

BOT_TOKEN = os.getenv(“BOT_TOKEN”)

CHAT_ID = os.getenv(“CHAT_ID”)

=====================================================================

TELEGRAM

=====================================================================

def send_telegram_message(message):

if not BOT_TOKEN or not CHAT_ID:
    print("BOT_TOKEN or CHAT_ID not found.")
    return
url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
# Telegram message limit protection
max_length = 4000
messages = [
    message[i:i + max_length]
    for i in range(
        0,
        len(message),
        max_length
    )
]
for msg in messages:
    payload = {
        "chat_id": CHAT_ID,
        "text": msg,
        "parse_mode": "HTML"
    }
    try:
        response = requests.post(
            url,
            json=payload,
            timeout=30
        )
        if response.status_code != 200:
            print(
                "Telegram Error:",
                response.text
            )
    except Exception as e:
        print(
            "Telegram Exception:",
            e
        )

=====================================================================

DOWNLOAD GOLD DATA

=====================================================================

def download_gold_data():

print("Downloading Gold data...")
df = yf.download(
    "GC=F",
    period="5d",
    interval="1m",
    progress=False,
    auto_adjust=False
)
if df.empty:
    raise ValueError(
        "No Gold data received"
    )
if isinstance(
    df.columns,
    pd.MultiIndex
):
    df.columns = df.columns.get_level_values(0)
df = df.dropna()
df.index = pd.to_datetime(
    df.index
)
if df.index.tz is None:
    df.index = df.index.tz_localize(
        "UTC"
    )
print(
    f"Downloaded rows: {len(df)}"
)
return df

=====================================================================

CONVERT TIMEZONE

=====================================================================

def convert_to_newyork(df):

df = df.copy()
ny_timezone = ZoneInfo(
    "America/New_York"
)
df.index = df.index.tz_convert(
    ny_timezone
)
return df

=====================================================================

GET YESTERDAY DATA

=====================================================================

def get_yesterday_data(df):

ny_timezone = ZoneInfo(
    "America/New_York"
)
now_ny = datetime.now(
    ny_timezone
)
yesterday = (
    now_ny - timedelta(days=1)
).date()
df = df[
    df.index.date == yesterday
].copy()
return df, yesterday

=====================================================================

FILTER NEW YORK SESSION

=====================================================================

def filter_new_york_session(df):

if df.empty:
    return df
session = df.between_time(
    NY_SESSION_START,
    NY_SESSION_END
)
return session.copy()

=====================================================================

RESAMPLE TO 5 MINUTES

=====================================================================

def resample_to_5_minutes(df):

if df.empty:
    return df
df5 = pd.DataFrame()
df5["Open"] = (
    df["Open"]
    .resample("5min")
    .first()
)
df5["High"] = (
    df["High"]
    .resample("5min")
    .max()
)
df5["Low"] = (
    df["Low"]
    .resample("5min")
    .min()
)
df5["Close"] = (
    df["Close"]
    .resample("5min")
    .last()
)
if "Volume" in df.columns:
    df5["Volume"] = (
        df["Volume"]
        .resample("5min")
        .sum()
    )
else:
    df5["Volume"] = 0
df5 = df5.dropna()
return df5

=====================================================================

CANDLE STRENGTH

=====================================================================

def get_candle_strength(candle):

candle_range = (
    candle["High"]
    -
    candle["Low"]
)
if candle_range <= 0:
    return 0
body = abs(
    candle["Close"]
    -
    candle["Open"]
)
strength = body / candle_range
return strength

=====================================================================

DETECT VALID BREAKOUTS

=====================================================================

def detect_breakouts(df):

breakouts = []
if len(df) < LOOKBACK_STRUCTURE + 1:
    return breakouts
for i in range(
    LOOKBACK_STRUCTURE,
    len(df)
):
    current = df.iloc[i]
    previous = df.iloc[
        i - LOOKBACK_STRUCTURE:i
    ]
    resistance = previous["High"].max()
    support = previous["Low"].min()
    strength = get_candle_strength(
        current
    )
    # =============================================================
    # LONG BREAKOUT
    # =============================================================
    if (
        current["Close"] > resistance
        and
        current["Close"] > current["Open"]
        and
        strength >= BODY_STRENGTH
    ):
        breakouts.append({
            "type": "LONG",
            "time": df.index[i],
            "breakout_open": float(
                current["Open"]
            ),
            "breakout_high": float(
                current["High"]
            ),
            "breakout_low": float(
                current["Low"]
            ),
            "breakout_close": float(
                current["Close"]
            ),
            "key_level": float(
                resistance
            ),
            "strength": float(
                strength
            )
        })
    # =============================================================
    # SHORT BREAKOUT
    # =============================================================
    elif (
        current["Close"] < support
        and
        current["Close"] < current["Open"]
        and
        strength >= BODY_STRENGTH
    ):
        breakouts.append({
            "type": "SHORT",
            "time": df.index[i],
            "breakout_open": float(
                current["Open"]
            ),
            "breakout_high": float(
                current["High"]
            ),
            "breakout_low": float(
                current["Low"]
            ),
            "breakout_close": float(
                current["Close"]
            ),
            "key_level": float(
                support
            ),
            "strength": float(
                strength
            )
        })
return breakouts

=====================================================================

FIND PULLBACK

=====================================================================

def find_pullback(df, breakout):

breakout_time = breakout["time"]
future = df[
    df.index > breakout_time
]
if future.empty:
    return None
direction = breakout["type"]
key_level = breakout["key_level"]
breakout_close = breakout[
    "breakout_close"
]
breakout_range = abs(
    breakout["breakout_high"]
    -
    breakout["breakout_low"]
)
tolerance = (
    breakout_range
    *
    PULLBACK_TOLERANCE_PERCENT
)
for index, row in future.iterrows():
    # =============================================================
    # LONG PULLBACK
    # =============================================================
    if direction == "LONG":
        touched_key_level = (
            row["Low"]
            <=
            key_level + tolerance
        )
        touched_breakout_close = (
            row["Low"]
            <=
            breakout_close + tolerance
        )
        if (
            touched_key_level
            or
            touched_breakout_close
        ):
            return {
                "time": index,
                "open": float(
                    row["Open"]
                ),
                "high": float(
                    row["High"]
                ),
                "low": float(
                    row["Low"]
                ),
                "close": float(
                    row["Close"]
                )
            }
    # =============================================================
    # SHORT PULLBACK
    # =============================================================
    elif direction == "SHORT":
        touched_key_level = (
            row["High"]
            >=
            key_level - tolerance
        )
        touched_breakout_close = (
            row["High"]
            >=
            breakout_close - tolerance
        )
        if (
            touched_key_level
            or
            touched_breakout_close
        ):
            return {
                "time": index,
                "open": float(
                    row["Open"]
                ),
                "high": float(
                    row["High"]
                ),
                "low": float(
                    row["Low"]
                ),
                "close": float(
                    row["Close"]
                )
            }
return None

=====================================================================

PRICE ACTION CONFIRMATION

=====================================================================

def has_price_action_confirmation(

direction,
candle

):

candle_range = (
    candle["high"]
    -
    candle["low"]
)
if candle_range <= 0:
    return False
body = abs(
    candle["close"]
    -
    candle["open"]
)
strength = body / candle_range
if direction == "LONG":
    return (
        candle["close"]
        >
        candle["open"]
        and
        strength >= BODY_STRENGTH
    )
elif direction == "SHORT":
    return (
        candle["close"]
        <
        candle["open"]
        and
        strength >= BODY_STRENGTH
    )
return False

=====================================================================

CALCULATE ENTRY PRICE

=====================================================================

def calculate_entry(

setup,
direction,
breakout,
pullback

):

# =============================================================
# LONG
# =============================================================
if direction == "LONG":
    # Setup 1
    # Buy Limit on Breakeven / Breakout Close
    if setup == 1:
        return breakout[
            "breakout_close"
        ]
    # Setup 2
    # Buy Stop above Pullback Candle
    elif setup == 2:
        return pullback["high"]
    # Setup 3
    # Buy Market after Pullback Close
    elif setup == 3:
        return pullback["close"]
    # Setup 4
    # Buy Limit on Key Level
    elif setup == 4:
        return breakout["key_level"]
    # Setup 5
    # Buy Stop above Breakout Candle
    elif setup == 5:
        return breakout[
            "breakout_high"
        ]
    # Setup 6
    # Market with Price Action Confirmation
    elif setup == 6:
        return pullback["close"]
# =============================================================
# SHORT
# =============================================================
elif direction == "SHORT":
    if setup == 1:
        return breakout[
            "breakout_close"
        ]
    elif setup == 2:
        return pullback["low"]
    elif setup == 3:
        return pullback["close"]
    elif setup == 4:
        return breakout["key_level"]
    elif setup == 5:
        return breakout[
            "breakout_low"
        ]
    elif setup == 6:
        return pullback["close"]
return None

=====================================================================

CALCULATE STOP LOSS

=====================================================================

def calculate_stop_loss(

direction,
breakout,
pullback

):

if direction == "LONG":
    swing_low = min(
        breakout["breakout_low"],
        pullback["low"]
    )
    return swing_low - STOP_BUFFER
elif direction == "SHORT":
    swing_high = max(
        breakout["breakout_high"],
        pullback["high"]
    )
    return swing_high + STOP_BUFFER
return None

=====================================================================

CHECK IF ENTRY IS TRIGGERED

=====================================================================

def check_entry_trigger(

setup,
direction,
entry,
candle

):

# Market entries happen immediately
if setup in [3, 6]:
    return True
# =============================================================
# LONG
# =============================================================
if direction == "LONG":
    if setup in [1, 4]:
        return (
            candle["Low"]
            <=
            entry
        )
    elif setup in [2, 5]:
        return (
            candle["High"]
            >=
            entry
        )
# =============================================================
# SHORT
# =============================================================
elif direction == "SHORT":
    if setup in [1, 4]:
        return (
            candle["High"]
            >=
            entry
        )
    elif setup in [2, 5]:
        return (
            candle["Low"]
            <=
            entry
        )
return False

=====================================================================

SIMULATE SINGLE TRADE

=====================================================================

def simulate_trade(

df,
breakout,
pullback,
setup

):

direction = breakout["type"]
# Setup 6 requires confirmation
if setup == 6:
    if not has_price_action_confirmation(
        direction,
        pullback
    ):
        return None
entry = calculate_entry(
    setup,
    direction,
    breakout,
    pullback
)
if entry is None:
    return None
sl = calculate_stop_loss(
    direction,
    breakout,
    pullback
)
risk_distance = abs(
    entry - sl
)
if risk_distance <= 0:
    return None
# =============================================================
# TARGETS
# =============================================================
if direction == "LONG":
    tp1 = entry + risk_distance
    tp2 = entry + (
        risk_distance * 2
    )
    tp3 = entry + (
        risk_distance * 3
    )
else:
    tp1 = entry - risk_distance
    tp2 = entry - (
        risk_distance * 2
    )
    tp3 = entry - (
        risk_distance * 3
    )
future = df[
    df.index > pullback["time"]
]
if future.empty:
    return None
entry_triggered = False
entry_time = None
breakeven_active = False
max_favorable = 0.0
max_adverse = 0.0
exit_price = None
exit_time = None
status = "OPEN"
# =============================================================
# MARKET ENTRY
# =============================================================
if setup in [3, 6]:
    entry_triggered = True
    entry_time = pullback["time"]
# =============================================================
# CANDLE LOOP
# =============================================================
for index, row in future.iterrows():
    high = float(row["High"])
    low = float(row["Low"])
    # =========================================================
    # WAIT FOR PENDING ORDER
    # =========================================================
    if not entry_triggered:
        if check_entry_trigger(
            setup,
            direction,
            entry,
            row
        ):
            entry_triggered = True
            entry_time = index
        else:
            continue
    # =========================================================
    # LONG TRADE
    # =========================================================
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
        # STOP LOSS BEFORE BE
        if not breakeven_active:
            if low <= sl:
                exit_price = sl
                exit_time = index
                status = "LOSS"
                break
        # HIT 1R
        if high >= tp1:
            breakeven_active = True
        # BREAKEVEN EXIT
        if breakeven_active:
            if low <= entry:
                exit_price = entry
                exit_time = index
                status = "BREAKEVEN"
                break
        # TP2
        if high >= tp2:
            exit_price = tp2
            exit_time = index
            status = "WIN_2R"
            break
    # =========================================================
    # SHORT TRADE
    # =========================================================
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
        # STOP LOSS BEFORE BE
        if not breakeven_active:
            if high >= sl:
                exit_price = sl
                exit_time = index
                status = "LOSS"
                break
        # HIT 1R
        if low <= tp1:
            breakeven_active = True
        # BREAKEVEN EXIT
        if breakeven_active:
            if high >= entry:
                exit_price = entry
                exit_time = index
                status = "BREAKEVEN"
                break
        # TP2
        if low <= tp2:
            exit_price = tp2
            exit_time = index
            status = "WIN_2R"
            break
# =============================================================
# NO EXIT -> SESSION CLOSE
# =============================================================
if entry_triggered and exit_price is None:
    last = future.iloc[-1]
    exit_price = float(
        last["Close"]
    )
    exit_time = future.index[-1]
    status = "SESSION_CLOSE"
# Order never triggered
if not entry_triggered:
    return None
# =============================================================
# CALCULATE RESULT
# =============================================================
if direction == "LONG":
    pnl_price = (
        exit_price
        -
        entry
    )
else:
    pnl_price = (
        entry
        -
        exit_price
    )
r_multiple = (
    pnl_price
    /
    risk_distance
)
return {
    "setup": int(setup),
    "direction": direction,
    "breakout_time": str(
        breakout["time"]
    ),
    "pullback_time": str(
        pullback["time"]
    ),
    "entry_time": str(
        entry_time
    ),
    "exit_time": str(
        exit_time
    ),
    "entry": round(
        float(entry),
        2
    ),
    "stop_loss": round(
        float(sl),
        2
    ),
    "tp1": round(
        float(tp1),
        2
    ),
    "tp2": round(
        float(tp2),
        2
    ),
    "tp3": round(
        float(tp3),
        2
    ),
    "exit": round(
        float(exit_price),
        2
    ),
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
            /
            risk_distance
        ),
        2
    ),
    "mae_r": round(
        float(
            max_adverse
            /
            risk_distance
        ),
        2
    )
}

=====================================================================

RUN STRATEGY

=====================================================================

def run_strategy(df):

breakouts = detect_breakouts(df)
print(
    f"Breakouts detected: {len(breakouts)}"
)
trades = []
for breakout in breakouts:
    pullback = find_pullback(
        df,
        breakout
    )
    if pullback is None:
        continue
    for setup in range(1, 7):
        trade = simulate_trade(
            df,
            breakout,
            pullback,
            setup
        )
        if trade is not None:
            trades.append(trade)
return trades

=====================================================================

ANALYZE SETUP PERFORMANCE

=====================================================================

def analyze_performance(trades):

results = {}
if not trades:
    return results
df = pd.DataFrame(trades)
for setup in range(1, 7):
    setup_df = df[
        df["setup"] == setup
    ].copy()
    if setup_df.empty:
        results[str(setup)] = {
            "trades": 0,
            "wins": 0,
            "losses": 0,
            "breakevens": 0,
            "winrate": 0,
            "average_r": 0,
            "total_r": 0,
            "profit_factor": 0
        }
        continue
    wins = len(
        setup_df[
            setup_df["r_multiple"] > 0
        ]
    )
    losses = len(
        setup_df[
            setup_df["r_multiple"] < 0
        ]
    )
    breakevens = len(
        setup_df[
            setup_df["r_multiple"] == 0
        ]
    )
    total = len(setup_df)
    winrate = (
        wins / total
    ) * 100
    average_r = (
        setup_df["r_multiple"]
        .mean()
    )
    total_r = (
        setup_df["r_multiple"]
        .sum()
    )
    gross_profit = (
        setup_df.loc[
            setup_df["r_multiple"] > 0,
            "r_multiple"
        ]
        .sum()
    )
    gross_loss = abs(
        setup_df.loc[
            setup_df["r_multiple"] < 0,
            "r_multiple"
        ]
        .sum()
    )
    if gross_loss > 0:
        profit_factor = (
            gross_profit
            /
            gross_loss
        )
    else:
        profit_factor = 0
    results[str(setup)] = {
        "trades": int(total),
        "wins": int(wins),
        "losses": int(losses),
        "breakevens": int(breakevens),
        "winrate": round(
            float(winrate),
            2
        ),
        "average_r": round(
            float(average_r),
            3
        ),
        "total_r": round(
            float(total_r),
            3
        ),
        "profit_factor": round(
            float(profit_factor),
            2
        )
    }
return results

=====================================================================

CALCULATE EQUITY CURVE

=====================================================================

def calculate_equity_curve(trades):

if not trades:
    return {
        "final_balance": INITIAL_BALANCE,
        "equity_curve": [
            INITIAL_BALANCE
        ],
        "max_drawdown": 0
    }
balance = INITIAL_BALANCE
peak = balance
max_drawdown = 0
equity_curve = [balance]
for trade in trades:
    risk_amount = (
        balance
        *
        RISK_PERCENT
    )
    pnl = (
        risk_amount
        *
        trade["r_multiple"]
    )
    balance += pnl
    equity_curve.append(
        balance
    )
    if balance > peak:
        peak = balance
    drawdown = (
        (peak - balance)
        /
        peak
    ) * 100
    max_drawdown = max(
        max_drawdown,
        drawdown
    )
return {
    "final_balance": round(
        balance,
        2
    ),
    "equity_curve": equity_curve,
    "max_drawdown": round(
        max_drawdown,
        2
    )
}

=====================================================================

LOAD HISTORY

=====================================================================

def load_history():

if not os.path.exists(DATA_FILE):
    return []
try:
    with open(
        DATA_FILE,
        "r",
        encoding="utf-8"
    ) as f:
        return json.load(f)
except Exception as e:
    print(
        "History load error:",
        e
    )
    return []

=====================================================================

SAVE HISTORY

=====================================================================

def save_history(history):

with open(
    DATA_FILE,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        history,
        f,
        ensure_ascii=False,
        indent=2
    )

=====================================================================

GENERATE DAILY REPORT

=====================================================================

def generate_report(

date,
trades,
summary,
cumulative_trades

):

separator = "━━━━━━━━━━━━━━━━━━━━"
# =============================================================
# NO TRADES
# =============================================================
if not trades:
    return f"""

📊 XAUUSD BACK TO BREAKEVEN

📅 تاریخ بررسی: {date}

{separator}

⏰ سشن بررسی شده

New York Session
09:30 - 16:00

{separator}

❌ هیچ معامله معتبری پیدا نشد

در سشن نیویورک روز گذشته،
ترکیب معتبر:

Breakout → Pullback → Entry

بر اساس قوانین تعریف شده تشکیل نشده است.

“””

# =============================================================
# DAILY STATISTICS
# =============================================================
total_trades = len(trades)
wins = len([
    x for x in trades
    if x["r_multiple"] > 0
])
losses = len([
    x for x in trades
    if x["r_multiple"] < 0
])
breakevens = len([
    x for x in trades
    if x["r_multiple"] == 0
])
total_r = sum(
    x["r_multiple"]
    for x in trades
)
avg_r = (
    total_r
    /
    total_trades
)
winrate = (
    wins
    /
    total_trades
) * 100
# =============================================================
# DAILY EQUITY
# =============================================================
equity = calculate_equity_curve(
    trades
)
# =============================================================
# CUMULATIVE EQUITY
# =============================================================
cumulative_equity = calculate_equity_curve(
    cumulative_trades
)
report = f"""

📊 XAUUSD BACK TO BREAKEVEN REPORT

📅 Trading Day: {date}

{separator}

💰 ACCOUNT CONFIGURATION

Initial Balance: ${INITIAL_BALANCE:,.0f}

Risk Per Trade: {RISK_PERCENT * 100:.0f}%

Main Target: 2R

Breakeven Activation: +1R

{separator}

📈 DAILY PERFORMANCE

Total Trades: {total_trades}

🟢 Wins: {wins}

🔴 Losses: {losses}

⚪ Breakeven: {breakevens}

Win Rate: {winrate:.1f}%

Total R: {total_r:.2f}R

Average R: {avg_r:.2f}R

Daily Simulated Balance: ${equity[‘final_balance’]:,.2f}

Max Drawdown: {equity[‘max_drawdown’]:.2f}%

{separator}

🧠 6 ENTRY MODELS COMPARISON

“””

for setup in range(1, 7):
    data = summary.get(
        str(setup),
        None
    )
    if data is None:
        continue
    report += f"""

🔹 Setup {setup}

Trades: {data[‘trades’]}

Win Rate: {data[‘winrate’]}%

Average R: {data[‘average_r’]}R

Total R: {data[‘total_r’]}R

Profit Factor: {data[‘profit_factor’]}

“””

# =============================================================
# CUMULATIVE PERFORMANCE
# =============================================================
report += f"""

{separator}

📊 CUMULATIVE PERFORMANCE

Total Historical Trades:
{len(cumulative_trades)}

Current Simulated Balance:
${cumulative_equity[‘final_balance’]:,.2f}

Total Return:
{((cumulative_equity[‘final_balance’] / INITIAL_BALANCE) - 1) * 100:.2f}%

Maximum Drawdown:
{cumulative_equity[‘max_drawdown’]:.2f}%

{separator}

📋 TRADE DETAILS

“””

for i, trade in enumerate(
    trades,
    start=1
):
    if trade["r_multiple"] > 0:
        emoji = "🟢"
    elif trade["r_multiple"] < 0:
        emoji = "🔴"
    else:
        emoji = "⚪"
    report += f"""

{emoji} TRADE {i}

Setup: {trade[‘setup’]}

Direction: {trade[‘direction’]}

Entry: {trade[‘entry’]}

SL: {trade[‘stop_loss’]}

TP1: {trade[‘tp1’]}

TP2: {trade[‘tp2’]}

Exit: {trade[‘exit’]}

Result: {trade[‘r_multiple’]}R

Status: {trade[‘status’]}

MFE: {trade[‘mfe_r’]}R

MAE: {trade[‘mae_r’]}R

“””

report += f"""

{separator}

⚠️ RISK WARNING

Risk per trade is configured at 10%.

This is an aggressive risk level.

The purpose of this agent is primarily
statistical validation of the strategy.

“””

return report

=====================================================================

MAIN

=====================================================================

def main():

print()
print("=" * 70)
print(
    "XAUUSD BACK TO BREAKEVEN STRATEGY AGENT"
)
print("=" * 70)
print()
# =============================================================
# DOWNLOAD DATA
# =============================================================
df = download_gold_data()
# =============================================================
# TIMEZONE
# =============================================================
df = convert_to_newyork(df)
# =============================================================
# GET YESTERDAY
# =============================================================
df, yesterday = get_yesterday_data(
    df
)
if df.empty:
    print(
        "No data available for yesterday."
    )
    return
# =============================================================
# FILTER NY SESSION
# =============================================================
df = filter_new_york_session(
    df
)
print(
    f"NY Session rows: {len(df)}"
)
if df.empty:
    print(
        "No New York session data."
    )
    return
# =============================================================
# RESAMPLE
# =============================================================
df5 = resample_to_5_minutes(
    df
)
print(
    f"5 Minute candles: {len(df5)}"
)
# =============================================================
# RUN STRATEGY
# =============================================================
trades = run_strategy(
    df5
)
print(
    f"Trades generated: {len(trades)}"
)
# =============================================================
# DAILY ANALYSIS
# =============================================================
summary = analyze_performance(
    trades
)
# =============================================================
# HISTORY
# =============================================================
history = load_history()
# Prevent duplicate date
history = [
    x for x in history
    if x.get("date") != str(yesterday)
]
history.append({
    "date": str(yesterday),
    "trades": trades,
    "summary": summary
})
save_history(
    history
)
# =============================================================
# CUMULATIVE TRADES
# =============================================================
cumulative_trades = []
for day in history:
    cumulative_trades.extend(
        day.get(
            "trades",
            []
        )
    )
# =============================================================
# GENERATE REPORT
# =============================================================
report = generate_report(
    date=yesterday,
    trades=trades,
    summary=summary,
    cumulative_trades=cumulative_trades
)
print(report)
# =============================================================
# SEND TELEGRAM
# =============================================================
send_telegram_message(
    report
)
print()
print(
    "Process completed successfully."
)
print()

if name == “main”:

main()
