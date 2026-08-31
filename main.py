# -*- coding: utf-8 -*-
"""
GOLD NEOWAVE PROBABILISTIC AGENT
================================

Features:
- Download historical Gold data
- Weekly timeframe analysis
- Adaptive pivot detection using ATR + prominence
- Basic NeoWave / Elliott structure detection
- Bullish & Bearish Impulse detection
- ABC correction detection
- Probabilistic scenario ranking
- Historical backtesting
- Statistical analysis
- Professional chart generation
- Telegram reporting
- Designed for GitHub Actions

IMPORTANT:
Automated wave counting is probabilistic, not deterministic.
This engine ranks valid structures rather than claiming certainty.
"""

import os
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import yfinance as yf
import requests

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from scipy.signal import find_peaks


warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

SYMBOL = "GC=F"
START_DATE = "1990-01-01"

REPORT_DIR = "reports"
CHART_FILE = os.path.join(
    REPORT_DIR,
    "gold_neowave_report.png"
)

# Pivot detection
PIVOT_DISTANCE = 3
ATR_PERIOD = 14
ATR_PROMINENCE_MULTIPLIER = 1.2

# Analysis
MAX_SCENARIOS = 5

# Backtest
MIN_HISTORY = 100
FORWARD_WEEKS = 12
BACKTEST_STEP = 4


# ============================================================
# DATA FETCHER
# ============================================================

def fetch_gold_data():

    print("\n" + "=" * 70)
    print("FETCHING GOLD WEEKLY DATA")
    print("=" * 70)

    ticker = yf.Ticker(SYMBOL)

    df = ticker.history(
        start=START_DATE,
        interval="1wk",
        auto_adjust=False
    )

    if df is None or df.empty:
        raise ValueError(
            "Could not retrieve Gold data from Yahoo Finance"
        )

    df.index = pd.to_datetime(df.index)

    if getattr(df.index, "tz", None) is not None:
        df.index = df.index.tz_localize(None)

    required_columns = [
        "Open",
        "High",
        "Low",
        "Close",
        "Volume"
    ]

    available = [
        col for col in required_columns
        if col in df.columns
    ]

    df = df[available].copy()

    if "Volume" not in df.columns:
        df["Volume"] = 0

    df = df.dropna(
        subset=[
            "Open",
            "High",
            "Low",
            "Close"
        ]
    )

    print(f"Symbol       : {SYMBOL}")
    print(f"Data Points  : {len(df)}")
    print(f"Start Date   : {df.index.min().date()}")
    print(f"End Date     : {df.index.max().date()}")
    print(f"Last Close   : ${df['Close'].iloc[-1]:,.2f}")

    return df


# ============================================================
# TECHNICAL INDICATORS
# ============================================================

def calculate_atr(df, period=14):

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    tr1 = high - low
    tr2 = abs(high - close.shift(1))
    tr3 = abs(low - close.shift(1))

    tr = pd.concat(
        [tr1, tr2, tr3],
        axis=1
    ).max(axis=1)

    atr = tr.rolling(
        window=period,
        min_periods=period
    ).mean()

    return atr


def calculate_rsi(series, period=14):

    delta = series.diff()

    gain = delta.clip(lower=0)

    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(period).mean()

    avg_loss = loss.rolling(period).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)

    rsi = 100 - (
        100 / (1 + rs)
    )

    return rsi


def calculate_adx(df, period=14):

    high = df["High"]
    low = df["Low"]
    close = df["Close"]

    plus_dm = high.diff()
    minus_dm = -low.diff()

    plus_dm = np.where(
        (plus_dm > minus_dm) &
        (plus_dm > 0),
        plus_dm,
        0
    )

    minus_dm = np.where(
        (minus_dm > plus_dm) &
        (minus_dm > 0),
        minus_dm,
        0
    )

    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())

    tr = pd.concat(
        [tr1, tr2, tr3],
        axis=1
    ).max(axis=1)

    atr = tr.rolling(period).mean()

    plus_di = (
        100 *
        pd.Series(
            plus_dm,
            index=df.index
        ).rolling(period).mean()
        / atr
    )

    minus_di = (
        100 *
        pd.Series(
            minus_dm,
            index=df.index
        ).rolling(period).mean()
        / atr
    )

    dx = (
        abs(plus_di - minus_di)
        /
        (plus_di + minus_di).replace(0, np.nan)
    ) * 100

    adx = dx.rolling(period).mean()

    return adx


# ============================================================
# PIVOT DETECTION
# ============================================================

def clean_pivots(pivots):

    if len(pivots) < 2:
        return pivots

    cleaned = [
        pivots[0]
    ]

    for pivot in pivots[1:]:

        last = cleaned[-1]

        # Alternating High / Low
        if pivot["type"] != last["type"]:

            cleaned.append(pivot)

        else:

            # Keep stronger high
            if pivot["type"] == "HIGH":

                if pivot["price"] > last["price"]:
                    cleaned[-1] = pivot

            # Keep stronger low
            elif pivot["type"] == "LOW":

                if pivot["price"] < last["price"]:
                    cleaned[-1] = pivot

    return cleaned


def detect_pivots(df):

    print("\nDetecting pivots...")

    df = df.copy()

    atr = calculate_atr(
        df,
        ATR_PERIOD
    )

    close = df["Close"].values

    valid_atr = atr.dropna()

    if len(valid_atr) > 0:

        prominence = (
            float(valid_atr.median())
            * ATR_PROMINENCE_MULTIPLIER
        )

    else:

        prominence = (
            np.std(close)
            * 0.5
        )

    peaks, _ = find_peaks(
        close,
        distance=PIVOT_DISTANCE,
        prominence=prominence
    )

    troughs, _ = find_peaks(
        -close,
        distance=PIVOT_DISTANCE,
        prominence=prominence
    )

    pivots = []

    for idx in peaks:

        pivots.append(
            {
                "index": int(idx),
                "date": df.index[idx],
                "price": float(df["High"].iloc[idx]),
                "type": "HIGH"
            }
        )

    for idx in troughs:

        pivots.append(
            {
                "index": int(idx),
                "date": df.index[idx],
                "price": float(df["Low"].iloc[idx]),
                "type": "LOW"
            }
        )

    pivots = sorted(
        pivots,
        key=lambda x: x["index"]
    )

    pivots = clean_pivots(
        pivots
    )

    print(
        f"Pivots detected: {len(pivots)}"
    )

    return pivots


# ============================================================
# NEOWAVE ENGINE
# ============================================================

class NeoWaveEngine:

    def __init__(self, pivots, df=None):

        self.pivots = pivots
        self.df = df

    # --------------------------------------------------------
    # Fibonacci score
    # --------------------------------------------------------

    @staticmethod
    def fib_score(
        value,
        targets,
        tolerance=0.15
    ):

        best_distance = min(
            abs(value - target)
            for target in targets
        )

        if best_distance <= tolerance:
            return 1.0

        return max(
            0,
            1 -
            best_distance /
            max(targets)
        )

    # --------------------------------------------------------
    # Bullish Impulse
    # --------------------------------------------------------

    def detect_bullish_impulse(self):

        p = self.pivots

        if len(p) < 6:
            return None

        p0, p1, p2, p3, p4, p5 = p[-6:]

        expected = [
            "LOW",
            "HIGH",
            "LOW",
            "HIGH",
            "LOW",
            "HIGH"
        ]

        actual = [
            p0["type"],
            p1["type"],
            p2["type"],
            p3["type"],
            p4["type"],
            p5["type"]
        ]

        if actual != expected:
            return None

        w1 = p1["price"] - p0["price"]
        w2 = p1["price"] - p2["price"]
        w3 = p3["price"] - p2["price"]
        w4 = p3["price"] - p4["price"]
        w5 = p5["price"] - p4["price"]

        if min(w1, w3, w5) <= 0:
            return None

        score = 0
        rules_passed = []

        # Rule 1
        if p2["price"] > p0["price"]:

            score += 20
            rules_passed.append(
                "Wave 2 valid"
            )

        # Rule 2
        if w3 >= min(w1, w5):

            score += 20
            rules_passed.append(
                "Wave 3 not shortest"
            )

        # Rule 3
        if p4["price"] > p1["price"]:

            score += 15
            rules_passed.append(
                "Wave 4 no overlap"
            )

        # Fibonacci ratios
        retrace_w2 = w2 / w1
        extension_w3 = w3 / w1
        retrace_w4 = w4 / w3
        extension_w5 = w5 / w1

        fib2 = self.fib_score(
            retrace_w2,
            [0.382, 0.5, 0.618, 0.786]
        )

        fib3 = self.fib_score(
            extension_w3,
            [1.0, 1.272, 1.618, 2.618]
        )

        fib4 = self.fib_score(
            retrace_w4,
            [0.236, 0.382, 0.5]
        )

        fib5 = self.fib_score(
            extension_w5,
            [0.618, 1.0, 1.618]
        )

        score += fib2 * 10
        score += fib3 * 15
        score += fib4 * 10
        score += fib5 * 10

        # Momentum bonus
        if self.df is not None:

            rsi = calculate_rsi(
                self.df["Close"]
            ).iloc[-1]

            if not pd.isna(rsi):

                if rsi > 50:
                    score += 5

        score = min(
            score,
            100
        )

        return {
            "pattern": "BULLISH_IMPULSE",
            "direction": "BULLISH",
            "wave_position": "Possible Wave 5 / Completed Impulse",
            "score": round(score, 2),
            "pivots": [
                p0, p1, p2, p3, p4, p5
            ],
            "waves": {
                "W1": w1,
                "W2": w2,
                "W3": w3,
                "W4": w4,
                "W5": w5
            },
            "ratios": {
                "W2/W1": retrace_w2,
                "W3/W1": extension_w3,
                "W4/W3": retrace_w4,
                "W5/W1": extension_w5
            },
            "rules": rules_passed
        }

    # --------------------------------------------------------
    # Bearish Impulse
    # --------------------------------------------------------

    def detect_bearish_impulse(self):

        p = self.pivots

        if len(p) < 6:
            return None

        p0, p1, p2, p3, p4, p5 = p[-6:]

        expected = [
            "HIGH",
            "LOW",
            "HIGH",
            "LOW",
            "HIGH",
            "LOW"
        ]

        actual = [
            p0["type"],
            p1["type"],
            p2["type"],
            p3["type"],
            p4["type"],
            p5["type"]
        ]

        if actual != expected:
            return None

        w1 = p0["price"] - p1["price"]
        w2 = p2["price"] - p1["price"]
        w3 = p2["price"] - p3["price"]
        w4 = p4["price"] - p3["price"]
        w5 = p4["price"] - p5["price"]

        if min(w1, w3, w5) <= 0:
            return None

        score = 0
        rules_passed = []

        if p2["price"] < p0["price"]:

            score += 20
            rules_passed.append(
                "Wave 2 valid"
            )

        if w3 >= min(w1, w5):

            score += 20
            rules_passed.append(
                "Wave 3 not shortest"
            )

        if p4["price"] < p1["price"]:

            score += 15
            rules_passed.append(
                "Wave 4 no overlap"
            )

        retrace_w2 = w2 / w1
        extension_w3 = w3 / w1
        retrace_w4 = w4 / w3
        extension_w5 = w5 / w1

        fib2 = self.fib_score(
            retrace_w2,
            [0.382, 0.5, 0.618, 0.786]
        )

        fib3 = self.fib_score(
            extension_w3,
            [1.0, 1.272, 1.618, 2.618]
        )

        fib4 = self.fib_score(
            retrace_w4,
            [0.236, 0.382, 0.5]
        )

        fib5 = self.fib_score(
            extension_w5,
            [0.618, 1.0, 1.618]
        )

        score += fib2 * 10
        score += fib3 * 15
        score += fib4 * 10
        score += fib5 * 10

        if self.df is not None:

            rsi = calculate_rsi(
                self.df["Close"]
            ).iloc[-1]

            if not pd.isna(rsi):

                if rsi < 50:
                    score += 5

        score = min(
            score,
            100
        )

        return {
            "pattern": "BEARISH_IMPULSE",
            "direction": "BEARISH",
            "wave_position": "Possible Wave 5 / Completed Impulse",
            "score": round(score, 2),
            "pivots": [
                p0, p1, p2, p3, p4, p5
            ],
            "waves": {
                "W1": w1,
                "W2": w2,
                "W3": w3,
                "W4": w4,
                "W5": w5
            },
            "ratios": {
                "W2/W1": retrace_w2,
                "W3/W1": extension_w3,
                "W4/W3": retrace_w4,
                "W5/W1": extension_w5
            },
            "rules": rules_passed
        }

    # --------------------------------------------------------
    # ABC Correction
    # --------------------------------------------------------

    def detect_abc(self):

        p = self.pivots

        if len(p) < 4:
            return None

        p0, p1, p2, p3 = p[-4:]

        a = abs(
            p1["price"] -
            p0["price"]
        )

        b = abs(
            p2["price"] -
            p1["price"]
        )

        c = abs(
            p3["price"] -
            p2["price"]
        )

        if a <= 0:
            return None

        b_ratio = b / a
        c_ratio = c / a

        score = 20

        fib_b = self.fib_score(
            b_ratio,
            [0.382, 0.5, 0.618, 0.786, 1.0]
        )

        fib_c = self.fib_score(
            c_ratio,
            [0.618, 1.0, 1.272, 1.618]
        )

        score += fib_b * 35
        score += fib_c * 35

        if p3["type"] == "HIGH":
            direction = "BULLISH"
        else:
            direction = "BEARISH"

        score = min(
            score,
            100
        )

        return {
            "pattern": "ABC_CORRECTION",
            "direction": direction,
            "wave_position": "Possible Wave C",
            "score": round(score, 2),
            "pivots": [
                p0,
                p1,
                p2,
                p3
            ],
            "ratios": {
                "B/A": b_ratio,
                "C/A": c_ratio
            }
        }

    # --------------------------------------------------------
    # Triangle Detection
    # --------------------------------------------------------

    def detect_triangle(self):

        p = self.pivots

        if len(p) < 6:
            return None

        recent = p[-6:]

        highs = [
            x["price"]
            for x in recent
            if x["type"] == "HIGH"
        ]

        lows = [
            x["price"]
            for x in recent
            if x["type"] == "LOW"
        ]

        if len(highs) < 2 or len(lows) < 2:
            return None

        contracting_highs = (
            highs[-1] < highs[0]
        )

        rising_lows = (
            lows[-1] > lows[0]
        )

        if contracting_highs and rising_lows:

            return {
                "pattern": "CONTRACTING_TRIANGLE",
                "direction": "NEUTRAL",
                "wave_position": "Possible Wave 4 / B",
                "score": 60,
                "pivots": recent
            }

        return None

    # --------------------------------------------------------
    # Generate scenarios
    # --------------------------------------------------------

    def generate_scenarios(self):

        scenarios = []

        detectors = [

            self.detect_bullish_impulse,
            self.detect_bearish_impulse,
            self.detect_abc,
            self.detect_triangle

        ]

        for detector in detectors:

            try:

                result = detector()

                if result is not None:
                    scenarios.append(result)

            except Exception as e:

                print(
                    f"Pattern detection error: {e}"
                )

        return scenarios


# ============================================================
# PROBABILITY ENGINE
# ============================================================

def softmax(values):

    values = np.array(
        values,
        dtype=float
    )

    if len(values) == 0:
        return []

    exp_values = np.exp(
        values - np.max(values)
    )

    return (
        exp_values /
        exp_values.sum()
    )


def calculate_probabilities(scenarios):

    if not scenarios:
        return []

    scores = []

    for scenario in scenarios:

        score = scenario.get(
            "score",
            0
        )

        scores.append(
            max(score / 10, 0.1)
        )

    probabilities = softmax(
        scores
    )

    for scenario, probability in zip(
        scenarios,
        probabilities
    ):

        scenario["probability"] = round(
            float(probability * 100),
            2
        )

    scenarios = sorted(
        scenarios,
        key=lambda x:
        x["probability"],
        reverse=True
    )

    return scenarios


def market_direction_probability(
    scenarios
):

    bullish = 0
    bearish = 0
    neutral = 0

    for scenario in scenarios:

        probability = scenario.get(
            "probability",
            0
        )

        direction = scenario.get(
            "direction",
            "NEUTRAL"
        )

        if direction == "BULLISH":
            bullish += probability

        elif direction == "BEARISH":
            bearish += probability

        else:
            neutral += probability

    return {
        "bullish": round(bullish, 2),
        "bearish": round(bearish, 2),
        "neutral": round(neutral, 2)
    }


# ============================================================
# HISTORICAL SIMILARITY ANALYSIS
# ============================================================

def calculate_market_features(df):

    close = df["Close"]

    features = pd.DataFrame(
        index=df.index
    )

    features["return_4w"] = (
        close.pct_change(4)
    )

    features["return_8w"] = (
        close.pct_change(8)
    )

    features["return_12w"] = (
        close.pct_change(12)
    )

    features["volatility"] = (
        close.pct_change()
        .rolling(12)
        .std()
    )

    features["rsi"] = (
        calculate_rsi(close)
    )

    features["ma20_distance"] = (
        close /
        close.rolling(20).mean()
        - 1
    )

    return features


def historical_similarity_analysis(
    df,
    lookback=12,
    forward_weeks=12
):

    features = calculate_market_features(
        df
    )

    features = features.dropna()

    if len(features) < 50:

        return {
            "samples": 0,
            "avg_return": 0,
            "median_return": 0,
            "bullish_probability": 0,
            "bearish_probability": 0
        }

    current = features.iloc[-1]

    historical = features.iloc[
        :-forward_weeks
    ].copy()

    if len(historical) == 0:

        return {
            "samples": 0,
            "avg_return": 0,
            "median_return": 0,
            "bullish_probability": 0,
            "bearish_probability": 0
        }

    feature_columns = list(
        features.columns
    )

    distances = []

    for idx, row in historical.iterrows():

        distance = 0

        for col in feature_columns:

            std = (
                historical[col].std()
            )

            if std == 0 or pd.isna(std):
                continue

            distance += (
                (current[col] - row[col])
                / std
            ) ** 2

        distances.append(
            (idx, np.sqrt(distance))
        )

    distances = sorted(
        distances,
        key=lambda x: x[1]
    )

    top_matches = distances[:20]

    future_returns = []

    for date, distance in top_matches:

        try:

            loc = df.index.get_loc(date)

            if (
                loc + forward_weeks
                >= len(df)
            ):
                continue

            current_price = (
                df["Close"].iloc[loc]
            )

            future_price = (
                df["Close"].iloc[
                    loc + forward_weeks
                ]
            )

            future_return = (
                future_price /
                current_price
                - 1
            ) * 100

            future_returns.append(
                future_return
            )

        except Exception:
            continue

    if not future_returns:

        return {
            "samples": 0,
            "avg_return": 0,
            "median_return": 0,
            "bullish_probability": 0,
            "bearish_probability": 0
        }

    future_returns = np.array(
        future_returns
    )

    bullish_probability = (
        np.mean(future_returns > 0)
        * 100
    )

    bearish_probability = (
        np.mean(future_returns < 0)
        * 100
    )

    return {
        "samples": len(future_returns),
        "avg_return": round(
            float(
                np.mean(future_returns)
            ),
            2
        ),
        "median_return": round(
            float(
                np.median(future_returns)
            ),
            2
        ),
        "bullish_probability": round(
            float(
                bullish_probability
            ),
            2
        ),
        "bearish_probability": round(
            float(
                bearish_probability
            ),
            2
        )
    }


# ============================================================
# HISTORICAL BACKTEST
# ============================================================

def run_backtest(df):

    print("\n" + "=" * 70)
    print("RUNNING HISTORICAL BACKTEST")
    print("=" * 70)

    results = []

    total_iterations = (
        len(df)
        - MIN_HISTORY
        - FORWARD_WEEKS
    )

    iteration = 0

    for i in range(
        MIN_HISTORY,
        len(df) - FORWARD_WEEKS,
        BACKTEST_STEP
    ):

        iteration += 1

        historical_df = (
            df.iloc[:i].copy()
        )

        try:

            pivots = detect_pivots(
                historical_df
            )

            if len(pivots) < 6:
                continue

            engine = NeoWaveEngine(
                pivots,
                historical_df
            )

            scenarios = (
                engine.generate_scenarios()
            )

            scenarios = (
                calculate_probabilities(
                    scenarios
                )
            )

            if not scenarios:
                continue

            best = scenarios[0]

            # Ignore neutral patterns
            if (
                best["direction"]
                == "NEUTRAL"
            ):
                continue

            current_price = float(
                historical_df[
                    "Close"
                ].iloc[-1]
            )

            future_price = float(
                df["Close"].iloc[
                    i + FORWARD_WEEKS
                ]
            )

            future_return = (
                (
                    future_price -
                    current_price
                )
                /
                current_price
            ) * 100

            actual_direction = (
                "BULLISH"
                if future_return > 0
                else "BEARISH"
            )

            correct = (
                best["direction"]
                == actual_direction
            )

            results.append(
                {
                    "date":
                        historical_df.index[-1],

                    "pattern":
                        best["pattern"],

                    "prediction":
                        best["direction"],

                    "probability":
                        best["probability"],

                    "future_return":
                        future_return,

                    "actual":
                        actual_direction,

                    "correct":
                        correct
                }
            )

        except Exception:
            continue

    if not results:

        return {
            "trades": 0,
            "accuracy": 0,
            "avg_return": 0,
            "median_return": 0,
            "win_rate": 0,
            "results": pd.DataFrame()
        }

    result_df = pd.DataFrame(
        results
    )

    accuracy = (
        result_df["correct"]
        .mean()
        * 100
    )

    avg_return = (
        result_df[
            "future_return"
        ].mean()
    )

    median_return = (
        result_df[
            "future_return"
        ].median()
    )

    # Direction-adjusted returns
    strategy_returns = []

    for _, row in result_df.iterrows():

        if (
            row["prediction"]
            == "BULLISH"
        ):

            strategy_returns.append(
                row["future_return"]
            )

        else:

            strategy_returns.append(
                -row["future_return"]
            )

    strategy_returns = np.array(
        strategy_returns
    )

    win_rate = (
        np.mean(strategy_returns > 0)
        * 100
    )

    print(
        f"Backtest signals : {len(result_df)}"
    )

    print(
        f"Direction accuracy: {accuracy:.2f}%"
    )

    print(
        f"Average return   : {avg_return:.2f}%"
    )

    return {
        "trades": len(result_df),

        "accuracy": round(
            float(accuracy),
            2
        ),

        "avg_return": round(
            float(avg_return),
            2
        ),

        "median_return": round(
            float(median_return),
            2
        ),

        "win_rate": round(
            float(win_rate),
            2
        ),

        "results": result_df
    }


# ============================================================
# MONTE CARLO ANALYSIS
# ============================================================

def monte_carlo_analysis(
    df,
    simulations=10000,
    horizon_weeks=12
):

    returns = (
        df["Close"]
        .pct_change()
        .dropna()
    )

    if len(returns) < 50:

        return {
            "expected_return": 0,
            "prob_positive": 0,
            "prob_negative": 0,
            "var_95": 0
        }

    mean_return = (
        returns.mean()
    )

    std_return = (
        returns.std()
    )

    simulated_returns = np.random.normal(
        mean_return,
        std_return,
        size=(
            simulations,
            horizon_weeks
        )
    )

    cumulative_returns = (
        (
            1 +
            simulated_returns
        ).prod(axis=1)
        - 1
    ) * 100

    return {
        "expected_return": round(
            float(
                np.mean(
                    cumulative_returns
                )
            ),
            2
        ),

        "median_return": round(
            float(
                np.median(
                    cumulative_returns
                )
            ),
            2
        ),

        "prob_positive": round(
            float(
                np.mean(
                    cumulative_returns > 0
                ) * 100
            ),
            2
        ),

        "prob_negative": round(
            float(
                np.mean(
                    cumulative_returns < 0
                ) * 100
            ),
            2
        ),

        "var_95": round(
            float(
                np.percentile(
                    cumulative_returns,
                    5
                )
            ),
            2
        )
    }


# ============================================================
# PRICE TARGET ENGINE
# ============================================================

def calculate_price_targets(
    df,
    scenarios
):

    current_price = float(
        df["Close"].iloc[-1]
    )

    targets = []

    if not scenarios:

        return {
            "current_price":
                current_price,

            "bullish_targets": [],
            "bearish_targets": []
        }

    # Recent ATR
    atr = calculate_atr(df).iloc[-1]

    if pd.isna(atr):

        atr = (
            df["Close"]
            .pct_change()
            .std()
            * current_price
        )

    bullish_targets = [

        current_price + atr * 3,

        current_price + atr * 6,

        current_price + atr * 10

    ]

    bearish_targets = [

        current_price - atr * 3,

        current_price - atr * 6,

        current_price - atr * 10

    ]

    return {
        "current_price":
            current_price,

        "bullish_targets":
            [
                round(x, 2)
                for x in bullish_targets
            ],

        "bearish_targets":
            [
                round(x, 2)
                for x in bearish_targets
            ]
    }


# ============================================================
# CHART GENERATOR
# ============================================================

def generate_chart(
    df,
    pivots,
    scenarios,
    direction_probs,
    backtest,
    similarity,
    monte_carlo
):

    print("\nGenerating chart...")

    os.makedirs(
        REPORT_DIR,
        exist_ok=True
    )

    fig = plt.figure(
        figsize=(18, 14)
    )

    # ========================================================
    # PRICE CHART
    # ========================================================

    ax1 = plt.subplot(
        3,
        1,
        1
    )

    display_df = df.tail(180)

    ax1.plot(
        display_df.index,
        display_df["Close"],
        linewidth=2,
        label="Gold Weekly Close"
    )

    recent_pivots = [

        p for p in pivots

        if p["date"]
        >= display_df.index.min()

    ]

    for pivot in recent_pivots:

        marker = (
            "^"
            if pivot["type"] == "HIGH"
            else "v"
        )

        ax1.scatter(
            pivot["date"],
            pivot["price"],
            marker=marker,
            s=80,
            zorder=5
        )

    # Wave labels
    if scenarios:

        best = scenarios[0]

        pattern = best["pattern"]

        if "IMPULSE" in pattern:

            labels = [
                "0",
                "1",
                "2",
                "3",
                "4",
                "5"
            ]

        elif "ABC" in pattern:

            labels = [
                "A",
                "B",
                "C",
                ""
            ]

        else:

            labels = [
                "A",
                "B",
                "C",
                "D",
                "E",
                ""
            ]

        for i, pivot in enumerate(
            best.get(
                "pivots",
                []
            )
        ):

            if i < len(labels):

                ax1.annotate(
                    labels[i],
                    (
                        pivot["date"],
                        pivot["price"]
                    ),
                    fontsize=13,
                    fontweight="bold"
                )

    ax1.set_title(
        "GOLD - PROBABILISTIC NEOWAVE ANALYSIS (WEEKLY)",
        fontsize=16,
        fontweight="bold"
    )

    ax1.set_ylabel(
        "USD"
    )

    ax1.grid(
        alpha=0.3
    )

    ax1.legend()

    # ========================================================
    # SCENARIO PROBABILITIES
    # ========================================================

    ax2 = plt.subplot(
        3,
        1,
        2
    )

    if scenarios:

        names = [
            x["pattern"]
            for x in scenarios
        ]

        probs = [
            x["probability"]
            for x in scenarios
        ]

        bars = ax2.barh(
            names,
            probs
        )

        ax2.set_xlim(
            0,
            100
        )

        ax2.set_xlabel(
            "Probability (%)"
        )

        ax2.set_title(
            "NeoWave Scenario Probabilities"
        )

        for bar, prob in zip(
            bars,
            probs
        ):

            ax2.text(
                prob + 1,
                bar.get_y()
                + bar.get_height() / 2,
                f"{prob:.1f}%",
                va="center",
                fontweight="bold"
            )

    # ========================================================
    # MARKET STATISTICS
    # ========================================================

    ax3 = plt.subplot(
        3,
        1,
        3
    )

    labels = [
        "Bullish\nWave",
        "Bearish\nWave",
        "Neutral",
        "Historical\nSimilarity",
        "Monte Carlo\nPositive"
    ]

    values = [

        direction_probs["bullish"],

        direction_probs["bearish"],

        direction_probs["neutral"],

        similarity[
            "bullish_probability"
        ],

        monte_carlo[
            "prob_positive"
        ]
    ]

    bars = ax3.bar(
        labels,
        values
    )

    ax3.set_ylim(
        0,
        100
    )

    ax3.set_ylabel(
        "Probability (%)"
    )

    ax3.set_title(
        "Probability & Statistical Analysis"
    )

    for bar, value in zip(
        bars,
        values
    ):

        ax3.text(
            bar.get_x()
            + bar.get_width() / 2,
            value + 2,
            f"{value:.1f}%",
            ha="center",
            fontweight="bold"
        )

    fig.text(
        0.01,
        0.01,
        (
            f"Historical Backtest | "
            f"Signals: {backtest['trades']} | "
            f"Accuracy: {backtest['accuracy']}% | "
            f"Win Rate: {backtest['win_rate']}% | "
            f"Avg Return: {backtest['avg_return']}%"
        ),
        fontsize=10
    )

    plt.tight_layout(
        rect=[0, 0.03, 1, 1]
    )

    plt.savefig(
        CHART_FILE,
        dpi=160,
        bbox_inches="tight"
    )

    plt.close()

    print(
        f"Chart saved: {CHART_FILE}"
    )

    return CHART_FILE


# ============================================================
# TELEGRAM
# ============================================================

def send_telegram_message(
    message,
    image_path=None
):

    if (
        not TELEGRAM_BOT_TOKEN
        or not TELEGRAM_CHAT_ID
    ):

        print(
            "\nTelegram credentials not configured."
        )

        return

    try:

        url = (
            f"https://api.telegram.org/bot"
            f"{TELEGRAM_BOT_TOKEN}"
            f"/sendMessage"
        )

        response = requests.post(

            url,

            data={
                "chat_id":
                    TELEGRAM_CHAT_ID,

                "text":
                    message,

                "parse_mode":
                    "HTML"
            },

            timeout=30
        )

        response.raise_for_status()

        print(
            "Telegram text sent successfully."
        )

        if (
            image_path
            and os.path.exists(
                image_path
            )
        ):

            photo_url = (
                f"https://api.telegram.org/bot"
                f"{TELEGRAM_BOT_TOKEN}"
                f"/sendPhoto"
            )

            with open(
                image_path,
                "rb"
            ) as photo:

                response = requests.post(

                    photo_url,

                    data={
                        "chat_id":
                            TELEGRAM_CHAT_ID,

                        "caption":
                            "🥇 Gold NeoWave Weekly Analysis"
                    },

                    files={
                        "photo":
                            photo
                    },

                    timeout=60
                )

            response.raise_for_status()

            print(
                "Telegram chart sent successfully."
            )

    except Exception as e:

        print(
            f"Telegram error: {e}"
        )


# ============================================================
# REPORT GENERATOR
# ============================================================

def create_report(
    df,
    scenarios,
    direction_probs,
    backtest,
    similarity,
    monte_carlo,
    targets
):

    current_price = (
        targets["current_price"]
    )

    now = datetime.utcnow().strftime(
        "%Y-%m-%d %H:%M UTC"
    )

    report = []

    report.append(
        "🥇 <b>تحلیل احتمالاتی نئوویو انس جهانی طلا</b>"
    )

    report.append(
        "━━━━━━━━━━━━━━━━━━"
    )

    report.append(
        f"💰 قیمت فعلی: "
        f"<b>${current_price:,.2f}</b>"
    )

    report.append(
        f"🕒 زمان تحلیل: {now}"
    )

    report.append("")

    # --------------------------------------------------------
    # PRIMARY SCENARIO
    # --------------------------------------------------------

    if scenarios:

        best = scenarios[0]

        report.append(
            "🎯 <b>سناریوی غالب</b>"
        )

        report.append(
            f"ساختار: "
            f"<b>{best['pattern']}</b>"
        )

        report.append(
            f"جهت: "
            f"<b>{best['direction']}</b>"
        )

        report.append(
            f"موقعیت موج: "
            f"{best.get('wave_position', 'N/A')}"
        )

        report.append(
            f"احتمال: "
            f"<b>{best['probability']}%</b>"
        )

        report.append(
            f"امتیاز ساختاری: "
            f"{best['score']:.1f}/100"
        )

    report.append("")

    # --------------------------------------------------------
    # TOP SCENARIOS
    # --------------------------------------------------------

    report.append(
        "📊 <b>سناریوهای احتمالی</b>"
    )

    for i, scenario in enumerate(
        scenarios[:3],
        start=1
    ):

        report.append(
            f"{i}. "
            f"{scenario['pattern']} | "
            f"{scenario['direction']} | "
            f"<b>{scenario['probability']}%</b>"
        )

    report.append("")

    # --------------------------------------------------------
    # DIRECTION
    # --------------------------------------------------------

    report.append(
        "📈 <b>احتمال جهت بازار</b>"
    )

    report.append(
        f"🟢 صعودی: "
        f"<b>{direction_probs['bullish']}%</b>"
    )

    report.append(
        f"🔴 نزولی: "
        f"<b>{direction_probs['bearish']}%</b>"
    )

    report.append(
        f"🟡 خنثی: "
        f"<b>{direction_probs['neutral']}%</b>"
    )

    report.append("")

    # --------------------------------------------------------
    # HISTORICAL SIMILARITY
    # --------------------------------------------------------

    report.append(
        "🔬 <b>تحلیل آماری الگوهای مشابه</b>"
    )

    report.append(
        f"نمونه‌های مشابه: "
        f"<b>{similarity['samples']}</b>"
    )

    report.append(
        f"احتمال رشد در ۱۲ هفته آینده: "
        f"<b>{similarity['bullish_probability']}%</b>"
    )

    report.append(
        f"میانگین بازده تاریخی: "
        f"<b>{similarity['avg_return']}%</b>"
    )

    report.append(
        f"میانه بازده: "
        f"{similarity['median_return']}%"
    )

    report.append("")

    # --------------------------------------------------------
    # MONTE CARLO
    # --------------------------------------------------------

    report.append(
        "🎲 <b>Monte Carlo - افق ۱۲ هفته</b>"
    )

    report.append(
        f"بازده مورد انتظار: "
        f"<b>{monte_carlo['expected_return']}%</b>"
    )

    report.append(
        f"احتمال بازده مثبت: "
        f"<b>{monte_carlo['prob_positive']}%</b>"
    )

    report.append(
        f"VaR 95%: "
        f"{monte_carlo['var_95']}%"
    )

    report.append("")

    # --------------------------------------------------------
    # BACKTEST
    # --------------------------------------------------------

    report.append(
        "🧪 <b>بک‌تست تاریخی</b>"
    )

    report.append(
        f"تعداد سیگنال: "
        f"{backtest['trades']}"
    )

    report.append(
        f"دقت جهت: "
        f"<b>{backtest['accuracy']}%</b>"
    )

    report.append(
        f"Win Rate: "
        f"<b>{backtest['win_rate']}%</b>"
    )

    report.append(
        f"میانگین بازده: "
        f"{backtest['avg_return']}%"
    )

    report.append("")

    # --------------------------------------------------------
    # TARGETS
    # --------------------------------------------------------

    report.append(
        "🎯 <b>اهداف آماری احتمالی</b>"
    )

    if targets["bullish_targets"]:

        report.append(
            "اهداف صعودی:"
        )

        report.append(
            " | ".join(
                f"${x:,.0f}"
                for x in
                targets["bullish_targets"]
            )
        )

        report.append(
            "اهداف نزولی:"
        )

        report.append(
            " | ".join(
                f"${x:,.0f}"
                for x in
                targets["bearish_targets"]
            )
        )

    report.append("")
    report.append(
        "━━━━━━━━━━━━━━━━━━"
    )

    report.append(
        "⚠️ این گزارش مبتنی بر تحلیل آماری و احتمالاتی است و توصیه خرید یا فروش محسوب نمی‌شود."
    )

    return "\n".join(report)


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n")
    print("=" * 80)
    print(" GOLD NEOWAVE PROBABILISTIC QUANT AGENT ")
    print("=" * 80)

    # --------------------------------------------------------
    # 1. Fetch data
    # --------------------------------------------------------

    df = fetch_gold_data()

    # --------------------------------------------------------
    # 2. Calculate indicators
    # --------------------------------------------------------

    print("\nCalculating indicators...")

    df["ATR"] = calculate_atr(df)
    df["RSI"] = calculate_rsi(
        df["Close"]
    )
    df["ADX"] = calculate_adx(df)

    # --------------------------------------------------------
    # 3. Detect pivots
    # --------------------------------------------------------

    pivots = detect_pivots(df)

    if len(pivots) < 6:

        raise ValueError(
            "Not enough pivots for NeoWave analysis"
        )

    # --------------------------------------------------------
    # 4. NeoWave scenarios
    # --------------------------------------------------------

    print("\nGenerating NeoWave scenarios...")

    engine = NeoWaveEngine(
        pivots,
        df
    )

    scenarios = (
        engine.generate_scenarios()
    )

    scenarios = (
        calculate_probabilities(
            scenarios
        )
    )

    # --------------------------------------------------------
    # Fallback scenario
    # --------------------------------------------------------

    if not scenarios:

        rsi = df["RSI"].iloc[-1]

        direction = (
            "BULLISH"
            if rsi >= 50
            else "BEARISH"
        )

        scenarios = [
            {
                "pattern":
                    "UNCLASSIFIED_STRUCTURE",

                "direction":
                    direction,

                "wave_position":
                    "Structure developing",

                "score":
                    50,

                "probability":
                    100,

                "pivots":
                    pivots[-6:]
            }
        ]

    direction_probs = (
        market_direction_probability(
            scenarios
        )
    )

    # --------------------------------------------------------
    # 5. Historical similarity
    # --------------------------------------------------------

    print(
        "\nRunning historical similarity analysis..."
    )

    similarity = (
        historical_similarity_analysis(
            df
        )
    )

    # --------------------------------------------------------
    # 6. Monte Carlo
    # --------------------------------------------------------

    print(
        "\nRunning Monte Carlo simulation..."
    )

    monte_carlo = (
        monte_carlo_analysis(
            df
        )
    )

    # --------------------------------------------------------
    # 7. Backtest
    # --------------------------------------------------------

    backtest = run_backtest(
        df
    )

    # --------------------------------------------------------
    # 8. Targets
    # --------------------------------------------------------

    targets = (
        calculate_price_targets(
            df,
            scenarios
        )
    )

    # --------------------------------------------------------
    # 9. Generate chart
    # --------------------------------------------------------

    chart_path = generate_chart(

        df=df,

        pivots=pivots,

        scenarios=scenarios,

        direction_probs=direction_probs,

        backtest=backtest,

        similarity=similarity,

        monte_carlo=monte_carlo
    )

    # --------------------------------------------------------
    # 10. Generate report
    # --------------------------------------------------------

    message = create_report(

        df=df,

        scenarios=scenarios,

        direction_probs=direction_probs,

        backtest=backtest,

        similarity=similarity,

        monte_carlo=monte_carlo,

        targets=targets
    )

    # --------------------------------------------------------
    # Console output
    # --------------------------------------------------------

    print("\n")
    print("=" * 80)
    print("FINAL REPORT")
    print("=" * 80)

    print(
        message.replace(
            "<b>",
            ""
        ).replace(
            "</b>",
            ""
        )
    )

    # --------------------------------------------------------
    # 11. Telegram
    # --------------------------------------------------------

    send_telegram_message(

        message=message,

        image_path=chart_path
    )

    print("\n")
    print("=" * 80)
    print("ANALYSIS COMPLETED SUCCESSFULLY")
    print("=" * 80)


if __name__ == "__main__":

    main()
