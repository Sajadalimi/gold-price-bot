"""
Exact Python port of two MetaTrader 5 indicators (© FARID HELALAT):

    Swing.mq5   v4.0  ->  swing()
    Robust.mq5  v9.00 ->  robust()

Both files are INDICATORS (no entry/exit/order logic in the source), so this
module ports the indicators bit-for-bit (same recursions, same constants, same
evaluation order) and exposes the only "signal" the source itself defines:
the trend flips of Robust (state 61 <-> 173).

Data must be in CHRONOLOGICAL order (oldest first). MT5 uses series order
inside Robust.mq5; everything here is translated to chronological indexing.

Requires: numpy, pandas
"""
from __future__ import annotations

import sys
from typing import Optional, Union

import numpy as np
import pandas as pd

DBL_MAX = sys.float_info.max          # MT5 EMPTY_VALUE

# MT5 PeriodSeconds() values
PERIOD_SECONDS = {
    "M1": 60, "M2": 120, "M3": 180, "M4": 240, "M5": 300, "M6": 360,
    "M10": 600, "M12": 720, "M15": 900, "M20": 1200, "M30": 1800,
    "H1": 3600, "H2": 7200, "H3": 10800, "H4": 14400, "H6": 21600,
    "H8": 28800, "H12": 43200, "D1": 86400, "W1": 604800, "MN1": 2592000,
}

BULL, BEAR = 61, 173                  # q0 states in Robust.mq5


# ----------------------------------------------------------------------------
# Swing.mq5  -> adaptive-smoothed RSI(14) in a separate window (levels 60/40)
# ----------------------------------------------------------------------------
def _rsi_value(gain: float, loss: float) -> float:
    if loss != 0.0:
        return 100.0 - 100.0 / (1.0 + gain / loss)
    return 100.0 if gain != 0.0 else 50.0


def swing(close, last_bar_closed: bool = True) -> pd.DataFrame:
    """
    Swing.mq5

    1) Wilder RSI(14) on close (seeded with the simple average of the first
       14 changes at index 14, then avg = (avg*13 + x)/14).
    2) Adaptive smoothing of that RSI:
           n = |r[i]-r[i-1]| + |r[i-1]-r[i-2]| + |r[i-2]-r[i-3]|
           e = |r[i]-r[i-3]| / n            (0 if n == 0)
           k = e*0.7777777777777778 + 0.2222222222222222
           swing[i] = swing[i-1] + k*k*(r[i] - swing[i-1])
       first value: swing[16] = r[16], recursion starts at i = 17.

    Chart levels in the source: 60 and 40 (visual only).
    `color`: 1 = coral (bar closed), 0 = yellow (last bar still forming).
    """
    is_series = isinstance(close, pd.Series)
    idx = close.index if is_series else None
    c = np.asarray(close, dtype=float)
    n = len(c)
    if n < 21:
        raise ValueError("Swing needs at least 21 bars (rates_total >= 21).")

    gain = np.zeros(n)
    loss = np.zeros(n)
    rsi = np.zeros(n)

    x = y = 0.0
    for i in range(1, 15):
        d = c[i] - c[i - 1]
        if d > 0.0:
            x += d
        else:
            y -= d
    gain[14] = x / 14.0
    loss[14] = y / 14.0
    rsi[14] = _rsi_value(gain[14], loss[14])

    for i in range(15, n):
        d = c[i] - c[i - 1]
        gain[i] = (gain[i - 1] * 13.0 + (d if d > 0.0 else 0.0)) / 14.0
        loss[i] = (loss[i - 1] * 13.0 + (-d if d < 0.0 else 0.0)) / 14.0
        rsi[i] = _rsi_value(gain[i], loss[i])

    sw = np.full(n, np.nan)
    sw[16] = rsi[16]
    for i in range(17, n):
        nn = abs(rsi[i] - rsi[i - 1]) + abs(rsi[i - 1] - rsi[i - 2]) + abs(rsi[i - 2] - rsi[i - 3])
        e = abs(rsi[i] - rsi[i - 3]) / nn if nn != 0.0 else 0.0
        k = e * 0.7777777777777778 + 0.2222222222222222
        sw[i] = sw[i - 1] + k * k * (rsi[i] - sw[i - 1])

    color = np.ones(n)
    color[-1] = 1.0 if last_bar_closed else 0.0

    rsi_out = rsi.copy()
    rsi_out[:14] = np.nan             # MT5 buffer holds 0 there; never used

    return pd.DataFrame({"swing": sw, "rsi": rsi_out, "color": color}, index=idx)


# ----------------------------------------------------------------------------
# Robust.mq5  -> adaptive channel / trailing-band trend indicator (chart window)
# ----------------------------------------------------------------------------
def _period_seconds(t: np.ndarray, period_seconds) -> int:
    if period_seconds is None:
        return int(pd.Series(np.diff(t)).mode().iloc[0])
    if isinstance(period_seconds, str):
        return PERIOD_SECONDS[period_seconds.upper()]
    return int(period_seconds)


def robust(
    df: pd.DataFrame,
    period_seconds: Optional[Union[int, str]] = None,
    uninit: str = "empty",
) -> pd.DataFrame:
    """
    Robust.mq5 (full-recalculation path, i.e. prev_calculated == 0).

    df : DataFrame with DatetimeIndex (ascending) and columns high/low/close
         (case-insensitive).
    period_seconds : MT5 PeriodSeconds() of the chart timeframe. int seconds,
         a name like "H1"/"D1", or None to infer (most common bar spacing).
         It is used for the ratchet rule  time[i] - t0 > PeriodSeconds,
         so timestamps with gaps (weekends) behave exactly like MT5.
    uninit : what MT5 buffers a0/a4/a6/a9 hold before they are first written.
         Only affects the very first bar's initial state:
            "empty" (EMPTY_VALUE = DBL_MAX) -> starts BEAR (173)
            "zero"                          -> starts BULL (61)

    Returned columns
    ----------------
    upper, mid, lower     plots 1, 2, 3   (a0, a2, a4)
    color_upper           a1  (0 = DeepSkyBlue, 1 = Tomato)
    color_lower           a5  (0 = DeepSkyBlue, 1 = Tomato)
    state                 +1 = q0 61 (bull), -1 = q0 173 (bear), 0 = none yet
    signal                +1 on flip to bull, -1 on flip to bear (else 0)
    ma_a, ma_b            a7 / a8  (two adaptive MAs, ER length 8)
    band_up, band_dn      a6 / a9  (max(ma)+x0 , min(ma)-x0)
    x0                    range used by the bands (ATR200 if available,
                          else ATR14, else 0) -- "ATR" here is the SMA of
                          True Range, exactly as coded in the source
    """
    d = df.copy()
    d.columns = [str(c).lower() for c in d.columns]
    high = d["high"].to_numpy(float)
    low = d["low"].to_numpy(float)
    close = d["close"].to_numpy(float)
    t = d.index.to_numpy().astype("datetime64[s]").astype("int64")
    n = len(close)
    if n <= 14:
        raise ValueError("Robust needs more than 14 bars.")
    ps = _period_seconds(t, period_seconds)
    fill = DBL_MAX if uninit == "empty" else 0.0

    # --- two adaptive MAs (Kaufman-style, ER over 8 bars) --------------------
    a7 = np.full(n, np.nan)
    a8 = np.full(n, np.nan)
    a7[7] = a8[7] = close[7]
    for c in range(8, n):
        v = 0.0
        for j in range(8):
            v += abs(close[c - j] - close[c - j - 1])
        r = abs(close[c] - close[c - 8]) / v if v != 0.0 else 0.0
        k = r * 0.5333333333333333 + 0.1333333333333333
        a7[c] = close[c] * k * k + a7[c - 1] * (1.0 - k * k)
        k = r * 0.2 + 0.1333333333333333
        a8[c] = close[c] * k * k + a8[c - 1] * (1.0 - k * k)

    # --- True Range and its 14 / 200 running means ---------------------------
    tr = np.full(n, np.nan)
    tr[1:] = np.maximum(high[1:], close[:-1]) - np.minimum(low[1:], close[:-1])

    def tr_mean(p: int) -> np.ndarray:
        out = np.full(n, np.nan)
        if n <= p:
            return out
        u = 0.0
        for c in range(1, p + 1):
            u += tr[c]
        out[p] = u / p
        for c in range(p + 1, n):
            out[c] = out[c - 1] + (tr[c] - tr[c - p]) / p
        return out

    a10 = tr_mean(14)
    a11 = tr_mean(200)               # only exists when n > 200
    x0 = np.where(~np.isnan(a11), a11, np.where(~np.isnan(a10), a10, 0.0))

    # --- bands ---------------------------------------------------------------
    start = 14                       # rates_total-15 in series indexing
    A6 = np.full(n, fill)
    A9 = np.full(n, fill)
    for c in range(start, n):
        A6[c] = max(a7[c], a8[c]) + x0[c]
        A9[c] = min(a7[c], a8[c]) - x0[c]

    # --- state machine -------------------------------------------------------
    A0 = np.full(n, fill)
    A2 = np.full(n, fill)
    A4 = np.full(n, fill)
    A1 = np.full(n, np.nan)
    A5 = np.full(n, np.nan)
    state = np.zeros(n, dtype=int)
    signal = np.zeros(n, dtype=int)

    q = 0
    t0 = 0
    for c in range(start, n):
        j = c - 1                    # previous (closed) bar = MT5 i+1
        mx = max(a7[c], a8[c])
        mn = min(a7[c], a8[c])
        thr = x0[j] * 0.1
        prev_q = q

        if q == BULL:
            if close[j] < A4[j] - thr:                       # -> bear
                A0[c] = A6[c]
                A2[c] = mx
                A4[c] = mn
                A2[c] = (A2[c] + A4[c]) / 2.0
                A1[j] = 1.0; A5[j] = 0.0
                A1[c] = 1.0; A5[c] = 0.0
                q = BEAR
                t0 = t[j]
            else:                                            # stay bull
                A0[c] = mx
                A2[c] = mn
                A4[c] = max(A4[j], A9[c]) if t[c] - t0 > ps else A9[c]
                A2[c] = (A2[c] + A0[c]) / 2.0
                A1[c] = 0.0; A5[c] = 1.0

        elif q == BEAR:
            if close[j] > A0[j] + thr:                       # -> bull
                A0[c] = mx
                A2[c] = mn
                A4[c] = A9[c]
                A2[c] = (A2[c] + A0[c]) / 2.0
                A1[j] = 0.0; A5[j] = 1.0
                A1[c] = 0.0; A5[c] = 1.0
                q = BULL
                t0 = t[j]
            else:                                            # stay bear
                A0[c] = min(A0[j], A6[c]) if t[c] - t0 > ps else A6[c]
                A2[c] = mx
                A4[c] = mn
                A2[c] = (A2[c] + A4[c]) / 2.0
                A1[c] = 1.0; A5[c] = 0.0

        else:                                                # q == 0 (first bar)
            if close[j] > A6[j] + thr:                       # -> bull
                A0[c] = mx
                A2[c] = mn
                A4[c] = A9[c]
                A2[c] = (A2[c] + A0[c]) / 2.0
                A1[c] = 0.0; A5[c] = 1.0
                q = BULL
                t0 = t[j]
            elif close[j] < A9[j] - thr:                     # -> bear
                A0[c] = A6[c]
                A2[c] = mx
                A4[c] = mn
                A2[c] = (A2[c] + A4[c]) / 2.0
                A1[c] = 1.0; A5[c] = 0.0
                q = BEAR
                t0 = t[j]

        state[c] = 0 if q == 0 else (1 if q == BULL else -1)
        if prev_q != 0 and q != prev_q:
            signal[c] = 1 if q == BULL else -1

    def clean(a: np.ndarray) -> np.ndarray:
        a = a.copy()
        a[a >= DBL_MAX / 2] = np.nan
        a[:start] = np.nan
        return a

    return pd.DataFrame(
        {
            "upper": clean(A0),
            "mid": clean(A2),
            "lower": clean(A4),
            "color_upper": A1,
            "color_lower": A5,
            "state": state,
            "signal": signal,
            "ma_a": a7,
            "ma_b": a8,
            "band_up": clean(A6),
            "band_dn": clean(A9),
            "x0": x0,
        },
        index=d.index,
    )


# ----------------------------------------------------------------------------
if __name__ == "__main__":
    # usage: python swing_robust.py data.csv [H1|D1|...]
    # CSV columns: time,open,high,low,close (time parseable by pandas)
    path = sys.argv[1]
    tf = sys.argv[2] if len(sys.argv) > 2 else None
    data = pd.read_csv(path, parse_dates=["time"], index_col="time").sort_index()
    print(swing(data["close"]).tail())
    print(robust(data, period_seconds=tf).tail())
S
