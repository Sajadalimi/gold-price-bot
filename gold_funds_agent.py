#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SA Invest · Ayar (عیار) BUY / SELL signals on the price chart  (v5)

Final output: ONE branded image — Ayar price over time with BUY ▲ / SELL ▼ ticks. Nothing else.

Signal logic (all thresholds fixed in advance, nothing is optimised):
  1) Trading-value signal  : Ayar trading value -> 3 MAs (5/15/60), % distance, activity Z-score -> state
                             (HOT/NORMAL/COLD x price above/below its MA60). For each state the agent looks at what
                             Ayar did 10 sessions later (using ONLY returns already realised) -> BUY / SELL / HOLD.
  2) Base-asset signal     : Robust trend of Ayar (Robust.mq5 v9.00 port, (c) Farid Helalat); Swing.mq5 port included.
  3) Filter                : a trading-value BUY counts only while Robust is UP, a SELL only while Robust is DOWN.
                             Everything else is ignored (HOLD).
  Robust state is the "effective" one (one synthetic next bar), so it already reflects today's close.

  data/gold_trade_value.csv   cache (symbol,date,value,volume,close,est)
  ayar_common.py (optional)   fetch_ohlc(sym) -> (df[date,jdate,open,high,low,close], meta) for adjusted OHLC;
                              without it Robust is approximated from the cached closes
  python gold_funds_agent.py [--no-send] [--cache-only]
"""
import argparse
import datetime as dt
import os
import re
import sys
import traceback
import warnings
from pathlib import Path
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore")

import jdatetime
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullLocator

import sa_common as sa

DATA = Path("data")
CACHE = DATA / "gold_trade_value.csv"
START_DEFAULT = "1399/10/01"
RIAL_TO_BT = 1e10                      # rial -> billion toman
AYAR = "عیار"
MAS = (5, 15, 60)
Z_WIN, Z_MIN = 250, 120
PRICE_MA = 60
ACT_HI, ACT_LO = 1.0, -1.0
H = 10                                 # forward-return horizon (sessions)
MIN_N = 60                             # min observations per state
START_OBS = 250                        # realised observations before the first signal
T_THR = 1.0
COST = 0.003                           # per switch
HIST_N = 250
PERIOD_SEC = 86400
UNSET_BUFFER = 0.0
PURPLE = "#c792ea"
VALUE_COLS = ("trade_value", "value", "trading_value", "total_trade_value", "transaction_value")
ID_KEYS = ("isin", "instrument_id", "ins_code", "provider_id", "id")
ACT_NAME = {2: "HOT", 1: "NORMAL", 0: "COLD"}
TREND = {1: "UP", -1: "DOWN", 0: "–"}


# ─────────────────────────── helpers ───────────────────────────
def norm(s):
    return str(s).replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ").replace("\u200f", "").strip()


def jtoday():
    return jdatetime.date.fromgregorian(date=dt.date.today()).strftime("%Y/%m/%d")


def to_jalali_str(ts):
    return jdatetime.date.fromgregorian(date=pd.Timestamp(ts).date()).strftime("%Y/%m/%d")


def fmt_bt(v):
    if v is None or not np.isfinite(v):
        return "–"
    return f"{v / 1000:.1f}T" if v >= 1000 else f"{v:,.0f}B"


def P(v, f="{:+.1%}"):
    return "–" if v is None or not np.isfinite(v) else f.format(v)


def sgn_col(v):
    return None if v is None or not np.isfinite(v) else (sa.CHEAP if v >= 0 else sa.RICH)


# =============================================================================
# INDICATORS — unchanged port of Swing.mq5 / Robust.mq5 (c) FARID HELALAT
# =============================================================================
def calc_swing(close):
    """Swing.mq5 : Wilder RSI(14) smoothed by an efficiency-ratio adaptive filter. Returns (rsi, line)."""
    close = np.asarray(close, dtype=float)
    n = len(close)
    if n < 21:
        raise ValueError("Swing needs at least 21 bars")

    gain, loss, rsi = np.zeros(n), np.zeros(n), np.zeros(n)

    def _rsi(g, l):
        if l != 0.0:
            return 100.0 - 100.0 / (1.0 + g / l)
        return 100.0 if g != 0.0 else 50.0

    x = y = 0.0
    for i in range(1, 15):
        d = close[i] - close[i - 1]
        if d > 0.0:
            x += d
        else:
            y -= d
    gain[14], loss[14] = x / 14.0, y / 14.0
    rsi[14] = _rsi(gain[14], loss[14])
    for i in range(15, n):
        d = close[i] - close[i - 1]
        gain[i] = (gain[i - 1] * 13.0 + (d if d > 0.0 else 0.0)) / 14.0
        loss[i] = (loss[i - 1] * 13.0 + (-d if d < 0.0 else 0.0)) / 14.0
        rsi[i] = _rsi(gain[i], loss[i])

    line = np.full(n, np.nan)
    line[16] = rsi[16]
    for i in range(17, n):
        nn = abs(rsi[i] - rsi[i - 1]) + abs(rsi[i - 1] - rsi[i - 2]) + abs(rsi[i - 2] - rsi[i - 3])
        e = abs(rsi[i] - rsi[i - 3]) / nn if nn != 0.0 else 0.0
        k = e * 0.7777777777777778 + 0.2222222222222222
        line[i] = line[i - 1] + k * k * (rsi[i] - line[i - 1])
    return rsi, line


def calc_robust(ts, high, low, close, period_sec=PERIOD_SEC, unset=UNSET_BUFFER):
    """Robust.mq5. a0 upper line, a1 its colour idx (0 up / 1 down), a2 mid, a4 lower line, a5 its colour idx,
    state (+1 bullish, -1 bearish, 0 undefined)."""
    ts = np.asarray(ts, dtype=np.int64)
    high, low, close = (np.asarray(v, dtype=float) for v in (high, low, close))
    n = len(close)
    if n < 30:
        raise ValueError("Robust needs at least 30 bars")

    a7, a8 = np.full(n, np.nan), np.full(n, np.nan)
    a7[7] = a8[7] = close[7]
    for c in range(8, n):
        v = np.abs(np.diff(close[c - 8:c + 1])).sum()
        r = abs(close[c] - close[c - 8]) / v if v != 0.0 else 0.0
        k = r * 0.5333333333333333 + 0.1333333333333333
        a7[c] = close[c] * k * k + a7[c - 1] * (1.0 - k * k)
        k = r * 0.2 + 0.1333333333333333
        a8[c] = close[c] * k * k + a8[c - 1] * (1.0 - k * k)

    tr = np.zeros(n)
    tr[1:] = np.maximum(high[1:], close[:-1]) - np.minimum(low[1:], close[:-1])
    a10, a11 = np.full(n, np.nan), np.full(n, np.nan)
    a10[14] = tr[1:15].sum() / 14.0
    for c in range(15, n):
        a10[c] = a10[c - 1] + (tr[c] - tr[c - 14]) / 14.0
    if n > 200:
        a11[200] = tr[1:201].sum() / 200.0
        for c in range(201, n):
            a11[c] = a11[c - 1] + (tr[c] - tr[c - 200]) / 200.0
    x0 = np.where(~np.isnan(a11), a11, np.where(~np.isnan(a10), a10, 0.0))

    a6 = np.full(n, unset, dtype=float)
    a9 = np.full(n, unset, dtype=float)
    for c in range(14, n):
        a6[c] = max(a7[c], a8[c]) + x0[c]
        a9[c] = min(a7[c], a8[c]) - x0[c]

    a0, a2, a4 = np.zeros(n), np.zeros(n), np.zeros(n)
    a1, a5 = np.zeros(n), np.zeros(n)
    state = np.zeros(n, dtype=int)
    q0, t0 = 0, 0
    for c in range(14, n):
        j = c - 1
        mx, mn = max(a7[c], a8[c]), min(a7[c], a8[c])
        mid = (mx + mn) / 2.0
        if q0 == 61:
            if close[j] < a4[j] - x0[j] * 0.1:
                a0[c], a2[c], a4[c] = a6[c], mid, mn
                a1[j], a5[j], a1[c], a5[c] = 1.0, 0.0, 1.0, 0.0
                q0, t0 = 173, ts[j]
            else:
                a0[c], a2[c] = mx, mid
                a4[c] = max(a4[j], a9[c]) if ts[c] - t0 > period_sec else a9[c]
                a1[c], a5[c] = 0.0, 1.0
        elif q0 == 173:
            if close[j] > a0[j] + x0[j] * 0.1:
                a0[c], a2[c], a4[c] = mx, mid, a9[c]
                a1[j], a5[j], a1[c], a5[c] = 0.0, 1.0, 0.0, 1.0
                q0, t0 = 61, ts[j]
            else:
                a0[c] = min(a0[j], a6[c]) if ts[c] - t0 > period_sec else a6[c]
                a2[c], a4[c] = mid, mn
                a1[c], a5[c] = 1.0, 0.0
        else:
            if close[j] > a6[j] + x0[j] * 0.1:
                a0[c], a2[c], a4[c] = mx, mid, a9[c]
                a1[c], a5[c] = 0.0, 1.0
                q0, t0 = 61, ts[j]
            elif close[j] < a9[j] - x0[j] * 0.1:
                a0[c], a2[c], a4[c] = a6[c], mid, mn
                a1[c], a5[c] = 1.0, 0.0
                q0, t0 = 173, ts[j]
        state[c] = 1 if q0 == 61 else (-1 if q0 == 173 else 0)
    return dict(a0=a0, a1=a1, a2=a2, a4=a4, a5=a5, state=state, a6=a6, a9=a9, x0=x0)


# ─────────────────────────── data ───────────────────────────
def parse_dates(s):
    sample = s.dropna().iloc[0]
    if isinstance(sample, str) and re.match(r"^1[34]\d\d[/-]\d", sample):
        def j(x):
            y, m, d = [int(p) for p in re.split(r"[/-]", str(x))[:3]]
            return pd.Timestamp(jdatetime.date(y, m, d).togregorian())
        return s.map(j)
    if not isinstance(sample, str) and pd.api.types.is_integer_dtype(s) and 13000101 <= int(sample) <= 15001231:
        def j(x):
            x = int(x)
            return pd.Timestamp(jdatetime.date(x // 10000, x // 100 % 100, x % 100).togregorian())
        return s.map(j)
    return pd.to_datetime(s)


def normalize(raw):
    d = raw.copy()
    vol = d["trade_volume"] if "trade_volume" in d else d.get("volume")
    px = d["close_price"] if "close_price" in d else d.get("final_price")
    if vol is None or px is None or "trading_date" not in d or "symbol" not in d:
        raise RuntimeError(f"unexpected oxtapus schema: {list(d.columns)}")
    vcol = next((c for c in VALUE_COLS if c in d), None)
    value = pd.to_numeric(d[vcol], errors="coerce") if vcol else pd.to_numeric(px, errors="coerce") * pd.to_numeric(vol, errors="coerce")
    out = pd.DataFrame({
        "symbol": d["symbol"].map(norm),
        "date": parse_dates(d["trading_date"]),
        "value": value,
        "volume": pd.to_numeric(vol, errors="coerce"),
        "close": pd.to_numeric(px, errors="coerce"),
        "est": vcol is None,
    })
    return out.dropna(subset=["date", "value"])


def load_cache():
    if CACHE.exists():
        d = pd.read_csv(CACHE, parse_dates=["date"])
        d["est"] = d["est"].astype(bool)
        return d
    return pd.DataFrame(columns=["symbol", "date", "value", "volume", "close", "est"])


def id_map(ox):
    try:
        mw = pd.DataFrame(ox.tsetmc.market_watch(["etf"]).to_dicts())
    except Exception as e:
        print(f"market_watch failed: {e}")
        return {}
    if mw.empty:
        return {}
    sym_col = "symbol" if "symbol" in mw else mw.columns[0]
    keys = [k for k in ID_KEYS if k in mw.columns] or [c for c in mw.columns if "isin" in c.lower() or c.lower().endswith("id")]
    ids = {}
    for rec in mw.to_dict("records"):
        for k in keys:
            if rec.get(k) not in (None, ""):
                ids.setdefault(norm(rec[sym_col]), str(rec[k]))
                break
    return ids


def variants(sym):
    v = [sym]
    if " " in sym:
        v += [sym.replace(" ", ""), sym.replace(" ", "\u200c")]
    return v


def fetch_one(ox, s, start, end, ids):
    err = None
    for name in [ids.get(s)] + variants(s):
        if not name:
            continue
        try:
            df = pd.DataFrame(ox.tsetmc.daily_prices([name], start=start, end=end).to_dicts())
            if df.empty:
                err = "empty result"
                continue
            df["symbol"] = s
            return normalize(df), None
        except Exception as e:
            err = f"{type(e).__name__}: {str(e)[:100]}"
    return None, err


def refresh(cache, cache_only):
    """Only Ayar is fetched (one request), incremental with a 10-day overlap."""
    if cache_only:
        return cache
    try:
        import oxtapus as ox
    except Exception as e:
        print(f"oxtapus unavailable ({e}); using cache")
        return cache
    sym = norm(AYAR)
    mine = cache[cache.symbol == sym] if len(cache) else cache
    start = to_jalali_str(mine.date.max() - pd.Timedelta(days=10)) if len(mine) else START_DEFAULT
    df, err = fetch_one(ox, sym, start, jtoday(), id_map(ox))
    if df is None:
        print(f"FAILED {sym}: {err}; using cache")
        return cache
    print(f"fetched {len(df)} rows for {sym}")
    merged = pd.concat([cache, df], ignore_index=True).drop_duplicates(["symbol", "date"], keep="last")
    merged["date"] = pd.to_datetime(merged["date"])
    for c in ("value", "volume", "close"):
        merged[c] = pd.to_numeric(merged[c], errors="coerce")
    merged["est"] = merged["est"].astype(bool)
    merged = merged.sort_values(["symbol", "date"])
    DATA.mkdir(exist_ok=True)
    merged.to_csv(CACHE, index=False)
    return merged


def unfinished_cutoff():
    """Today's session is incomplete before ~13:00 Tehran; an unfinished day would fake a 'cold' reading."""
    now = dt.datetime.now(ZoneInfo("Asia/Tehran"))
    return pd.Timestamp(now.date()) if now.hour < 13 else None


def load_series(data):
    d = data[data.symbol == norm(AYAR)].copy()
    d["value"] = pd.to_numeric(d["value"], errors="coerce")
    d["close"] = pd.to_numeric(d["close"], errors="coerce")
    d = d.drop_duplicates("date").set_index("date").sort_index()
    d = d[(d.value > 0) & (d.close > 0)]
    if d.empty:
        raise SystemExit("No Ayar data: oxtapus fetch failed and the cache has no Ayar rows")
    est = bool(d["est"].any())
    cut = unfinished_cutoff()
    if cut is not None and d.index[-1] >= cut:
        print("dropping today's unfinished session")
        d = d[d.index < cut]
    return d["value"] / RIAL_TO_BT, d["close"].astype(float), est


def load_ohlc(cache_only, p_cache):
    """OHLC for Robust/Swing: ayar_common.fetch_ohlc (adjusted when available), else cached closes (H=L=O=C)."""
    if not cache_only:
        try:
            import ayar_common as C
            df, meta = C.fetch_ohlc(AYAR)
            d = df.copy()
            d["date"] = pd.to_datetime(d["date"])
            d = d.drop_duplicates("date").set_index("date").sort_index()
            for c in ("open", "high", "low", "close"):
                d[c] = pd.to_numeric(d[c], errors="coerce")
            d = d.dropna(subset=["close"])
            for c in ("open", "high", "low"):
                d[c] = d[c].fillna(d.close)
            meta = meta if isinstance(meta, dict) else {}
            cut = unfinished_cutoff()
            if cut is not None:
                d = d[d.index < cut]
            return d[["open", "high", "low", "close"]], dict(adjusted=bool(meta.get("adjusted", False)), has_hl=bool(meta.get("has_hl", True)))
        except Exception as e:
            print(f"ayar_common.fetch_ohlc unavailable ({type(e).__name__}: {str(e)[:80]}); Robust approximated from cached closes")
    d = pd.DataFrame({"open": p_cache, "high": p_cache, "low": p_cache, "close": p_cache})
    return d, dict(adjusted=False, has_hl=False)


# ─────────────────────────── analytics ───────────────────────────
def zscore(x):
    m = x.rolling(Z_WIN, min_periods=Z_MIN).mean()
    s = x.rolling(Z_WIN, min_periods=Z_MIN).std()
    return (x - m) / s.replace(0, np.nan)


def activity(y):
    ma = {w: y.rolling(w, min_periods=w).mean() for w in MAS}
    ok = (ma[5] > 0) & (ma[15] > 0) & (ma[60] > 0)
    z5 = zscore(np.log((ma[5] / ma[60]).where(ok)))
    z15 = zscore(np.log((ma[15] / ma[60]).where(ok)))
    return ma, z5, z15, (z5 + z15) / 2


def cell_t(S1, S2, N, c, h=H):
    n = N[c]
    if n < 3:
        return np.nan
    m = S1[c] / n
    sd = np.sqrt(max((S2[c] - n * m * m) / (n - 1), 0))
    if sd == 0:
        return np.nan
    allm = S1.sum() / N.sum()
    return (m - allm) / (sd / np.sqrt(max(n / h, 1.0)))       # n/h: overlapping windows


def robust_inputs(ohlc):
    """Robust bands, Swing, and the EFFECTIVE trend: state of the next bar, i.e. already using the latest close."""
    ts = ohlc.index.values.astype("datetime64[s]").astype(np.int64)
    h, l, c = ohlc.high.values, ohlc.low.values, ohlc.close.values
    rob = calc_robust(ts, h, l, c)
    ext = calc_robust(np.append(ts, ts[-1] + PERIOD_SEC), np.append(h, c[-1]), np.append(l, c[-1]), np.append(c, c[-1]))
    _, swing = calc_swing(c)
    eff = pd.Series(ext["state"][1:], index=ohlc.index)       # eff[t] = state at bar t+1 (uses close[t])
    bands = pd.DataFrame({k: rob[k] for k in ("a0", "a1", "a4", "a5")}, index=ohlc.index)
    bands["swing"] = swing
    return eff, bands


def pos_from(sig):
    pos = np.ones(len(sig))
    for t in range(len(sig)):
        pos[t] = 1.0 if sig[t] == 1 else 0.0 if sig[t] == -1 else (pos[t - 1] if t else 1.0)
    return pos


def walk_forward(df):
    """Evidence at date t uses only forward returns already realised (obs i <= t-H) -> no look-ahead.
    The trading-value signal is ACCEPTED only when it agrees with the Robust trend of the base asset."""
    n = len(df)
    z, pma, p, eff = df.z.values, df.pma.values, df.p.values, df.eff.values
    ok = np.isfinite(z) & np.isfinite(pma)
    act = np.where(z >= ACT_HI, 2, np.where(z <= ACT_LO, 0, 1))
    up = (p > pma).astype(int)
    cell = np.where(ok, act * 2 + up, -1)
    f = np.full(n, np.nan)
    f[:-H] = p[H:] / p[:-H] - 1
    f = np.where(ok, f, np.nan)
    S1, S2, N = np.zeros(6), np.zeros(6), np.zeros(6)
    raw = np.zeros(n, int)
    first = None
    for t in range(n):
        i = t - H
        if i >= 0 and np.isfinite(f[i]):
            c = cell[i]
            S1[c] += f[i]; S2[c] += f[i] ** 2; N[c] += 1
        if cell[t] < 0 or N.sum() < START_OBS:
            continue
        if first is None:
            first = t
        c = cell[t]
        if N[c] < MIN_N:
            continue
        tv = cell_t(S1, S2, N, c)
        if np.isfinite(tv):
            raw[t] = 1 if tv >= T_THR else -1 if tv <= -T_THR else 0
    if first is None:
        raise SystemExit(f"Not enough history (need ~{START_OBS + H + Z_MIN + 60} sessions)")
    sig = np.where(raw == eff, raw, 0)                          # <- alignment filter
    return dict(raw=raw, sig=sig, pos=pos_from(sig), e=first)


def analyze(v, ohlc, info):
    eff, bands = robust_inputs(ohlc)
    p = ohlc.close
    _, _, _, z = activity(v)
    pma = p.rolling(PRICE_MA, min_periods=PRICE_MA).mean()
    df = pd.concat([v.rename("v"), p.rename("p"), z.rename("z"), pma.rename("pma")], axis=1).dropna(subset=["v", "p"])
    df["eff"] = eff.reindex(df.index).fillna(0).astype(int)
    df["swing"] = bands["swing"].reindex(df.index)
    if not np.isfinite(df.z.iloc[-1]):
        raise SystemExit(f"Not enough history for the z-score (need ~{60 + Z_MIN} sessions)")
    return dict(df=df, W=walk_forward(df), info=info)


def jticks(ax, idx, step=2):
    pos, lab, last = [], [], None
    for i, d in enumerate(idx):
        j = jdatetime.date.fromgregorian(date=d.date())
        if (j.year, j.month) != last:
            pos.append(i); lab.append(f"{j.year}/{j.month:02d}"); last = (j.year, j.month)
    if len(pos) > 1 and pos[1] < 8:
        pos, lab = pos[1:], lab[1:]
    step = max(step, int(np.ceil(len(pos) / 9)))
    ax.set_xticks(pos[::step])
    ax.set_xticklabels(lab[::step], fontsize=9)


def signal_points(A):
    """BUY = position goes cash -> long, SELL = long -> cash (the confirmed signal), from the first possible signal on."""
    df, W = A["df"], A["W"]
    d = df.iloc[W["e"]:]
    pos = W["pos"][W["e"]:]
    buys = [k for k in range(1, len(d)) if pos[k] == 1 and pos[k - 1] == 0]
    sells = [k for k in range(1, len(d)) if pos[k] == 0 and pos[k - 1] == 1]
    return d, buys, sells


def fig_signals(A):
    d, buys, sells = signal_points(A)
    x = np.arange(len(d))
    p = d.p.values
    ev = sorted([(k, "BUY") for k in buys] + [(k, "SELL") for k in sells])
    today = int(A["W"]["sig"][-1])
    sub = f"Trading-value signal accepted only when confirmed by the Robust trend · {len(buys)} buys · {len(sells)} sells"
    if ev:
        sub += f" · last: {ev[-1][1]} {to_jalali_str(d.index[ev[-1][0]])}"
    sub += f" · today: {'BUY' if today == 1 else 'SELL' if today == -1 else 'no new signal'}"
    fig, gs = sa.canvas("AYAR · BUY / SELL SIGNALS", 1, 1, size=(14, 8.2), sub=sub)
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(x, p, color=sa.FG, lw=1.8, zorder=3)
    ax.set_yscale("log")
    b, s = np.array(buys, dtype=int), np.array(sells, dtype=int)
    ax.scatter(b, p[b] * .965, marker="^", s=120, color=sa.CHEAP, edgecolor=sa.BG, linewidths=.8, zorder=5)
    ax.scatter(s, p[s] * 1.035, marker="v", s=120, color=sa.RICH, edgecolor=sa.BG, linewidths=.8, zorder=5)
    if ev:
        k, nm = ev[-1]
        ax.text(.985, .04, f"LAST SIGNAL · {nm}\n{to_jalali_str(d.index[k])} · {p[k]:,.0f}", transform=ax.transAxes, ha="right", va="bottom",
                fontsize=11, fontweight="bold", color=sa.CHEAP if nm == "BUY" else sa.RICH, linespacing=1.5,
                bbox=dict(boxstyle="round,pad=0.5", facecolor=sa.PANEL, edgecolor=sa.GRID))
    fmt = FuncFormatter(lambda v, _: f"{v / 1e3:,.0f}K")
    ax.yaxis.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0)))
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlim(-2, len(d) + 4)
    ax.set_ylabel("Ayar price (log scale)")
    ax.legend(handles=[Line2D([0], [0], marker="^", color="none", markerfacecolor=sa.CHEAP, markeredgecolor=sa.BG, ms=11, label="BUY"),
                       Line2D([0], [0], marker="v", color="none", markerfacecolor=sa.RICH, markeredgecolor=sa.BG, ms=11, label="SELL")],
              loc="upper left", fontsize=10)
    jticks(ax, d.index, step=3)
    return sa.save(fig, "ayar_signals.png")


def run(args):
    sa.set_style()
    data = refresh(load_cache(), args.cache_only)
    if data.empty:
        raise SystemExit("No data: oxtapus fetch failed and data/gold_trade_value.csv is empty")
    v, p_cache, est = load_series(data)
    ohlc, info = load_ohlc(args.cache_only, p_cache)
    A = analyze(v, ohlc, info)
    last = A["df"].index[-1]
    sa.set_footer(f"{sa.BRAND_NAME} · Ayar Signals · TSETMC via oxtapus · data to {to_jalali_str(last)}"
                  f"{' · adjusted prices' if info['adjusted'] else ''}{'' if info['has_hl'] else ' · Robust from closes'}"
                  f"{' · value≈price×volume' if est else ''} · {dt.date.today().isoformat()}")
    W = A["W"]
    d, buys, sells = signal_points(A)
    print(f"buys={len(buys)} sells={len(sells)} today: value={int(W['raw'][-1])} final={int(W['sig'][-1])} robust={TREND[int(A['df'].eff.iloc[-1])]} "
          f"swing={A['df'].swing.iloc[-1]:.0f} adjusted={info['adjusted']} has_hl={info['has_hl']}")
    path = fig_signals(A)
    print("figure:", path)
    token, chat = os.getenv("BOT_TOKEN"), os.getenv("CHAT_ID")
    if args.no_send or not (token and chat):
        print("Telegram skipped")
        return
    sa.tg_album(token, chat, [path], f"{sa.BRAND_NAME} · Ayar Signals · {to_jalali_str(last)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-send", action="store_true")
    ap.add_argument("--cache-only", action="store_true")
    args = ap.parse_args()
    try:
        run(args)
    except BaseException as e:
        traceback.print_exc()
        token, chat = os.getenv("BOT_TOKEN"), os.getenv("CHAT_ID")
        if token and chat and not args.no_send:
            try:
                sa.tg_text(token, chat, f"{sa.BRAND_NAME} Ayar agent failed: {type(e).__name__}: {str(e)[:300]}")
            except Exception:
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
