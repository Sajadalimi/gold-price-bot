#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SA Invest · Ayar (عیار) Trading-Value Signal confirmed by Robust trend  (v4)

oxtapus (TSETMC) -> Ayar trading value + price
  1) trading-value signal : 3 MAs (5/15/60), % distance, activity Z -> state (3 activity x price vs MA60)
                            -> BUY / SELL / HOLD from walk-forward evidence (thresholds fixed, no optimisation)
  2) base-asset signal    : Robust trend of Ayar (Robust.mq5 v9.00 port, (c) Farid Helalat)
                            + Swing (Swing.mq5 v4.0) shown as context
  3) FILTER               : a trading-value BUY is accepted only if Robust is UP, a SELL only if Robust is DOWN;
                            otherwise it is ignored (HOLD, keep the current position)
  -> walk-forward validation vs buy & hold and vs Robust alone -> branded charts -> Telegram (images only)

  data/gold_trade_value.csv   cache (symbol,date,value,volume,close,est)
  ayar_common.py (optional)   fetch_ohlc(sym) -> (df[date,jdate,open,high,low,close], meta) for adjusted OHLC;
                              without it Robust is approximated from cached closes
  python gold_funds_agent.py [--no-send] [--cache-only] [--sell-only]

Robust state at bar t only knows closes up to t-1 (the flip is seen on the next bar), so the agent uses the
"effective" state built with one synthetic next bar: it already reflects today's close (act on the next bar).
"""
import argparse
import datetime as dt
import os
import re
import sys
import traceback
import warnings
from math import comb
from pathlib import Path
from zoneinfo import ZoneInfo

warnings.filterwarnings("ignore")

import jdatetime
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection
from matplotlib.ticker import FuncFormatter, MaxNLocator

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


def perf(r, pos):
    if len(r) < 5:
        return dict(ret=np.nan, sharpe=np.nan, dd=np.nan, tim=np.nan)
    eq = np.cumprod(1 + r)
    sd = r.std(ddof=1)
    return dict(ret=float(eq[-1] - 1), sharpe=float(r.mean() / sd * np.sqrt(250)) if sd > 0 else 0.0,
                dd=float((eq / np.maximum.accumulate(eq) - 1).min()), tim=float(np.mean(pos)))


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
    """Evidence at date t uses only forward returns already realised (obs i <= t-H).
    Value signal is ACCEPTED only when it agrees with the Robust trend of the base asset."""
    n = len(df)
    z, pma, p, eff = df.z.values, df.pma.values, df.p.values, df.eff.values
    ok = np.isfinite(z) & np.isfinite(pma)
    act = np.where(z >= ACT_HI, 2, np.where(z <= ACT_LO, 0, 1))
    up = (p > pma).astype(int)
    cell = np.where(ok, act * 2 + up, -1)
    f = np.full(n, np.nan)
    f[:-H] = p[H:] / p[:-H] - 1
    f = np.where(ok, f, np.nan)
    r = np.r_[0.0, p[1:] / p[:-1] - 1]
    S1, S2, N, HC = np.zeros(6), np.zeros(6), np.zeros(6), np.zeros(6)
    raw = np.zeros(n, int)
    tst = np.full(n, np.nan)
    ncell = np.zeros(n, int)
    first = None
    for t in range(n):
        i = t - H
        if i >= 0 and np.isfinite(f[i]):
            c = cell[i]
            S1[c] += f[i]; S2[c] += f[i] ** 2; N[c] += 1; HC[c] += f[i] > 0
        if cell[t] < 0 or N.sum() < START_OBS:
            continue
        if first is None:
            first = t
        c = cell[t]
        ncell[t] = int(N[c])
        if N[c] < MIN_N:
            continue
        tv = cell_t(S1, S2, N, c)
        tst[t] = tv
        if np.isfinite(tv):
            raw[t] = 1 if tv >= T_THR else -1 if tv <= -T_THR else 0
    if first is None:
        raise SystemExit(f"Not enough history (need ~{START_OBS + H + Z_MIN + 60} sessions)")
    sig = np.where(raw == eff, raw, 0)                          # <- alignment filter
    pos = pos_from(sig)
    ppos = np.r_[1.0, pos[:-1]]
    sr = ppos * r - COST * np.abs(np.diff(np.r_[1.0, ppos]))
    pos_r = pos_from(eff)                                       # Robust alone (baseline)
    ppos_r = np.r_[1.0, pos_r[:-1]]
    sr_r = ppos_r * r - COST * np.abs(np.diff(np.r_[1.0, ppos_r]))
    e = first
    s_, b_, rb_ = perf(sr[e:], ppos[e:]), perf(r[e:], np.ones(n - e)), perf(sr_r[e:], ppos_r[e:])
    if s_["tim"] > .985:
        ver, vc = "NO TRADES", sa.MUTED
    elif s_["sharpe"] >= b_["sharpe"]:
        ver, vc = "USEFUL", sa.CHEAP
    elif s_["sharpe"] >= .7 * b_["sharpe"] and s_["dd"] > .7 * b_["dd"]:
        ver, vc = "RISK FILTER", sa.AMBER
    else:
        ver, vc = "NO EDGE", sa.RICH
    return dict(raw=raw, sig=sig, pos=pos, ppos=ppos, tst=tst, ncell=ncell, cell=cell, e=e, r=r, sr=sr, sr_r=sr_r,
                st=(S1, S2, N, HC), strat=s_, bh=b_, rob=rb_, verdict=ver, vcol=vc,
                conf=(int((sig[e:] != 0).sum()), int((raw[e:] != 0).sum())))


def analyze(v, ohlc, info):
    eff, bands = robust_inputs(ohlc)
    p = ohlc.close
    ma, z5, z15, z = activity(v)
    pma = p.rolling(PRICE_MA, min_periods=PRICE_MA).mean()
    df = pd.concat([v.rename("v"), p.rename("p"), z.rename("z"), pma.rename("pma")], axis=1).dropna(subset=["v", "p"])
    for w in MAS:
        df[f"ma{w}"] = ma[w].reindex(df.index)
    df["eff"] = eff.reindex(df.index).fillna(0).astype(int)
    for c in bands.columns:
        df[c] = bands[c].reindex(df.index)
    if not np.isfinite(df.z.iloc[-1]):
        raise SystemExit(f"Not enough history for the z-score (need ~{60 + Z_MIN} sessions)")
    W = walk_forward(df)
    last = df.iloc[-1]
    c = int(W["cell"][-1])
    S1, S2, N, HC = W["st"]
    ev = df.eff.values
    flips = [t for t in range(1, len(ev)) if ev[t] != ev[t - 1] and ev[t - 1] != 0 and ev[t] != 0]
    return dict(df=df, W=W, last=last, info=info, zl=float(last.z), act=ACT_NAME[c // 2], up=bool(c % 2), c=c,
                pdist=float(last.p / last.pma - 1), eff=int(ev[-1]), flips=flips,
                flip_now=bool(flips and flips[-1] == len(ev) - 1), swing=float(last.swing),
                align="5 > 15 > 60" if last.ma5 > last.ma15 > last.ma60 else "5 < 15 < 60" if last.ma5 < last.ma15 < last.ma60 else "mixed MAs",
                cmean=S1[c] / N[c] if N[c] else np.nan, allmean=S1.sum() / N.sum(), tcur=float(W["tst"][-1]),
                ncur=int(W["ncell"][-1]), raw=int(W["raw"][-1]), sig=int(W["sig"][-1]), pos=float(W["pos"][-1]))


def signal_log(A):
    W, df = A["W"], A["df"]
    pos, p, idx = W["pos"], df.p.values, df.index
    ch = [t for t in range(max(W["e"], 1), len(pos)) if pos[t] != pos[t - 1]]
    rows = []
    for k, t in enumerate(ch):
        o = k + 1 == len(ch)
        t2 = len(pos) - 1 if o else ch[k + 1]
        mv = p[t2] / p[t] - 1
        buy = pos[t] == 1
        rows.append(dict(date=idx[t], sig="BUY" if buy else "SELL", price=p[t], held=t2 - t, move=mv, open=o,
                         right=None if o else (mv > 0 if buy else mv < 0)))
    return rows


# ─────────────────────────── drawing helpers ───────────────────────────
def jticks(ax, idx, step=2):
    pos, lab, last = [], [], None
    for i, d in enumerate(idx):
        j = jdatetime.date.fromgregorian(date=d.date())
        if (j.year, j.month) != last:
            pos.append(i); lab.append(f"{j.year}/{j.month:02d}"); last = (j.year, j.month)
    if len(pos) > 1 and pos[1] < 8:
        pos, lab = pos[1:], lab[1:]
    step = max(step, int(np.ceil(len(pos) / 8)))
    ax.set_xticks(pos[::step])
    ax.set_xticklabels(lab[::step], fontsize=9)


def cards(ax, items):
    ax.axis("off"); ax.grid(False); ax.set_facecolor(sa.BG); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    n = len(items)
    gap = .0187
    w = (1 - gap * (n - 1)) / n
    for i, (lab_, val, col, sub) in enumerate(items):
        x0 = i * (w + gap)
        ax.add_patch(plt.Rectangle((x0, .04), w, .92, fc=sa.PANEL, ec=sa.GRID, lw=1))
        ax.text(x0 + w / 2, .80, lab_, ha="center", va="center", color=sa.MUTED, fontsize=9.5, fontweight="bold")
        ax.text(x0 + w / 2, .47, val, ha="center", va="center", color=col, fontweight="bold",
                fontsize=min(23, 23 * 8 / max(len(val), 1)))
        ax.text(x0 + w / 2, .15, sub, ha="center", va="center", color=sa.MUTED, fontsize=9.5 if len(sub) < 28 else 8)


def _segs(ax, x, y, col, palette, mask, lw):
    for k_, color in palette.items():
        segs = [[(x[k - 1], y[k - 1]), (x[k], y[k])] for k in range(1, len(x)) if mask[k] and mask[k - 1] and col[k] == k_]
        if segs:
            ax.add_collection(LineCollection(segs, colors=color, linewidths=lw, zorder=3))


def sname_col(s):
    return ("BUY", sa.CHEAP) if s == 1 else ("SELL", sa.RICH) if s == -1 else ("HOLD", sa.AMBER)


def align_text(A):
    if A["raw"] == 0:
        return "no value signal"
    return "confirmed by Robust" if A["raw"] == A["eff"] else f"blocked · Robust {TREND[A['eff']]}"


# ─────────────────────────── figures ───────────────────────────
def fig_dashboard(A, est):
    df, W = A["df"], A["W"]
    n = min(HIST_N, len(df))
    d = df.iloc[-n:]
    idx, x = d.index, np.arange(n)
    ma = {w: d[f"ma{w}"].values for w in MAS}
    t = d.v.values
    zl = d.z.values
    pr, pma = d.p.values, d.pma.values
    pos = W["pos"][-n:]
    off = len(df) - n
    zc = {"HOT": sa.AMBER, "NORMAL": sa.FG, "COLD": sa.BLUE}[A["act"]]
    sname, scol = sname_col(A["sig"])
    rname, rcol = sname_col(A["raw"])
    ssub = ("long Ayar" if A["sig"] == 1 else "exit to cash" if A["sig"] == -1 else ("stay long" if A["pos"] == 1 else "stay in cash")) + f" · {W['verdict']}"
    ev, evc = ("THIN DATA", sa.MUTED) if A["ncur"] < MIN_N or not np.isfinite(A["tcur"]) else \
        (("SIGNIFICANT", sa.CHEAP) if abs(A["tcur"]) >= 2 else ("WEAK", sa.AMBER) if abs(A["tcur"]) >= T_THR else ("NO EDGE", sa.MUTED))
    fl = A["flips"]
    rsub = f"NEW on today's close" if A["flip_now"] else (f"since {to_jalali_str(df.index[fl[-1]])}" if fl else "") + f" · Swing {A['swing']:.0f}"
    fig, gs = sa.canvas("AYAR · TRADING VALUE SIGNAL + ROBUST FILTER", 6, 1, size=(14, 15.2), hratios=[.5, 1.4, .55, .7, .55, 1.3], hspace=.34,
                        sub=f"Value signal accepted only when it agrees with the Robust trend · last session {fmt_bt(A['last'].v)} · {to_jalali_str(idx[-1])}")
    cards(fig.add_subplot(gs[0, 0]), [
        ("FINAL SIGNAL", sname, scol, ssub),
        ("VALUE SIGNAL", rname, rcol, align_text(A)),
        ("ROBUST TREND", TREND[A["eff"]] + (" ▲" if A["eff"] == 1 else " ▼" if A["eff"] == -1 else ""),
         sa.CHEAP if A["eff"] == 1 else sa.RICH, rsub),
        ("ACTIVITY", A["act"], zc, f"Z {A['zl']:+.2f} · MA {A['align']}"),
        ("EVIDENCE", ev, evc, f"t = {P(A['tcur'], '{:+.1f}')} · N = {A['ncur']}")])

    ax = fig.add_subplot(gs[1, 0])
    ax.bar(x, t, width=.8, color=sa.MUTED, alpha=.28, linewidth=0)
    ax.fill_between(x, ma[5], ma[60], where=ma[5] >= ma[60], color=sa.CHEAP, alpha=.13, interpolate=True)
    ax.fill_between(x, ma[5], ma[60], where=ma[5] < ma[60], color=sa.RICH, alpha=.13, interpolate=True)
    for w, c in ((5, sa.BLUE), (15, sa.AMBER), (60, PURPLE)):
        ax.plot(x, ma[w], color=c, lw=2.3 if w == 60 else 1.8, label=f"MA {w}")
        ax.text(n - 1 + n * .01, ma[w][-1], f"{w}", color=c, fontsize=9.5, va="center", fontweight="bold")
    ax.set_xlim(-1, n - 1 + n * .045)
    ax.set_ylim(0, max(np.nanmax(ma[5]), np.nanpercentile(t, 97)) * 1.12)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_bt(v)))
    ax.set_title("Ayar daily trading value with MA 5 / 15 / 60  (green band: MA5 above MA60 · red: below)", fontsize=11)
    ax.legend(loc="upper left", ncol=3, fontsize=9)
    ax.tick_params(labelbottom=False)

    ax = fig.add_subplot(gs[2, 0], sharex=ax)
    ax.axhline(0, color=sa.FG, lw=.8, alpha=.6)
    ax.fill_between(x, ma[5] / ma[60] - 1, 0, color=sa.BLUE, alpha=.14)
    ax.plot(x, ma[5] / ma[60] - 1, color=sa.BLUE, lw=1.7, label="MA5 vs MA60")
    ax.plot(x, ma[15] / ma[60] - 1, color=sa.AMBER, lw=1.5, label="MA15 vs MA60")
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0%}"))
    ax.set_title("% distance of the short MAs from MA60", fontsize=11)
    ax.legend(loc="upper right", ncol=2, fontsize=9)
    ax.tick_params(labelbottom=False)

    ax = fig.add_subplot(gs[3, 0], sharex=ax)
    zc_ = np.clip(zl, -3.5, 3.5)
    ax.axhspan(ACT_LO, ACT_HI, color=sa.MUTED, alpha=.10)
    for v_ in (ACT_HI, ACT_LO):
        ax.axhline(v_, color=sa.AMBER, lw=.8, ls=":")
    ax.axhline(0, color=sa.FG, lw=.8, alpha=.6)
    ax.plot(x, zc_, color=sa.FG, lw=1.5)
    ax.fill_between(x, zc_, ACT_HI, where=zc_ > ACT_HI, color=sa.AMBER, alpha=.55, interpolate=True)
    ax.fill_between(x, zc_, ACT_LO, where=zc_ < ACT_LO, color=sa.BLUE, alpha=.55, interpolate=True)
    ax.scatter([x[-1]], [zc_[-1]], s=50, color=zc, edgecolor=sa.BG, zorder=5)
    ax.annotate(f"{A['zl']:+.2f}", (x[-1], zc_[-1]), xytext=(-8, 9), textcoords="offset points", ha="right", color=sa.FG, fontweight="bold")
    for yy, lbl in ((2.3, "HOT"), (0, "NORMAL"), (-2.3, "COLD")):
        ax.text(.006, yy, lbl, transform=ax.get_yaxis_transform(), color=sa.MUTED, fontsize=8, va="center", alpha=.8)
    ax.set_ylim(-3.5, 3.5)
    ax.set_title("Activity Z-score = average of z(ln MA5/MA60) and z(ln MA15/MA60), 250-session window", fontsize=11)
    ax.tick_params(labelbottom=False)

    ax = fig.add_subplot(gs[4, 0], sharex=ax)
    sw = d.swing.values
    ax.plot(x, sw, color=sa.AMBER, lw=2)
    for lvl in (60, 40):
        ax.axhline(lvl, color=sa.MUTED, lw=1, ls="-.")
    fin = sw[np.isfinite(sw)]
    ax.set_ylim(min(fin.min(), 40) - 6, max(fin.max(), 60) + 6)
    ax.set_title("Swing (Robust/Swing © Farid Helalat)", fontsize=11)
    ax.tick_params(labelbottom=False)

    ax = fig.add_subplot(gs[5, 0], sharex=ax)
    lo, hi = np.nanmin(pr) * .96, np.nanmax(pr) * 1.04
    live = np.arange(n) + off >= W["e"]
    ax.fill_between(x, lo, hi, where=(pos == 1) & live, color=sa.CHEAP, alpha=.12, step="post")
    ax.fill_between(x, lo, hi, where=(pos == 0) & live, color=sa.RICH, alpha=.12, step="post")
    ax.plot(x, pr, color=sa.FG, lw=1.6, label="Ayar price")
    m_ = (np.arange(n) + off >= 17) & (d.a0.values > 0)
    pal = {0: sa.BLUE, 1: sa.RICH}
    _segs(ax, x, d.a0.values, d.a1.values, pal, m_, 2.4)
    _segs(ax, x, d.a4.values, d.a5.values, pal, m_, 2.4)
    for k in range(1, n):
        if live[k] and pos[k] != pos[k - 1]:
            b = pos[k] == 1
            ax.scatter([k], [pr[k]], marker="^" if b else "v", s=90, color=sa.CHEAP if b else sa.RICH, edgecolor=sa.BG, zorder=6)
    ax.set_ylim(lo, hi)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1e3:,.0f}K"))
    ax.set_title("Ayar price + Robust band (blue = up trend · red = down) · green = long, red = cash · ▲ buy ▼ sell", fontsize=11)
    ax.legend(loc="upper left", fontsize=9)
    jticks(ax, idx)
    return sa.save(fig, "01_ayar_signal.png")


def fig_evidence(A):
    W = A["W"]
    S1, S2, N, HC = W["st"]
    s, b, rb = W["strat"], W["bh"], W["rob"]
    n_oos = len(A["df"]) - W["e"]
    kept, rawn = W["conf"]
    fig, gs = sa.canvas("SIGNAL VALIDATION · WALK-FORWARD", 2, 2, size=(14, 8.4), ratios=[1, 1.15], hratios=[.34, 1.6], hspace=.25,
                        sub=f"Value signal accepted only if Robust agrees: {kept} of {rawn} signal days kept · no optimisation · cost {COST:.1%} per switch · {n_oos} out-of-sample sessions")
    cards(fig.add_subplot(gs[0, :]), [
        ("RELIABILITY", W["verdict"], W["vcol"], "adds to Robust" if s["sharpe"] > rb["sharpe"] else "no gain vs Robust alone"),
        ("OOS RETURN", P(s["ret"], "{:+.0%}"), sgn_col(s["ret"] - b["ret"]), f"B&H {P(b['ret'], '{:+.0%}')} · Robust {P(rb['ret'], '{:+.0%}')}"),
        ("OOS SHARPE", P(s["sharpe"], "{:+.2f}"), sa.CHEAP if s["sharpe"] >= b["sharpe"] else sa.AMBER, f"B&H {P(b['sharpe'], '{:+.2f}')} · Robust {P(rb['sharpe'], '{:+.2f}')}"),
        ("MAX DRAWDOWN", P(s["dd"], "{:.0%}"), sa.CHEAP if s["dd"] >= b["dd"] else sa.AMBER, f"B&H {P(b['dd'], '{:.0%}')} · Robust {P(rb['dd'], '{:.0%}')}"),
        ("TIME IN MARKET", P(s["tim"], "{:.0%}"), sa.FG, f"Robust alone {P(rb['tim'], '{:.0%}')}")])

    ax = fig.add_subplot(gs[1, 0])
    ax.axis("off"); ax.grid(False); ax.set_facecolor(sa.BG); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    x0, cw, ch = .22, .37, .27
    ax.text(x0 + cw / 2, .96, "PRICE ABOVE MA60", ha="center", color=sa.MUTED, fontsize=9.5, fontweight="bold")
    ax.text(x0 + cw * 1.5 + .02, .96, "PRICE BELOW MA60", ha="center", color=sa.MUTED, fontsize=9.5, fontweight="bold")
    for ri, act in enumerate((2, 1, 0)):
        y0 = .64 - ri * (ch + .03)
        ax.text(.0, y0 + ch / 2, ACT_NAME[act], ha="left", va="center", color=sa.FG, fontsize=11, fontweight="bold")
        for ci, up in enumerate((1, 0)):
            c = act * 2 + up
            xx = x0 + ci * (cw + .02)
            n_ = N[c]
            ax.add_patch(plt.Rectangle((xx, y0), cw, ch, fc=sa.PANEL, ec=sa.GRID, lw=1))
            if n_ < MIN_N:
                ax.text(xx + cw / 2, y0 + ch / 2, f"N = {int(n_)} < {MIN_N}", ha="center", va="center", color=sa.MUTED, fontsize=10)
            else:
                m, tv = S1[c] / n_, cell_t(S1, S2, N, c)
                if np.isfinite(tv):
                    ax.add_patch(plt.Rectangle((xx, y0), cw, ch, fc=sa.CHEAP if tv > 0 else sa.RICH, alpha=min(abs(tv) / 3, 1) * .4, lw=0))
                ax.text(xx + cw / 2, y0 + ch * .68, P(m), ha="center", va="center", color=sgn_col(m), fontsize=16, fontweight="bold")
                ax.text(xx + cw / 2, y0 + ch * .38, f"hit {HC[c] / n_:.0%} · N = {int(n_)}", ha="center", va="center", color=sa.FG, fontsize=9)
                ax.text(xx + cw / 2, y0 + ch * .15, f"t = {P(tv, '{:+.1f}')}", ha="center", va="center", fontsize=9.5,
                        color=sa.CHEAP if tv >= T_THR else sa.RICH if tv <= -T_THR else sa.MUTED)
            if c == A["c"]:
                ax.add_patch(plt.Rectangle((xx, y0), cw, ch, fc="none", ec=sa.FG, lw=2.2))
    ax.text(.5, .01, f"Ayar mean {H}-session forward return per state · t vs all days ({P(A['allmean'])}) · white frame = today",
            ha="center", color=sa.MUTED, fontsize=8.5)

    ax = fig.add_subplot(gs[1, 1])
    e = W["e"]
    xs = np.arange(n_oos)
    ax.plot(xs, np.cumprod(1 + W["r"][e:]) * 100, color=sa.MUTED, lw=1.7, label="Buy & hold")
    ax.plot(xs, np.cumprod(1 + W["sr_r"][e:]) * 100, color=sa.AMBER, lw=1.7, label="Robust alone")
    ax.plot(xs, np.cumprod(1 + W["sr"][e:]) * 100, color=sa.CHEAP, lw=2.3, label="Value signal + Robust filter")
    ax.set_ylabel("Equity (start = 100)")
    ax.legend(loc="upper left")
    jticks(ax, A["df"].index[e:], step=3)
    ax.set_title("Out-of-sample equity", fontsize=11)
    return sa.save(fig, "02_validation.png")


def fig_log(A, rows):
    rows = rows[-12:][::-1]
    done = [r for r in rows if r["right"] is not None]
    hit = f"{np.mean([r['right'] for r in done]):.0%} of closed signals were right" if done else "no closed signals yet"
    hdr = ["Date", "Signal", "Ayar price", "Sessions", "Price move after", "Result"]
    cx = [.10, .26, .42, .58, .75, .91]
    tab, cols = [], []
    for r in rows:
        res = "OPEN" if r["open"] else "RIGHT" if r["right"] else "WRONG"
        tab.append([to_jalali_str(r["date"]), r["sig"], f"{r['price']:,.0f}", str(r["held"]), P(r["move"]), res])
        cols.append([None, sa.CHEAP if r["sig"] == "BUY" else sa.RICH, None, None, None,
                     sa.MUTED if r["open"] else sa.CHEAP if r["right"] else sa.RICH])
    h = min(max(4.2, 1.9 + .42 * (len(tab) + 1)), 9)
    fig, gs = sa.canvas("SIGNAL LOG · AYAR", 1, 1, size=(14, h),
                        sub=f"Last {len(tab)} position changes (value signal confirmed by Robust, newest first) · move = price change until the next signal · {hit}")
    sa.draw_table(fig.add_subplot(gs[0, 0]), hdr, tab, cx, cols, fs=11.5)
    return sa.save(fig, "03_signal_log.png")


# ─────────────────────────── SELL validation ───────────────────────────
def binom_sf(k, n, p0):
    return sum(comb(n, i) * p0 ** i * (1 - p0) ** (n - i) for i in range(k, n + 1))


def sell_stats(A):
    """Every SELL = position switch long -> cash (out-of-sample, Robust-confirmed). 'Correct' = price lower afterwards."""
    W, df = A["W"], A["df"]
    pos, p, idx, e = W["pos"], df.p.values, df.index, W["e"]
    n = len(p)
    rng = range(max(e, 1), n)
    ev = [t for t in rng if pos[t] == 0 and pos[t - 1] == 1]
    buys = [t for t in rng if pos[t] == 1 and pos[t - 1] == 0]
    rows = []
    for t in ev:
        nb = next((b for b in buys if b > t), None)
        t2 = n - 1 if nb is None else nb
        r = dict(date=idx[t], open=nb is None, until=p[t2] / p[t] - 1)
        for h in (5, 10, 20):
            r[f"m{h}"] = p[t + h] / p[t] - 1 if t + h < n else np.nan
        rows.append(r)
    out = []
    for key, lab, h in (("m5", "5D", 5), ("m10", "10D", 10), ("m20", "20D", 20), ("until", "To next BUY", None)):
        v = np.array([r[key] for r in rows if np.isfinite(r[key]) and not (key == "until" and r["open"])])
        if h:
            allv = p[e + h:] / p[e:-h] - 1
            base_dn, base_m = float((allv < 0).mean()), float(allv.mean())
        else:
            base_dn = base_m = np.nan
        k = int((v < 0).sum())
        out.append(dict(lab=lab, n=len(v), frac=k / len(v) if len(v) else np.nan, mean=float(v.mean()) if len(v) else np.nan,
                        med=float(np.median(v)) if len(v) else np.nan, base_dn=base_dn, base_m=base_m,
                        pval=binom_sf(k, len(v), base_dn) if len(v) and np.isfinite(base_dn) else np.nan))
    return rows, out


def fig_sell(A):
    rows, tab = sell_stats(A)
    if not rows:
        raise SystemExit("No SELL switches in the out-of-sample period")
    t10, tu = tab[1], tab[3]
    reliable = t10["n"] >= 10 and np.isfinite(t10["pval"]) and t10["pval"] < .10 and t10["mean"] < 0
    ver, vc = ("THIN DATA", sa.MUTED) if t10["n"] < 10 else (("RELIABLE", sa.CHEAP) if reliable else ("NOT RELIABLE", sa.RICH))
    fig, gs = sa.canvas("SELL SIGNAL VALIDATION · AYAR", 2, 2, size=(14, 8.2), ratios=[1.2, 1], hratios=[.34, 1.6], hspace=.45,
                        sub=f"{len(rows)} SELL switches out-of-sample (Robust-confirmed) · correct = Ayar price lower afterwards · vs base rate of ALL days")
    cards(fig.add_subplot(gs[0, :]), [
        ("SELL EVENTS", str(len(rows)), sa.FG, f"{tu['n']} closed · {len(rows) - tu['n']} open"),
        ("PRICE LOWER AFTER 10D", P(t10["frac"], "{:.0%}"), sa.CHEAP if t10["frac"] > t10["base_dn"] else sa.RICH, f"all days {P(t10['base_dn'], '{:.0%}')}"),
        ("AVG MOVE AFTER 10D", P(t10["mean"]), sa.CHEAP if t10["mean"] < 0 else sa.RICH, f"all days {P(t10['base_m'])}"),
        ("UNTIL NEXT BUY", P(tu["frac"], "{:.0%}"), sa.CHEAP if tu["frac"] >= .5 else sa.RICH, f"correct · avg move {P(tu['mean'])}"),
        ("SELL RELIABILITY", ver, vc, f"p = {P(t10['pval'], '{:.2f}')} vs base rate")])
    ax = fig.add_subplot(gs[1, 0])
    for i, r in enumerate(rows):
        ax.bar(i, r["until"], color=sa.CHEAP if r["until"] < 0 else sa.RICH, alpha=.45 if r["open"] else .95, linewidth=0)
    ax.axhline(0, color=sa.FG, lw=.8, alpha=.6)
    ax.set_xticks(np.arange(len(rows)))
    ax.set_xticklabels([to_jalali_str(r["date"])[2:] for r in rows], rotation=60, ha="right", fontsize=8)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.0%}"))
    ax.set_title("Price move after each SELL until next BUY  (green = fell = correct)", fontsize=10.5, loc="left")
    ax = fig.add_subplot(gs[1, 1])
    hdr = ["Horizon", "N", "Price fell", "Avg move", "Median", "All days", "p-value"]
    cx = [.12, .27, .39, .52, .65, .79, .94]
    body, cols = [], []
    for t in tab:
        body.append([t["lab"], str(t["n"]), P(t["frac"], "{:.0%}"), P(t["mean"]), P(t["med"]), P(t["base_dn"], "{:.0%}"), P(t["pval"], "{:.2f}")])
        cols.append([None, None, None if not np.isfinite(t["base_dn"]) else (sa.CHEAP if t["frac"] > t["base_dn"] else sa.RICH),
                     sa.CHEAP if t["mean"] < 0 else sa.RICH, sa.CHEAP if t["med"] < 0 else sa.RICH, None,
                     sa.CHEAP if np.isfinite(t["pval"]) and t["pval"] < .1 else None])
    sa.draw_table(ax, hdr, body, cx, cols, fs=10)
    return sa.save(fig, "04_sell_validation.png")


# ─────────────────────────── main ───────────────────────────
def run(args):
    sa.set_style()
    data = refresh(load_cache(), args.cache_only)
    if data.empty:
        raise SystemExit("No data: oxtapus fetch failed and data/gold_trade_value.csv is empty")
    v, p_cache, est = load_series(data)
    ohlc, info = load_ohlc(args.cache_only, p_cache)
    A = analyze(v, ohlc, info)
    last = A["df"].index[-1]
    sa.set_footer(f"{sa.BRAND_NAME} · Ayar Value Signal + Robust · TSETMC via oxtapus · data to {to_jalali_str(last)}"
                  f"{' · adjusted prices' if info['adjusted'] else ''}{'' if info['has_hl'] else ' · Robust from closes'}"
                  f"{' · value≈price×volume' if est else ''} · {dt.date.today().isoformat()}")
    W = A["W"]
    kept, rawn = W["conf"]
    print(f"final={'BUY' if A['sig'] == 1 else 'SELL' if A['sig'] == -1 else 'HOLD'} value_raw={'BUY' if A['raw'] == 1 else 'SELL' if A['raw'] == -1 else 'HOLD'} "
          f"robust={TREND[A['eff']]}{' (new today)' if A['flip_now'] else ''} swing={A['swing']:.0f} act={A['act']} Z={A['zl']:+.2f} "
          f"verdict={W['verdict']} | OOS sharpe: combo={W['strat']['sharpe']:+.2f} robust_only={W['rob']['sharpe']:+.2f} bh={W['bh']['sharpe']:+.2f} "
          f"| confirmed {kept}/{rawn} signal days")
    if args.sell_only:
        rows_, tab_ = sell_stats(A)
        for t in tab_:
            print(f"SELL {t['lab']}: N={t['n']} price fell {t['frac']:.0%} (all days {t['base_dn']:.0%}) avg move {t['mean']:+.1%} median {t['med']:+.1%} p={t['pval']:.2f}")
        paths = [fig_sell(A)]
    else:
        paths = [fig_dashboard(A, est), fig_evidence(A)]
        rows = signal_log(A)
        if rows:
            paths.append(fig_log(A, rows))
        if sell_stats(A)[0]:
            paths.append(fig_sell(A))
    print("figures:", [str(x) for x in paths])
    token, chat = os.getenv("BOT_TOKEN"), os.getenv("CHAT_ID")
    if args.no_send or not (token and chat):
        print("Telegram skipped")
        return
    sa.tg_album(token, chat, paths, f"{sa.BRAND_NAME} · Ayar Signal · {to_jalali_str(last)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-send", action="store_true")
    ap.add_argument("--cache-only", action="store_true")
    ap.add_argument("--sell-only", action="store_true", help="only the SELL-signal validation image")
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