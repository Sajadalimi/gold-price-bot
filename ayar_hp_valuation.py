"""
SAINVEST_ | عیار (Gold ETF) – HP-Filter Valuation & Deviation-Band Backtest
=========================================================================
File: ayar_hp_valuation.py   (workflow: .github/workflows/ayar_hp_valuation.yml)

Implements the logic of the user's FEZAR/عیار script, exactly:
  1) daily close -> month-end close
  2) Hodrick-Prescott filter (lambda = 129600, the monthly-data value) on the monthly close
  3) Pct_Deviation = Close / Trend - 1
  4) grid search of symmetric deviation bands 1%..10%:
        Close < Trend*(1-d)  -> BUY  (undervalued)
        Close > Trend*(1+d)  -> SELL (overvalued)      positions are held in between,
        return(t) = monthly_return(t) * position(t-1)  (one-month execution lag)
  5) best band = highest compounded return; current state = Undervalued / Fair Value / Overvalued

Two deliberate engineering notes
--------------------------------
 * In the original code `signals.replace(0, nan).ffill()` can never exit a position once bought
   (the SELL signal 0.0 is turned into NaN and forward-filled), so the "strategy" was just
   buy-and-hold after the first undervalued month.  Here the SELL signal really exits to cash.
 * The two-sided HP filter uses FUTURE data for every past trend value (look-ahead) and the last
   trend point is an end-point estimate, so the classic backtest is optimistic.  The agent therefore
   ALSO reports a real-time version: the HP trend at month t is recomputed with data up to t only.
   The Telegram caption shows both; the chart shows the classic one (as in the original script).

Data: oxtapus ox.tsetmc.daily_prices(['عیار']) -> algotik_tse.get_history("عیار", ins_code=..., asset_type="fund") -> fallback finpy_tse (as in
the original) -> fallback TGJU 'ime_fund_ayar'.  Set DRY_RUN=1 to skip Telegram.
No channel handle at the end of messages (standing rule).
"""
import os
import re
import math
import warnings
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

try:
    import algotik_tse as att
except Exception:  # noqa
    att = None

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================
DRY_RUN = bool(os.getenv("DRY_RUN"))
BOT_TOKEN = os.environ.get("BOT_TOKEN", "")
CHAT_ID = os.environ.get("CHAT_ID", "")
if not DRY_RUN and (not BOT_TOKEN or not CHAT_ID):
    raise SystemExit("BOT_TOKEN / CHAT_ID missing")

TEHRAN = ZoneInfo("Asia/Tehran")
SYMBOL = "عیار"
INS_CODE = os.getenv("AYAR_INS_CODE", "34144395039913458")
START_DATE = os.getenv("START_DATE", "2021-01-01")     # fund listing is recent; keep everything
LAMBDA = 129600                                        # HP lambda for monthly data (as in original)
DEVIATIONS = np.round(np.arange(0.01, 0.1001, 0.01), 2)
MIN_MONTHS = 24
RT_MIN_MONTHS = 18                                     # warm-up before the real-time filter is used

BG, FG, GRID = "#0B1220", "#E5E7EB", "#1F2A44"
C_PRICE, C_TREND, C_UP, C_DOWN, C_DEV = "#F5C242", "#38B6FF", "#34D399", "#EF4444", "#A78BFA"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "axes.edgecolor": GRID, "axes.labelcolor": FG, "text.color": FG,
                     "xtick.color": FG, "ytick.color": FG, "axes.grid": True,
                     "grid.color": GRID, "grid.alpha": 0.6, "font.size": 10})


# ============================================================
# DATA
# ============================================================
def _to_series(df):
    """Robustly turn a history DataFrame (any of the library layouts) into a Gregorian-indexed close series."""
    if df is None or len(df) == 0:
        return None
    d = df.copy()
    cols = {str(c).lower(): c for c in d.columns}
    # date
    if isinstance(d.index, pd.DatetimeIndex):
        idx = d.index
    else:
        dc = next((cols[k] for k in ("date", "gdate", "g_date", "datetime", "time", "dtyyyymmdd") if k in cols), None)
        if dc is None:
            dc = next((c for c in d.columns if "date" in str(c).lower() and "j" not in str(c).lower()), None)
        if dc is None:
            return None
        raw = d[dc]
        if np.issubdtype(raw.dtype, np.number):
            raw = raw.astype(int).astype(str)
        idx = pd.to_datetime(raw, errors="coerce")
        if idx.isna().all():
            return None
        idx = pd.DatetimeIndex(idx)
    # close
    cc = None
    for k in ("close", "final", "adj_close", "adjclose", "last", "price", "pclosing", "قیمت پایانی", "پایانی"):
        if k in cols:
            cc = cols[k]
            break
    if cc is None:
        cc = next((c for c in d.columns if re.search("close|final|پایانی", str(c), re.I)), None)
    if cc is None:
        return None
    s = pd.Series(pd.to_numeric(d[cc], errors="coerce").values, index=idx).dropna()
    s = s[s > 0]
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s.index = s.index.tz_localize(None) if s.index.tz is not None else s.index
    return s if len(s) else None


def _ox_prices():
    import oxtapus as ox
    end = datetime.now().date()
    d = ox.tsetmc.daily_prices(symbols=[SYMBOL], start="1400/01/01", end=str(end), progress=False)
    dd = d.to_dict(as_series=False)
    dc = "trading_date" if "trading_date" in dd else next(c for c in dd if "date" in c.lower())
    cc = "close_price" if "close_price" in dd else next(c for c in dd if "close" in c.lower())
    s = pd.Series(dd[cc], index=pd.to_datetime(dd[dc])).astype(float).dropna()
    s = s[s > 0]
    return s[~s.index.duplicated(keep="last")].sort_index()


def load_prices():
    errs = []
    try:
        s = _ox_prices()
        if len(s) > 150:
            print(f"data: oxtapus tsetmc.daily_prices -> {len(s)} daily rows")
            return s
        errs.append(f"oxtapus: only {len(s)} rows")
    except Exception as e:  # noqa
        errs.append(f"oxtapus: {str(e)[:100]}")
    if att is not None:
        for kw in ({"symbol": SYMBOL, "ins_code": INS_CODE, "asset_type": "fund"},
                   {"symbol": SYMBOL, "asset_type": "fund"}, {"symbol": SYMBOL}):
            try:
                s = _to_series(att.get_history(**kw))
                if s is not None and len(s) > 150:
                    print(f"data: algotik_tse.get_history{list(kw)} -> {len(s)} daily rows")
                    return s
            except Exception as e:  # noqa
                errs.append(f"algotik {list(kw)}: {str(e)[:80]}")
    try:
        import finpy_tse as fpy
        df = fpy.Get_Price_History(stock=SYMBOL, start_date="1398-01-01",
                                   end_date="1410-01-01", ignore_date=False, adjust_price=True,
                                   show_weekday=False, double_date=True)
        s = _to_series(df)
        if s is not None and len(s) > 150:
            print(f"data: finpy_tse -> {len(s)} daily rows")
            return s
    except Exception as e:  # noqa
        errs.append(f"finpy_tse: {str(e)[:80]}")
    if att is not None:
        try:
            df = att.get_currency("ime_fund_ayar")
            s = _to_series(df)
            if s is not None and len(s) > 60:
                print(f"data: TGJU ime_fund_ayar -> {len(s)} daily rows (short history)")
                return s
        except Exception as e:  # noqa
            errs.append(f"tgju: {str(e)[:80]}")
    raise RuntimeError("No data for عیار. " + " | ".join(errs))


def monthly(s):
    m = s[s.index >= pd.Timestamp(START_DATE)].resample("ME").last().dropna()
    if len(m) < MIN_MONTHS:
        raise RuntimeError(f"Only {len(m)} monthly points (need >= {MIN_MONTHS})")
    return m


# ============================================================
# HP FILTER (exact, sparse): trend = (I + lambda * D'D)^-1 y
# ============================================================
def hp_trend(y, lamb=LAMBDA):
    y = np.asarray(y, float)
    n = len(y)
    if n < 4:
        return y.copy()
    D = sp.diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n), format="csc")
    A = sp.identity(n, format="csc") + lamb * (D.T @ D)
    return spsolve(A, y)


def realtime_trend(y, warm=RT_MIN_MONTHS):
    """Trend value at month t from an HP filter fitted on data up to t only (no look-ahead)."""
    out = np.full(len(y), np.nan)
    for t in range(warm - 1, len(y)):
        out[t] = hp_trend(y[:t + 1])[-1]
    return out


# ============================================================
# BACKTEST  (position at month t decided with info at t, earns return of t+1)
# ============================================================
def positions_for(close, trend, dev):
    pos = np.zeros(len(close))
    state = 0.0
    for i in range(len(close)):
        if np.isnan(trend[i]):
            pos[i] = state
            continue
        if close[i] < trend[i] * (1 - dev):
            state = 1.0
        elif close[i] > trend[i] * (1 + dev):
            state = 0.0
        pos[i] = state
    return pos


def run_grid(close, trend):
    ret = np.concatenate([[0.0], close[1:] / close[:-1] - 1])
    res = {}
    for dev in DEVIATIONS:
        pos = positions_for(close, trend, dev)
        lagged = np.concatenate([[0.0], pos[:-1]])
        strat = ret * lagged
        res[float(dev)] = {"ret": float((1 + strat).prod() - 1), "invested": float(lagged.mean()),
                           "trades": int((np.diff(np.concatenate([[0.0], pos])) > 0).sum()),
                           "pos": pos, "curve": np.cumprod(1 + strat)}
    best = max(res, key=lambda k: res[k]["ret"])
    return res, best


def max_dd(curve):
    peak = np.maximum.accumulate(curve)
    return float(((curve / peak) - 1).min())


# ============================================================
# CHART
# ============================================================
def fmt_m(x):
    return f"{x:,.0f}"


def make_chart(m, trend, dev_pct, best, grid, bh_curve, state, path):
    close = m.values
    up, lo = trend * (1 + best), trend * (1 - best)
    over = close > up
    under = close < lo
    fig = plt.figure(figsize=(11.5, 11))
    gs = GridSpec(3, 1, height_ratios=[3.2, 1.7, 1.7], hspace=0.28)

    ax = fig.add_subplot(gs[0])
    ax.fill_between(m.index, lo, up, color=C_TREND, alpha=0.12, lw=0, label=f"±{best * 100:.0f}% band")
    ax.plot(m.index, trend, color=C_TREND, lw=2.6, label="HP trend (λ=129600)")
    ax.plot(m.index, close, color=C_PRICE, lw=1.8, label="Ayar monthly close")
    ax.scatter(m.index[over], close[over], color=C_DOWN, s=55, zorder=5, label="Overvalued")
    ax.scatter(m.index[under], close[under], color=C_UP, s=55, zorder=5, label="Undervalued")
    ax.scatter(m.index[-1], close[-1], s=170, facecolor="none", edgecolor="white", lw=2, zorder=6)
    ax.annotate(f"{fmt_m(close[-1])}\n{state[0]}  {dev_pct[-1]:+.1f}%", (m.index[-1], close[-1]),
                xytext=(-92, 26), textcoords="offset points", fontsize=10, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="white", lw=0.8))
    ax.set_title("Ayar (Gold ETF)  |  Price vs HP Structural Trend", fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=5, loc="upper left")

    ax = fig.add_subplot(gs[1], sharex=ax)
    ax.fill_between(m.index, dev_pct, 0, where=dev_pct >= 0, color=C_DEV, alpha=0.25, lw=0)
    ax.fill_between(m.index, dev_pct, 0, where=dev_pct < 0, color=C_UP, alpha=0.25, lw=0)
    ax.plot(m.index, dev_pct, color=C_DEV if dev_pct[-1] > 0 else C_UP, lw=1.8)
    for v, c in ((best * 100, C_DOWN), (-best * 100, C_UP)):
        ax.axhline(v, color=c, ls="--", lw=1.2)
    ax.axhline(0, color="white", lw=0.8)
    ax.set_ylabel("Deviation %")
    ax.set_title(f"Deviation from trend  |  thresholds ±{best * 100:.0f}%", fontweight="bold", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[2])
    devs = list(grid.keys())
    vals = [grid[d]["ret"] * 100 for d in devs]
    ax.bar([f"{d * 100:.0f}%" for d in devs], vals,
           color=[C_TREND if d == best else "#64748B" for d in devs])
    ax.axhline((bh_curve[-1] - 1) * 100, color=C_PRICE, ls="--", lw=1.4,
               label=f"Buy & hold {(bh_curve[-1] - 1) * 100:+.0f}%")
    ax.axhline(0, color="white", lw=0.8)
    ax.set_title("Grid search: band width vs strategy return (%)", fontweight="bold", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    fig.suptitle("SAINVEST_  |  Ayar – HP Filter Valuation", fontsize=15, fontweight="bold", y=0.95)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# TELEGRAM
# ============================================================
def tg_photo(path, caption):
    if DRY_RUN:
        print("[DRY_RUN] photo:", caption)
        return
    with open(path, "rb") as f:
        r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
                          data={"chat_id": CHAT_ID, "caption": caption[:1000], "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


# ============================================================
# MAIN
# ============================================================
def main():
    daily = load_prices()
    m = monthly(daily)
    close = m.values
    print(f"monthly points: {len(m)}  {m.index[0].date()} -> {m.index[-1].date()}")

    trend = hp_trend(close)
    dev_pct = (close / trend - 1) * 100
    grid, best = run_grid(close, trend)
    bh = np.cumprod(1 + np.concatenate([[0.0], close[1:] / close[:-1] - 1]))

    # real-time (no look-ahead) version
    rt = realtime_trend(close)
    grid_rt, best_rt = run_grid(close, rt)
    rt_dev_now = (close[-1] / rt[-1] - 1) * 100

    up, lo = trend[-1] * (1 + best), trend[-1] * (1 - best)
    if close[-1] > up:
        state = ("گران‌شده", "🔴", "Overvalued")
    elif close[-1] < lo:
        state = ("ارزان", "🟢", "Undervalued")
    else:
        state = ("منصفانه", "⚪", "Fair Value")
    st_en = (state[2], state[1])
    pos_now = "در بازار" if grid[best]["pos"][-1] > 0 else "نقد"

    make_chart(m, trend, dev_pct, best, grid, bh, (state[2],), "ayar_hp.png")

    g = grid[best]
    print({f"{d * 100:.0f}%": f"{v['ret'] * 100:+.1f}%" for d, v in grid.items()})
    print("best", best, "real-time best", best_rt, f"{grid_rt[best_rt]['ret'] * 100:+.1f}%")

    caption = (
        f"{state[1]} <b>عیار | ارزش‌سنجی HP</b> | {datetime.now(TEHRAN).strftime('%Y-%m-%d')}\n\n"
        f"وضعیت: <b>{state[0]}</b> | انحراف از روند: <b>{dev_pct[-1]:+.1f}٪</b> (آستانه ±{best * 100:.0f}٪)\n"
        f"قیمت: {close[-1]:,.0f} | خط روند: {trend[-1]:,.0f}\n"
        f"محدوده منصفانه: {lo:,.0f} تا {up:,.0f}\n\n"
        f"📊 <b>بک‌تست ({len(m)} ماه)</b>\n"
        f"• استراتژی باند ±{best * 100:.0f}٪: <b>{g['ret'] * 100:+.0f}٪</b> | افت حداکثر {max_dd(g['curve']) * 100:.0f}٪ | "
        f"خرید و نگهداری {(bh[-1] - 1) * 100:+.0f}٪\n"
        f"• نسخه بدون نگاه به آینده: {grid_rt[best_rt]['ret'] * 100:+.0f}٪ (انحراف فعلی {rt_dev_now:+.1f}٪)\n"
        f"• موقعیت فعلی استراتژی: {pos_now}\n\n"
        f"⚠️ فیلتر HP دوطرفه از داده آینده استفاده می‌کند و نقطه آخر روند ناپایدار است؛ نتیجه بک‌تست خوش‌بینانه است. "
        f"تحلیل آماری است، نه توصیه سرمایه‌گذاری."
    )
    tg_photo("ayar_hp.png", caption)
    print("Done.")


if __name__ == "__main__":
    main()
