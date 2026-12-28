"""
SAINVEST_ | عیار (Gold ETF) – HP-Filter Valuation  (v2: log-trend, real-time, asymmetric bands)
=========================================================================================
File: ayar_hp_valuation.py   (workflow: .github/workflows/ayar_hp_valuation.yml)

Core idea (same as the original script): Hodrick-Prescott trend on the MONTHLY close,
deviation = Close/Trend - 1, buy when undervalued, exit when overvalued.

What v2 fixes (why v1 looked poor on a fast-trending fund):
  1) HP on LOG price (trend = exp(HP(log P))): deviations are in % and consistent across a 10x price rise.
     On raw prices an exponentially rising fund looks "overvalued" for years.
  2) REAL-TIME filter only: trend at month t uses data up to t (two-sided HP sees the future -> fake edge).
  3) Parameters (lambda, BUY-below / SELL-above thresholds, asymmetric) are chosen by REAL-TIME
     risk-adjusted performance (Calmar), net of switching fee, with cash earning CASH_MONTHLY.
  4) Position is really exited on the SELL signal (original ffill bug kept you in forever).
  5) Honest reliability check: strategy vs buy&hold on the same window, plus analog statistics
     ("what happened FWD months after similar deviations").

Data: oxtapus ox.tsetmc.daily_prices(['عیار']) -> algotik_tse.get_history -> finpy_tse -> TGJU.
Set DRY_RUN=1 to skip Telegram.  No channel handle at the end of messages (standing rule).
"""
import tse_cache  # noqa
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
import matplotlib.ticker
import matplotlib.patches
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
CASH_MONTHLY = float(os.getenv("CASH_MONTHLY", "0.03"))   # yield while OUT of the fund (fixed-income assumption, set 0 for idle cash)
FEE = float(os.getenv("FEE", "0.005"))                    # cost per switch (share of position)
LAMBDAS = (14400, 129600, 500000)                         # HP smoothing candidates (monthly data)
BUY_GRID = np.round(np.arange(0.02, 0.2001, 0.02), 2)
SELL_GRID = np.round(np.arange(0.02, 0.3001, 0.02), 2)
FWD = 3                                                   # months ahead for analog statistics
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
def hp_trend(y, lamb):
    y = np.asarray(y, float)
    n = len(y)
    if n < 4:
        return y.copy()
    D = sp.diags([1, -2, 1], [0, 1, 2], shape=(n - 2, n), format="csc")
    A = sp.identity(n, format="csc") + lamb * (D.T @ D)
    return spsolve(A, y)


def realtime_trend(logp, lamb, warm):
    """exp(HP trend at month t, fitted with data up to t only)."""
    out = np.full(len(logp), np.nan)
    for t in range(warm - 1, len(logp)):
        out[t] = hp_trend(logp[:t + 1], lamb)[-1]
    return np.exp(out)


# ============================================================
# BACKTEST  (decide at month-end t with info at t, earn month t+1)
# ============================================================
def simulate(ret, dev, buy, sell, start):
    n = len(ret)
    pos = np.zeros(n)
    state = 0.0
    for i in range(n):
        if not np.isnan(dev[i]):
            if dev[i] < -buy:
                state = 1.0
            elif dev[i] > sell:
                state = 0.0
        pos[i] = state
    held = np.concatenate([[0.0], pos[:-1]])
    switch = np.abs(np.diff(np.concatenate([[0.0], held])))
    r = held * ret + (1 - held) * CASH_MONTHLY - FEE * switch
    r[:start] = 0.0
    curve = np.cumprod(1 + r)
    return r, curve, pos, int((np.diff(np.concatenate([[0.0], held])) > 0).sum())


def metrics(r, start):
    x = r[start:]
    curve = np.cumprod(1 + x)
    total = float(curve[-1] - 1)
    yrs = max(len(x) / 12, 1e-9)
    cagr = float(curve[-1] ** (1 / yrs) - 1)
    peak = np.maximum.accumulate(curve)
    dd = float((curve / peak - 1).min())
    calmar = cagr / max(abs(dd), 0.05)
    return {"total": total, "cagr": cagr, "dd": dd, "calmar": calmar}


def optimize(close):
    n = len(close)
    logp = np.log(close)
    ret = np.concatenate([[0.0], close[1:] / close[:-1] - 1])
    warm = min(max(18, n // 4), n - 6)
    trends = {lam: realtime_trend(logp, lam, warm) for lam in LAMBDAS}
    best, rows = None, []
    for lam, tr in trends.items():
        dev = close / tr - 1
        for b in BUY_GRID:
            for sl in SELL_GRID:
                r, curve, pos, trades = simulate(ret, dev, b, sl, warm)
                if trades < 1:
                    continue
                m = metrics(r, warm)
                rows.append((lam, float(b), float(sl), m, trades))
                if best is None or m["calmar"] > best[3]["calmar"]:
                    best = (lam, float(b), float(sl), m, trades)
    lam, b, sl, m, trades = best
    tr = trends[lam]
    dev = close / tr - 1
    r, curve, pos, _ = simulate(ret, dev, b, sl, warm)
    bh_r = ret.copy()
    bh_r[:warm] = 0.0
    bh_curve = np.cumprod(1 + bh_r)
    bh = metrics(bh_r, warm)
    # robustness: median Calmar of the 8 nearest parameter neighbours (same lambda)
    near = [x[3]["calmar"] for x in rows if x[0] == lam and abs(x[1] - b) <= 0.04 and abs(x[2] - sl) <= 0.04]
    robust = float(np.median(near)) if near else float("nan")
    return {"lam": lam, "buy": b, "sell": sl, "m": m, "trades": trades, "trend": tr, "dev": dev, "curve": curve,
            "pos": pos, "bh": bh, "bh_curve": bh_curve, "warm": warm, "robust": robust, "n_combos": len(rows),
            "ret": ret}


def analog(close, dev, warm):
    """Forward FWD-month return after months with a similar real-time deviation."""
    logp = np.log(close)
    cur = dev[-1]
    idx = np.arange(warm - 1, len(close) - FWD)
    fwd = logp[idx + FWD] - logp[idx]
    d = dev[idx]
    for tol in (0.05, 0.08, 0.12):
        mask = np.abs(d - cur) <= tol
        if mask.sum() >= 8:
            break
    f = fwd[mask]
    return {"n": int(mask.sum()), "mean": float(np.expm1(f.mean())) if len(f) else float("nan"),
            "p_up": float((f > 0).mean()) if len(f) else float("nan"),
            "all_mean": float(np.expm1(fwd.mean())), "all_p_up": float((fwd > 0).mean())}


# ============================================================
# CHART
# ============================================================
def make_chart(m, o, state_en, in_pos_now, an, path):
    close, tr, dev = m.values, o["trend"], o["dev"] * 100
    w = o["warm"] - 1
    up, lo = tr * (1 + o["sell"]), tr * (1 - o["buy"])
    fig = plt.figure(figsize=(11.5, 12.4))
    gs = GridSpec(4, 1, height_ratios=[0.95, 3.2, 1.6, 2.0], hspace=0.32)

    # ---- KPI strip ----
    kax = fig.add_subplot(gs[0])
    kax.axis("off")
    kax.set_xlim(0, 6)
    kax.set_ylim(0, 1)
    sc = {"Overvalued": C_DOWN, "Undervalued": C_UP}.get(state_en, "#9CA3AF")
    cards = [
        ("STATE", state_en.upper(), f"{dev[-1]:+.1f}% vs trend", sc),
        ("PRICE / TREND", f"{close[-1]:,.0f}", f"trend {tr[-1]:,.0f}", FG),
        ("BUY BELOW / SELL ABOVE", f"{tr[-1] * (1 - o['buy']):,.0f}", f"sell > {tr[-1] * (1 + o['sell']):,.0f}", FG),
        ("POSITION", "IN FUND" if in_pos_now else "OUT (cash)", f"{o['trades']} trades in test", C_UP if in_pos_now else "#9CA3AF"),
        ("STRATEGY vs BUY&HOLD", f"{o['m']['total'] * 100:+.0f}% / {o['bh']['total'] * 100:+.0f}%",
         f"max DD {o['m']['dd'] * 100:.0f}% / {o['bh']['dd'] * 100:.0f}%", C_TREND),
        (f"ANALOG {FWD}M AHEAD", f"{an['mean'] * 100:+.0f}%" if an["n"] >= 8 else "n/a",
         f"vs all {an['all_mean'] * 100:+.0f}%  (n={an['n']})", FG),
    ]
    for i, (t, v, sub, c) in enumerate(cards):
        kax.add_patch(matplotlib.patches.FancyBboxPatch((i + 0.04, 0.05), 0.92, 0.9, boxstyle="round,pad=0,rounding_size=0.06",
                                                        facecolor="#111B30", edgecolor=GRID, lw=1.2))
        kax.text(i + 0.5, 0.80, t, ha="center", va="center", fontsize=7.5, color="#9CA3AF")
        kax.text(i + 0.5, 0.50, v, ha="center", va="center", fontsize=13 if len(v) < 14 else 10.5,
                 fontweight="bold", color=c)
        kax.text(i + 0.5, 0.20, sub, ha="center", va="center", fontsize=7.5, color="#9CA3AF")

    ax = fig.add_subplot(gs[1])
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.fill_between(m.index[w:], lo[w:], up[w:], color=C_TREND, alpha=0.12, lw=0,
                    label=f"band: buy < -{o['buy'] * 100:.0f}% / sell > +{o['sell'] * 100:.0f}%")
    ax.plot(m.index[w:], tr[w:], color=C_TREND, lw=2.4, label=f"Real-time HP trend (λ={o['lam']:,})")
    ax.plot(m.index, close, color=C_PRICE, lw=1.8, label="Ayar monthly close")
    inpos = o["pos"] > 0
    ax.scatter(m.index[inpos], close[inpos], color=C_UP, s=14, zorder=4, label="Strategy: in fund")
    ax.scatter(m.index[-1], close[-1], s=170, facecolor="none", edgecolor="white", lw=2, zorder=6)
    ax.annotate(f"{close[-1]:,.0f}\n{state_en}  {dev[-1]:+.1f}%", (m.index[-1], close[-1]),
                xytext=(-95, -48), textcoords="offset points", fontsize=10, fontweight="bold",
                arrowprops=dict(arrowstyle="-", color="white", lw=0.8))
    ax.set_title("Ayar (Gold ETF)  |  Price vs real-time HP trend (log scale)", fontweight="bold", loc="left")
    ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")

    ax = fig.add_subplot(gs[2], sharex=ax)
    x = m.index[w:]
    d = dev[w:]
    ax.fill_between(x, d, 0, where=d >= 0, color=C_DOWN, alpha=0.25, lw=0)
    ax.fill_between(x, d, 0, where=d < 0, color=C_UP, alpha=0.25, lw=0)
    ax.plot(x, d, color=C_DEV, lw=1.8)
    ax.axhline(o["sell"] * 100, color=C_DOWN, ls="--", lw=1.2)
    ax.axhline(-o["buy"] * 100, color=C_UP, ls="--", lw=1.2)
    ax.axhline(0, color="white", lw=0.8)
    ax.set_ylabel("Deviation %")
    ax.set_title("Deviation from trend (real-time)", fontweight="bold", loc="left", fontsize=10)

    ax = fig.add_subplot(gs[3])
    ax.plot(m.index[w:], (o["curve"][w:] / o["curve"][w] - 1) * 100, color=C_TREND, lw=2.2,
            label=f"Strategy {o['m']['total'] * 100:+.0f}%")
    ax.plot(m.index[w:], (o["bh_curve"][w:] / o["bh_curve"][w] - 1) * 100, color=C_PRICE, lw=1.8,
            label=f"Buy & hold {o['bh']['total'] * 100:+.0f}%")
    ax.set_ylabel("Cumulative return %")
    ax.set_title(f"Out-of-sample equity (fee {FEE * 100:.1f}%/switch, cash {CASH_MONTHLY * 100:.0f}%/month)",
                 fontweight="bold", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=9, loc="upper left")

    fig.suptitle("SAINVEST_  |  Ayar – HP Filter Valuation", fontsize=15, fontweight="bold", y=0.96)
    fig.text(0.5, 0.075, f"Thresholds fitted in-sample on {len(m) - o['warm']} months (λ={o['lam']:,}, real-time trend, "
             f"fee {FEE * 100:.1f}%, cash {CASH_MONTHLY * 100:.0f}%/mo). Statistical analysis, not investment advice.",
             ha="center", fontsize=8, color="#9CA3AF")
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

    o = optimize(close)
    an = analog(close, o["dev"], o["warm"])
    dev_now = o["dev"][-1]
    tr_now = o["trend"][-1]
    if dev_now > o["sell"]:
        st = ("گران‌شده", "🔴", "Overvalued")
    elif dev_now < -o["buy"]:
        st = ("ارزان", "🟢", "Undervalued")
    else:
        st = ("منصفانه", "⚪", "Fair Value")
    in_pos = o["pos"][-1] > 0

    # reliability verdict: strategy must beat buy&hold on risk-adjusted terms AND be robust to nearby parameters
    ok_edge = o["m"]["calmar"] > o["bh"]["calmar"]
    ok_robust = o["robust"] > 0.5 * o["m"]["calmar"] if not math.isnan(o["robust"]) else False
    rel = "قابل‌اتکا" if (ok_edge and ok_robust and o["trades"] >= 3) else ("متوسط" if (ok_edge or ok_robust) else "ضعیف")

    make_chart(m, o, st[2], in_pos, an, "ayar_hp.png")
    print(f"best: lambda={o['lam']} buy=-{o['buy']:.0%} sell=+{o['sell']:.0%} trades={o['trades']} "
          f"calmar={o['m']['calmar']:.2f} bh_calmar={o['bh']['calmar']:.2f} robust={o['robust']:.2f}")

    rel_txt = {"ارزان": "قیمت زیر روند ساختاری؛ منطقه خرید",
               "گران‌شده": "قیمت بالای روند ساختاری؛ منطقه فروش",
               "منصفانه": "قیمت نزدیک روند؛ بدون سیگنال"}[st[0]]
    caption = (
        f"{st[1]} <b>عیار | ارزش‌سنجی HP</b> | {datetime.now(TEHRAN).strftime('%Y-%m-%d')}\n"
        f"<b>{st[0]}</b>: {abs(dev_now) * 100:.1f}٪ {'زیر' if dev_now < 0 else 'بالای'} روند ({tr_now:,.0f}) — {rel_txt}.\n"
        f"موقعیت استراتژی: {'در صندوق' if in_pos else 'خارج'} | "
        f"خرید زیر {tr_now * (1 - o['buy']):,.0f} | فروش بالای {tr_now * (1 + o['sell']):,.0f}"
    )
    tg_photo("ayar_hp.png", caption)
    print("Done.")


if __name__ == "__main__":
    main()
