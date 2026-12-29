#!/usr/bin/env python3
"""
SA Invest | XAU (gold ounce) agent
Logic taken from:
  [VB]   Bouchouev, "Virtual Barrels" (2024): ch.5.2 momentum, 5.4 value, 5.5 reaction
         function + vol targeting, 7.5 macro fair-value, 8.4 realized vol, 9.3 VRP
  [Chan] Chan, "Quantitative Trading" (2nd ed.): ch.6 Kelly / half-Kelly, ch.7 OU
         half-life, ADF stationarity, ch.3 Sharpe / max drawdown / look-ahead rules

Output: Telegram images only (no caption), SA Invest logo + name on every image.
Usage:  python xau_vb_chan_agent.py              # fetch data, build images, send to Telegram
        python xau_vb_chan_agent.py --no-send    # only save PNGs to ./out
        python xau_vb_chan_agent.py --synthetic  # offline test with simulated data
"""
import os
import sys
import argparse
import time
import tempfile
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import requests
from statsmodels.tsa.stattools import adfuller

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Parameters. Values marked [book] come from the books; [impl] are implementation
# choices the books leave open (kept simple on purpose: VB warns against fitting).
# ----------------------------------------------------------------------------
CFG = dict(
    gold="XAUUSD",                                 # spot gold via Stooq (Yahoo dropped XAUUSD=X)
    gold_fallback="GC=F",                          # used only if spot history is too short
    factors={"USD": "DX-Y.NYB", "Miners": "GDX", "Infl": "TIP"},  # VB 7.5 analog: FX, producers' equity, inflation
    gvz="^GVZ",                                    # CBOE gold implied vol index
    start="2008-01-01",
    n_mom=20,          # [book] benchmark 20-day momentum (VB 5.2)
    n_val=250,         # [impl] slower horizon for value (VB 5.4: value works on slower frequency)
    eps_val=1.0,       # [impl] value threshold epsilon in z-units (VB eq. 5.4)
    fv_lookback=750,   # [impl] long rolling window (VB 7.5: long lookback for cointegration idea)
    fv_eps=1.0,        # [impl] epsilon = 1 std of in-window residual (VB 7.5)
    lam=0.94,          # [impl] EWMA decay for realized vol (VB 8.4 recommends exponential weights)
    tgt_vol=0.10,      # [impl] annual vol target (VB 5.5 vol targeting)
    max_lev=2.0,       # [impl] hard cap on leverage
    kelly_win=756,     # [impl] trailing window for Kelly estimate (Chan ch.6)
    kelly_frac=0.5,    # [book] half-Kelly (Chan ch.6)
    cost_bps=5.0,      # [book] Chan ex.3.7: 5 bp per trade (conservative for gold)
    oos_frac=0.3,      # [book] Chan ch.3: keep the most recent part for out-of-sample
    la_days=60,        # [book] Chan ch.3: truncate N days for the look-ahead test
    ann=252,
)

NAVY, PANEL, GOLD, GRID = "#0B1F3A", "#102A4C", "#D4AF37", "#27456E"
TXT, GREEN, RED, BLUE, GREY = "#E8EEF7", "#3DDC97", "#FF5C5C", "#5DA9FF", "#8FA3BF"


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def yf_close(ticker, tries=4):
    """One ticker at a time (no threads): avoids yfinance SQLite 'database is locked'."""
    import yfinance as yf
    for i in range(tries):
        try:
            r = yf.download(ticker, start=CFG["start"], auto_adjust=True, progress=False, threads=False)["Close"]
            c = (r.iloc[:, 0] if isinstance(r, pd.DataFrame) else r).dropna()
            if len(c) >= CFG["fv_lookback"]:
                c.index = pd.to_datetime(c.index).tz_localize(None)
                return c
            print(f"{ticker}: only {len(c)} rows (attempt {i + 1}/{tries})")
        except Exception as e:
            print(f"{ticker}: {e} (attempt {i + 1}/{tries})")
        time.sleep(5 * (i + 1))
    raise RuntimeError(f"Download failed for {ticker} after {tries} attempts")


def load_data(synthetic=False):
    if synthetic:
        rng = np.random.default_rng(7)
        n = 4000
        idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
        usd = 90 * np.exp(np.cumsum(rng.normal(0, .004, n)))
        tip = 100 * np.exp(np.cumsum(rng.normal(0.0001, .003, n)))
        trend = np.cumsum(rng.normal(0.0002, .010, n))
        gold = 1200 * np.exp(trend - 0.3 * np.log(usd / 90) + 0.4 * np.log(tip / 100))
        gdx = 30 * np.exp(1.5 * (trend - trend[0]) + np.cumsum(rng.normal(0, .01, n)))
        r = np.log(pd.Series(gold)).diff().abs().ewm(alpha=.06).mean() * np.sqrt(252) * 1.25
        gvz = (r.bfill() * 100).values
        return pd.DataFrame({"gold": gold, "USD": usd, "Miners": gdx, "Infl": tip, "gvz": gvz}, index=idx)
    import io
    import yfinance as yf
    yf.set_tz_cache_location(tempfile.mkdtemp())   # fresh cache for each run
    raw = pd.DataFrame({t: yf_close(t) for t in [CFG["gvz"]] + list(CFG["factors"].values())}).sort_index()

    g, src = None, None
    try:   # spot gold from Stooq (no futures-roll jumps; VB 5.2 roll warning)
        r = requests.get("https://stooq.com/q/d/l/?s=xauusd&i=d", timeout=30)
        d = pd.read_csv(io.StringIO(r.text), parse_dates=["Date"], index_col="Date")
        c = d["Close"].dropna()
        c = c[c.index >= CFG["start"]]
        if len(c) > 1500 and c.index[-1] >= pd.Timestamp.today() - pd.Timedelta(days=7):
            g, src = c, "Stooq XAUUSD spot"
    except Exception:
        pass
    if g is None:
        g = yf_close(CFG["gold_fallback"])
        src = "Yahoo GC=F (continuous futures, small roll jumps possible)"
    print("gold source:", src)
    g.index = pd.to_datetime(g.index).tz_localize(None)
    df = pd.DataFrame({"gold": g.reindex(raw.index.union(g.index)), "gvz": raw[CFG["gvz"]],
                       **{k: raw[v] for k, v in CFG["factors"].items()}})
    df = df.dropna(subset=["gold"]).ffill().dropna()
    if len(df) < CFG["fv_lookback"] + CFG["kelly_win"]:
        raise RuntimeError(f"Not enough aligned data: {len(df)} rows")
    return df


# ----------------------------------------------------------------------------
# [VB 5.2] momentum: M_t(n) = P_t - MA_t(n); signal = sign(M), sign(0)=+1
# [VB 5.4] value:    -1 if M>eps, +1 if M<-eps, 0 otherwise (eq. 5.4)
# [VB 5.5] z-score = M / std; reaction function R(x) = x*exp(0.5*(1-x^2))
# ----------------------------------------------------------------------------
def m_scale(sig_dP, n):
    """Std of M_t(n). M_t(n)=sum_{i=1}^{n-1} (n-i)/n * dP  =>  var = sigma^2 * sum w^2."""
    w = (n - np.arange(1, n)) / n
    return sig_dP * np.sqrt((w ** 2).sum())


def reaction(x):
    return x * np.exp(0.5 * (1.0 - x ** 2))


def signals(df, n_mom=None):
    n_mom = n_mom or CFG["n_mom"]
    P = df["gold"]
    dP = P.diff()
    sig_dP = np.sqrt((dP ** 2).ewm(alpha=1 - CFG["lam"], adjust=False).mean())

    M = P - P.rolling(n_mom).mean()
    pi_mom = pd.Series(np.where(M >= 0, 1.0, -1.0), index=P.index).where(M.notna())
    z_mom = M / m_scale(sig_dP, n_mom)

    Mv = P - P.rolling(CFG["n_val"]).mean()
    z_val = Mv / m_scale(sig_dP, CFG["n_val"])
    pi_val = pd.Series(0.0, index=P.index)
    pi_val[z_val > CFG["eps_val"]] = -1.0
    pi_val[z_val < -CFG["eps_val"]] = 1.0
    pi_val = pi_val.where(Mv.notna())

    lr = np.log(P).diff()
    rv_ewma = np.sqrt((lr ** 2).ewm(alpha=1 - CFG["lam"], adjust=False).mean() * CFG["ann"])
    scale = (CFG["tgt_vol"] / rv_ewma).clip(upper=CFG["max_lev"])     # vol targeting
    rf = reaction(z_mom).clip(-1, 1)
    return dict(P=P, lr=lr, M=M, z_mom=z_mom, pi_mom=pi_mom, z_val=z_val, pi_val=pi_val,
                rf=rf, scale=scale, rv_ewma=rv_ewma)


# ----------------------------------------------------------------------------
# [VB 7.5] macro fair value: P_t = b0 + sum b_i x_i,t (price levels, rolling OLS)
# signal: -1 if P-Phat > eps, +1 if P-Phat < -eps, else 0
# [Chan 7] half-life from OU regression dz = theta*(z_{t-1}-mean) + e; HL = -ln2/theta
# ----------------------------------------------------------------------------
def fair_value(df):
    names = list(CFG["factors"].keys())
    X = np.column_stack([np.ones(len(df))] + [df[c].values for c in names])
    y = df["gold"].values
    W = CFG["fv_lookback"]
    fv = np.full(len(df), np.nan)
    eps = np.full(len(df), np.nan)
    for t in range(W - 1, len(df)):
        Xi, yi = X[t - W + 1:t + 1], y[t - W + 1:t + 1]
        b, *_ = np.linalg.lstsq(Xi, yi, rcond=None)
        res = yi - Xi @ b
        fv[t] = X[t] @ b
        eps[t] = CFG["fv_eps"] * res.std(ddof=len(b))
    fv = pd.Series(fv, index=df.index)
    eps = pd.Series(eps, index=df.index)
    dev = df["gold"] - fv
    pi = pd.Series(0.0, index=df.index)
    pi[dev > eps] = -1.0
    pi[dev < -eps] = 1.0
    pi = pi.where(fv.notna())
    return fv, eps, dev, pi


def half_life(resid):
    z = resid.dropna().values
    prev, dz = z[:-1], np.diff(z)
    x = prev - prev.mean()
    theta = (x @ dz) / (x @ x)
    hl = -np.log(2) / theta if theta < 0 else np.inf
    return hl, theta


# ----------------------------------------------------------------------------
# [VB 8.4, 9.3] realized vol (EWMA + 1m/6m/12m "ghost" view) vs implied (GVZ);
# VRP proxy: selling variance at implied, paying realized (no option chain needed).
# ----------------------------------------------------------------------------
def vrp_block(df, S):
    lr = S["lr"]
    gvz = df["gvz"] / 100.0
    rv = {k: lr.rolling(w).std() * np.sqrt(CFG["ann"]) for k, w in [("1M", 21), ("6M", 126), ("12M", 252)]}
    spread = gvz - S["rv_ewma"]
    prem = (gvz.shift(1) ** 2) / CFG["ann"]
    pnl = prem - lr ** 2
    retained = pnl.rolling(252).sum() / prem.rolling(252).sum()    # "premium retained ratio"
    pct = spread.rank(pct=True)
    return dict(gvz=gvz, rv=rv, spread=spread, retained=retained, pct=pct)


# ----------------------------------------------------------------------------
# Backtest rules [VB 5.2 / Chan ch.3]: P&L(t) = position(t-1) * return(t)  (no look-ahead)
# ----------------------------------------------------------------------------
def run_bt(pos, lr):
    pos = pos.fillna(0.0)
    cost = pos.diff().abs().fillna(0.0) * CFG["cost_bps"] / 1e4
    r = pos.shift(1).fillna(0.0) * lr.fillna(0.0) - cost
    return r


def sharpe_of(r):
    r = r.dropna()
    sd = r.std()
    return r.mean() / sd * np.sqrt(CFG["ann"]) if sd > 0 else np.nan


def stats(r):
    """Chan ch.3: Sharpe (no risk-free subtraction: futures/spot margin strategy), max drawdown,
    max drawdown duration, MAR = CAGR / |maxDD|; plus in-sample / out-of-sample split."""
    r = r.dropna()
    if (r != 0).any():
        r = r[r.index >= r.index[(r != 0).argmax()]]
    mu, sd = r.mean() * CFG["ann"], r.std() * np.sqrt(CFG["ann"])
    eq = np.exp(r.cumsum())
    dd = eq / eq.cummax() - 1
    under = (dd < 0).astype(int)
    grp = (under != under.shift()).cumsum()
    dur = under.groupby(grp).sum().max() if under.any() else 0
    cagr = eq.iloc[-1] ** (CFG["ann"] / len(r)) - 1
    k = int(len(r) * (1 - CFG["oos_frac"]))
    return dict(ret=mu, vol=sd, sharpe=mu / sd if sd > 0 else np.nan, cagr=cagr,
                maxdd=dd.min(), dd_days=int(dur), mar=cagr / abs(dd.min()) if dd.min() < 0 else np.nan,
                sh_is=sharpe_of(r.iloc[:k]), sh_oos=sharpe_of(r.iloc[k:]), n=len(r), eq=eq)


def confidence(sh, n):
    """Chan ch.3 minimum-backtest-length rules of thumb (Bailey et al.), only the three quoted cases."""
    if sh >= 1.5 and n >= 2739:
        return "true SR >= 1 (95%)"
    if (sh >= 2 and n >= 174) or (sh >= 1 and n >= 681):
        return "true SR > 0 (95%)"
    return "not confirmed"


def kelly(unit_r, win):
    """Chan ch.6: f = m / s^2 (single strategy), g = r + S^2/2 at optimum."""
    m = unit_r.rolling(win).mean()
    v = unit_r.rolling(win).var()
    return m / v


# ----------------------------------------------------------------------------
# Full pipeline
# ----------------------------------------------------------------------------
def core(df):
    S = signals(df)
    fv, eps, dev, pi_fv = fair_value(df)
    # Chan ch.6: Kelly from the strategy's own unit-size trailing returns (lagged one day)
    unit_mom = S["rf"].shift(1) * S["lr"]
    f_trail = kelly(unit_mom, CFG["kelly_win"]).shift(1)
    kcap = (CFG["kelly_frac"] * f_trail).clip(lower=0.0)
    scale_eff = np.minimum(S["scale"], kcap).where(kcap.notna(), S["scale"])
    return dict(S=S, fv=fv, eps=eps, dev=dev, pi_fv=pi_fv, kcap=kcap, unit_mom=unit_mom,
                pos_mom=S["rf"] * scale_eff,
                pos_fv=pi_fv * S["scale"].clip(upper=CFG["max_lev"]),
                pos_val=S["pi_val"] * S["scale"].clip(upper=CFG["max_lev"]))


def lookahead_test(df, C):
    """Chan ch.3: positions from full data vs data truncated by N days must be identical."""
    N = CFG["la_days"]
    C2 = core(df.iloc[:-N])
    ok = True
    for k in ("pos_mom", "pos_fv", "pos_val"):
        a, b = C[k].loc[C2[k].index], C2[k]
        ok &= bool(np.allclose(a.values, b.values, equal_nan=True, atol=1e-9))
    return ok


def sensitivity(df):
    """Chan ch.3 / VB 5.2: stability of the momentum signal to its lookback (unit-size R(z), no costs)."""
    out = {}
    for n in (10, 20, 40, 60, 120):
        S = signals(df, n)
        out[n] = sharpe_of(S["rf"].shift(1) * S["lr"])
    return out


def analyze(df):
    C = core(df)
    S = C["S"]
    hl, theta = half_life(C["dev"].iloc[-CFG["fv_lookback"]:])
    adf_p = adfuller(C["dev"].dropna().iloc[-CFG["fv_lookback"]:], autolag="AIC")[1]
    V = vrp_block(df, S)
    um = C["unit_mom"].dropna()
    f_full = kelly(um, len(um)).iloc[-1] if len(um) > 300 else np.nan

    res = {"Momentum + R(z) + sizing": run_bt(C["pos_mom"], S["lr"]),
           "Macro fair value": run_bt(C["pos_fv"], S["lr"]),
           "Value (threshold)": run_bt(C["pos_val"], S["lr"]),
           "Buy & hold": S["lr"].fillna(0.0)}
    st = {k: stats(v) for k, v in res.items()}
    for k in st:
        st[k]["conf"] = confidence(st[k]["sharpe"], st[k]["n"])
    return dict(S=S, fv=C["fv"], eps=C["eps"], dev=C["dev"], pi_fv=C["pi_fv"], hl=hl, theta=theta,
                adf_p=adf_p, V=V, pos_mom=C["pos_mom"], kcap=C["kcap"], f_full=f_full, f_trail=None,
                st=st, la_ok=lookahead_test(df, C), sens=sensitivity(df))


# ----------------------------------------------------------------------------
# Rendering (every image carries the SA Invest logo + name)
# ----------------------------------------------------------------------------
def brand(fig, title):
    fig.patch.set_facecolor(NAVY)
    logo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")
    if os.path.exists(logo):
        ax = fig.add_axes([0.012, 0.915, 0.07, 0.07])
        ax.imshow(mpimg.imread(logo)); ax.axis("off")
        x0 = 0.09
    else:
        w = fig.get_figwidth()
        fig.text(0.5 / w, 0.945, "SA", color=NAVY, fontsize=17, fontweight="bold", ha="center", va="center",
                 bbox=dict(boxstyle="round,pad=0.35", fc=GOLD, ec=GOLD))
        x0 = 1.0 / w
    fig.text(x0, 0.955, "SA Invest", color=GOLD, fontsize=18, fontweight="bold", va="center")
    fig.text(x0, 0.925, "Investment Research", color=GREY, fontsize=9, va="center")
    fig.text(0.5, 0.94, title, color=TXT, fontsize=16, fontweight="bold", ha="center", va="center")
    fig.text(0.985, 0.955, pd.Timestamp.today().strftime("%d %b %Y"), color=GREY, fontsize=10, ha="right")


def style(ax, title):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color=TXT, fontsize=11, loc="left", pad=8)
    ax.tick_params(colors=GREY, labelsize=8)
    for s in ax.spines.values():
        s.set_color(GRID)
    ax.grid(color=GRID, alpha=.5, lw=.5)


def legend(ax):
    lg = ax.legend(fontsize=7.5, facecolor=PANEL, edgecolor=GRID, labelcolor=TXT, loc="upper left")
    return lg


def dashboard(df, A, out):
    S, V = A["S"], A["V"]
    N = 750
    sl = slice(-N, None)
    fig = plt.figure(figsize=(16, 10))
    brand(fig, "XAU  |  Quant Signal Dashboard")
    gs = fig.add_gridspec(2, 2, left=.05, right=.975, top=.88, bottom=.07, hspace=.28, wspace=.12)

    ax = fig.add_subplot(gs[0, 0]); style(ax, "Price, fair value band [VB 7.5], 20d MA [VB 5.2]")
    P = df["gold"].iloc[sl]
    ax.plot(P.index, P, color=GOLD, lw=1.6, label="XAU")
    ax.plot(P.index, df["gold"].rolling(CFG["n_mom"]).mean().iloc[sl], color=BLUE, lw=1, label="MA20")
    ax.plot(A["fv"].iloc[sl].index, A["fv"].iloc[sl], color=TXT, lw=1, ls="--", label="Macro fair value")
    ax.fill_between(A["fv"].iloc[sl].index, (A["fv"] - A["eps"]).iloc[sl], (A["fv"] + A["eps"]).iloc[sl],
                    color=BLUE, alpha=.18, label="± epsilon")
    legend(ax)

    ax = fig.add_subplot(gs[0, 1]); style(ax, "Momentum z-score and target position (reaction function)")
    z = S["z_mom"].iloc[sl]
    ax.plot(z.index, z, color=BLUE, lw=1, label="z (momentum)")
    pm = A["pos_mom"].iloc[sl]
    ax.fill_between(pm.index, 0, pm, where=pm >= 0, color=GREEN, alpha=.5, label="position (long)")
    ax.fill_between(pm.index, 0, pm, where=pm < 0, color=RED, alpha=.5, label="position (short)")
    ax.axhline(0, color=GREY, lw=.6); legend(ax)
    ins = ax.inset_axes([0.70, 0.06, 0.27, 0.34]); ins.set_facecolor(NAVY); ins.patch.set_alpha(.9)
    xs = np.linspace(-3.5, 3.5, 200); ins.plot(xs, reaction(xs), color=GOLD, lw=1.3)
    ins.axhline(0, color=GREY, lw=.5); ins.set_title("R(x)=x·e^{0.5(1-x²)}", color=TXT, fontsize=7)
    ins.tick_params(colors=GREY, labelsize=6)
    for s in ins.spines.values(): s.set_color(GRID)

    ax = fig.add_subplot(gs[1, 0]); style(ax, "Implied (GVZ) vs realized vol [VB 8.4, 9.3]")
    gv = V["gvz"].iloc[sl] * 100
    ax.plot(gv.index, gv, color=GOLD, lw=1.4, label="GVZ (implied)")
    ax.plot(gv.index, S["rv_ewma"].iloc[sl] * 100, color=BLUE, lw=1.1, label="Realized EWMA")
    for k, c in [("1M", GREEN), ("12M", RED)]:
        ax.plot(gv.index, V["rv"][k].iloc[sl] * 100, color=c, lw=.8, alpha=.8, label=f"RV {k}")
    ax.set_ylabel("vol %", color=GREY, fontsize=8); legend(ax)

    ax = fig.add_subplot(gs[1, 1]); style(ax, "Backtest equity  (P&L = position[t-1] x return[t])")
    cols = {"Momentum + R(z) + sizing": GOLD, "Macro fair value": BLUE, "Value (threshold)": GREEN, "Buy & hold": GREY}
    for k, c in cols.items():
        e = A["st"][k]["eq"].iloc[sl]; e = e / e.iloc[0]
        ax.plot(e.index, e, color=c, lw=1.4 if k != "Buy & hold" else 1, label=k)
    legend(ax)
    fig.savefig(out, dpi=130, facecolor=NAVY); plt.close(fig)


def summary_card(df, A, out):
    S, V = A["S"], A["V"]
    last = df.index[-1]
    P = df["gold"].iloc[-1]
    zm, zv = S["z_mom"].iloc[-1], S["z_val"].iloc[-1]
    dev, eps = A["dev"].iloc[-1], A["eps"].iloc[-1]
    arrow = lambda v: "LONG" if v > 0 else ("SHORT" if v < 0 else "FLAT")
    pos = A["pos_mom"].iloc[-1]
    hl = A["hl"]
    rows = [
        ("Price (USD/oz)", f"{P:,.1f}", ""),
        ("Momentum M(20) z-score", f"{zm:+.2f}", arrow(S["pi_mom"].iloc[-1])),
        ("Reaction function R(z)", f"{reaction(zm):+.2f}", "size factor"),
        ("Vol-target scale (10%)", f"{S['scale'].iloc[-1]:.2f}x", f"RV {S['rv_ewma'].iloc[-1]*100:.1f}%"),
        ("Half-Kelly cap", f"{A['kcap'].iloc[-1]:.2f}x" if pd.notna(A['kcap'].iloc[-1]) else "n/a",
         f"full f* {A['f_full']:.1f}" if pd.notna(A["f_full"]) else ""),
        ("TARGET POSITION", f"{pos:+.2f}x", arrow(pos)),
        ("Value z (250d, eps=1)", f"{zv:+.2f}", arrow(S["pi_val"].iloc[-1]) if S["pi_val"].iloc[-1] != 0 else "inside band"),
        ("Macro fair value", f"{A['fv'].iloc[-1]:,.1f}", f"dev {dev:+.0f} / eps {eps:.0f}"),
        ("Fair-value signal", arrow(A["pi_fv"].iloc[-1]), "cheap" if dev < -eps else ("rich" if dev > eps else "inside band")),
        ("Residual half-life", f"{hl:.0f} d" if np.isfinite(hl) else "no reversion", f"ADF p={A['adf_p']:.2f}"),
        ("GVZ − realized (VRP)", f"{V['spread'].iloc[-1]*100:+.1f} pts", f"pctile {V['pct'].iloc[-1]*100:.0f}%"),
        ("VRP retained (252d)", f"{V['retained'].iloc[-1]*100:.0f}%", "variance-sale proxy"),
    ]
    fig = plt.figure(figsize=(10, 14))
    brand(fig, f"XAU  |  Signal Summary  ({last:%d %b %Y})")
    ax = fig.add_axes([.05, .575, .90, .31]); ax.set_facecolor(PANEL); ax.axis("off")
    ax.set_xlim(0, 1); ax.set_ylim(0, len(rows))
    for i, (a, b, c) in enumerate(rows):
        y = len(rows) - i - .5
        hi = a == "TARGET POSITION"
        if hi:
            ax.add_patch(plt.Rectangle((0, y - .5), 1, 1, color=GRID, alpha=.7))
        col = GOLD if hi else TXT
        ax.text(.02, y, a, color=col, fontsize=12, va="center", fontweight="bold" if hi else None)
        vc = GREEN if "+" in b and hi else (RED if b.startswith("-") and hi else col)
        ax.text(.52, y, b, color=vc, fontsize=12, va="center", fontweight="bold")
        ax.text(.98, y, c, color=GREY, fontsize=10, va="center", ha="right")

    # performance table (Chan ch.3: Sharpe, max drawdown + duration, MAR; in/out-of-sample)
    ax2 = fig.add_axes([.05, .31, .90, .23]); ax2.set_facecolor(PANEL); ax2.axis("off")
    hdr = ["Strategy", "Sharpe", "CAGR", "Max DD", "MAR", "DD days", "IS | OOS"]
    xs = [.02, .40, .50, .60, .70, .80, .93]
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 6)
    for x, h in zip(xs, hdr):
        ax2.text(x, 5.4, h, color=GOLD, fontsize=10.5, fontweight="bold", ha="left" if x < .1 else "center")
    for i, (k, s_) in enumerate(A["st"].items()):
        y = 4.3 - i * 1.0
        vals = [k, f"{s_['sharpe']:.2f}", f"{s_['cagr']*100:+.1f}%", f"{s_['maxdd']*100:.1f}%",
                f"{s_['mar']:.2f}", f"{s_['dd_days']}", f"{s_['sh_is']:.2f} | {s_['sh_oos']:.2f}"]
        for x, v in zip(xs, vals):
            ax2.text(x, y, v, color=TXT, fontsize=10.5, ha="left" if x < .1 else "center")

    # integrity + statistical confidence + parameter sensitivity
    ax3 = fig.add_axes([.05, .06, .42, .20]); style(ax3, "Momentum lookback sensitivity (Sharpe)")
    ks = list(A["sens"].keys()); vs = list(A["sens"].values())
    ax3.bar([str(k) for k in ks], vs, color=[GOLD if k == CFG["n_mom"] else BLUE for k in ks])
    ax3.axhline(0, color=GREY, lw=.6)
    ax4 = fig.add_axes([.53, .06, .42, .20]); ax4.set_facecolor(PANEL); ax4.axis("off")
    ax4.set_xlim(0, 1); ax4.set_ylim(0, 6)
    ax4.text(.03, 5.3, "Backtest integrity [Chan ch.3]", color=GOLD, fontsize=10.5, fontweight="bold")
    ok = A["la_ok"]
    ax4.text(.03, 4.4, f"Look-ahead test ({CFG['la_days']}d truncation)", color=TXT, fontsize=9.5)
    ax4.text(.97, 4.4, "PASS" if ok else "FAIL", color=GREEN if ok else RED, fontsize=10, ha="right", fontweight="bold")
    ax4.text(.03, 3.5, "Sample confidence (95%):", color=TXT, fontsize=9.5)
    for i, (k, s_) in enumerate(list(A["st"].items())[:3]):
        ax4.text(.03, 2.7 - i * .8, k.split(" +")[0], color=GREY, fontsize=9)
        ax4.text(.97, 2.7 - i * .8, s_["conf"], color=GREEN if s_["conf"] != "not confirmed" else RED,
                 fontsize=9, ha="right")
    fig.text(.05, .025, f"P&L = position(t-1) x return(t); cost {CFG['cost_bps']:.0f} bp per unit traded; "
             f"OOS = last {int(CFG['oos_frac']*100)}%. Past results are not a forecast.", color=GREY, fontsize=8)
    fig.savefig(out, dpi=130, facecolor=NAVY); plt.close(fig)


def send_telegram(paths):
    tok = os.getenv("BOT_TOKEN") or os.getenv("TELEGRAM_BOT_TOKEN")
    chat = os.getenv("CHAT_ID") or os.getenv("TELEGRAM_CHAT_ID")
    if not tok or not chat:
        print("Telegram secrets missing; images saved only."); return
    for p in paths:  # images only, no caption
        with open(p, "rb") as f:
            r = requests.post(f"https://api.telegram.org/bot{tok}/sendPhoto", data={"chat_id": chat},
                              files={"photo": f}, timeout=60)
        print(p, r.status_code)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-send", action="store_true")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    os.makedirs("out", exist_ok=True)
    df = load_data(a.synthetic)
    A = analyze(df)
    p1, p2 = "out/xau_vb_chan_summary.png", "out/xau_vb_chan_dashboard.png"
    summary_card(df, A, p1)
    dashboard(df, A, p2)
    if not a.no_send and not a.synthetic:
        send_telegram([p1, p2])
    print("done")


if __name__ == "__main__":
    sys.exit(main())
