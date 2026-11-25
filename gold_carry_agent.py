"""
Gold Ounce - Cost of Carry model (SAINVEST_)

Layer 1  Term structure : implied lease rate from COMEX calendar spreads (+ spot-based carry curve)
Layer 2  Fair value     : theoretical forward F* = S*exp((r+u)T), deviation z-score, roll yield
Layer 3  Signal         : regimes, Newey-West regressions of forward returns, walk-forward backtest

Output: one dashboard image + short Persian caption to Telegram.
Env: BOT_TOKEN, CHAT_ID
"""
import io
import os
import warnings
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.collections import LineCollection
from matplotlib.patches import Rectangle

warnings.filterwarnings("ignore")

TEHRAN = ZoneInfo("Asia/Tehran")
IMAGE_PATH = "gold_carry_dashboard.png"

HISTORY_YEARS = 3
STORAGE_COST = 0.0015          # u : storage + insurance, annual
MIN_DAYS_TO_EXPIRY = 45        # ignore contracts too close to expiry (delivery noise)
Z_WINDOW = 252
Z_MIN = 120
HORIZONS = [21, 63]
MIN_TRAIN = 252
REBAL_EVERY = 5
MONTH_CODES = {2: "G", 4: "J", 6: "M", 8: "Q", 10: "V", 12: "Z"}

REGIMES = ["Abundant", "Normal", "Tight", "Stress"]
REGIME_FA = {"Abundant": "فراوان", "Normal": "عادی", "Tight": "تنگ", "Stress": "تنش"}
REGIME_COLOR = {"Abundant": "#38BDF8", "Normal": "#94A3B8", "Tight": "#FBBF24", "Stress": "#F87171"}

BG = "#0A0E17"
PANEL = "#0F1626"
GRID = "#1E293B"
TXT = "#F1F5F9"
MUTED = "#94A3B8"
GOLD = "#F59E0B"


# ------------------------------------------------------------
# DATA
# ------------------------------------------------------------

def _close(df):
    if df is None or len(df) == 0:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    s = pd.to_numeric(df["Close"], errors="coerce").dropna()
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s if len(s) else None


def yf_close(ticker, start):
    import yfinance as yf
    try:
        return _close(yf.download(ticker, start=start, progress=False, auto_adjust=False))
    except Exception as e:
        print(f"{ticker} failed: {e}")
        return None


def fetch_spot(start):
    for tk in ["XAUUSD=X", "GC=F"]:
        s = yf_close(tk, start)
        if s is not None and len(s) > 200:
            print(f"Spot: {tk} ({len(s)} rows)")
            return s
    raise RuntimeError("spot gold unavailable")


def expiry_of(year, month):
    """COMEX gold: last trading day = third last business day of delivery month."""
    me = pd.Timestamp(year, month, 1) + pd.offsets.BMonthEnd(0)
    return (me - pd.offsets.BDay(2)).normalize()


def fetch_contracts(start):
    today = pd.Timestamp.today().normalize()
    first = pd.Timestamp(start) - pd.Timedelta(days=45)
    last = today + pd.Timedelta(days=540)
    out = {}
    for y in range(first.year, last.year + 1):
        for m, code in MONTH_CODES.items():
            exp = expiry_of(y, m)
            if exp < first or exp > last:
                continue
            tk = f"GC{code}{str(y)[2:]}.CMX"
            s = yf_close(tk, start)
            if s is not None and len(s) > 20:
                s = s[s.index <= exp]
                out[tk] = {"px": s, "exp": exp}
    print(f"Contracts with data: {len(out)} -> {list(out)}")
    if len(out) < 2:
        raise RuntimeError("not enough futures contracts")
    return out


def fred(series_id):
    try:
        r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                         params={"id": series_id}, timeout=30)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        df.columns = ["date", "v"]
        df["date"] = pd.to_datetime(df["date"])
        s = pd.to_numeric(df["v"], errors="coerce").set_index("date")["v"].dropna()
        return s
    except Exception as e:
        print(f"FRED {series_id} failed: {e}")
        return None


def fetch_rates(index):
    tenors = [0.25, 0.5, 1.0, 2.0]
    ids = ["DGS3MO", "DGS6MO", "DGS1", "DGS2"]
    cols = {}
    for t, i in zip(tenors, ids):
        s = fred(i)
        if s is not None:
            cols[t] = s / 100.0
    if len(cols) < 2:
        irx = yf_close("^IRX", "2018-01-01")
        if irx is None:
            raise RuntimeError("no risk-free rate source")
        cols = {0.25: irx / 100.0}
    curve = pd.DataFrame(cols).sort_index()
    curve = curve.reindex(curve.index.union(index)).ffill().reindex(index).ffill().bfill()
    real = fred("DFII10")
    real = None if real is None else real.reindex(real.index.union(index)).ffill().reindex(index)
    return curve, real


def r_of(curve, date, T):
    row = curve.loc[date]
    xs = np.array(row.index, dtype=float)
    return float(np.interp(T, xs, row.values.astype(float)))


# ------------------------------------------------------------
# LAYERS 1-2 : TERM STRUCTURE, IMPLIED LEASE, FAIR VALUE
# ------------------------------------------------------------

def build_panel(contracts, spot, curve):
    """For every date: front (>=45d) and second contract -> calendar-spread implied lease rate."""
    items = sorted(contracts.items(), key=lambda kv: kv[1]["exp"])
    dates = sorted(set().union(*[set(v["px"].index) for _, v in items]))
    rows = []
    for d in dates:
        avail = []
        for tk, v in items:
            if d in v["px"].index and (v["exp"] - d).days >= MIN_DAYS_TO_EXPIRY:
                avail.append((tk, v["exp"], float(v["px"][d])))
        if len(avail) < 2 or d not in curve.index:
            continue
        (t1, e1, f1), (t2, e2, f2) = avail[0], avail[1]
        T1, T2 = (e1 - d).days / 365.0, (e2 - d).days / 365.0
        if T2 - T1 < 0.1:
            continue
        cal = np.log(f2 / f1) / (T2 - T1)                     # annualised calendar carry
        rf = r_of(curve, d, (T1 + T2) / 2)
        y_cal = rf + STORAGE_COST - cal                        # implied lease rate
        rec = {"date": d, "F1": f1, "F2": f2, "T1": T1, "T2": T2, "cal": cal, "r": rf,
               "y_cal": y_cal, "front": t1, "second": t2}
        if d in spot.index:
            S = float(spot[d])
            rec["S"] = S
            rec["carry1"] = np.log(f1 / S) / T1
            rec["y_spot"] = r_of(curve, d, T1) + STORAGE_COST - rec["carry1"]
        rows.append(rec)
    df = pd.DataFrame(rows).set_index("date")
    if df.empty:
        raise RuntimeError("could not build carry panel")
    df["S"] = spot.reindex(df.index).ffill()
    return df


def regime_of(z):
    if not np.isfinite(z):
        return None
    if z < -1:
        return "Abundant"
    if z < 1:
        return "Normal"
    if z < 2:
        return "Tight"
    return "Stress"


def add_features(df, real):
    y = df["y_cal"].rolling(3, min_periods=1).mean()          # light smoothing of settlement noise
    df["y"] = y
    mu = y.rolling(Z_WINDOW, min_periods=Z_MIN).mean()
    sd = y.rolling(Z_WINDOW, min_periods=Z_MIN).std()
    df["zy"] = (y - mu) / sd
    df["dyz"] = (y - y.shift(20)) / sd
    df["mom63"] = np.log(df["S"]).diff(63)
    if real is not None:
        df["dreal"] = real.reindex(df.index).ffill().diff(20)
    else:
        df["dreal"] = np.nan
    df["regime"] = [regime_of(z) for z in df["zy"]]
    # fair-value deviation of the second contract vs the front (cost-of-carry parity)
    df["fv_dev"] = np.log(df["F2"] / df["F1"]) - (df["r"] + STORAGE_COST) * (df["T2"] - df["T1"])
    ls = np.log(df["S"])
    for h in HORIZONS:
        df[f"f{h}"] = ls.shift(-h) - ls
    return df


# ------------------------------------------------------------
# LAYER 3 : REGRESSION, REGIMES, WALK-FORWARD
# ------------------------------------------------------------

FEATS = ["zy", "dyz", "dreal", "mom63"]


def ols_nw(X, y, lags):
    X = np.column_stack([np.ones(len(X)), X])
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    e = y - X @ beta
    k = X.shape[1]
    S = (X * e[:, None]).T @ (X * e[:, None])
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        G = (X[l:] * e[l:, None]).T @ (X[:-l] * e[:-l, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    se = np.sqrt(np.clip(np.diag(V), 1e-18, None))
    r2 = 1 - (e @ e) / np.sum((y - y.mean()) ** 2)
    return beta, beta / se, r2


def run_regressions(df, feats):
    out = {}
    for h in HORIZONS:
        d = df[feats + [f"f{h}"]].dropna()
        if len(d) < 150:
            continue
        beta, t, r2 = ols_nw(d[feats].values, d[f"f{h}"].values, lags=h)
        out[h] = {"beta": dict(zip(["const"] + feats, beta)),
                  "t": dict(zip(["const"] + feats, t)), "r2": r2, "n": len(d)}
    return out


def regime_stats(df, h=21):
    rows = []
    for rg in REGIMES:
        d = df[df["regime"] == rg][f"f{h}"].dropna()
        if len(d) == 0:
            rows.append((rg, 0, np.nan, np.nan))
        else:
            rows.append((rg, len(d), d.mean() * 100, (d > 0).mean() * 100))
    return rows


def walk_forward(df, feats, h=21):
    d = df[feats + [f"f{h}", "S"]].copy()
    d["ret"] = np.log(d["S"]).diff()
    valid = d[feats].dropna().index
    pos = pd.Series(np.nan, index=d.index)
    idx = list(d.index)
    for i in range(len(idx)):
        if i % REBAL_EVERY or idx[i] not in valid:
            continue
        tr = d.iloc[: max(i - h + 1, 0)].dropna(subset=feats + [f"f{h}"])
        if len(tr) < MIN_TRAIN:
            continue
        X = np.column_stack([np.ones(len(tr)), tr[feats].values])
        beta = np.linalg.pinv(X.T @ X) @ X.T @ tr[f"f{h}"].values
        pred = np.r_[1.0, d[feats].iloc[i].values] @ beta
        pos.iloc[i] = 1.0 if pred > 0 else 0.0
    pos = pos.ffill()
    first = pos.first_valid_index()
    if first is None:
        return None
    d = d.loc[first:]
    p = pos.loc[first:].shift(1).fillna(0.0)
    strat = (p * d["ret"]).fillna(0.0)
    bh = d["ret"].fillna(0.0)

    def stats(r):
        eq = np.exp(r.cumsum())
        sh = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else np.nan
        dd = (eq / eq.cummax() - 1).min()
        return {"eq": eq, "sharpe": sh, "ret": eq.iloc[-1] - 1, "mdd": dd}

    s, b = stats(strat), stats(bh)
    s["exposure"] = p.mean() * 100
    return {"strat": s, "bh": b, "pos": p}


# ------------------------------------------------------------
# CHART
# ------------------------------------------------------------

def style_ax(ax):
    ax.set_facecolor(PANEL)
    for sp in ax.spines.values():
        sp.set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, lw=0.6)


def draw_table(ax, x0, y0, headers, rows, colw, rowh=0.42, colors=None):
    x = x0
    for h, w in zip(headers, colw):
        ax.add_patch(Rectangle((x, y0), w, rowh, fc="#16233B", ec=GRID, lw=0.8))
        ax.text(x + w / 2, y0 + rowh / 2, h, color=MUTED, fontsize=9.5, ha="center", va="center",
                fontweight="bold")
        x += w
    for i, row in enumerate(rows):
        y = y0 - (i + 1) * rowh
        x = x0
        for j, (v, w) in enumerate(zip(row, colw)):
            ax.add_patch(Rectangle((x, y), w, rowh, fc=PANEL, ec=GRID, lw=0.8))
            c = TXT
            if colors and colors[i][j]:
                c = colors[i][j]
            ax.text(x + w / 2, y + rowh / 2, v, color=c, fontsize=10, ha="center", va="center",
                    fontweight="bold" if j == 0 else "normal")
            x += w


def make_dashboard(df, last, regs, rstats, wf, path=IMAGE_PATH):
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(16, 11.5), dpi=160, facecolor=BG)
    gs = fig.add_gridspec(4, 2, height_ratios=[0.5, 3.2, 3.2, 2.6], left=0.05, right=0.975,
                          top=0.915, bottom=0.04, hspace=0.38, wspace=0.14)
    now = datetime.now(TEHRAN).strftime("%Y-%m-%d")
    fig.text(0.05, 0.965, "SAINVEST_", color=GOLD, fontsize=14, fontweight="bold", va="center")
    fig.text(0.05, 0.935, "Gold Ounce — Cost of Carry Model", color=TXT, fontsize=20,
             fontweight="bold", va="center")
    fig.text(0.975, 0.965, f"{now}  ·  COMEX GC calendar spreads · FRED rates", color=MUTED,
             fontsize=10.5, ha="right", va="center")

    # ---- stat strip
    axs = fig.add_subplot(gs[0, :]); axs.axis("off"); axs.set_xlim(0, 8); axs.set_ylim(0, 1)
    rg = last["regime"] or "n/a"
    stats = [
        ("SPOT", f"${last['S']:,.0f}", "#FDE68A"),
        ("FRONT", f"${last['F1']:,.0f}", "#FFFFFF"),
        ("CARRY (SPOT)", f"{last.get('carry1', np.nan) * 100:.2f}%", "#7DD3FC"),
        ("r + u", f"{(last['r'] + STORAGE_COST) * 100:.2f}%", "#C4B5FD"),
        ("IMPL. LEASE", f"{last['y'] * 100:.2f}%", "#FCA5A5" if last["y"] > 0.01 else "#86EFAC"),
        ("Z-SCORE", f"{last['zy']:+.2f}" if np.isfinite(last["zy"]) else "n/a", "#FFFFFF"),
        ("FV DEV", f"{last['fv_dev'] * 1e4:+.0f} bp", "#FFFFFF"),
        ("REGIME", rg.upper(), REGIME_COLOR.get(rg, MUTED)),
    ]
    for i, (k, v, c) in enumerate(stats):
        axs.add_patch(Rectangle((i + 0.03, 0.05), 0.94, 0.9, fc=PANEL, ec=GRID, lw=1.0))
        axs.text(i + 0.5, 0.72, k, color=MUTED, fontsize=8.5, ha="center", va="center")
        axs.text(i + 0.5, 0.33, v, color=c, fontsize=13, fontweight="bold", ha="center", va="center")

    # ---- panel 1: carry curve
    ax1 = fig.add_subplot(gs[1, 0]); style_ax(ax1)
    cur = last["curve"]
    if cur is not None and len(cur) >= 2:
        Ts = np.array([c["T"] * 12 for c in cur])
        carry = np.array([c["carry"] * 100 for c in cur])
        fin = np.array([(c["r"] + STORAGE_COST) * 100 for c in cur])
        ax1.fill_between(Ts, carry, fin, color="#F87171", alpha=0.18, label="Implied lease rate")
        ax1.plot(Ts, fin, color="#C4B5FD", lw=2, label="Financing r + u")
        ax1.plot(Ts, carry, color="#7DD3FC", lw=2.2, marker="o", ms=6, label="Futures carry (ann.)")
        for t, c, n in zip(Ts, carry, [c["name"] for c in cur]):
            ax1.annotate(n, (t, c), xytext=(0, 9), textcoords="offset points", color=TXT,
                         fontsize=8, ha="center")
        ax1.set_xlabel("Months to expiry", color=MUTED, fontsize=9)
    ax1.set_ylabel("% per year", color=MUTED, fontsize=9)
    ax1.set_title("Carry term structure (today)", color=TXT, fontsize=12, loc="left", fontweight="bold")
    ax1.legend(loc="best", fontsize=8.5, facecolor=BG, edgecolor=GRID, labelcolor=TXT)

    # ---- panel 2: implied lease rate with bands
    ax2 = fig.add_subplot(gs[1, 1]); style_ax(ax2)
    y = df["y"] * 100
    mu = y.rolling(Z_WINDOW, min_periods=Z_MIN).mean()
    sd = y.rolling(Z_WINDOW, min_periods=Z_MIN).std()
    ax2.plot(y.index, y, color="#FDE68A", lw=1.6, label="Implied lease (calendar)")
    ax2.plot(mu.index, mu, color=MUTED, lw=1.0, ls="--", label="252d mean")
    ax2.fill_between(mu.index, mu - sd, mu + sd, color="#94A3B8", alpha=0.12, label="±1σ")
    ax2.fill_between(mu.index, mu + sd, mu + 2 * sd, color="#FBBF24", alpha=0.10, label="1–2σ (Tight)")
    ax2.plot(mu.index, mu + 2 * sd, color="#F87171", lw=0.9, ls=":", label="+2σ (Stress)")
    ax2.axhline(0, color=GRID, lw=1.2)
    ax2.scatter([y.index[-1]], [y.iloc[-1]], color="#FFFFFF", s=28, zorder=6)
    ax2.annotate(f"{y.iloc[-1]:.2f}%", (y.index[-1], y.iloc[-1]), xytext=(-8, 10),
                 textcoords="offset points", color="#FFFFFF", fontsize=10, fontweight="bold", ha="right")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.set_title("Implied lease rate · calendar-spread based", color=TXT, fontsize=12, loc="left",
                  fontweight="bold")
    ax2.set_ylabel("% per year", color=MUTED, fontsize=9)
    ax2.legend(loc="upper left", fontsize=8, facecolor=BG, edgecolor=GRID, labelcolor=TXT, ncol=2)

    # ---- panel 3: price colored by regime
    ax3 = fig.add_subplot(gs[2, 0]); style_ax(ax3)
    d3 = df.dropna(subset=["S"])
    x = mdates.date2num(d3.index.to_pydatetime())
    pts = np.column_stack([x, d3["S"].values])
    segs = np.stack([pts[:-1], pts[1:]], axis=1)
    cols = [REGIME_COLOR.get(r, "#475569") for r in d3["regime"].values[1:]]
    ax3.add_collection(LineCollection(segs, colors=cols, linewidths=2.0))
    ax3.set_xlim(x.min(), x.max()); ax3.set_ylim(d3["S"].min() * 0.97, d3["S"].max() * 1.03)
    ax3.xaxis_date(); ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax3.set_title("Gold ounce coloured by carry regime", color=TXT, fontsize=12, loc="left",
                  fontweight="bold")
    for i, rgn in enumerate(REGIMES):
        ax3.plot([], [], color=REGIME_COLOR[rgn], lw=3, label=rgn)
    ax3.legend(loc="upper left", fontsize=8.5, facecolor=BG, edgecolor=GRID, labelcolor=TXT, ncol=4)
    ax3.set_ylabel("USD / oz", color=MUTED, fontsize=9)

    # ---- panel 4: walk-forward equity
    ax4 = fig.add_subplot(gs[2, 1]); style_ax(ax4)
    ax4.set_title("Walk-forward signal vs buy & hold", color=TXT, fontsize=12, loc="left",
                  fontweight="bold")
    if wf:
        ax4.plot(wf["bh"]["eq"].index, wf["bh"]["eq"], color=MUTED, lw=1.6, label="Buy & hold")
        ax4.plot(wf["strat"]["eq"].index, wf["strat"]["eq"], color=GOLD, lw=2.2, label="Carry model (long/flat)")
        ax4.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax4.legend(loc="upper left", fontsize=8.5, facecolor=BG, edgecolor=GRID, labelcolor=TXT)
        ax4.set_ylabel("Growth of 1", color=MUTED, fontsize=9)
    else:
        ax4.text(0.5, 0.5, "Insufficient history for walk-forward test", color=MUTED, fontsize=11,
                 ha="center", va="center", transform=ax4.transAxes)

    # ---- bottom tables
    axt = fig.add_subplot(gs[3, :]); axt.axis("off"); axt.set_xlim(0, 16); axt.set_ylim(0, 6)
    axt.text(0.0, 5.75, "REGIME PERFORMANCE · fwd 21d spot return", color=MUTED, fontsize=9.5,
             fontweight="bold", va="center")
    rows, colors = [], []
    for rgn, n, m, hit in rstats:
        rows.append([rgn, f"{n}", "—" if np.isnan(m) else f"{m:+.2f}%",
                     "—" if np.isnan(hit) else f"{hit:.0f}%"])
        colors.append([REGIME_COLOR[rgn], None,
                       None if np.isnan(m) else ("#86EFAC" if m > 0 else "#FCA5A5"), None])
    draw_table(axt, 0.0, 4.6, ["Regime", "N days", "Mean", "Hit rate"], rows, [1.7, 1.3, 1.5, 1.5],
               rowh=0.8, colors=colors)

    axt.text(8.3, 5.75, "NEWEY-WEST OLS · β (t-stat)", color=MUTED, fontsize=9.5, fontweight="bold",
             va="center")
    feats = [f for f in FEATS if any(f in regs[h]["beta"] for h in regs)] if regs else []
    names = {"zy": "Lease z-score", "dyz": "Δ20d lease", "dreal": "Δ20d real yld", "mom63": "Mom 63d"}
    rrows, rcols = [], []
    for f in feats:
        row, col = [names[f]], [None]
        for h in HORIZONS:
            if h in regs and f in regs[h]["beta"]:
                b, t = regs[h]["beta"][f], regs[h]["t"][f]
                row.append(f"{b * 100:+.2f}  ({t:+.1f})")
                col.append("#86EFAC" if t > 2 else ("#FCA5A5" if t < -2 else None))
            else:
                row.append("—"); col.append(None)
        rrows.append(row); rcols.append(col)
    if regs:
        rrows.append(["R² / N"] + [f"{regs[h]['r2']:.3f} / {regs[h]['n']}" if h in regs else "—" for h in HORIZONS])
        rcols.append([None, None, None])
        draw_table(axt, 8.3, 4.6, ["Feature", "21d", "63d"], rrows, [2.4, 2.5, 2.5], rowh=0.62, colors=rcols)
    else:
        axt.text(8.3, 3.8, "Insufficient history for regression", color=MUTED, fontsize=11, va="center")

    if wf:
        s, b = wf["strat"], wf["bh"]
        axt.text(0.0, 0.55,
                 f"Walk-forward (expanding OLS, long/flat, rebalance {REBAL_EVERY}d):  Carry model  "
                 f"Sharpe {s['sharpe']:.2f} · Return {s['ret'] * 100:+.0f}% · MaxDD {s['mdd'] * 100:.0f}% · "
                 f"Exposure {s['exposure']:.0f}%     |     Buy & hold  Sharpe {b['sharpe']:.2f} · "
                 f"Return {b['ret'] * 100:+.0f}% · MaxDD {b['mdd'] * 100:.0f}%",
                 color=TXT, fontsize=9.5, va="center")
    axt.text(0.0, 0.05,
             "Implied lease = r + u − ln(F2/F1)/(T2−T1), u = 0.15%.  Regimes by 252d z-score: "
             "<−1 Abundant · −1…1 Normal · 1…2 Tight · >2 Stress.  Features use data up to t only.",
             color=MUTED, fontsize=8.5, va="center")

    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path


# ------------------------------------------------------------
# TELEGRAM
# ------------------------------------------------------------

def send_photo(path, caption):
    url = f"https://api.telegram.org/bot{os.environ['BOT_TOKEN']}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": os.environ["CHAT_ID"], "caption": caption,
                                     "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


# ------------------------------------------------------------
# MAIN
# ------------------------------------------------------------

def current_curve(contracts, spot, curve, date):
    S = float(spot.reindex([date]).ffill().iloc[0]) if date in spot.index else float(spot.iloc[-1])
    out = []
    for tk, v in sorted(contracts.items(), key=lambda kv: kv[1]["exp"]):
        px = v["px"][v["px"].index <= date]
        if len(px) == 0 or (date - px.index[-1]).days > 5:
            continue
        T = (v["exp"] - date).days / 365.0
        if T < MIN_DAYS_TO_EXPIRY / 365.0:
            continue
        F = float(px.iloc[-1])
        out.append({"name": tk[2:5], "T": T, "carry": np.log(F / S) / T, "r": r_of(curve, date, T)})
    return out


def analyse(spot, contracts, curve, real):
    df = build_panel(contracts, spot, curve)
    df = add_features(df, real)
    feats = [f for f in FEATS if df[f].notna().sum() > 150]
    regs = run_regressions(df, feats) if feats else {}
    rstats = regime_stats(df)
    wf = walk_forward(df, feats) if feats and df["zy"].notna().sum() > MIN_TRAIN + 60 else None
    last = df.iloc[-1].to_dict()
    last["curve"] = current_curve(contracts, spot, curve, df.index[-1])
    return df, last, regs, rstats, wf


def main():
    start = (pd.Timestamp.today() - pd.DateOffset(years=HISTORY_YEARS)).strftime("%Y-%m-%d")
    spot = fetch_spot(start)
    contracts = fetch_contracts(start)
    idx = pd.bdate_range(start, pd.Timestamp.today().normalize())
    curve, real = fetch_rates(idx)
    df, last, regs, rstats, wf = analyse(spot, contracts, curve, real)
    path = make_dashboard(df, last, regs, rstats, wf)

    rg = last["regime"] or "n/a"
    now = datetime.now(TEHRAN).strftime("%Y-%m-%d")
    caption = (f"🥇 <b>مدل Cost of Carry انس طلا</b>\n📅 {now}\n"
               f"📊 رژیم: <b>{REGIME_FA.get(rg, rg)}</b> | نرخ اجاره ضمنی: <b>{last['y'] * 100:.2f}%</b>")
    send_photo(path, caption)
    print("Sent.")


if __name__ == "__main__":
    main()
