"""
SAINVEST_ | Regression-Driven Probabilistic Portfolio Optimizer (1-month horizon)
=================================================================================
File: portfolio_optimizer_agent.py   (workflow: .github/workflows/portfolio_optimizer.yml)

Assets
------
  1) شاخص کل بورس (TEPIX)      -> TGJU via algotik_tse   (slug fallbacks: bourse, ...)
  2) طلای ۱۸ عیار (هر گرم)     -> TGJU via algotik_tse   (slug fallbacks: geram18, ...)
  3) دلار آزاد                  -> TGJU via algotik_tse   (slug: dollar)
  4) صندوق درآمد ثابت          -> assumption: 3% / month (tiny noise)
  5) مسکن                       -> assumption: 5% / month (+ vol, + illiquidity cap)

Pipeline
--------
  A. Regression layer (per market asset): degree-2 log-trend + residual sigma bands
     -> Z-score, percentile, AR(1) half-life of the residual.
  B. Expected 1M return (Bayesian-style blend):
        * mean-reversion pull toward trend (AR(1) on residual) + trend drift
        * analog-day empirical forward return (days with similar Z), shrunk by n/(n+k)
  C. Scenario engine: Filtered Historical Simulation (EWMA vol-standardised residuals)
     + joint moving-block bootstrap (keeps cross-asset correlation & vol clustering),
     means shifted to the regression-implied expectations.  Housing / fixed income
     are simulated from their stated monthly returns with assumed vol & correlation.
  D. Allocation models (all long-only, per-asset caps):
        Resampled Efficient Frontier (Michaud) max-Sharpe, Mean-CVaR (Rockafellar-Uryasev LP),
        Equal Risk Contribution, Hierarchical Risk Parity, Minimum Variance
     -> ensemble blend -> final 1-month weights.
  E. Telegram: 3 images + short Persian summary (no channel handle, by standing rule).

NOTE: Housing / fixed-income returns are USER ASSUMPTIONS, not data.  A deterministic
5%/month housing return would dominate everything, so HOUSING_MONTHLY_VOL and
HOUSING_MAX_WEIGHT below act as the realism guard-rails — tune them freely.
"""

import os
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
import scipy.optimize as sco
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
import algotik_tse as att

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================
BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]
TEHRAN = ZoneInfo("Asia/Tehran")

LOOKBACK_ROWS = int(os.getenv("LOOKBACK_ROWS", "2500"))
H = 21                       # ~1 month of trading rows
N_SIMS = 20000
BLOCK = 5
SEED = 2026

FI_MONTHLY = 0.03            # صندوق درآمد ثابت
FI_VOL = 0.002
HOUSING_MONTHLY = 0.05       # مسکن
HOUSING_VOL = 0.02           # assumed monthly vol (price-index noise / illiquidity)
HOUSING_CORR_USD = 0.35
HOUSING_CORR_TEPIX = 0.20

ASSETS = ["TEPIX", "Gold18", "USD", "FixedIncome", "Housing"]
ASSETS_FA = {"TEPIX": "شاخص کل", "Gold18": "طلای ۱۸", "USD": "دلار",
             "FixedIncome": "درآمد ثابت", "Housing": "مسکن"}
COLORS = {"TEPIX": "#38B6FF", "Gold18": "#F5C242", "USD": "#34D399",
          "FixedIncome": "#A78BFA", "Housing": "#FB7185"}
MAX_W = {"TEPIX": 0.50, "Gold18": 0.60, "USD": 0.60, "FixedIncome": 0.80, "Housing": 0.35}

SLUGS = {
    "TEPIX": ["bourse", "tedpix", "شاخص-کل"],
    "Gold18": ["geram18", "18ayar", "gold-18"],
    "USD": ["dollar", "usd"],
}

ENSEMBLE = {"resampled_msr": 0.30, "mean_cvar": 0.25, "erc": 0.15, "hrp": 0.15, "min_var": 0.15}
METHOD_LABEL = {"resampled_msr": "Resampled MSR", "mean_cvar": "Mean-CVaR", "erc": "Risk Parity",
                "hrp": "HRP", "min_var": "Min Variance", "final": "FINAL"}

BG, FG, GRID = "#0B1220", "#E5E7EB", "#1F2A44"
plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
                     "axes.edgecolor": GRID, "axes.labelcolor": FG, "text.color": FG,
                     "xtick.color": FG, "ytick.color": FG, "axes.grid": True,
                     "grid.color": GRID, "grid.alpha": 0.6, "font.size": 10})


# ============================================================
# DATA
# ============================================================
def get_series(asset):
    last_err = None
    for slug in SLUGS[asset]:
        try:
            df = att.get_currency(name=slug, limit=LOOKBACK_ROWS, date_format="gregorian",
                                  ascending=True, progress=False).copy()
            if df is None or df.empty:
                continue
            df.index = pd.to_datetime(df.index)
            s = pd.to_numeric(df["Close"], errors="coerce").dropna()
            s = s[s > 0]
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if len(s) >= 300:
                print(f"{asset}: slug '{slug}' -> {len(s)} rows")
                return s
        except Exception as e:  # noqa
            last_err = e
            print(f"{asset}: slug '{slug}' failed: {e}")
    raise RuntimeError(f"No data for {asset} ({last_err})")


def load_market():
    px = pd.concat({a: get_series(a) for a in ["TEPIX", "Gold18", "USD"]}, axis=1, join="inner").dropna()
    if len(px) < 300:
        raise RuntimeError("Aligned history too short")
    return px


# ============================================================
# A. REGRESSION LAYER
# ============================================================
def regression_layer(s):
    t = (s.index - s.index[0]).days.values.astype(float)
    y = np.log(s.values)
    coef = np.polyfit(t, y, 2)
    poly = np.poly1d(coef)
    trend = poly(t)
    resid = y - trend
    sd = resid.std(ddof=1)
    z = resid / sd
    # AR(1) on residual (per row)
    x0, x1 = resid[:-1], resid[1:]
    b = float(np.cov(x0, x1)[0, 1] / np.var(x0, ddof=1))
    b = min(max(b, 0.0), 0.9995)
    halflife = (-math.log(2) / math.log(b)) if 0 < b < 1 else float("nan")
    # trend drift per H rows from the last ~year of the fitted curve (stable vs. raw derivative)
    n_back = min(250, len(t) - 1)
    drift_row = (trend[-1] - trend[-1 - n_back]) / n_back
    return {"t": t, "y": y, "trend": trend, "resid": resid, "sd": sd, "z": z,
            "z_now": float(z[-1]), "b": b, "halflife": halflife,
            "pctile": float((resid < resid[-1]).mean() * 100),
            "drift_H": float(drift_row * H), "poly": poly}


def analog_stats(reg, tol=0.4):
    y, z = reg["y"], reg["z"]
    fwd = y[H:] - y[:-H]
    zz = z[:-H]
    mask = np.abs(zz - reg["z_now"]) <= tol
    r = fwd[mask]
    if len(r) < 15:
        return {"n": int(len(r)), "mean": None, "p_up": None}
    return {"n": int(len(r)), "mean": float(r.mean()), "p_up": float((r > 0).mean()),
            "q10": float(np.percentile(r, 10)), "q90": float(np.percentile(r, 90))}


def expected_log_return(reg, ana, k=40, cap=0.35):
    pull = -(1 - reg["b"] ** H) * reg["resid"][-1]          # mean reversion toward trend
    structural = reg["drift_H"] + pull
    if ana["mean"] is None:
        mu = structural
        w = 0.0
    else:
        w = ana["n"] / (ana["n"] + k)
        mu = w * ana["mean"] + (1 - w) * structural
    return float(np.clip(mu, -cap, cap)), float(w), float(structural)


# ============================================================
# C. SCENARIO ENGINE (FHS + block bootstrap)
# ============================================================
def ewma_sigma(r, lam=0.94):
    v = np.empty(len(r))
    v[0] = np.var(r[:30]) if len(r) > 30 else np.var(r)
    for i in range(1, len(r)):
        v[i] = lam * v[i - 1] + (1 - lam) * r[i - 1] ** 2
    return np.sqrt(v)


def simulate(px, mu_log):
    rng = np.random.default_rng(SEED)
    cols = ["TEPIX", "Gold18", "USD"]
    lr = np.log(px[cols]).diff().dropna()
    R = lr.values
    sig = np.column_stack([ewma_sigma(R[:, j]) for j in range(3)])
    Z = R / np.where(sig > 0, sig, np.nan)
    Z = np.nan_to_num(Z - np.nanmean(Z, axis=0))
    sigma_now = np.sqrt(0.94 * sig[-1] ** 2 + 0.06 * R[-1] ** 2)

    n = len(Z)
    nb = int(math.ceil(H / BLOCK))
    starts = rng.integers(0, n - BLOCK, size=(N_SIMS, nb))
    idx = (starts[..., None] + np.arange(BLOCK)).reshape(N_SIMS, -1)[:, :H]
    draws = Z[idx]                                           # (S,H,3)
    mu_vec = np.array([mu_log[c] for c in cols])
    log_paths = mu_vec / H + draws * sigma_now
    sim_log = log_paths.sum(axis=1)                          # (S,3)
    sim = np.exp(sim_log) - 1

    zs = (sim_log - sim_log.mean(0)) / sim_log.std(0)
    eps = rng.standard_normal(N_SIMS)
    resid_w = math.sqrt(max(1 - HOUSING_CORR_USD ** 2 - HOUSING_CORR_TEPIX ** 2, 0.05))
    housing = HOUSING_MONTHLY + HOUSING_VOL * (HOUSING_CORR_USD * zs[:, 2]
                                               + HOUSING_CORR_TEPIX * zs[:, 0] + resid_w * eps)
    fi = FI_MONTHLY + FI_VOL * rng.standard_normal(N_SIMS)
    out = np.column_stack([sim[:, 0], sim[:, 1], sim[:, 2], fi, housing])
    return out, sigma_now


# ============================================================
# D. ALLOCATION MODELS
# ============================================================
CAPS = np.array([MAX_W[a] for a in ASSETS])
N = len(ASSETS)
BOUNDS = [(0, c) for c in CAPS]
CONS = ({"type": "eq", "fun": lambda w: np.sum(w) - 1},)
W0 = CAPS / CAPS.sum()


def project(w):
    w = np.clip(np.asarray(w, float), 0, CAPS)
    for _ in range(50):
        gap = 1 - w.sum()
        if abs(gap) < 1e-10:
            break
        room = (CAPS - w) if gap > 0 else w
        if room.sum() <= 0:
            break
        w = np.clip(w + gap * room / room.sum(), 0, CAPS)
    return w / w.sum()


def max_sharpe(mu, cov, rf):
    def f(w):
        v = math.sqrt(max(w @ cov @ w, 1e-14))
        return -(w @ mu - rf) / v
    r = sco.minimize(f, W0, method="SLSQP", bounds=BOUNDS, constraints=CONS, options={"maxiter": 300})
    return project(r.x if r.success else W0)


def min_var(cov):
    r = sco.minimize(lambda w: w @ cov @ w, W0, method="SLSQP", bounds=BOUNDS, constraints=CONS)
    return project(r.x if r.success else W0)


def resampled_msr(sims, rf, n_res=150, sub=600, seed=11):
    rng = np.random.default_rng(seed)
    acc = np.zeros(N)
    ok = 0
    for _ in range(n_res):
        s = sims[rng.integers(0, len(sims), size=sub)]
        w = max_sharpe(s.mean(0), np.cov(s.T), rf)
        acc += w
        ok += 1
    return project(acc / ok)


def erc(cov):
    def f(w):
        return 0.5 * w @ cov @ w - (1.0 / N) * np.sum(np.log(np.maximum(w, 1e-9))) * float(np.mean(np.diag(cov)))
    r = sco.minimize(f, W0, method="SLSQP", bounds=[(1e-6, c) for c in CAPS],
                     constraints=CONS, options={"maxiter": 400})
    return project(r.x if r.success else W0)


def hrp(cov):
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    dist = np.sqrt(np.clip((1 - corr) / 2, 0, 1))
    np.fill_diagonal(dist, 0)
    order = list(leaves_list(linkage(squareform(dist, checks=False), "single")))
    w = pd.Series(1.0, index=order)
    clusters = [order]
    while clusters:
        clusters = [c[i:j] for c in clusters if len(c) > 1
                    for i, j in ((0, len(c) // 2), (len(c) // 2, len(c)))]
        for k in range(0, len(clusters), 2):
            a, b = clusters[k], clusters[k + 1]
            def cvar(items):
                sub = cov[np.ix_(items, items)]
                ivp = 1 / np.diag(sub)
                ivp /= ivp.sum()
                return float(ivp @ sub @ ivp)
            va, vb = cvar(a), cvar(b)
            alpha = 1 - va / (va + vb)
            w[a] *= alpha
            w[b] *= 1 - alpha
    out = np.zeros(N)
    out[w.index.values] = w.values
    return project(out / out.sum())


def mean_cvar(sims, beta=0.95, lam=0.6, S=4000, seed=5):
    """max  mu'w - lam * CVaR_beta(w)   (Rockafellar-Uryasev LP)"""
    rng = np.random.default_rng(seed)
    r = sims[rng.integers(0, len(sims), size=S)]
    mu = r.mean(0)
    # vars: w (N), alpha (1), u (S)
    c = np.concatenate([-mu, [lam], np.full(S, lam / ((1 - beta) * S))])
    A_ub = np.hstack([-r, -np.ones((S, 1)), -np.eye(S)])
    b_ub = np.zeros(S)
    A_eq = np.concatenate([np.ones(N), [0], np.zeros(S)])[None, :]
    bounds = BOUNDS + [(None, None)] + [(0, None)] * S
    res = sco.linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1], bounds=bounds, method="highs")
    return project(res.x[:N] if res.success else W0)


def portfolio_stats(w, sims):
    pr = sims @ w
    var95 = -np.percentile(pr, 5)
    cvar95 = -pr[pr <= -var95].mean() if (pr <= -var95).any() else var95
    return {"mean": float(pr.mean()), "vol": float(pr.std()), "var95": float(var95),
            "cvar95": float(cvar95), "p_loss": float((pr < 0).mean()),
            "p_beat_fi": float((pr > FI_MONTHLY).mean()),
            "q10": float(np.percentile(pr, 10)), "q50": float(np.percentile(pr, 50)),
            "q90": float(np.percentile(pr, 90)),
            "sharpe": float((pr.mean() - FI_MONTHLY) / pr.std()) if pr.std() > 0 else float("nan"),
            "returns": pr}


def frontier(mu, cov, n=40):
    lo = float((min_var(cov) @ mu))
    hi = float(np.max(CAPS * 0 + mu))
    hi = min(hi, float(sco.linprog(-mu, A_eq=np.ones((1, N)), b_eq=[1], bounds=BOUNDS).x @ mu))
    pts = []
    for tgt in np.linspace(lo, hi, n):
        cons = CONS + ({"type": "eq", "fun": lambda w, t=tgt: w @ mu - t},)
        r = sco.minimize(lambda w: w @ cov @ w, W0, method="SLSQP", bounds=BOUNDS, constraints=cons)
        if r.success:
            pts.append((math.sqrt(r.fun), tgt))
    return np.array(pts)


# ============================================================
# E. CHARTS
# ============================================================
def pct(x, d=1):
    return f"{x * 100:+.{d}f}%"


def chart_regression(px, regs, path):
    fig, axes = plt.subplots(3, 1, figsize=(11, 12))
    names = {"TEPIX": "TEPIX (Tehran Stock Index)", "Gold18": "Gold 18k (per gram)", "USD": "USD (free market)"}
    for ax, a in zip(axes, ["TEPIX", "Gold18", "USD"]):
        reg = regs[a]
        idx = px.index
        price = np.exp(reg["y"])
        trend = np.exp(reg["trend"])
        ax.plot(idx, price, color=COLORS[a], lw=1.6, label="Price")
        ax.plot(idx, trend, color="white", lw=1.4, ls="--", label="Log-trend (poly-2)")
        for k, al in [(1, 0.18), (2, 0.10)]:
            ax.fill_between(idx, trend * np.exp(-k * reg["sd"]), trend * np.exp(k * reg["sd"]),
                            color=COLORS[a], alpha=al, lw=0)
        ax.set_yscale("log")
        ax.set_title(f"{names[a]}   |   Z = {reg['z_now']:+.2f}σ   |   percentile {reg['pctile']:.0f}%",
                     fontsize=12, color=COLORS[a], loc="left")
        ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.suptitle("SAINVEST_  |  Regression Valuation (bands = ±1σ / ±2σ)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_frontier(mu, cov, sims, methods, front, path):
    rng = np.random.default_rng(3)
    ws = rng.dirichlet(np.ones(N), size=5000)
    ws = np.array([project(w) for w in ws[:1500]])
    rets, vols = ws @ mu, np.sqrt(np.einsum("ij,jk,ik->i", ws, cov, ws))
    sh = (rets - FI_MONTHLY) / vols
    fig, ax = plt.subplots(figsize=(11, 7.5))
    sc = ax.scatter(vols * 100, rets * 100, c=sh, cmap="viridis", s=10, alpha=0.55)
    cb = fig.colorbar(sc, ax=ax, pad=0.01)
    cb.set_label("Sharpe (vs fixed income)")
    if len(front):
        ax.plot(front[:, 0] * 100, front[:, 1] * 100, color="#F5C242", lw=2.6, label="Efficient frontier")
    sd = np.sqrt(np.diag(cov))
    for i, a in enumerate(ASSETS):
        ax.scatter(sd[i] * 100, mu[i] * 100, s=130, color=COLORS[a], edgecolor="white", zorder=5)
        ax.annotate(a, (sd[i] * 100, mu[i] * 100), xytext=(6, 6), textcoords="offset points", fontsize=9)
    mk = {"resampled_msr": "^", "mean_cvar": "s", "erc": "D", "hrp": "v", "min_var": "P", "final": "*"}
    for m, w in methods.items():
        ax.scatter(np.sqrt(w @ cov @ w) * 100, (w @ mu) * 100, marker=mk[m],
                   s=420 if m == "final" else 110, color="#EF4444" if m == "final" else "white",
                   edgecolor="black", zorder=6, label=METHOD_LABEL[m])
    ax.set_xlabel("1-month volatility (%)")
    ax.set_ylabel("1-month expected return (%)")
    ax.set_title("SAINVEST_  |  Efficient Frontier & Model Portfolios (1M horizon)", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def chart_allocation(methods, final_stats, sims, path):
    fig = plt.figure(figsize=(12, 10))
    gs = GridSpec(2, 2, figure=fig, hspace=0.32, wspace=0.25)
    w = methods["final"]

    ax = fig.add_subplot(gs[0, 0])
    keep = [(a, x) for a, x in zip(ASSETS, w) if x > 0.005]
    ax.pie([x for _, x in keep], labels=[f"{a}\n{x * 100:.1f}%" for a, x in keep],
           colors=[COLORS[a] for a, _ in keep], startangle=90, counterclock=False,
           wedgeprops=dict(width=0.42, edgecolor=BG, linewidth=2), textprops=dict(color=FG, fontsize=9))
    ax.set_title("Recommended 1-Month Allocation", fontweight="bold")
    ax.grid(False)

    ax = fig.add_subplot(gs[0, 1])
    order = ["resampled_msr", "mean_cvar", "erc", "hrp", "min_var", "final"]
    bottom = np.zeros(len(order))
    for i, a in enumerate(ASSETS):
        vals = np.array([methods[m][i] for m in order]) * 100
        ax.bar([METHOD_LABEL[m] for m in order], vals, bottom=bottom, color=COLORS[a], label=a, edgecolor=BG)
        bottom += vals
    ax.set_ylim(0, 100)
    ax.set_title("Weights by Model", fontweight="bold")
    ax.tick_params(axis="x", rotation=30, labelsize=8)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.32))

    ax = fig.add_subplot(gs[1, 0])
    pr = final_stats["returns"] * 100
    ax.hist(pr, bins=70, color="#38B6FF", alpha=0.85)
    ax.axvline(final_stats["mean"] * 100, color="white", ls="--", lw=1.2, label=f"Mean {final_stats['mean'] * 100:+.1f}%")
    ax.axvline(-final_stats["var95"] * 100, color="#EF4444", lw=1.5, label=f"VaR95 {-final_stats['var95'] * 100:+.1f}%")
    ax.axvline(FI_MONTHLY * 100, color="#A78BFA", lw=1.2, label="Fixed income 3%")
    ax.set_title("Simulated 1M Return Distribution (final portfolio)", fontweight="bold")
    ax.set_xlabel("%")
    ax.legend(frameon=False, fontsize=8)

    ax = fig.add_subplot(gs[1, 1])
    data = [sims[:, i] * 100 for i in range(N)]
    bp = ax.boxplot(data, labels=ASSETS, patch_artist=True, showfliers=False, whis=(5, 95))
    for patch, a in zip(bp["boxes"], ASSETS):
        patch.set_facecolor(COLORS[a]); patch.set_alpha(0.8)
    for el in ["whiskers", "caps", "medians"]:
        for ln in bp[el]:
            ln.set_color(FG)
    ax.axhline(0, color="white", lw=0.8)
    ax.set_title("1M Return Range per Asset (5–95%)", fontweight="bold")
    ax.tick_params(axis="x", rotation=25, labelsize=8)

    fig.suptitle("SAINVEST_  |  Optimal Portfolio – 1 Month", fontsize=15, fontweight="bold")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# TELEGRAM
# ============================================================
def tg_photo(path, caption):
    with open(path, "rb") as f:
        r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
                          data={"chat_id": CHAT_ID, "caption": caption[:1000], "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


def tg_text(text):
    r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                      data={"chat_id": CHAT_ID, "text": text[:4000], "parse_mode": "HTML",
                            "disable_web_page_preview": True}, timeout=30)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


def z_label(z):
    if z >= 2: return "🔴🔴 خیلی گران"
    if z >= 1: return "🔴 گران"
    if z >= 0.5: return "🟠 کمی گران"
    if z > -0.5: return "⚪ نزدیک روند"
    if z > -1: return "🟢 کمی ارزان"
    if z > -2: return "🟢🟢 ارزان"
    return "🟢🟢🟢 خیلی ارزان"


# ============================================================
# MAIN
# ============================================================
def main():
    px = load_market()
    regs, anas, mu_log, wts = {}, {}, {}, {}
    for a in ["TEPIX", "Gold18", "USD"]:
        regs[a] = regression_layer(px[a])
        anas[a] = analog_stats(regs[a])
        mu_log[a], wts[a], _ = expected_log_return(regs[a], anas[a])
        print(a, f"z={regs[a]['z_now']:+.2f}", anas[a], f"mu1m={mu_log[a]:+.3%}")

    sims, sigma_now = simulate(px, mu_log)
    mu = sims.mean(0)
    cov = np.cov(sims.T)
    rf = FI_MONTHLY

    methods = {
        "resampled_msr": resampled_msr(sims, rf),
        "mean_cvar": mean_cvar(sims),
        "erc": erc(cov),
        "hrp": hrp(cov),
        "min_var": min_var(cov),
    }
    final = project(sum(ENSEMBLE[m] * methods[m] for m in ENSEMBLE))
    methods["final"] = final

    stats = {m: portfolio_stats(w, sims) for m, w in methods.items()}
    fs = stats["final"]
    front = frontier(mu, cov)

    chart_regression(px, regs, "pf_regression.png")
    chart_frontier(mu, cov, sims, methods, front, "pf_frontier.png")
    chart_allocation(methods, fs, sims, "pf_allocation.png")

    now = datetime.now(TEHRAN).strftime("%Y-%m-%d")
    alloc_lines = "\n".join(
        f"{'▪️'} {ASSETS_FA[a]}: <b>{x * 100:.0f}٪</b>" for a, x in sorted(zip(ASSETS, final), key=lambda t: -t[1]) if x >= 0.005)

    tg_photo("pf_allocation.png",
             f"💼 <b>پرتفوی پیشنهادی یک‌ماهه</b> | {now}\n\n{alloc_lines}\n\n"
             f"بازده مورد انتظار: <b>{pct(fs['mean'])}</b> | VaR 95٪: {pct(-fs['var95'])}")
    tg_photo("pf_regression.png",
             "📐 <b>ارزش‌گذاری رگرسیونی</b>\nفاصله قیمت از خط روند بلندمدت (باندهای ±۱ و ±۲ سیگما)")
    tg_photo("pf_frontier.png",
             "🎯 <b>مرز کارا و مدل‌های چینش</b>\n⭐ نقطه قرمز = ترکیب نهایی مدل‌ها")

    rows = []
    for a in ["TEPIX", "Gold18", "USD"]:
        r, an = regs[a], anas[a]
        pu = f"{an['p_up'] * 100:.0f}٪ (n={an['n']})" if an["p_up"] is not None else "نمونه کم"
        rows.append(f"<b>{ASSETS_FA[a]}</b>: {z_label(r['z_now'])} | Z={r['z_now']:+.2f}\n"
                    f"   بازده مورد انتظار ۱ماه: {pct(sims[:, ASSETS.index(a)].mean())} | "
                    f"احتمال رشد در موارد مشابه: {pu}")
    txt = (
        f"📊 <b>جزئیات تحلیل | {now}</b>\n\n" + "\n".join(rows) + "\n\n"
        f"🔹 درآمد ثابت: {pct(FI_MONTHLY)} ماهانه | مسکن: {pct(HOUSING_MONTHLY)} ماهانه (فرض ورودی)\n\n"
        f"<b>ریسک و احتمالات پرتفوی نهایی (۱ ماه):</b>\n"
        f"• میانگین: {pct(fs['mean'])} | میانه: {pct(fs['q50'])}\n"
        f"• بازه ۱۰–۹۰٪: {pct(fs['q10'])} تا {pct(fs['q90'])}\n"
        f"• احتمال زیان: {fs['p_loss'] * 100:.0f}٪ | احتمال بهتر از درآمد ثابت: {fs['p_beat_fi'] * 100:.0f}٪\n"
        f"• VaR 95٪: {pct(-fs['var95'])} | CVaR 95٪: {pct(-fs['cvar95'])}\n"
        f"• نسبت شارپ ماهانه: {fs['sharpe']:.2f}\n\n"
        f"<b>روش‌ها:</b> مرز کارای بازنمونه‌گیری‌شده، Mean-CVaR، پریتی ریسک، HRP و حداقل واریانس؛ "
        f"وزن نهایی ترکیب وزنی این مدل‌هاست. شبیه‌سازی: Filtered Historical Simulation + Block Bootstrap "
        f"({N_SIMS:,} مسیر).\n\n"
        f"⚠️ بازده درآمد ثابت و مسکن فرض ورودی است، نه داده بازار؛ سقف وزنی مسکن به‌دلیل نقدشوندگی "
        f"{MAX_W['Housing'] * 100:.0f}٪ تنظیم شده. این گزارش تحلیل آماری است و توصیه سرمایه‌گذاری نیست."
    )
    print(txt)
    tg_text(txt)
    print("Done.")


if __name__ == "__main__":
    main()
