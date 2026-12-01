#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Steel Equilibrium Monitor  (GitHub Actions agent -> Telegram images)

Inputs
  data/prices.csv            year,month,product,price[,volume]   (Jalali year/month; you maintain it)
     or data/raw/YYYY-MM.json  (raw IME GetAmareMoamelatList dumps, same as before)
  data/dollar.csv            auto-updated from tgju (cache, committed back by the workflow)
  data/liquidity.csv         optional: year,liquidity  (overrides defaults below)

Model (per product, monthly)
  Stage 1  ln USD  = a + b ln LIQ + u          -> u = "dollar premium" (USD beyond what liquidity explains)
  Stage 2  ln P    = α + β_L ln LIQ + β_U u + e  (HAC/Newey-West)
           β_L is the TOTAL liquidity effect (direct + via the dollar), β_U the pure dollar shock.
  Z-score = standardised residual e ; AR(1) mean-reversion + half-life ; Engle-Granger cointegration.
  Forecast = Monte-Carlo (parameter uncertainty + AR(1) residual + AR(1) dollar premium),
             scenarios on liquidity growth and dollar-premium shock (USD is derived from liquidity).
"""
import argparse
import datetime as dt
import json
import os
import re
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import FuncFormatter, MultipleLocator
from statsmodels.stats.stattools import durbin_watson
from statsmodels.tsa.stattools import coint

# ─────────────────────────── config ───────────────────────────
DATA = Path("data")
RAW = DATA / "raw"
OUT = Path("out")

PRODUCTS = {  # value-chain order
    "sponge_iron": "Sponge Iron", "billet": "Billet", "bloom": "Bloom",
    "rebar": "Rebar", "beam": "Beam",
}
COLORS = {"sponge_iron": "#ffb454", "billet": "#ff5d73", "bloom": "#b48ead",
          "rebar": "#4cc9f0", "beam": "#2ee59d"}

LIQUIDITY_DEFAULT = {
    1396: 15_299_800, 1397: 18_828_000, 1398: 24_720_000, 1399: 34_670_000,
    1400: 47_500_000, 1401: 65_000_000, 1402: 79_000_000, 1403: 102_000_000,
    1404: 155_812_000, 1405: 264_880_400,
}
LIQ_ANCHOR_MONTH = 12      # annual value is treated as end-of-year level, log-linear in between
MIN_OBS = 24
HORIZON = 12
N_SIM = 4000
HAC_LAGS = 6
SCEN_LIQ = [0.20, 0.35, 0.50, 0.75]               # annual liquidity growth
SCEN_PREM = [-0.10, 0.0, 0.15, 0.30, 0.50]        # dollar-premium shock over liquidity-implied USD
SCENARIOS = [("Disinflation", 0.25, -0.10), ("Base", None, 0.0), ("USD rebound", None, 0.15),
             ("High liquidity", 0.90, 0.15), ("Stress", 1.00, 0.50)]   # (name, liquidity growth | None=trailing-12M, USD-premium shock)
PARITY_INPUTS = ["billet", "bloom", "sponge_iron"]
PARITY_OUTPUTS = ["rebar", "beam"]
PARITY_K = {}      # your own cost formula: {("bloom","beam"): 1.18, ("billet","rebar"): 1.12}  (output = input × k)
PARITY_CAL = 24    # months used to calibrate the conversion ratio when no PARITY_K is given
BT_H = 6           # backtest horizon (months)
MONTHS = ["Far", "Ord", "Kho", "Tir", "Mor", "Sha", "Meh", "Aba", "Aza", "Dey", "Bah", "Esf"]

# branding
BRAND_NAME = "SA Invest"
LOGO_PATH = Path("assets/logo.png")     # put your logo here (PNG, transparent ok); text wordmark is used if missing

# dark theme
BG, PANEL, FG, MUTED, GRID = "#0b1220", "#111a2e", "#e6edf3", "#8b98b0", "#26324a"
RICH, CHEAP, AMBER, BLUE = "#ff5d73", "#2ee59d", "#ffb454", "#4cc9f0"


def set_style():
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
        "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "text.color": FG,
        "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": GRID,
        "axes.grid": True, "grid.alpha": .55, "grid.linewidth": .6,
        "font.size": 10, "axes.titlesize": 11.5, "axes.titleweight": "bold",
        "axes.titlecolor": FG, "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "legend.fontsize": 9, "font.family": "DejaVu Sans",
    })


# ─────────────────────────── helpers ───────────────────────────
def lab(t):
    t = int(round(t))
    return f"{t // 12}/{t % 12 + 1:02d}"


def unit(v):
    return (1e6, "M IRR") if v >= 1e6 else (1e3, "K IRR")


def fmt_price(v):
    s, u = unit(v)
    return f"{v / s:,.2f}M" if s == 1e6 else f"{v / s:,.0f}K"


def signal(z):
    if z >= 2: return "EXT. RICH", RICH
    if z >= 1: return "RICH", RICH
    if z <= -2: return "EXT. CHEAP", CHEAP
    if z <= -1: return "CHEAP", CHEAP
    return "FAIR", MUTED


def ar1(r, t=None):
    r = np.asarray(r, float)
    a, b = r[1:], r[:-1]
    if t is not None:                      # use only consecutive months (data may have gaps)
        ok = np.diff(np.asarray(t)) == 1
        a, b = a[ok], b[ok]
    phi = float(a @ b / (b @ b))
    phi = min(max(phi, 0.0), 0.98)
    sig = float(np.std(a - phi * b, ddof=1))
    return phi, sig


def fullidx(df):
    """Reindex a frame with column t to every month so gaps show as breaks, not straight lines."""
    d = df.set_index("t")
    return d.reindex(np.arange(d.index.min(), d.index.max() + 1)).reset_index()


def tfmt(ax, step=12, full=False):
    ax.xaxis.set_major_locator(MultipleLocator(step))
    if full:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: lab(x)))
        ax.tick_params(axis="x", labelsize=8)
    else:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(round(x)) // 12}"))


# ─────────────────────────── data: steel (IME) ───────────────────────────
RULES = {
    "sponge_iron": dict(inc=r"اسفنج", exc=r""),
    "bloom": dict(inc=r"بلوم", exc=r""),
    "billet": dict(inc=r"بیلت|شمش", exc=r"بلوم|طلا|نقره|مس|آلومینیوم|روی|سرب|قراضه|مفتول|سکه|زینک|منیزیم|قلع|نیکل|اسفنج"),
    "rebar": dict(inc=r"میلگرد", exc=r"کلاف|آلیاژ|CK|RST|10B|C15C|70CR"),
    "beam": dict(inc=r"تیر ?آهن", exc=r"بال ?پهن|شیب"),
}


def _norm(s):
    return (str(s).replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ").replace("\u200f", ""))


def classify(name):
    n = _norm(name)
    for p in ("sponge_iron", "bloom", "rebar", "beam", "billet"):
        r = RULES[p]
        if re.search(r["inc"], n) and not (r["exc"] and re.search(r["exc"], n)):
            return p
    return None


def prices_from_raw():
    rows = []
    for f in sorted(RAW.glob("*.json")):
        m = re.match(r"(\d{4})-(\d{1,2})", f.stem)
        if not m:
            continue
        y, mo = int(m[1]), int(m[2])
        try:
            df = pd.DataFrame(json.loads(f.read_text(encoding="utf-8")))
        except Exception:
            continue
        if df.empty or "GoodsName" not in df:
            continue
        df["product"] = df["GoodsName"].map(classify)
        df = df.dropna(subset=["product"])
        for c in ("Price", "Quantity"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        if "Currency" in df.columns:
            df = df[df["Currency"].fillna("ریال").astype(str).str.contains(r"ریال|ريال|IRR|^$", regex=True)]
        df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
        for p, g in df.groupby("product"):
            rows.append(dict(year=y, month=mo, product=p,
                             price=(g.Price * g.Quantity).sum() / g.Quantity.sum(),
                             volume=g.Quantity.sum()))
    return pd.DataFrame(rows)


def load_prices():
    f = DATA / "prices.csv"
    df = pd.read_csv(f, sep=None, engine="python") if f.exists() else prices_from_raw()  # comma or tab
    if df is None or df.empty:
        raise SystemExit("No steel data: put data/prices.csv or data/raw/*.json in the repo")
    df.columns = [c.strip().lower() for c in df.columns]
    df = df[df["product"].isin(PRODUCTS)].copy()
    df["t"] = df["year"].astype(int) * 12 + df["month"].astype(int) - 1
    df = df.groupby(["product", "t"], as_index=False)["price"].mean()
    return clean_outliers(df)


def clean_outliers(df, win=5, min_thr=0.25):
    """Drop isolated spikes: |ln P - rolling median| > max(4·robust σ, 0.25)."""
    out = []
    for p, g in df.groupby("product"):
        g = g.sort_values("t").copy()
        s = np.log(g.price.values)
        med = pd.Series(s).rolling(win, center=True, min_periods=3).median().values
        d = s - med
        mad = np.nanmedian(np.abs(d - np.nanmedian(d))) * 1.4826
        keep = np.abs(d) <= max(4 * mad, min_thr)
        if (~keep).any():
            print(f"outliers dropped [{p}]:", [lab(t) for t in g.t[~keep]])
        out.append(g[keep])
    return pd.concat(out, ignore_index=True)


# ─────────────────────────── data: USD (tgju) ───────────────────────────
TGJU = "https://api.tgju.org/v1/market/indicator/summary-table-data/price_dollar_rl"
TGJU_HEAD = {"User-Agent": "Mozilla/5.0",
             "Referer": "https://www.tgju.org/profile/price_dollar_rl/history",
             "X-Requested-With": "XMLHttpRequest"}
DATE_RE = re.compile(r"(1[34]\d{2})[/-](\d{1,2})[/-](\d{1,2})")


def _parse_tgju(cells):
    txt = [re.sub(r"<[^>]+>", "", str(c)).strip() for c in cells]
    date, nums = None, []
    for t in txt:
        m = DATE_RE.search(t)
        if m:
            date = tuple(int(x) for x in m.groups())
    for t in txt:
        t2 = t.replace(",", "").replace("٬", "")
        if re.fullmatch(r"\d+(\.\d+)?", t2):
            nums.append(float(t2))
    if date is None or len(nums) < 4:
        return None
    return date[0], date[1], date[2], nums[3]


def update_usd(from_year=1397):
    cache = DATA / "dollar.csv"
    old = pd.read_csv(cache) if cache.exists() else pd.DataFrame(columns=["year", "month", "usd"])
    rows, start = [], 0
    pages = 1 if len(old) else 30
    try:
        for _ in range(pages):
            r = requests.get(TGJU, params=dict(lang="fa", draw=1, start=start, length=500),
                             headers=TGJU_HEAD, timeout=45)
            r.raise_for_status()
            data = r.json().get("data", [])
            if not data:
                break
            got = [g for g in (_parse_tgju(d) for d in data) if g]
            rows += got
            start += 500
            if got and min(g[0] for g in got) <= from_year - 1:
                break
            time.sleep(0.7)
    except Exception as e:
        print(f"tgju fetch failed ({e}); using cache")
    if rows:
        d = pd.DataFrame(rows, columns=["year", "month", "day", "close"])
        d = d[d.year >= from_year].drop_duplicates(["year", "month", "day"])
        mon = d.groupby(["year", "month"])["close"].mean().reset_index().rename(columns={"close": "usd"})
        if len(old) and len(mon) > 1:       # first month of a partial window is incomplete
            first = mon.sort_values(["year", "month"]).iloc[0]
            mon = mon[~((mon.year == first.year) & (mon.month == first.month))]
        key = set(zip(mon.year, mon.month))
        old = old[[(y, m) not in key for y, m in zip(old.year, old.month)]]
        new = pd.concat([old, mon], ignore_index=True).sort_values(["year", "month"])
        DATA.mkdir(exist_ok=True)
        new.to_csv(cache, index=False)
        old = new
    if old.empty:
        raise SystemExit("No USD data (tgju failed and no data/dollar.csv cache)")
    return old


def load_liquidity():
    f = DATA / "liquidity.csv"
    if f.exists():
        d = pd.read_csv(f)
        d.columns = [c.strip().lower() for c in d.columns]
        return {int(y): float(v) for y, v in zip(d["year"], d["liquidity"])}
    return dict(LIQUIDITY_DEFAULT)


# ─────────────────────────── model ───────────────────────────
def build_macro(usd, liq_annual):
    usd = usd.copy()
    usd["t"] = usd.year.astype(int) * 12 + usd.month.astype(int) - 1
    usd = usd.sort_values("t").drop_duplicates("t")
    ys = sorted(liq_annual)
    at = np.array([y * 12 + LIQ_ANCHOR_MONTH - 1 for y in ys], float)
    av = np.log([liq_annual[y] for y in ys])
    slope = (av[-1] - av[-2]) / (at[-1] - at[-2])

    def liq_at(t):
        t = np.asarray(t, float)
        v = np.interp(t, at, av)
        return np.where(t > at[-1], av[-1] + slope * (t - at[-1]), v)

    m = usd[["t", "usd"]].copy()
    m["log_usd"] = np.log(m.usd)
    m["log_liq"] = liq_at(m.t.values)
    X = sm.add_constant(m[["log_liq"]])
    f = sm.OLS(m.log_usd, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    m["usd_fit"] = np.exp(f.fittedvalues)
    m["prem"] = f.resid
    phi, sig = ar1(m.prem.values)
    st1 = dict(a=f.params["const"], b=f.params["log_liq"], r2=f.rsquared, phi=phi, sig=sig,
               prem_sd=float(m.prem.std(ddof=1)))
    return m.reset_index(drop=True), st1, liq_at


def fit_product(prices, macro):
    sub = prices.merge(macro, on="t", how="inner").sort_values("t").reset_index(drop=True)
    if len(sub) < MIN_OBS:
        return None
    y = np.log(sub.price)
    X = sm.add_constant(sub[["log_liq", "prem"]])
    m = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    e = m.resid
    sd = float(e.std(ddof=1))
    sub["fair"] = np.exp(m.fittedvalues)
    sub["e"] = e
    sub["z"] = (e - e.mean()) / sd
    phi, sig = ar1(e.values, sub.t.values)
    try:
        p_eg = float(coint(y, sub[["log_liq", "log_usd"]])[1])
    except Exception:
        p_eg = np.nan
    ci = m.conf_int()
    last = sub.iloc[-1]
    return dict(
        sub=sub, model=m, params=m.params.values, cov=m.cov_params().values,
        a=m.params["const"], b_l=m.params["log_liq"], b_u=m.params["prem"],
        ci_l=ci.loc["log_liq"].values, ci_u=ci.loc["prem"].values,
        r2=m.rsquared, adj=m.rsquared_adj, dw=float(durbin_watson(e)), p_eg=p_eg,
        sd=sd, phi=phi, sig=sig,
        half=(np.log(.5) / np.log(phi)) if 0 < phi < .98 else np.inf,
        price=float(last.price), eqp=float(last.fair), z=float(last.z), e_T=float(last.e),
        gap=float(last.price / last.fair - 1), pct=float((sub.z <= last.z).mean()),
        t_T=int(last.t), ll_T=float(last.log_liq), prem_T=float(last.prem), n=len(sub),
    )


def expected(R, st1, g, shock, H=HORIZON):
    ll = R["ll_T"] + np.log1p(g) * H / 12
    prem = R["prem_T"] + np.log1p(shock)
    e = R["phi"] ** H * R["e_T"]
    price = np.exp(R["a"] + R["b_l"] * ll + R["b_u"] * prem + e)
    usd = np.exp(st1["a"] + st1["b"] * ll + prem)
    return price, usd


def _ols(X, y):
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    return b, y - X @ b


def fit_ecm(sub):
    """ΔlnP_t = c + λ·e_{t-1} + θ·Δprem_t + φ·ΔlnP_{t-1}   (consecutive months only)."""
    t = sub.t.values; y = np.log(sub.price.values); e = sub.e.values; pr = sub.prem.values
    i = np.arange(2, len(y))
    i = i[(t[i] - t[i - 1] == 1) & (t[i - 1] - t[i - 2] == 1)]
    if len(i) < 20:
        return None
    X = np.c_[np.ones(len(i)), e[i - 1], pr[i] - pr[i - 1], y[i - 1] - y[i - 2]]
    m = sm.OLS(y[i] - y[i - 1], X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    b = np.asarray(m.params, float)
    se = np.sqrt(np.diag(np.asarray(m.cov_params(), float)))
    lam = float(b[1])
    return dict(lam=lam, t_lam=float(lam / se[1]), theta=float(b[2]), t_theta=float(b[2] / se[2]),
                half=(np.log(.5) / np.log(1 + lam)) if -1 < lam < 0 else np.inf)


def backtest(pr, macro, H=BT_H, min_train=36):
    """Expanding-window H-month-ahead test (stage 1 + stage 2 refit each origin) on realised drivers,
    versus a naive trend-extrapolation (random walk with trailing 12M drift)."""
    d = pr.merge(macro, on="t").sort_values("t").reset_index(drop=True)
    if len(d) < min_train + 12:
        return None
    t = d.t.values; y = np.log(d.price.values); ll = d.log_liq.values; lu = d.log_usd.values
    pos = {tt: i for i, tt in enumerate(t)}
    em, er = [], []
    for o in range(min_train - 1, len(d)):
        j = pos.get(t[o] + H)
        if j is None:
            continue
        mk = macro.t.values <= t[o]
        b1, _ = _ols(np.c_[np.ones(mk.sum()), macro.log_liq.values[mk]], macro.log_usd.values[mk])
        prem = lu[: o + 1] - (b1[0] + b1[1] * ll[: o + 1])
        b, res = _ols(np.c_[np.ones(o + 1), ll[: o + 1], prem], y[: o + 1])
        phi, _ = ar1(res, t[: o + 1])
        pj = lu[j] - (b1[0] + b1[1] * ll[j])
        em.append(y[j] - (b[0] + b[1] * ll[j] + b[2] * pj + phi ** H * res[-1]))
        drift = (y[o] - y[o - 12]) / max(t[o] - t[o - 12], 1)
        er.append(y[j] - y[o] - drift * H)
    if len(em) < 12:
        return None
    rm, rr = float(np.sqrt(np.mean(np.square(em)))), float(np.sqrt(np.mean(np.square(er))))
    return dict(rmse=rm, rmse_rw=rr, skill=1 - rm / rr, n=len(em))


def simulate(R, st1, g, shock=0.0, n=N_SIM, H=HORIZON, seed=7):
    rng = np.random.default_rng(seed)
    h = np.arange(1, H + 1)
    ll = R["ll_T"] + np.log1p(g) / 12 * h
    prem_det = R["prem_T"] + np.log1p(shock) * h / H
    nu, e = np.zeros(n), np.full(n, R["e_T"])
    NU, E = np.zeros((n, H)), np.zeros((n, H))
    for i in range(H):
        nu = st1["phi"] * nu + st1["sig"] * rng.standard_normal(n)
        e = R["phi"] * e + R["sig"] * rng.standard_normal(n)
        NU[:, i], E[:, i] = nu, e
    prem = prem_det[None, :] + NU
    beta = rng.multivariate_normal(R["params"], R["cov"], n)
    lp = beta[:, [0]] + beta[:, [1]] * ll[None, :] + beta[:, [2]] * prem + E
    usd = np.exp(st1["a"] + st1["b"] * ll[None, :] + prem)
    return np.exp(lp), usd


# ─────────────────────────── plotting kit ───────────────────────────
class Meta:
    footer = ""
    sample = ""


def add_brand(fig, size):
    """SA Invest logo + name, top-right of every image."""
    from matplotlib.patches import FancyBboxPatch
    fw, fh = size
    h = .068                                    # logo height as fraction of figure height
    x_right = .975
    logo = None
    if LOGO_PATH.exists():
        try:
            logo = plt.imread(str(LOGO_PATH))
        except Exception as e:
            print(f"logo unreadable ({e}); using text mark")
    if logo is not None:
        ar = logo.shape[1] / logo.shape[0]
        w = min(h * fh / fw * ar, .16)
        x0 = x_right - w - .006
        fig.add_artist(FancyBboxPatch((x0 - .006, .915 - .004), w + .012, h + .008, boxstyle="round,pad=0,rounding_size=.006",
                                      transform=fig.transFigure, fc="#f4f6fa", ec="none", alpha=.96))
        ax = fig.add_axes([x0, .915, w, h]); ax.imshow(logo); ax.axis("off"); ax.set_zorder(10)
        tx = x0 - .014
    else:
        w = h * fh / fw
        x0 = x_right - w
        fig.add_artist(FancyBboxPatch((x0, .915), w, h, boxstyle="round,pad=0,rounding_size=.008",
                                      transform=fig.transFigure, fc=BLUE, ec="none"))
        fig.text(x0 + w / 2, .915 + h / 2, "SA", ha="center", va="center", fontsize=17, fontweight="bold", color=BG)
        tx = x0 - .014
    fig.text(tx, .915 + h / 2 + .006, BRAND_NAME.upper(), ha="right", va="center", fontsize=15,
             fontweight="bold", color=FG)
    fig.text(tx, .915 + h / 2 - .022, "INVESTMENT RESEARCH", ha="right", va="center", fontsize=7.5, color=MUTED)


def canvas(title, nr, nc, sub=None, size=(14, 8), ratios=None, left=.055):
    fig = plt.figure(figsize=size)
    gs = fig.add_gridspec(nr, nc, hspace=.42, wspace=.24, left=left, right=.975,
                          top=.845, bottom=.085, width_ratios=ratios)
    fig.text(.055, .955, title, fontsize=21, fontweight="bold", color=FG, ha="left", va="top")
    if sub:
        fig.text(.055, .905, sub, fontsize=11.5, color=MUTED, ha="left", va="top")
    fig.add_artist(plt.Line2D([.055, .975], [.875, .875], color=BLUE, lw=1.6, alpha=.8))
    add_brand(fig, size)
    return fig, gs


def save(fig, name):
    fig.text(.975, .022, Meta.footer, fontsize=8, color=MUTED, ha="right")
    OUT.mkdir(exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def draw_table(ax, header, rows, col_x, colors=None, fs=11.5):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False)
    ax.set_facecolor(BG)
    n = len(rows) + 1
    h = 1 / n
    for hd, x in zip(header, col_x):
        ax.text(x, 1 - h / 2, hd, ha="center", va="center", color=MUTED, fontsize=fs - 1.5, fontweight="bold")
    ax.plot([0, 1], [1 - h] * 2, color=GRID, lw=1.2)
    for i, r in enumerate(rows):
        y = 1 - h * (i + 1.5)
        for j, (v, x) in enumerate(zip(r, col_x)):
            c = colors[i][j] if colors and colors[i][j] else FG
            ax.text(x, y, v, ha="center", va="center", color=c, fontsize=fs,
                    fontweight="bold" if j in (0,) else "normal")
        ax.plot([0, 1], [y - h / 2] * 2, color=GRID, lw=.4)


def last_label(ax, x, y, txt, color):
    ax.scatter([x], [y], s=46, color=color, zorder=5, edgecolor=BG)
    ax.annotate(txt, (x, y), xytext=(-8, 10), textcoords="offset points", ha="right", color=color,
                fontsize=9.5, fontweight="bold")


# ─────────────────────────── figures ───────────────────────────
def fig_dashboard(R, base):
    names = list(R)
    fig, gs = canvas("STEEL CHAIN · EQUILIBRIUM MONITOR", 1, 2, ratios=[1.85, 1],
                     sub=f"Position vs fundamental value (USD × Liquidity)  ·  as of {lab(max(r['t_T'] for r in R.values()))}")
    ax = fig.add_subplot(gs[0, 0])
    hdr = ["Product", "Actual", "Equilibrium", "Gap", "Z-score", "Pctile", "Signal", "12M base", "R²"]
    cx = [.07, .19, .31, .42, .51, .60, .74, .90, .98]
    rows, cols = [], []
    for p in names:
        r = R[p]
        sg, sc = signal(r["z"])
        b = base[p]
        rows.append([PRODUCTS[p], fmt_price(r["price"]), fmt_price(r["eqp"]), f"{r['gap']:+.1%}",
                     f"{r['z']:+.2f}", f"{r['pct']:.0%}", sg, f"{b:+.1%}", f"{r['r2']:.2f}"])
        cols.append([COLORS[p], None, None, sc, sc, None, sc, CHEAP if b > 0 else RICH, None])
    draw_table(ax, hdr, rows, cx, cols, fs=11)

    ax2 = fig.add_subplot(gs[0, 1])
    order = sorted(names, key=lambda p: R[p]["z"])
    zs = [R[p]["z"] for p in order]
    ax2.axvspan(-1, 1, color=MUTED, alpha=.12)
    ax2.axvspan(1, 4, color=RICH, alpha=.08); ax2.axvspan(-4, -1, color=CHEAP, alpha=.08)
    ax2.barh([PRODUCTS[p] for p in order], zs, color=[signal(z)[1] if abs(z) >= 1 else MUTED for z in zs],
             height=.55)
    for i, z in enumerate(zs):
        ax2.text(z + (.08 if z >= 0 else -.08), i, f"{z:+.2f}", va="center",
                 ha="left" if z >= 0 else "right", fontweight="bold", fontsize=11)
    for v in (-2, -1, 0, 1, 2):
        ax2.axvline(v, color=FG if v == 0 else MUTED, lw=1 if v == 0 else .7, ls="-" if v == 0 else ":")
    lim = max(3, max(abs(z) for z in zs) + .6)
    ax2.set_xlim(-lim, lim)
    ax2.set_title("Z-score  (+ rich / − cheap)")
    ax2.grid(False)
    return save(fig, "01_dashboard.png")


def fig_zscores(R, macro, st1):
    fig, gs = canvas("Z-SCORE MONITOR", 2, 3, sub="Standardised deviation from equilibrium · bands at ±1σ / ±2σ")
    items = [(PRODUCTS[p], R[p]["sub"].t.values, R[p]["sub"].z.values, COLORS[p]) for p in R]
    zp = ((macro.prem - macro.prem.mean()) / macro.prem.std(ddof=1)).values
    items.append(("USD premium vs liquidity", macro.t.values, zp, AMBER))
    for i, (nm, t, z, c) in enumerate(items):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        ts = pd.Series(z, index=t).reindex(np.arange(t.min(), t.max() + 1))
        t, z = ts.index.values, ts.values
        ax.axhspan(-1, 1, color=MUTED, alpha=.10)
        for v in (-2, 2):
            ax.axhline(v, color=RICH, lw=.8, ls=":")
        for v in (-1, 1):
            ax.axhline(v, color=AMBER, lw=.8, ls=":")
        ax.axhline(0, color=FG, lw=.8, alpha=.6)
        ax.plot(t, z, color=c, lw=1.8)
        ax.fill_between(t, z, 1, where=z > 1, color=RICH, alpha=.45, interpolate=True)
        ax.fill_between(t, z, -1, where=z < -1, color=CHEAP, alpha=.45, interpolate=True)
        last_label(ax, t[-1], z[-1], f"{z[-1]:+.2f}", signal(z[-1])[1] if abs(z[-1]) >= 1 else FG)
        ax.set_title(nm)
        ax.set_ylim(min(-3, z.min() - .3), max(3, z.max() + .3))
        tfmt(ax)
    return save(fig, "02_zscores.png")


def fig_equilibrium(R):
    fig, gs = canvas("ACTUAL vs EQUILIBRIUM", 2, 3, sub="Fitted fair value with ±1σ band · gap in % of equilibrium")
    for i, p in enumerate(R):
        r = R[p]; s = fullidx(r["sub"])
        sc, u = unit(r["price"])
        ax = fig.add_subplot(gs[i // 3, i % 3])
        lo, hi = s.fair * np.exp(-r["sd"]), s.fair * np.exp(r["sd"])
        ax.fill_between(s.t, lo / sc, hi / sc, color=COLORS[p], alpha=.14, label="±1σ")
        ax.plot(s.t, s.fair / sc, color=COLORS[p], lw=1.6, ls="--", label="Equilibrium")
        ax.plot(s.t, s.price / sc, color=FG, lw=2, label="Actual")
        c = signal(r["z"])[1]
        last_label(ax, s.t.iloc[-1], r["price"] / sc, f"{r['gap']:+.1%}", c)
        ax.set_title(f"{PRODUCTS[p]}  ·  Z {r['z']:+.2f}")
        ax.set_ylabel(u)
        tfmt(ax)
    ax = fig.add_subplot(gs[1, 2]); ax.axis("off")
    h, l = fig.axes[0].get_legend_handles_labels()
    ax.legend(h, l, loc="center", fontsize=11)
    return save(fig, "03_equilibrium.png")


def fig_macro(macro, st1):
    fig, gs = canvas("DRIVERS · DOLLAR IS A FUNCTION OF LIQUIDITY", 2, 2,
                     sub=f"Stage 1:  ln USD = {st1['a']:.2f} + {st1['b']:.2f}·ln LIQ   (R² {st1['r2']:.2f})  ·  premium = USD beyond liquidity")
    sc, u = unit(macro.usd.iloc[-1])
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(macro.t, macro.usd / sc, color=CHEAP, lw=2, label="USD actual")
    ax.plot(macro.t, macro.usd_fit / sc, color=AMBER, lw=1.6, ls="--", label="Liquidity-implied USD")
    ax.fill_between(macro.t, macro.usd / sc, macro.usd_fit / sc, where=macro.usd > macro.usd_fit,
                    color=RICH, alpha=.3, interpolate=True)
    ax.fill_between(macro.t, macro.usd / sc, macro.usd_fit / sc, where=macro.usd <= macro.usd_fit,
                    color=CHEAP, alpha=.3, interpolate=True)
    ax.set_title("USD vs liquidity-implied USD"); ax.set_ylabel(u); ax.legend(loc="upper left"); tfmt(ax)

    ax = fig.add_subplot(gs[0, 1])
    pr = (np.exp(macro.prem) - 1) * 100
    ax.fill_between(macro.t, pr, 0, where=pr >= 0, color=RICH, alpha=.5, interpolate=True)
    ax.fill_between(macro.t, pr, 0, where=pr < 0, color=CHEAP, alpha=.5, interpolate=True)
    ax.plot(macro.t, pr, color=FG, lw=1.2)
    sd = (np.exp(st1["prem_sd"]) - 1) * 100
    for v in (-sd, sd):
        ax.axhline(v, color=AMBER, ls=":", lw=.9)
    last_label(ax, macro.t.iloc[-1], pr.iloc[-1], f"{pr.iloc[-1]:+.1f}%", RICH if pr.iloc[-1] > 0 else CHEAP)
    ax.set_title("Dollar premium over liquidity (%)"); tfmt(ax)

    ax = fig.add_subplot(gs[1, 0])
    yu = (macro.usd / macro.usd.shift(12) - 1) * 100
    yl = (np.exp(macro.log_liq - macro.log_liq.shift(12)) - 1) * 100
    ax.plot(macro.t, yu, color=CHEAP, lw=2, label="USD YoY %")
    ax.plot(macro.t, yl, color=AMBER, lw=2, label="Liquidity YoY %")
    ax.set_title("Year-over-year growth"); ax.legend(loc="upper left"); tfmt(ax)

    ax = fig.add_subplot(gs[1, 1])
    sca = ax.scatter(macro.log_liq, macro.log_usd, c=macro.t, cmap="cool", s=22)
    xs = np.linspace(macro.log_liq.min(), macro.log_liq.max(), 50)
    ax.plot(xs, st1["a"] + st1["b"] * xs, color=AMBER, lw=1.8)
    ax.scatter(macro.log_liq.iloc[-1], macro.log_usd.iloc[-1], s=90, color=RICH, edgecolor=FG, zorder=5)
    ax.set_xlabel("ln Liquidity"); ax.set_ylabel("ln USD"); ax.set_title("Long-run relation")
    return save(fig, "04_macro_drivers.png")


def fig_diagnostics(R):
    fig, gs = canvas("MODEL DIAGNOSTICS & VALIDATION", 2, 3, size=(14, 8.4),
                     sub="HAC errors · 95% CI · error-correction model (ECM) · 6M-ahead backtest on realised drivers vs naive trend")
    names = list(R)
    xs = np.arange(len(names))
    for k, (key, ci, ttl) in enumerate([("b_l", "ci_l", "β Liquidity (total effect)"),
                                        ("b_u", "ci_u", "β USD premium (pure dollar shock)")]):
        ax = fig.add_subplot(gs[0, k])
        for i, p in enumerate(names):
            b, c = R[p][key], R[p][ci]
            ax.errorbar(i, b, yerr=[[b - c[0]], [c[1] - b]], fmt="o", color=COLORS[p], ms=9, capsize=5, lw=2)
            ax.text(i, c[1], f" {b:.2f}", va="bottom", ha="center", fontsize=9, color=FG)
        ax.axhline(0, color=MUTED, lw=.8)
        ax.set_xticks(xs); ax.set_xticklabels([PRODUCTS[p] for p in names], fontsize=8.5, rotation=15)
        ax.set_title(ttl, fontsize=10.5)
    ax = fig.add_subplot(gs[0, 2])
    w = .38
    for i, p in enumerate(names):
        bt = R[p].get("bt")
        if not bt:
            continue
        ax.bar(i - w / 2, bt["rmse"] * 100, w, color=COLORS[p])
        ax.bar(i + w / 2, bt["rmse_rw"] * 100, w, color=MUTED, alpha=.6)
        ax.text(i - w / 2, bt["rmse"] * 100, f"{bt['rmse'] * 100:.0f}", ha="center", va="bottom", fontsize=8.5)
        ax.text(i + w / 2, bt["rmse_rw"] * 100, f"{bt['rmse_rw'] * 100:.0f}", ha="center", va="bottom", fontsize=8.5, color=MUTED)
    ax.set_xticks(xs); ax.set_xticklabels([PRODUCTS[p] for p in names], fontsize=8.5, rotation=15)
    ax.set_title(f"{BT_H}M-ahead RMSE %  (colour = model, grey = naive)", fontsize=10.5)
    ax = fig.add_subplot(gs[1, :])
    hdr = ["Product", "N", "R²", "Durbin-Watson", "Eng-Granger p", "Resid σ", "ECM λ (t-stat)", "ECM half-life (m)", f"{BT_H}M skill vs naive"]
    cx = [.055, .15, .24, .35, .47, .58, .71, .84, .95]
    rows, cols = [], []
    for p in names:
        r = R[p]; eg = r["p_eg"]; e = r.get("ecm"); bt = r.get("bt")
        rows.append([PRODUCTS[p], str(r["n"]), f"{r['r2']:.3f}", f"{r['dw']:.2f}",
                     "n/a" if np.isnan(eg) else f"{eg:.3f}", f"{(np.exp(r['sd']) - 1):.1%}",
                     f"{e['lam']:.2f} ({e['t_lam']:.1f})" if e else "n/a",
                     (f"{e['half']:.1f}" if np.isfinite(e["half"]) else "∞") if e else "n/a",
                     f"{bt['skill']:+.0%}" if bt else "n/a"])
        cols.append([COLORS[p], None, None, AMBER if r["dw"] < 1 else None,
                     None if np.isnan(eg) else (CHEAP if eg < .10 else AMBER), None,
                     (CHEAP if e["t_lam"] < -2 else AMBER) if e else None, None,
                     (CHEAP if bt["skill"] > 0 else RICH) if bt else None])
    draw_table(ax, hdr, rows, cx, cols, fs=11)
    return save(fig, "08_diagnostics.png")


def fig_fan(R, st1):
    fig, gs = canvas("12-MONTH FORECAST FAN", 2, 3,
                     sub="Base case: liquidity grows at trailing-12M pace · USD derived from liquidity · bands P10–P90 / P25–P75")
    first = None
    for i, p in enumerate(R):
        r = R[p]
        sc, u = unit(r["price"])
        ax = fig.add_subplot(gs[i // 3, i % 3])
        sub = r["sub"].tail(36)
        ax.plot(sub.t, sub.price / sc, color=FG, lw=2)
        sim = r["sim"][0]
        x = np.r_[r["t_T"], r["t_T"] + np.arange(1, HORIZON + 1)]
        q = np.percentile(sim, [10, 25, 50, 75, 90], axis=0) / sc
        q = np.c_[np.full((5, 1), r["price"] / sc), q]
        ax.fill_between(x, q[0], q[4], color=COLORS[p], alpha=.16)
        ax.fill_between(x, q[1], q[3], color=COLORS[p], alpha=.32)
        ax.plot(x, q[2], color=COLORS[p], lw=2.2, ls="--")
        ax.axvline(r["t_T"], color=MUTED, ls=":", lw=1)
        med = q[2, -1] * sc / r["price"] - 1
        ax.set_title(f"{PRODUCTS[p]}  ·  P50 {med:+.0%}  [{q[0, -1] * sc / r['price'] - 1:+.0%} … {q[4, -1] * sc / r['price'] - 1:+.0%}]",
                     fontsize=10.5)
        ax.set_ylabel(u)
        tfmt(ax, 12, full=True)
        if first is None:
            first = p
    ax = fig.add_subplot(gs[1, 2])
    r = R[first]
    usd = r["sim"][1]
    base = np.exp(st1["a"] + st1["b"] * r["ll_T"] + r["prem_T"])
    sc, u = unit(base)
    x = np.r_[r["t_T"], r["t_T"] + np.arange(1, HORIZON + 1)]
    q = np.percentile(usd, [10, 25, 50, 75, 90], axis=0) / sc
    q = np.c_[np.full((5, 1), base / sc), q]
    ax.fill_between(x, q[0], q[4], color=CHEAP, alpha=.16)
    ax.fill_between(x, q[1], q[3], color=CHEAP, alpha=.32)
    ax.plot(x, q[2], color=CHEAP, lw=2.2, ls="--")
    ax.set_title(f"Implied USD  ·  P50 {q[2, -1] / q[2, 0] - 1:+.0%}", fontsize=10.5)
    ax.set_ylabel(u); tfmt(ax, 12, full=True)
    return save(fig, "07_forecast_fan.png")


def draw_cells(ax, header, rows, col_x, fs=11.5, hl=None, label_colors=None):
    """rows: list of lists; cell = str or (main, sub, color)."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False); ax.set_facecolor(BG)
    n = len(rows) + 1
    h = 1 / n
    if hl is not None:
        ax.axvspan(hl[0], hl[1], color=BLUE, alpha=.08)
    for hd, x in zip(header, col_x):
        ax.text(x, 1 - h / 2, hd, ha="center", va="center", color=MUTED, fontsize=fs - 1, fontweight="bold")
    ax.plot([0, 1], [1 - h] * 2, color=GRID, lw=1.2)
    for i, r in enumerate(rows):
        y = 1 - h * (i + 1.5)
        for j, (v, x) in enumerate(zip(r, col_x)):
            if isinstance(v, tuple):
                ax.text(x, y + h * .13, v[0], ha="center", va="center", color=FG, fontsize=fs, fontweight="bold")
                ax.text(x, y - h * .2, v[1], ha="center", va="center", color=v[2] or MUTED, fontsize=fs - 1.5)
            else:
                lc = (label_colors[i] if label_colors and label_colors[i] else MUTED) if j == 0 else FG
                ax.text(x, y, v, ha="center", va="center", color=lc, fontsize=fs - (1 if j == 0 else 0),
                        fontweight="bold" if j == 0 else "normal")
        ax.plot([0, 1], [y - h / 2] * 2, color=GRID, lw=.4)


def fig_scen_table(R, st1, g_base):
    fig, gs = canvas("NEXT-YEAR SCENARIO TABLE · 12M AHEAD", 1, 1, size=(14, 8.2),
                     sub=f"Liquidity drives USD (stage 1); premium shock = USD beyond liquidity-implied · Base liquidity = trailing-12M pace (+{g_base:.0%})")
    ax = fig.add_subplot(gs[0, 0])
    names = list(R)
    r0 = R[names[0]]
    base_usd = np.exp(st1["a"] + st1["b"] * r0["ll_T"] + r0["prem_T"])
    hdr = [""] + [sc[0] for sc in SCENARIOS] + ["Base P10–P90"]
    cx = [.085, .225, .35, .475, .60, .725, .90]
    gl = [(g if g is not None else g_base) for _, g, _ in SCENARIOS]
    rows = [["Liquidity growth"] + [f"{g:+.0%}" for g in gl] + [""],
            ["USD premium shock"] + [f"{sh:+.0%}" for _, _, sh in SCENARIOS] + [""]]
    usd_cells = []
    for g, (_, _, sh) in zip(gl, SCENARIOS):
        u = expected(r0, st1, g, sh)[1]
        usd_cells.append((fmt_price(u), f"{u / base_usd - 1:+.0%}", AMBER))
    rows.append(["Implied USD"] + usd_cells + [""])
    for p in names:
        r = R[p]
        cells = []
        for g, (_, _, sh) in zip(gl, SCENARIOS):
            pr = expected(r, st1, g, sh)[0]
            ch = pr / r["price"] - 1
            cells.append((fmt_price(pr), f"{ch:+.0%}", CHEAP if ch >= 0 else RICH))
        q = np.percentile(r["sim"][0][:, -1], [10, 50, 90])
        cells.append((fmt_price(q[1]), f"{q[0] / r['price'] - 1:+.0%} … {q[2] / r['price'] - 1:+.0%}", MUTED))
        rows.append([PRODUCTS[p]] + cells)
    draw_cells(ax, hdr, rows, cx, fs=12, hl=(.29, .41), label_colors=[None, None, None] + [COLORS[p] for p in names])
    return save(fig, "06_scenario_table.png")


def parity_calc(prices_w):
    out = {}
    for tgt in PARITY_OUTPUTS:
        if tgt not in prices_w:
            continue
        o = prices_w[tgt]
        legs, series = {}, {}
        for inp in PARITY_INPUTS:
            if inp not in prices_w:
                continue
            i = prices_w[inp]
            idx = o.index.intersection(i.index)
            if len(idx) < 18:
                continue
            r = o[idx] / i[idx]
            k = (pd.Series(PARITY_K[(inp, tgt)], index=idx) if (inp, tgt) in PARITY_K
                 else r.rolling(PARITY_CAL, min_periods=12).median().shift(1))
            par = (i[idx] * k).dropna()
            if par.empty or idx[-1] != o.index.max():
                continue
            lg = np.log(o[par.index] / par)
            now = float(par.iloc[-1])
            z = float((np.log(o.iloc[-1] / now) - lg.mean()) / lg.std(ddof=1)) if lg.std(ddof=1) > 0 else 0.0
            legs[inp] = dict(par=now, gap=float(o.iloc[-1] / now - 1), z=z)
            series[inp] = par
        if not legs:
            continue
        D = pd.DataFrame(series)
        blend = D.median(axis=1)
        lg = np.log(o[blend.index] / blend).dropna()
        bn = float(np.median([v["par"] for v in legs.values()]))
        out[tgt] = dict(legs=legs, blend=blend, lo=D.min(axis=1), hi=D.max(axis=1), actual=float(o.iloc[-1]),
                        par=bn, gap=float(o.iloc[-1] / bn - 1),
                        z=float((np.log(o.iloc[-1] / bn) - lg.mean()) / lg.std(ddof=1)))
    return out


def fig_parity(P, prices_w):
    fig, gs = canvas("COST PARITY · REBAR & BEAM FROM FEEDSTOCK", 2, 2, size=(14, 8.2),
                     sub="Parity = feedstock price × conversion ratio (trailing-24M median unless PARITY_K is set) · blended = median of the three")
    outs = list(P)
    for k, tgt in enumerate(outs[:2]):
        d = P[tgt]; o = prices_w[tgt]
        ax = fig.add_subplot(gs[0, k])
        full = np.arange(d["blend"].index.min(), o.index.max() + 1)
        sc, u = unit(o.iloc[-1])
        ax.fill_between(full, d["lo"].reindex(full) / sc, d["hi"].reindex(full) / sc, color=COLORS[tgt], alpha=.16, label="Range of 3 parities")
        ax.plot(full, d["blend"].reindex(full) / sc, color=COLORS[tgt], lw=1.8, ls="--", label="Blended parity")
        ax.plot(full, o.reindex(full) / sc, color=FG, lw=2, label="Actual")
        c = signal(d["z"])[1] if abs(d["z"]) >= 1 else FG
        last_label(ax, o.index.max(), d["actual"] / sc, f"{d['gap']:+.1%}", c)
        ax.set_title(f"{PRODUCTS[tgt]}  ·  gap {d['gap']:+.1%}  ·  z {d['z']:+.1f}"); ax.set_ylabel(u)
        tfmt(ax)
        if k == 0:
            ax.legend(loc="upper left", fontsize=8.5)
    ax = fig.add_subplot(gs[1, :])
    hdr = ["Product", "Actual", "From Billet", "From Bloom", "From Sponge Iron", "Blended parity", "Gap", "Gap z"]
    cx = [.07, .19, .32, .46, .60, .73, .85, .95]
    rows, cols = [], []
    for tgt in outs:
        d = P[tgt]
        row, col = [PRODUCTS[tgt], fmt_price(d["actual"])], [COLORS[tgt], None]
        for inp in PARITY_INPUTS:
            L = d["legs"].get(inp)
            row.append(f"{fmt_price(L['par'])}\n{L['gap']:+.1%}" if L else "n/a")
            col.append((RICH if L["gap"] > 0 else CHEAP) if L else None)
        sg = signal(d["z"])[1] if abs(d["z"]) >= 1 else None
        row += [fmt_price(d["par"]), f"{d['gap']:+.1%}", f"{d['z']:+.2f}"]
        col += [None, sg, sg]
        rows.append(row); cols.append(col)
    draw_table(ax, hdr, rows, cx, cols, fs=12)
    return save(fig, "05_cost_parity.png")


def fig_chain(R, prices_w):
    fig, gs = canvas("VALUE-CHAIN SPREADS & CO-MOVEMENT", 2, 2,
                     sub="Price ratios along the chain with ±1σ / ±2σ bands · correlation of equilibrium residuals")
    pairs = [("rebar", "billet", "Rebar / Billet"), ("beam", "billet", "Beam / Billet"),
             ("billet", "sponge_iron", "Billet / Sponge Iron")]
    k = 0
    for a, b, nm in pairs:
        if a not in prices_w or b not in prices_w:
            continue
        ax = fig.add_subplot(gs[k // 2, k % 2]); k += 1
        ratio = (prices_w[a] / prices_w[b]).dropna()
        mu, sd = ratio.mean(), ratio.std(ddof=1)
        z_last = (ratio.iloc[-1] - mu) / sd
        last_v, last_t = ratio.iloc[-1], ratio.index[-1]
        ratio = ratio.reindex(np.arange(ratio.index.min(), ratio.index.max() + 1))
        for m_, c_ in ((1, AMBER), (2, RICH)):
            ax.axhspan(mu + (m_ - 1) * sd, mu + m_ * sd, color=c_, alpha=.07)
            ax.axhspan(mu - m_ * sd, mu - (m_ - 1) * sd, color=c_, alpha=.07)
        ax.axhline(mu, color=FG, lw=.9)
        ax.plot(ratio.index, ratio.values, color=BLUE, lw=2)
        last_label(ax, last_t, last_v, f"{last_v:.2f}  (z {z_last:+.1f})",
                   signal(z_last)[1] if abs(z_last) >= 1 else FG)
        ax.set_title(nm); tfmt(ax)
    ax = fig.add_subplot(gs[1, 1])
    E = pd.DataFrame({p: R[p]["sub"].set_index("t")["e"] for p in R}).dropna()
    C = E.corr().values
    ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
    n = len(E.columns)
    ax.set_xticks(range(n)); ax.set_xticklabels([PRODUCTS[p] for p in E.columns], rotation=20, fontsize=8.5)
    ax.set_yticks(range(n)); ax.set_yticklabels([PRODUCTS[p] for p in E.columns], fontsize=8.5)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=10, color="black" if abs(C[i, j]) < .6 else "white")
    ax.set_title("Residual correlation"); ax.grid(False)
    return save(fig, "09_value_chain.png")


def fig_seasonality(prices_w):
    rows = {}
    for p in PRODUCTS:
        if p not in prices_w:
            continue
        s = np.log(prices_w[p].dropna())
        lr = s.diff()[s.index.to_series().diff() == 1].dropna()
        if len(lr) < 24:
            continue
        yr = lr.index // 12
        dm = lr - lr.groupby(yr).transform("mean")
        cnt = lr.groupby(yr).transform("count")
        dm = dm[cnt >= 6]
        rows[p] = dm.groupby(dm.index % 12).mean().reindex(range(12)) * 100
    if not rows:
        return None
    M = pd.DataFrame(rows).T
    fig, gs = canvas("SEASONALITY", 1, 1, left=.105, sub="Average monthly return minus that year's mean monthly return (%, by Jalali month)")
    ax = fig.add_subplot(gs[0, 0])
    vmax = max(np.nanmax(np.abs(M.values)), .5)
    cmap = LinearSegmentedColormap.from_list("sea", ["#2ee59d", "#162238", "#ff5d73"])
    ax.imshow(M.values, cmap=cmap, norm=TwoSlopeNorm(0, -vmax, vmax), aspect="auto")
    ax.set_xticks(range(12)); ax.set_xticklabels(MONTHS)
    ax.set_yticks(range(len(M))); ax.set_yticklabels([PRODUCTS[p] for p in M.index])
    for i in range(M.shape[0]):
        for j in range(12):
            v = M.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=10.5, fontweight="bold")
    ax.grid(False); ax.tick_params(length=0)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return save(fig, "10_seasonality.png")


def fetch_global():
    try:
        import jdatetime
        import yfinance as yf
        df = yf.download("HRC=F", start="2017-01-01", interval="1mo", progress=False, auto_adjust=True)
        s = df["Close"]
        s = s.iloc[:, 0] if isinstance(s, pd.DataFrame) else s
        s = s.dropna()
        t = [jdatetime.date.fromgregorian(date=d.date()).year * 12 + jdatetime.date.fromgregorian(date=d.date()).month - 1
             for d in s.index]
        g = pd.Series(s.values, index=t)
        return g[~g.index.duplicated()]
    except Exception as e:
        print(f"global series skipped ({e})")
        return None


def fig_global(prices_w, macro, g):
    if g is None or len(g) < 24:
        return None
    usd = macro.set_index("t")["usd"]
    dom = {p: (prices_w[p] / usd).dropna() for p in prices_w}
    idx = g.index
    for p in dom:
        idx = idx.intersection(dom[p].index)
    if len(idx) < 24:
        return None
    fig, gs = canvas("GLOBAL LINKAGE · HRC FUTURES", 1, 2, sub="Domestic prices in USD terms vs global hot-rolled coil (rebased 100) · lead-lag correlation of monthly returns",
                     ratios=[1.5, 1])
    ax = fig.add_subplot(gs[0, 0])
    for p in dom:
        d = dom[p].reindex(idx)
        ax.plot(idx, d / d.iloc[0] * 100, color=COLORS[p], lw=1.5, label=PRODUCTS[p])
    gg = g.reindex(idx)
    ax.plot(idx, gg / gg.iloc[0] * 100, color=FG, lw=2.6, label="Global HRC")
    ax.set_title("Index (first common month = 100)"); ax.legend(ncol=3, loc="upper left"); tfmt(ax)
    ax = fig.add_subplot(gs[0, 1])
    lags = [0, 1, 2, 3, 4]
    gr = np.log(g).diff()
    M = np.full((len(dom), len(lags)), np.nan)
    for i, p in enumerate(dom):
        dr = np.log(dom[p]).diff()
        for j, k in enumerate(lags):
            M[i, j] = pd.concat([dr, gr.shift(k)], axis=1).dropna().corr().iloc[0, 1]
    ax.imshow(M, cmap="RdBu_r", vmin=-.6, vmax=.6, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.2f}", ha="center", va="center", fontsize=10.5,
                    color="black" if abs(M[i, j]) < .4 else "white")
    ax.set_xticks(range(len(lags))); ax.set_xticklabels([f"lag {k}m" for k in lags], fontsize=9)
    ax.set_yticks(range(len(dom))); ax.set_yticklabels([PRODUCTS[p] for p in dom], fontsize=9)
    ax.set_title("Global leads domestic by k months"); ax.grid(False)
    return save(fig, "11_global_linkage.png")


# ─────────────────────────── telegram ───────────────────────────
def tg_text(token, chat, text):
    requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                  data={"chat_id": chat, "text": text}, timeout=30)


def tg_album(token, chat, paths, caption):
    paths = [str(p) for p in paths if p]
    k = max(1, -(-len(paths) // 10))
    size = -(-len(paths) // k)                      # balanced albums (≤10 photos each)
    for c in range(0, len(paths), size):
        chunk = paths[c:c + size]
        files, media = {}, []
        for i, p in enumerate(chunk):
            files[f"f{i}"] = open(p, "rb")
            m = {"type": "photo", "media": f"attach://f{i}"}
            if c == 0 and i == 0:
                m["caption"] = caption
            media.append(m)
        for attempt in range(3):
            try:
                for f in files.values():
                    f.seek(0)
                r = requests.post(f"https://api.telegram.org/bot{token}/sendMediaGroup",
                                  data={"chat_id": chat, "media": json.dumps(media)}, files=files, timeout=120)
                if r.ok:
                    break
                print("telegram:", r.status_code, r.text[:200])
            except Exception as e:
                print("telegram error:", e)
            time.sleep(4)
        for f in files.values():
            f.close()


# ─────────────────────────── main ───────────────────────────
def run(args):
    set_style()
    prices = load_prices()
    usd = update_usd()
    macro, st1, liq_at = build_macro(usd, load_liquidity())

    R = {}
    for p in PRODUCTS:
        r = fit_product(prices[prices["product"] == p][["t", "price"]], macro)
        if r:
            R[p] = r
    if not R:
        raise SystemExit("Not enough overlapping data (need ≥24 months per product)")

    for p in R:
        R[p]["ecm"] = fit_ecm(R[p]["sub"])
        R[p]["bt"] = backtest(prices[prices["product"] == p][["t", "price"]], macro)

    tN = macro.t.iloc[-1]
    g_base = float(np.exp(liq_at(tN) - liq_at(tN - 12)) - 1)
    base = {}
    for i, p in enumerate(R):
        R[p]["sim"] = simulate(R[p], st1, g_base, 0.0, seed=11)
        base[p] = float(np.median(R[p]["sim"][0][:, -1]) / R[p]["price"] - 1)

    prices_w = {p: prices[prices["product"] == p].set_index("t")["price"].sort_index() for p in R}
    t_last = max(r["t_T"] for r in R.values())
    t_first = min(R[p]["sub"].t.iloc[0] for p in R)
    Meta.footer = (f"{BRAND_NAME} · Steel Equilibrium Monitor · sample {lab(t_first)}–{lab(t_last)} · OLS-HAC({HAC_LAGS}) · "
                   f"{N_SIM:,} sims · {dt.date.today().isoformat()}")

    P = parity_calc(prices_w)
    paths = [
        fig_dashboard(R, base), fig_zscores(R, macro, st1), fig_equilibrium(R), fig_macro(macro, st1),
        fig_parity(P, prices_w) if P else None, fig_scen_table(R, st1, g_base), fig_fan(R, st1),
        fig_diagnostics(R), fig_chain(R, prices_w), fig_seasonality(prices_w),
    ]
    if not args.no_global:
        paths.append(fig_global(prices_w, macro, fetch_global()))
    paths = [p for p in paths if p]
    print("figures:", [str(p) for p in paths])

    token, chat = os.getenv("BOT_TOKEN"), os.getenv("CHAT_ID")
    if args.no_send or not (token and chat):
        print("Telegram skipped (no creds or --no-send)")
        return
    tg_album(token, chat, paths, f"{BRAND_NAME} · Steel Equilibrium Monitor · {lab(t_last)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-send", action="store_true")
    ap.add_argument("--no-global", action="store_true")
    args = ap.parse_args()
    try:
        run(args)
    except BaseException as e:
        import traceback
        traceback.print_exc()
        token, chat = os.getenv("BOT_TOKEN"), os.getenv("CHAT_ID")
        if token and chat and not args.no_send:
            try:
                tg_text(token, chat, f"Steel agent failed: {type(e).__name__}: {str(e)[:300]}")
            except Exception:
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
