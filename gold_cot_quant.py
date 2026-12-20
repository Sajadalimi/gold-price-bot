#!/usr/bin/env python3
"""
SA Invest — Gold COT Quant & Weekly Forecast Agent
===================================================
Data   : CFTC Disaggregated Futures-Only (COMEX Gold) + GC=F daily prices (yfinance)
Output : 4 branded images -> Telegram album (BOT_TOKEN / CHAT_ID)
Method :
  1) Positioning analytics : net position, %OI, 1w/4w change, COT Index (Williams), rolling z-score,
     concentration, Long/Short ratio, Open Interest regime.
  2) Forecast of next-week gold return (Friday-release close -> next Friday close), strictly no look-ahead:
       - Ridge multi-factor regression on vol-normalised return (lambda picked by forward-chaining CV)
       - Kernel (Nadaraya-Watson) analog model on Managed-Money z / Swap z
       - Adaptive ensemble weights (trailing OOS skill) + rolling calibration shrinkage (slope in [0,1])
       - EWMA (RiskMetrics) volatility + empirical OOS standardised-residual quantiles -> fan chart, P(up)
  3) Walk-forward validation : OOS IC (Spearman), hit-rate (binomial test), OOS R2, strategy vs buy&hold,
     Newey-West t-stats of drivers.
Usage  : python gold_cot_quant.py          (live)
         python gold_cot_quant.py --demo   (synthetic data, offline render test)
Not investment advice. Weekly return prediction has low signal-to-noise: the agent reports its own
out-of-sample skill so the forecast is always shown with its honest confidence level.
"""
import os
import sys
import datetime as dt
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle

import sa_common as sa
from sa_common import BG, PANEL, FG, MUTED, GRID, RICH, CHEAP, AMBER, BLUE
from sa_common import fa as _fa_legacy

_MPL = tuple(int(x) for x in matplotlib.__version__.split(".")[:2])
_NATIVE_RTL = (_MPL >= (3, 11)) if os.getenv("FA_RAW") is None else os.getenv("FA_RAW") == "1"


def ltr(t):
    """Keep dates / numbers left-to-right inside Persian lines (Unicode LTR isolate)."""
    return f"\u2066{t}\u2069" if _NATIVE_RTL else str(t)


def fa(t):
    """matplotlib >= 3.11 does complex-text layout itself (re-ordering again would flip Persian)."""
    return str(t) if _NATIVE_RTL else _fa_legacy(t)

warnings.filterwarnings("ignore")

# ─────────────────────────────── CONFIG ────────────────────────────────────
BOT_TOKEN = os.getenv("BOT_TOKEN")
CHAT_ID = os.getenv("CHAT_ID")
START_YEAR = int(os.getenv("COT_START_YEAR", "2007"))
LOOKBACK_W = 156            # 3y window for COT Index / z-score
MIN_TRAIN = 260             # ~5y minimum training sample before the first OOS forecast
LAMS = [20, 100, 400, 1500, 6000]
EMBARGO = 2                 # weeks between last training obs and the forecast obs
COST_RT = 0.0003            # round-trip cost assumption for the signal strategy
CAPTION_CHANNEL = "t.me/GoldSAinvest"
CACHE = Path("cache/gold_cot.csv")
MARKET_KEYWORD = "GOLD - COMMODITY EXCHANGE INC."
GOLD = "#f7d070"
PURPLE = "#b48ead"

CATS = [  # key, Persian label, column keyword
    ("prod", "تولیدکنندگان", "prod_merc"),
    ("swap", "سواپ‌دیلرها", "swap"),
    ("mm", "صندوق‌های مدیریت‌شده", "m_money"),
    ("other", "سایر بزرگ‌ها", "other_rept"),
    ("nonrep", "معامله‌گران خرد", "nonrept"),
]
FEATS = ["mm_lz", "mm_z", "mm_d4", "mm_dl1", "mm_res", "sw_z", "sw_lz", "sw_res", "pr_sz", "pr_res", "ot_z", "ot_d4",
         "nr_z", "oi_d4", "mm_i6", "com_i", "ls_i", "season"]
FEAT_LABEL = {"mm_lz": "MM long z", "mm_z": "MM net z", "mm_d4": "MM net Δ4w", "mm_dl1": "MM buying flow 1w", "mm_res": "MM flow ex-price", "sw_res": "Swap flow ex-price",
              "pr_res": "Producer flow ex-price",
              "sw_z": "Swap net z", "sw_lz": "Swap long z", "pr_sz": "Producer short z", "ot_z": "Other net z",
              "ot_d4": "Other net Δ4w", "nr_z": "Retail net z", "oi_d4": "Open Interest Δ4w", "mm_i6": "MM COT Index 6M",
              "com_i": "Commercials COT Idx", "ls_i": "Large Specs COT Idx", "season": "Seasonality (month)"}
FEAT_GROUP = {"mm_lz": "Managed Money", "mm_z": "Managed Money", "mm_d4": "Managed Money", "mm_dl1": "Managed Money", "mm_res": "Managed Money", "sw_res": "Swap Dealers", "pr_res": "Producers",
              "sw_z": "Swap Dealers", "sw_lz": "Swap Dealers", "pr_sz": "Producers", "ot_z": "Other Rept.",
              "ot_d4": "Other Rept.", "nr_z": "Retail", "oi_d4": "Open Interest", "mm_i6": "Managed Money",
              "com_i": "Commercials", "ls_i": "Large Specs", "season": "Seasonality"}
ROLE_FA = {"prod": "هجینگ تولید/مصرف فیزیکی", "swap": "طرف مقابل مشتریان (هج OTC)",
           "mm": "سفته‌باز مدیریت‌شده / روندگرا", "other": "نهادهای بزرگ دیگر", "nonrep": "معامله‌گران کوچک / خرد"}


# ───────────────────────────── DATA LAYER ──────────────────────────────────
def _find_col(cols, include, exclude=("pct", "change", "traders", "conc", "_old", "_other")):
    for c in cols:
        cl = c.lower()
        if all(k in cl for k in include) and not any(k in cl for k in exclude):
            return c
    return None


def load_cot_real():
    import cot_reports as cot
    now_y = dt.datetime.utcnow().year
    cached = None
    years = list(range(START_YEAR, now_y + 1))
    if CACHE.exists():
        cached = pd.read_csv(CACHE, parse_dates=["_date"])
        if cached["_date"].min().year <= START_YEAR + 1:      # cache covers the full history -> refresh recent years only
            years = [now_y - 1, now_y]
        else:                                                  # older cache (shorter history) -> rebuild everything
            cached = None
    frames = []
    for y in years:
        try:
            print(f"COT {y} ...")
            frames.append(cot.cot_year(year=y, cot_report_type="disaggregated_fut"))
        except Exception as e:
            print(f"  skip {y}: {e}")
    if not frames and cached is None:
        raise RuntimeError("no COT data downloaded")
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    out = []
    if len(df):
        g = df[df["Market_and_Exchange_Names"].str.contains(MARKET_KEYWORD, na=False)].copy()
        g = g[g["Market_and_Exchange_Names"] == g["Market_and_Exchange_Names"].value_counts().idxmax()]
        dcol = next(c for c in ["Report_Date_as_YYYY-MM-DD", "Report_Date_as_MM_DD_YYYY", "As_of_Date_In_Form_YYMMDD"]
                    if c in g.columns)
        g["_date"] = pd.to_datetime(g[dcol], errors="coerce")
        cols = list(g.columns)
        res = pd.DataFrame({"_date": g["_date"]})
        oi = _find_col(cols, ["open_interest", "all"]) or _find_col(cols, ["open_interest"])
        res["oi"] = pd.to_numeric(g[oi], errors="coerce")
        for key, _, kw in CATS:
            lc = _find_col(cols, [kw, "positions_long", "_all"])
            sc = _find_col(cols, [kw, "positions_short", "_all"])
            print(f"  {key}: {lc} / {sc}")
            res[f"{key}_long"] = pd.to_numeric(g[lc], errors="coerce")
            res[f"{key}_short"] = pd.to_numeric(g[sc], errors="coerce")
        for nm, col in [("conc4l", "Conc_Gross_LE_4_TDR_Long_All"), ("conc4s", "Conc_Gross_LE_4_TDR_Short_All"),
                        ("conc8l", "Conc_Gross_LE_8_TDR_Long_All"), ("conc8s", "Conc_Gross_LE_8_TDR_Short_All")]:
            res[nm] = pd.to_numeric(g[col], errors="coerce") if col in g.columns else np.nan
        out.append(res)
    if cached is not None:
        out.insert(0, cached)
    res = pd.concat(out, ignore_index=True).dropna(subset=["_date"])
    res = res.sort_values("_date").drop_duplicates("_date", keep="last").reset_index(drop=True)
    CACHE.parent.mkdir(exist_ok=True)
    res.to_csv(CACHE, index=False)
    res = res.set_index("_date")
    for key, _, _ in CATS:
        res[f"{key}_net"] = res[f"{key}_long"] - res[f"{key}_short"]
    return res


def load_prices_real():
    import yfinance as yf
    df = yf.download("GC=F", start=f"{START_YEAR - 1}-06-01", interval="1d", progress=False, auto_adjust=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    px = df["Close"].dropna().astype(float)
    px.index = pd.to_datetime(px.index).tz_localize(None)
    return px


def demo_data():
    rng = np.random.default_rng(7)
    dates = pd.date_range("2007-01-02", "2026-12-15", freq="W-TUE")
    n = len(dates)
    lat = np.zeros(n)
    for i in range(1, n):
        lat[i] = 0.93 * lat[i - 1] + rng.normal(0, 0.35)
    oi = 420000 + 30000 * np.sin(np.arange(n) / 40) + rng.normal(0, 9000, n)
    d = pd.DataFrame(index=dates)
    d["oi"] = oi
    base = {"prod": (-0.00, 0.03), "swap": (-0.45, 0.05), "mm": (0.27, 0.16), "other": (0.12, 0.05),
            "nonrep": (0.05, 0.02)}
    for k, (m, s) in base.items():
        sgn = 1 if k in ("mm", "other") else (-1 if k == "swap" else 0)
        net = (m + s * (lat * sgn + rng.normal(0, .3, n))) * oi
        gross = 0.35 * oi
        d[f"{k}_long"] = gross + net / 2
        d[f"{k}_short"] = gross - net / 2
        d[f"{k}_net"] = net
    for nm, v in [("conc4l", 24), ("conc4s", 39), ("conc8l", 33), ("conc8s", 57)]:
        d[nm] = v + rng.normal(0, 1, n)
    days = pd.bdate_range("2006-06-01", "2026-12-18")
    ret = rng.normal(0.0003, 0.0095, len(days))
    wk = pd.Series(lat, index=dates).reindex(days, method="ffill").fillna(0).values
    ret += -0.0006 * (wk - np.roll(wk, 5))   # tiny contrarian effect
    px = pd.Series(1200 * np.exp(np.cumsum(ret)), index=days)
    px = px * (3677.9 / px.iloc[-1])
    return d, px


# ─────────────────────────── FEATURE ENGINEERING ───────────────────────────
def rz(s, w=LOOKBACK_W, minp=52):
    return (s - s.rolling(w, min_periods=minp).mean()) / s.rolling(w, min_periods=minp).std()


def asof_px(px, dates, mask_future=True):
    dates = pd.DatetimeIndex(dates)
    s = px.reindex(px.index.union(dates)).ffill().reindex(dates)
    if mask_future:
        s[dates > px.index[-1]] = np.nan
    return s


def cot_index(s, w=LOOKBACK_W):
    """Williams COT Index: (net - lowest) / (highest - lowest) * 100 (MarketBulls: 6-month and 36-month windows)."""
    mp = 13 if w <= 52 else 52
    lo, hi = s.rolling(w, min_periods=mp).min(), s.rolling(w, min_periods=mp).max()
    return (s - lo) / (hi - lo).replace(0, np.nan) * 100


def build_dataset(cot, px):
    D = cot.copy()
    D["com_net"] = D["prod_net"] + D["swap_net"]          # Legacy "Commercials"  ≈ producers + swap dealers
    D["ls_net"] = D["mm_net"] + D["other_net"]            # Legacy "Large speculators" ≈ managed money + other reportables
    tue = D.index
    rel = tue + pd.Timedelta(days=3)       # Friday release (data are as-of Tuesday)
    nxt = tue + pd.Timedelta(days=10)      # following Friday
    lr = np.log(px).diff()
    sig_d = np.sqrt((lr ** 2).ewm(alpha=0.06, adjust=False, min_periods=20).mean() * 5)   # weekly σ (RiskMetrics)
    D["p_tue"] = asof_px(px, tue).values
    D["p_rel"] = asof_px(px, rel, mask_future=False).values
    D["p_nxt"] = asof_px(px, nxt).values
    D["sig_rel"] = asof_px(sig_d, rel, mask_future=False).values
    D["y"] = np.log(D["p_nxt"] / D["p_rel"])
    for k, _, _ in CATS:
        D[f"{k}_pct"] = D[f"{k}_net"] / D["oi"] * 100
        D[f"{k}_z"] = rz(D[f"{k}_net"])
        D[f"{k}_idx"] = cot_index(D[f"{k}_net"])
        D[f"{k}_idx6"] = cot_index(D[f"{k}_net"], 26)
        D[f"{k}_oishare"] = (D[f"{k}_long"] + D[f"{k}_short"]) / (2 * D["oi"]) * 100
    for k in ("com", "ls"):
        D[f"{k}_idx"] = cot_index(D[f"{k}_net"])
        D[f"{k}_idx6"] = cot_index(D[f"{k}_net"], 26)
    for k, _, _ in CATS:
        D[f"{k}_lz"] = rz(D[f"{k}_long"] / D["oi"])
        D[f"{k}_sz"] = rz(D[f"{k}_short"] / D["oi"])
    D["mm_z"] = rz(D["mm_pct"])
    D["mm_d4"] = rz(D["mm_pct"].diff(4))
    D["mm_dl1"] = rz(D["mm_long"].diff() / D["oi"] * 100)
    D["sw_z"] = rz(D["swap_pct"])
    D["pr_sz"] = D["prod_sz"]
    D["sw_lz"] = D["swap_lz"]
    D["ot_z"] = rz(D["other_pct"])
    D["ot_d4"] = rz(D["other_pct"].diff(4))
    D["nr_z"] = rz(D["nonrep_pct"])
    D["oi_d4"] = rz(np.log(D["oi"] / D["oi"].shift(4)))
    D["ret_w"] = np.log(D["p_tue"] / D["p_tue"].shift(1))
    for k, nm in (("mm", "mm_res"), ("swap", "sw_res"), ("prod", "pr_res")):   # flow not explained by this week's price move
        dn = D[f"{k}_net"].diff() / D["oi"] * 100
        beta = (dn.rolling(LOOKBACK_W, min_periods=52).cov(D["ret_w"]) /
                D["ret_w"].rolling(LOOKBACK_W, min_periods=52).var()).shift(1)
        D[nm] = rz((dn - beta * D["ret_w"]).rolling(4).sum())
    D["ys"] = D["y"] / D["sig_rel"]
    D["mm_i6"] = (D["mm_idx6"] - 50) / 29
    D["com_i"] = (D["com_idx"] - 50) / 29
    D["ls_i"] = (D["ls_idx"] - 50) / 29
    mth = np.array([(d + pd.Timedelta(days=10)).month for d in D.index])     # month of the forecast week
    ysv = D["ys"].values
    season = np.full(len(D), np.nan)
    for i in range(len(D)):                                                     # past-only seasonal mean (no look-ahead)
        j = np.arange(0, max(i - EMBARGO + 1, 0))
        j = j[(mth[j] == mth[i]) & ~np.isnan(ysv[j])]
        if len(j) >= 12:
            season[i] = ysv[j].mean()
    D["season"] = season
    return D


# ─────────────────────────────── MODELS ────────────────────────────────────
def ridge_fit(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    ym = y.mean()
    beta = np.linalg.solve(Z.T @ Z + lam * np.eye(X.shape[1]), Z.T @ (y - ym))
    return mu, sd, ym, beta


def ridge_pred(m, X):
    mu, sd, ym, beta = m
    return ym + ((X - mu) / sd) @ beta


def pick_lam(X, y):
    n = len(X)
    folds = np.array_split(np.arange(n), 4)[1:]
    best, best_err = LAMS[-1], np.inf
    for lam in LAMS:
        err, cnt = 0.0, 0
        for f in folds:
            tr = np.arange(0, max(f[0] - EMBARGO, 0))
            if len(tr) < 80:
                continue
            m = ridge_fit(X[tr], y[tr], lam)
            err += np.sum((y[f] - ridge_pred(m, X[f])) ** 2)
            cnt += len(f)
        if cnt and err / cnt < best_err:
            best, best_err = lam, err / cnt
    return best


def kernel_pred(Xk, y, x0, bw=0.8, shrink_k=30.0):
    d2 = ((Xk - x0) ** 2).sum(1)
    w = np.exp(-0.5 * d2 / bw ** 2)
    sw = w.sum()
    if sw < 1e-9:
        return 0.0
    neff = sw ** 2 / (w ** 2).sum()
    return float((w * y).sum() / sw * neff / (neff + shrink_k))


def logit_fit(X, y, lam=60.0, it=25):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z1 = np.column_stack([np.ones(len(X)), (X - mu) / sd])
    w = np.zeros(Z1.shape[1]); R = lam * np.eye(len(w)); R[0, 0] = 0
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(Z1 @ w, -30, 30)))
        g = Z1.T @ (p - y) + R @ w
        H = (Z1.T * (p * (1 - p))) @ Z1 + R + 1e-6 * np.eye(len(w))
        w = w - np.linalg.solve(H, g)
    return mu, sd, w


def logit_pred(m, x):
    mu, sd, w = m
    return float(1 / (1 + np.exp(-np.clip(w[0] + ((x - mu) / sd) @ w[1:], -30, 30))))


def fit_predict(Xtr, ytr, x0):
    """All three models use COT features only and return the *excess* signal (drift removed)."""
    lam = pick_lam(Xtr, ytr)
    m = ridge_fit(Xtr, ytr, lam)
    pr = float(ridge_pred(m, x0[None, :])[0]) - m[2]
    ki = [FEATS.index("mm_z"), FEATS.index("sw_z")]
    pk = kernel_pred(Xtr[:, ki], ytr - ytr.mean(), x0[ki])
    base = float((ytr > 0).mean())
    pl = logit_pred(logit_fit(Xtr, (ytr > 0).astype(float)), x0) - base
    return pr, pk, pl, m, lam


def walk_forward(D):
    n = len(D)
    X = D[FEATS].values
    ys = D["ys"].values
    fv = ~np.isnan(X).any(1)
    yv = ~np.isnan(ys)
    pr, pk, pl = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    ok = np.where(fv & yv)[0]
    if len(ok) <= MIN_TRAIN:
        raise RuntimeError("not enough history for walk-forward")
    first = ok[MIN_TRAIN]
    info = {}
    for i in range(first, n):
        if not fv[i]:
            continue
        tr = np.where(fv & yv & (np.arange(n) <= i - EMBARGO))[0]
        if len(tr) < MIN_TRAIN:
            continue
        a, b, c, m, lam = fit_predict(X[tr], ys[tr], X[i])
        pr[i], pk[i], pl[i] = a, b, c
        if i == n - 1:
            info = {"model": m, "lam": lam, "x": X[i]}
    # adaptive ensemble + rolling calibration (only past, fully-realised observations)
    ens, w_r, bcal = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    final = np.full(n, np.nan)
    for i in range(first, n):
        if np.isnan(pr[i]):
            continue
        past = np.arange(max(first, i - 104), i - EMBARGO + 1)
        past = past[~np.isnan(pr[past]) & yv[past]]
        if len(past) >= 26:
            m0 = np.mean(ys[past] ** 2)
            sr = max(0.0, 1 - np.mean((ys[past] - pr[past]) ** 2) / m0)
            sk = max(0.0, 1 - np.mean((ys[past] - pk[past]) ** 2) / m0)
            wr = (sr + .01) / (sr + sk + .02)
        else:
            wr = 0.5
        ens[i] = wr * pr[i] + (1 - wr) * pk[i]
        w_r[i] = wr
        pc = np.arange(max(first, i - 156), i - EMBARGO + 1)
        pc = pc[~np.isnan(ens[pc]) & yv[pc]]
        if len(pc) >= 26 and (ens[pc] ** 2).sum() > 0:
            bcal[i] = float(np.clip((ens[pc] * ys[pc]).sum() / (ens[pc] ** 2).sum(), 0, 1))
        else:
            bcal[i] = 0.5
        final[i] = bcal[i] * ens[i]
    D = D.copy()
    D["pl"] = pl
    D["pr"], D["pk"], D["ens"], D["w_r"], D["b"], D["mu_s"] = pr, pk, ens, w_r, bcal, final
    D["mu"] = D["mu_s"] * D["sig_rel"]
    return D, info


def ols_hac(X, y, L=4):
    n = len(y)
    Z = np.column_stack([np.ones(n), X])
    XtXi = np.linalg.inv(Z.T @ Z)
    beta = XtXi @ Z.T @ y
    u = y - Z @ beta
    S = (Z * u[:, None]).T @ (Z * u[:, None])
    for l in range(1, L + 1):
        w = 1 - l / (L + 1)
        G = (Z[l:] * u[l:, None]).T @ (Z[:-l] * u[:-l, None])
        S += w * (G + G.T)
    V = XtXi @ S @ XtXi
    return beta, beta / np.sqrt(np.diag(V))


def validate(D):
    o = D.dropna(subset=["ens", "y", "sig_rel"]).copy()
    o["raw"] = o["ens"] * o["sig_rel"]                    # raw COT signal in return units
    ic, ic_p = stats.spearmanr(o["raw"], o["y"])
    hits = (np.sign(o["raw"]) == np.sign(o["y"]))
    hit = float(hits.mean())
    hit_p = stats.binomtest(int(hits.sum()), len(o), 0.5).pvalue
    om = o.dropna(subset=["mu"])
    r2 = 1 - np.sum((om["y"] - om["mu"]) ** 2) / np.sum((om["y"] - om["y"].expanding().mean().shift(1).fillna(0)) ** 2)
    pos = np.sign(o["raw"])
    pnl = pos * o["y"] - COST_RT * pos.diff().abs().fillna(0)
    sharpe = pnl.mean() / pnl.std() * np.sqrt(52) if pnl.std() > 0 else np.nan
    bh = o["y"]
    sh_bh = bh.mean() / bh.std() * np.sqrt(52)
    ic52 = stats.spearmanr(o["raw"].tail(52), o["y"].tail(52))[0]
    rolling_ic = o["raw"].rolling(52, min_periods=26).corr(o["y"])
    rolling_hit = hits.astype(float).rolling(52, min_periods=26).mean()
    o["bin"] = pd.qcut(o["raw"], 5, labels=False, duplicates="drop")
    cal = o.groupby("bin").agg(pred=("raw", "mean"), real=("y", "mean"), n=("y", "size"))
    tr = D.dropna(subset=FEATS + ["ys"])
    beta, t = ols_hac(tr[FEATS].values, tr["ys"].values)
    zres = ((om["y"] - om["mu"]) / om["sig_rel"]).tail(400)
    n_act = int((om["mu"].abs() > 1e-9).sum())
    return dict(o=o, ic=ic, ic_p=ic_p, hit=hit, hit_p=hit_p, r2=r2, sharpe=sharpe, sh_bh=sh_bh, ic52=ic52,
                rolling_ic=rolling_ic, rolling_hit=rolling_hit, pnl=pnl, bh=bh, cal=cal, nw_beta=beta[1:],
                nw_t=t[1:], zres=zres.values, n=len(o), n_act=n_act)


def live_forecast(D, V, info, px):
    last = D.iloc[-1]
    p0 = float(px.iloc[-1])
    sig = float(last["sig_rel"]) if not np.isnan(last["sig_rel"]) else float(D["sig_rel"].dropna().iloc[-1])
    mu = float(last["mu"])
    zr = V["zres"]
    qs = {k: np.quantile(zr, v) for k, v in {"lo95": .025, "lo80": .10, "lo50": .25, "hi50": .75, "hi80": .90,
                                             "hi95": .975}.items()}
    p_up = float((zr > -mu / sig).mean())
    cs = last["w_r"]
    m, x = info["model"], info["x"]
    contrib = m[3] * ((x - m[0]) / m[1]) * sig * 100 * cs      # % points of weekly return
    gc = {}
    for f, v in zip(FEATS, contrib):
        gc[FEAT_GROUP[f]] = gc.get(FEAT_GROUP[f], 0.0) + float(v)
    raw = float(last["ens"])
    raw_pct = raw * sig * 100
    raw_dir = "bull" if raw > 0 else "bear"
    agree = int(sum(np.sign(v) == np.sign(raw) for v in (last["pr"], last["pk"], last["pl"])))
    ratio = mu / sig
    direction = "bull" if ratio > 0.12 else ("bear" if ratio < -0.12 else "flat")
    if V["ic_p"] < 0.01 and V["ic52"] > 0:
        conf = 3
    elif V["ic_p"] < 0.10 and V["ic52"] > -0.05:
        conf = 2
    else:
        conf = 1
    return dict(p0=p0, sig=sig, mu=mu, q=qs, p_up=p_up, contrib=contrib, gc=gc, agree=agree, raw_pct=raw_pct, raw_dir=raw_dir, ratio=ratio, direction=direction,
                conf=conf, b=float(last["b"]), w_r=float(last["w_r"]), pr=float(last["pr"]), pk=float(last["pk"]), pl=float(last["pl"]))


# ───────────────────────────── DRAWING HELPERS ─────────────────────────────
def fmt_k(v, d=0):
    return f"{v:+,.{d}f}"


def card(ax, x, y, w, h, title, value, sub=None, color=FG):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.02", transform=ax.transAxes,
                                fc=PANEL, ec=GRID, lw=1))
    ax.text(x + w / 2, y + h * .80, title, ha="center", va="center", color=MUTED, fontsize=9.5,
            transform=ax.transAxes)
    ax.text(x + w / 2, y + h * .46, value, ha="center", va="center", color=color, fontsize=19,
            fontweight="bold", transform=ax.transAxes)
    if sub:
        ax.text(x + w / 2, y + h * .14, sub, ha="center", va="center", color=MUTED, fontsize=8.5,
                transform=ax.transAxes)


def kpi_row(ax, items):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False)
    n = len(items)
    gap = .012
    w = (1 - gap * (n - 1)) / n
    for i, it in enumerate(items):
        card(ax, i * (w + gap), 0, w, 1, *it)


def takeaway(ax, lines, title="خلاصه تحلیل"):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False)
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=.03", transform=ax.transAxes,
                                fc=PANEL, ec=BLUE, lw=1.2))
    ax.text(.985, .86, fa(title), ha="right", va="center", color=GOLD, fontsize=12.5, fontweight="bold")
    step = .74 / max(len(lines), 1)
    for i, ln in enumerate(lines):
        ax.text(.985, .70 - i * step, fa("• " + ln), ha="right", va="center", color=FG, fontsize=11.2)


def style_dates(ax, step=4):
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %y"))
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=step))


def cc(v):
    return CHEAP if v > 0 else (RICH if v < 0 else FG)


# ───────────────────────────────── IMAGES ──────────────────────────────────
def img_positioning(D, px, last_date):
    L = D.iloc[-1]
    P = D.iloc[-2]
    w3 = D.tail(LOOKBACK_W)
    oi_chg1 = (L["oi"] / P["oi"] - 1) * 100
    oi_chg4 = (L["oi"] / D["oi"].iloc[-5] - 1) * 100
    oi_pct = (D["oi"].tail(LOOKBACK_W) <= L["oi"]).mean() * 100
    price = float(px.iloc[-1])
    wk = (price / float(px.iloc[-6]) - 1) * 100
    mm_ls = L["mm_long"] / L["mm_short"]
    fig, gs = sa.canvas("GOLD · COT POSITIONING", 3, 2, sub=fa(f"گزارش CFTC به تاریخ {last_date:%Y-%m-%d}  |  فیوچرز طلا COMEX"),
                        size=(14, 10), hratios=[.5, 1.35, 1.15])
    gs.update(right=.925)
    kpi_row(fig.add_subplot(gs[0, :]), [
        ("Gold (GC=F)", f"\\${price:,.0f}", f"{wk:+.2f}% 1W", cc(wk)),
        ("Open Interest", f"{L['oi']:,.0f}", f"{oi_chg1:+.2f}% 1W | {oi_chg4:+.1f}% 4W", cc(oi_chg1)),
        ("Managed Money net", fmt_k(L["mm_net"]), f"{L['mm_pct']:+.1f}% of OI", cc(L["mm_net"])),
        ("COT Index (MM, 3Y)", f"{L['mm_idx']:.0f}/100", f"z = {L['mm_z']:+.2f}",
         RICH if L["mm_idx"] >= 80 else (CHEAP if L["mm_idx"] <= 20 else FG)),
        ("MM Long/Short", f"{mm_ls:.2f}", f"OI percentile {oi_pct:.0f}%", FG),
        ("Top-4 traders L / S", f"{L['conc4l']:.0f}% / {L['conc4s']:.0f}%", "share of OI", FG),
    ])
    # price + OI
    ax = fig.add_subplot(gs[1, :])
    pxx = px[px.index >= w3.index[0]]
    ax.plot(pxx.index, pxx.values, color=GOLD, lw=1.7, label="Gold price")
    ax.set_ylabel("USD / oz", color=GOLD)
    ax2 = ax.twinx()
    ax2.fill_between(w3.index, w3["oi"] / 1e3, color=BLUE, alpha=.22, step="mid", label="Open Interest")
    ax2.plot(w3.index, w3["oi"] / 1e3, color=BLUE, lw=1.1, alpha=.9)
    ax2.set_ylabel("Open Interest (k contracts)", color=BLUE)
    ax2.set_ylim(w3["oi"].min() / 1e3 * .75, w3["oi"].max() / 1e3 * 1.08)
    ax2.grid(False); ax2.spines["right"].set_visible(True); ax2.spines["right"].set_color(GRID)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    ax.set_title("Price vs Open Interest (3Y)", loc="left")
    style_dates(ax)
    ax.annotate(f"\\${price:,.0f}", (pxx.index[-1], price), xytext=(-6, 22), textcoords="offset points", color=GOLD,
                fontsize=10, fontweight="bold", ha="right")
    # net positions
    ax = fig.add_subplot(gs[2, 0])
    for k, c, lab in [("mm", BLUE, "Managed Money"), ("swap", AMBER, "Swap Dealers"), ("other", PURPLE, "Other Rept."),
                      ("nonrep", MUTED, "Retail")]:
        ax.plot(w3.index, w3[f"{k}_net"] / 1e3, color=c, lw=1.5, label=lab)
    ax.axhline(0, color=FG, lw=.6, alpha=.5)
    ax.set_title("Net positions (k contracts)", loc="left"); ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, -.14), fontsize=8); style_dates(ax, 6)
    # MM long vs short
    ax = fig.add_subplot(gs[2, 1])
    ax.fill_between(w3.index, w3["mm_long"] / 1e3, color=CHEAP, alpha=.18)
    ax.fill_between(w3.index, w3["mm_short"] / 1e3, color=RICH, alpha=.18)
    ax.plot(w3.index, w3["mm_long"] / 1e3, color=CHEAP, lw=1.5, label="MM Long")
    ax.plot(w3.index, w3["mm_short"] / 1e3, color=RICH, lw=1.5, label="MM Short")
    ax3 = ax.twinx()
    ax3.plot(w3.index, w3["mm_long"] / w3["mm_short"], color=GOLD, lw=1.2, ls="--", label="L/S ratio")
    ax3.grid(False); ax3.set_ylabel("L/S ratio", color=GOLD)
    ax.set_title("MM gross long vs short (k)", loc="left"); ax.legend(loc="upper center", bbox_to_anchor=(.5, -.14), ncol=2, fontsize=8)
    style_dates(ax, 6)
    return sa.save(fig, "1_positioning.png")


def img_table(D, last_date):
    L, P, P4, P52 = D.iloc[-1], D.iloc[-2], D.iloc[-5], D.iloc[-53]
    fig, gs = sa.canvas("GOLD · BUY-SIDE MAP", 2, 2, sub=fa("پوزیشن خریداران (Long) هر دسته: حجم، سهم از OI، جریان هفتگی و z-score سه‌ساله"),
                        size=(14, 9.5), hratios=[1.05, 1.0])
    ax = fig.add_subplot(gs[0, :])
    hdr = ["Category", "Long", "Long % OI", "Δ Long 1W", "Δ Long 4W", "Long z (3Y)", "Net", "COT Idx"]
    colx = [.10, .28, .38, .49, .60, .71, .82, .93]
    rows, cols = [], []
    for k, lab, _ in CATS:
        l = L[f"{k}_long"]
        d1, d4 = l - P[f"{k}_long"], l - P4[f"{k}_long"]
        z = L[f"{k}_lz"]
        rows.append([fa(lab), f"{l:,.0f}", f"{l / L['oi'] * 100:.1f}%", fmt_k(d1), fmt_k(d4), f"{z:+.2f}",
                     fmt_k(L[f"{k}_net"]), f"{L[f'{k}_idx']:.0f}"])
        zc = AMBER if abs(z) > 1.5 else FG
        cols.append([None, None, None, cc(d1), cc(d4), zc, cc(L[f"{k}_net"]), None])
    sa.draw_table(ax, hdr, rows, colx, colors=cols, fs=11.5)
    # who the buyers are: share of total long contracts
    ax = fig.add_subplot(gs[1, 0])
    keys = [c[0] for c in CATS]
    def share(r):
        tot = sum(r[f"{k}_long"] for k in keys)
        return [r[f"{k}_long"] / tot * 100 for k in keys]
    sh = [share(L), share(P4), share(P52)]
    xs = np.arange(len(keys))
    for j, (v, lab, c, al) in enumerate(zip(sh, ["Now", "4W ago", "1Y ago"], [BLUE, AMBER, MUTED], [1, .8, .6])):
        ax.bar(xs + (j - 1) * .27, v, .26, color=c, alpha=al, label=lab)
    for i, v in enumerate(sh[0]):
        ax.text(i - .27 + .27, v + .8, f"{v:.0f}%", ha="center", color=FG, fontsize=9.5)
    ax.set_xticks(xs); ax.set_xticklabels([fa(c[1]).replace(" / ", "\n") if False else c[0].upper() for c in CATS])
    ax.set_ylim(0, max(max(v) for v in sh) * 1.25)
    ax.set_title("Who holds the long side (share of total long contracts)", loc="left"); ax.legend(loc="upper right", ncol=3)
    # long z-scores
    ax = fig.add_subplot(gs[1, 1])
    z = [L[f"{k}_lz"] for k in keys]
    ax.barh([c[0].upper() for c in CATS][::-1], z[::-1], color=[AMBER if abs(v) > 1.5 else BLUE for v in z[::-1]], alpha=.9)
    for i, v in enumerate(z[::-1]):
        ax.text(v + (.06 if v >= 0 else -.06), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right", color=FG)
    for g in (-2, -1, 1, 2):
        ax.axvline(g, color=GRID, lw=.8, ls=":")
    ax.axvline(0, color=FG, lw=.7); ax.set_xlim(-3, 3)
    ax.set_title("Long-side z-score by category (3Y, % of OI)", loc="left")
    return sa.save(fig, "2_buy_side_map.png")


def cat_behavior(D):
    out = []
    for k, lab, _ in CATS:
        dn = D[f"{k}_net"].diff() / D["oi"] * 100
        a = pd.concat([dn, D["ret_w"]], axis=1).dropna()
        contemp = a.corr().iloc[0, 1]
        b = pd.concat([D[f"{k}_z"], D["ys"]], axis=1).dropna()
        ic, p = stats.spearmanr(b.iloc[:, 0], b.iloc[:, 1])
        c = pd.concat([D[f"{k}_lz"], D["ys"]], axis=1).dropna()
        icl, pl = stats.spearmanr(c.iloc[:, 0], c.iloc[:, 1])
        out.append(dict(k=k, lab=lab, contemp=contemp, ic=ic, p=p, icl=icl, pl=pl))
    return out


def img_behavior(D):
    B = cat_behavior(D)
    fig, gs = sa.canvas("GOLD · WHO IS WHO IN COT", 2, 2, sub=fa("تفاوت بنیادی دسته‌ها: نقش ساختاری، رفتار واقعی و قدرت پیش‌بینی هر دسته"),
                        size=(14, 9.8), hratios=[1.0, 1.05], left=.07)
    names = [b["k"].upper() for b in B]
    ax = fig.add_subplot(gs[0, 0])
    v = [b["contemp"] for b in B]
    ax.bar(names, v, color=[CHEAP if x > 0 else RICH for x in v], alpha=.9)
    for i, x in enumerate(v):
        ax.text(i, x + (.015 if x >= 0 else -.015), f"{x:+.2f}", ha="center", va="bottom" if x >= 0 else "top", color=FG)
    ax.axhline(0, color=FG, lw=.7)
    ax.margins(y=.35)
    ax.set_title("Same-week: corr(Δ net position, gold return)", loc="left")
    ax.set_ylabel(">0 trend-chasing · <0 contrarian", color=MUTED, fontsize=8.5)
    ax = fig.add_subplot(gs[0, 1])
    xs = np.arange(len(B))
    for off, key, pk, lab, c in [(-.2, "ic", "p", "Net z → next week", BLUE), (.2, "icl", "pl", "Long z → next week", GOLD)]:
        vals = [b[key] for b in B]
        ax.bar(xs + off, vals, .38, color=c, alpha=.9, label=lab)
        for i, b in enumerate(B):
            star = "**" if b[pk] < .01 else ("*" if b[pk] < .05 else "")
            ax.text(i + off, vals[i] + (.004 if vals[i] >= 0 else -.004), f"{vals[i]:+.2f}{star}", ha="center",
                    va="bottom" if vals[i] >= 0 else "top", color=FG, fontsize=8.5)
    ax.set_xticks(xs); ax.set_xticklabels(names); ax.axhline(0, color=FG, lw=.7)
    ax.margins(y=.45)
    ax.set_title("Next-week rank IC (* p<.05, ** p<.01)", loc="left"); ax.legend(loc="lower right", ncol=2, fontsize=8)
    ax = fig.add_subplot(gs[1, :])
    hdr = ["Category", "Structural role", "corr(Δnet, ret)", "IC net z", "IC long z", "Measured behaviour"]
    colx = [.10, .31, .50, .62, .73, .89]
    rows, cols = [], []
    for b in B:
        beh = "تعقیب‌کننده روند" if b["contemp"] > .15 else ("ضدروند (کنترارین)" if b["contemp"] < -.15 else "مستقل از روند هفته")
        rows.append([fa(b["lab"]), fa(ROLE_FA[b["k"]]), f"{b['contemp']:+.2f}", f"{b['ic']:+.3f}", f"{b['icl']:+.3f}", fa(beh)])
        cols.append([None, MUTED, cc(b["contemp"]), CHEAP if b["p"] < .05 else None, CHEAP if b["pl"] < .05 else None, GOLD])
    sa.draw_table(ax, hdr, rows, colx, colors=cols, fs=10.5)
    return sa.save(fig, "3_category_behavior.png")


def img_forecast(D, V, F, px, last_date):
    fig, gs = sa.canvas("GOLD · NEXT-WEEK FORECAST", 3, 2,
                        sub=fa("جهت هفته آینده فقط از پوزیشن‌های COT: رگرسیون + لاجیت + z-score + مدل آنالوگ"),
                        size=(14, 10.5), hratios=[1.4, 1.05, .62], ratios=[1.7, 1], left=.17)
    p0, sig, mu = F["p0"], F["sig"], F["mu"]
    # fan chart
    ax = fig.add_subplot(gs[0, 0])
    hist = px.tail(150)
    ax.plot(hist.index, hist.values, color=GOLD, lw=1.7)
    x0 = hist.index[-1]
    xs = pd.date_range(x0, periods=8, freq="D")
    s = np.linspace(0, 1, len(xs))
    for (a, b), al in [(("lo95", "hi95"), .12), (("lo80", "hi80"), .20), (("lo50", "hi50"), .32)]:
        lo = p0 * np.exp(mu * s + sig * np.sqrt(s) * F["q"][a])
        hi = p0 * np.exp(mu * s + sig * np.sqrt(s) * F["q"][b])
        ax.fill_between(xs, lo, hi, color=BLUE, alpha=al, lw=0)
    mid = p0 * np.exp(mu * s)
    ax.plot(xs, mid, color=CHEAP if mu > 0 else RICH, lw=2.2, ls="--")
    tgt = p0 * np.exp(mu)
    ax.scatter([xs[-1]], [tgt], color=CHEAP if mu > 0 else RICH, s=55, zorder=5)
    ax.annotate(f"\\${tgt:,.0f}", (xs[-1], tgt), xytext=(8, 0), textcoords="offset points", color=FG, fontsize=11,
                fontweight="bold", va="center")
    ax.set_xlim(hist.index[-110], xs[-1] + pd.Timedelta(days=12))
    ax.set_title("Price & 1-week fan (50 / 80 / 95% bands)", loc="left"); style_dates(ax)
    ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(interval=1))
    # forecast card
    ax = fig.add_subplot(gs[0, 1])
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False)
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=.03", transform=ax.transAxes,
                                fc=PANEL, ec=GRID, lw=1))
    dtxt, dcol = {"bull": ("BULLISH", CHEAP), "bear": ("BEARISH", RICH), "flat": ("NEUTRAL", AMBER)}[F["direction"]]
    ax.text(.5, .91, "MODEL VIEW", ha="center", color=MUTED, fontsize=10)
    ax.text(.5, .80, dtxt, ha="center", color=dcol, fontsize=26, fontweight="bold")
    rl = {"bull": "Bullish", "bear": "Bearish"}[F["raw_dir"]]
    items = [("Calibrated view", f"{mu * 100:+.2f}%"), ("Raw COT lean", f"{rl} {F['raw_pct']:+.2f}%"),
             ("Target (Fri close)", f"\\${p0 * np.exp(mu):,.0f}"), ("P(up)", f"{F['p_up'] * 100:.0f}%"),
             ("80% range", f"\\${p0 * np.exp(mu + sig * F['q']['lo80']):,.0f} – \\${p0 * np.exp(mu + sig * F['q']['hi80']):,.0f}"),
             ("Weekly σ (EWMA)", f"{sig * 100:.2f}%"), ("Models agreeing", f"{F['agree']} / 3")]
    for i, (a, b) in enumerate(items):
        y = .67 - i * .082
        ax.text(.07, y, a, color=MUTED, fontsize=10, va="center")
        ax.text(.93, y, b, color=FG, fontsize=11, fontweight="bold", va="center", ha="right")
    conf_t = {1: "LOW", 2: "MEDIUM", 3: "HIGH"}[F["conf"]]
    conf_c = {1: RICH, 2: AMBER, 3: CHEAP}[F["conf"]]
    ax.text(.07, .08, "Model reliability", color=MUTED, fontsize=10, va="center")
    ax.text(.93, .08, conf_t, color=conf_c, fontsize=13, fontweight="bold", va="center", ha="right")
    # drivers by category (who is pushing the forecast)
    ax = fig.add_subplot(gs[1, 0])
    gcs = sorted(F["gc"].items(), key=lambda kv: kv[1])
    names = [k for k, _ in gcs]; vals = np.array([v for _, v in gcs])
    ax.barh(names, vals, color=[CHEAP if v > 0 else RICH for v in vals], alpha=.9)
    for i, v in enumerate(vals):
        ax.text(v + (.002 if v >= 0 else -.002), i, f"{v:+.3f}%", va="center", ha="left" if v >= 0 else "right", color=FG, fontsize=9.5)
    ax.axvline(0, color=FG, lw=.7)
    ax.set_title("Which category pushes next week (raw COT signal)", loc="left")
    lim = max(abs(vals).max() * 1.5, .01); ax.set_xlim(-lim, lim)
    # analog distribution
    ax = fig.add_subplot(gs[1, 1])
    cur = D["mm_z"].iloc[-1]
    an = D[(D["mm_z"] - cur).abs() < .5].dropna(subset=["y"])
    ys = an["y"].values * 100
    ax.hist(ys, bins=18, color=BLUE, alpha=.75, edgecolor=BG)
    ax.axvline(0, color=FG, lw=.8)
    ax.axvline(mu * 100, color=CHEAP if mu > 0 else RICH, lw=2, ls="--", label=f"Model {mu * 100:+.2f}%")
    ax.axvline(np.mean(ys), color=GOLD, lw=1.6, label=f"Analog mean {np.mean(ys):+.2f}%")
    ax.set_title(f"Analogs: MM z ≈ {cur:+.1f} (n={len(ys)}, up {np.mean(ys > 0) * 100:.0f}%)", loc="left")
    ax.legend(loc="upper right"); ax.set_xlabel("next-week return %")
    # takeaway
    ax = fig.add_subplot(gs[2, :])
    conf_fa = {1: "پایین", 2: "متوسط", 3: "بالا"}[F["conf"]]
    dir_fa = {"bull": "صعودی", "bear": "نزولی", "flat": "خنثی"}[F["direction"]]
    L = D.iloc[-1]
    lines = [
        f"سیگنال خام COT: {'صعودی' if F['raw_dir'] == 'bull' else 'نزولی'} ({F['raw_pct']:+.2f}%) | دیدگاه کالیبره‌شده: {dir_fa} | احتمال صعود {F['p_up'] * 100:.0f}%",
        f"خریداران صندوقی: Long = {L['mm_long'] / L['oi'] * 100:.1f}% از OI | z-score = {L['mm_lz']:+.2f} | COT Index = {L['mm_idx']:.0f}",
        f"اعتبار مدل {conf_fa}: همبستگی رتبه‌ای = {V['ic']:+.2f} | دقت جهت = {V['hit'] * 100:.0f}% | n = {V['n']} هفته",
    ]
    takeaway(ax, lines)
    return sa.save(fig, "4_forecast.png")


def img_validation(D, V):
    fig, gs = sa.canvas("GOLD · MODEL VALIDATION", 2, 2,
                        sub=fa("آزمون خارج از نمونه (Walk-Forward) — بدون نگاه به آینده"), size=(14, 9.5))
    o = V["o"]
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(o.index, V["pnl"].cumsum() * 100, color=CHEAP, lw=1.8, label=f"Raw-signal long/short (Sharpe {V['sharpe']:.2f})")
    ax.plot(o.index, V["bh"].cumsum() * 100, color=MUTED, lw=1.3, label=f"Buy & hold (Sharpe {V['sh_bh']:.2f})")
    ax.axhline(0, color=FG, lw=.5)
    ax.set_title("OOS cumulative log-return % (raw signal, cost incl.)", loc="left"); ax.legend(loc="upper left")
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(V["rolling_ic"].index, V["rolling_ic"], color=BLUE, lw=1.6, label="Rolling 52w correlation")
    ax.axhline(0, color=FG, lw=.6)
    ax2 = ax.twinx()
    ax2.plot(V["rolling_hit"].index, V["rolling_hit"] * 100, color=GOLD, lw=1.3, label="Rolling hit-rate %")
    ax2.axhline(50, color=GOLD, lw=.6, ls=":"); ax2.grid(False)
    ax.set_title("Stability: rolling IC & hit-rate", loc="left")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left")
    ax = fig.add_subplot(gs[1, 0])
    cal = V["cal"]
    x = np.arange(len(cal))
    ax.bar(x - .2, cal["pred"] * 100, .38, color=BLUE, label="Predicted")
    ax.bar(x + .2, cal["real"] * 100, .38, color=[CHEAP if v > 0 else RICH for v in cal["real"]], label="Realised")
    ax.set_xticks(x); ax.set_xticklabels([f"Q{i + 1}" for i in x])
    ax.axhline(0, color=FG, lw=.6)
    ax.set_title("Calibration by forecast quintile (% per week)", loc="left"); ax.legend(loc="upper left")
    ax = fig.add_subplot(gs[1, 1])
    hdr = ["Metric", "Value", "Verdict"]
    ok = lambda c: CHEAP if c else AMBER
    rows = [["Rank IC (raw signal)", f"{V['ic']:+.3f}", f"p = {V['ic_p']:.3f}"],
            ["Direction hit-rate", f"{V['hit'] * 100:.1f}%", f"p = {V['hit_p']:.3f}"],
            ["IC last 52w", f"{V['ic52']:+.3f}", "recent"],
            ["Calibrated OOS R²", f"{V['r2'] * 100:+.2f}%", "vs zero-mean"],
            ["Calibrated view active", f"{V['n_act']}", f"of {V['n']} weeks"]]
    cols = [[None, None, ok(V["ic_p"] < .05)], [None, None, ok(V["hit_p"] < .05)], [None, cc(V["ic52"]), None],
            [None, cc(V["r2"]), None], [None, None, None]]
    sa.draw_table(ax, hdr, rows, [.30, .62, .88], colors=cols, fs=11)
    ax.set_title("Out-of-sample scorecard", loc="left")
    ts = [f"{FEAT_LABEL[f]} {t:+.1f}" for f, t in zip(FEATS, V["nw_t"])]
    ax.text(.0, -.05, "Driver t-stats (Newey-West, in-sample):", fontsize=8, color=MUTED, transform=ax.transAxes)
    for r in range(4):
        ax.text(.0, -.10 - r * .05, " · ".join(ts[r * 5:(r + 1) * 5]), fontsize=7.8, color=MUTED, transform=ax.transAxes)
    return sa.save(fig, "5_validation.png")


GROUP_FA = {"Managed Money": "صندوق‌های مدیریت‌شده", "Swap Dealers": "سواپ‌دیلرها", "Producers": "تولیدکنندگان",
            "Other Rept.": "سایر بزرگ‌ها", "Retail": "معامله‌گران خرد", "Open Interest": "Open Interest",
            "Commercials": "کامرشال‌ها", "Large Specs": "سفته‌بازان بزرگ", "Seasonality": "فصلی‌بودن"}
GROUP_SHORT = {"Managed Money": "MM", "Swap Dealers": "Swap", "Producers": "Prod", "Other Rept.": "Other",
               "Retail": "Retail", "Open Interest": "OI", "Commercials": "Comm", "Large Specs": "LSpec",
               "Seasonality": "Season"}


MONTH_FA = ["ژانویه", "فوریه", "مارس", "آوریل", "مه", "ژوئن", "ژوئیه", "اوت", "سپتامبر", "اکتبر", "نوامبر", "دسامبر"]
NAME_FA = {k: lab for k, lab, _ in CATS}
NAME_FA.update(com="کامرشال‌ها", ls="سفته‌بازان بزرگ")


def season_info(D, last_date):
    """Average weekly return (%) of gold in the calendar month of the forecast week (history)."""
    dd = D.dropna(subset=["y"])
    m = (last_date + pd.Timedelta(days=10)).month
    sel = dd[[(d + pd.Timedelta(days=3)).month == m for d in dd.index]]
    return (float(sel["y"].mean() * 100) if len(sel) else 0.0), m


def summary_lines(D, V, F, last_date, px_date, lt=str):
    """Professional short Persian outlook: probable direction + reasons (used in the image and in the Telegram caption)."""
    L = D.iloc[-1]
    dir_fa = {"bull": "صعودی", "bear": "نزولی", "flat": "خنثی"}[F["direction"]]
    if F["conf"] == 1 and F["direction"] != "flat":
        dir_fa = "تمایل " + dir_fa
    conf_fa = {1: "پایین", 2: "متوسط", 3: "بالا"}[F["conf"]]
    p0, sig, q = F["p0"], F["sig"], F["q"]
    lo = p0 * np.exp(F["mu"] + sig * q["lo80"])
    hi = p0 * np.exp(F["mu"] + sig * q["hi80"])
    p_up = lt("%.0f%%" % (F["p_up"] * 100))
    rng = lt("{:,.0f}–{:,.0f}".format(lo, hi))
    l1 = "جهت‌گیری محتمل هفته آینده: %s | احتمال صعود %s | بازه ۸۰٪ قیمت %s دلار" % (dir_fa, p_up, rng)
    top = sorted(F["gc"].items(), key=lambda kv: -abs(kv[1]))[:2]
    parts = []
    for k, v in top:
        nm = GROUP_FA.get(k, k)
        if nm == "Open Interest":
            nm = lt(nm)
        side = "نزولی" if v < 0 else "صعودی"
        parts.append("%s (%s %s)" % (nm, side, lt("%+.2f%%" % v)))
    l2 = "دلیل اصلی: فشار %s؛ %d مدل از ۳ مدل هم‌جهت‌اند." % (" و ".join(parts), F["agree"])
    mm_long = lt("%.1f%%" % (L["mm_long"] / L["oi"] * 100))
    ci = lt("COT Index")
    m6, m36 = lt("%.0f" % L["mm_idx6"]), lt("%.0f" % L["mm_idx"])
    c6, c36 = lt("%.0f" % L["com_idx6"]), lt("%.0f" % L["com_idx"])
    l3 = "ساختار پوزیشن: صندوق‌ها %s از OI، %s ۶ ماهه %s | ۳۶ ماهه %s؛ کامرشال‌ها %s | %s" % (mm_long, ci, m6, m36, c6, c36)
    ext = []
    for k in ("com", "ls", "prod", "swap", "mm", "other", "nonrep"):
        v = L[k + "_idx"]
        if v >= 80 or v <= 20:
            ext.append("%s %s (%s)" % (NAME_FA[k], "بالا" if v >= 80 else "پایین", lt("%.0f" % v)))
    sv, sm = season_info(D, last_date)
    ext_txt = "، ".join(ext[:3]) if ext else "هیچ دسته‌ای در محدوده‌ی حدی نیست"
    l4 = "سطح حدی: %s | فصلی‌بودن %s: میانگین هفتگی %s" % (ext_txt, MONTH_FA[sm - 1], lt("%+.2f%%" % sv))
    ic_s, p_s = lt("%+.2f" % V["ic"]), lt("p=%.2f" % V["ic_p"])
    hit_s = lt("%.0f%%" % (V["hit"] * 100))
    l5 = "اعتبار مدل %s: همبستگی رتبه‌ای %s (%s) و دقت جهت %s؛ دیدگاه احتمالی است، نه قطعی." % (conf_fa, ic_s, p_s, hit_s)
    return [l1, l2, l3, l4, l5]


def img_dashboard(D, V, F, px, last_date):
    """ONE professional image: data date, positioning, buy-side table, category behaviour, forecast, validation, summary."""
    L, P, P4 = D.iloc[-1], D.iloc[-2], D.iloc[-5]
    px_date = px.index[-1]
    price = float(px.iloc[-1]); wk = (price / float(px.iloc[-6]) - 1) * 100
    oi_chg1 = (L["oi"] / P["oi"] - 1) * 100; oi_chg4 = (L["oi"] / D["oi"].iloc[-5] - 1) * 100
    fig, gs = sa.canvas("GOLD · COT QUANT DASHBOARD", 9, 2,
                        sub=fa(f"آخرین داده {ltr('COT:')} {ltr(f'{last_date:%Y-%m-%d}')}   |   قیمت تا {ltr(f'{px_date:%Y-%m-%d}')}   |   {ltr('CFTC + COMEX')}"),
                        size=(11.5, 23.5), hratios=[.40, 1.1, .85, .95, .88, .88, 1.05, .9, 1.05], hspace=.55, left=.085)
    gs.update(right=.93)
    p0, sig, mu = F["p0"], F["sig"], F["mu"]
    # 0) KPI row
    kpi_row(fig.add_subplot(gs[0, :]), [
        ("Latest COT data", f"{last_date:%Y-%m-%d}", f"price to {px_date:%m-%d}", GOLD),
        ("Gold (GC=F)", f"\\${price:,.0f}", f"{wk:+.2f}% 1W", cc(wk)),
        ("Open Interest", f"{L['oi']:,.0f}", f"{oi_chg1:+.2f}% 1W | {oi_chg4:+.1f}% 4W", cc(oi_chg1)),
        ("MM net", fmt_k(L["mm_net"]), f"{L['mm_pct']:+.1f}% of OI", cc(L["mm_net"])),
        ("COT Index (MM)", f"{L['mm_idx']:.0f}/100", f"z = {L['mm_z']:+.2f}",
         RICH if L["mm_idx"] >= 80 else (CHEAP if L["mm_idx"] <= 20 else FG)),
    ])
    # 1) price vs OI
    ax = fig.add_subplot(gs[1, :]); w3 = D.tail(LOOKBACK_W)
    pxx = px[px.index >= w3.index[0]]
    ax.plot(pxx.index, pxx.values, color=GOLD, lw=1.7); ax.set_ylabel("USD / oz", color=GOLD)
    ax2 = ax.twinx()
    ax2.fill_between(w3.index, w3["oi"] / 1e3, color=BLUE, alpha=.22, step="mid")
    ax2.plot(w3.index, w3["oi"] / 1e3, color=BLUE, lw=1.1)
    ax2.set_ylabel("Open Interest (k)", color=BLUE)
    ax2.set_ylim(w3["oi"].min() / 1e3 * .75, w3["oi"].max() / 1e3 * 1.08)
    ax2.grid(False); ax2.spines["right"].set_visible(True); ax2.spines["right"].set_color(GRID)
    ax.set_zorder(ax2.get_zorder() + 1); ax.patch.set_visible(False)
    ax.set_title("Gold price (gold) vs Open Interest (blue) · 3Y", loc="left"); style_dates(ax, 4)
    ax.annotate(f"\\${price:,.0f}", (pxx.index[-1], price), xytext=(-6, 26), textcoords="offset points", color=GOLD,
                fontsize=10, fontweight="bold", ha="right", bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec=GOLD, lw=.8))
    # 1b) Open Interest over time (full history, 3Y mean +/- 1 sigma)
    ax = fig.add_subplot(gs[2, :]); oik = D["oi"] / 1e3
    ma, sdv = oik.rolling(LOOKBACK_W, min_periods=52).mean(), oik.rolling(LOOKBACK_W, min_periods=52).std()
    ax.fill_between(D.index, ma - sdv, ma + sdv, color=BLUE, alpha=.12, lw=0)
    ax.plot(D.index, ma, color=MUTED, lw=1, ls="--", label="3Y mean ±1σ")
    ax.plot(D.index, oik, color=BLUE, lw=1.5, label="Open Interest")
    ax.scatter([D.index[-1]], [oik.iloc[-1]], color=GOLD, s=40, zorder=5)
    oi_pct = (oik.tail(LOOKBACK_W) <= oik.iloc[-1]).mean() * 100
    ax.annotate("%s k · pct %.0f%%" % (format(oik.iloc[-1], ",.0f"), oi_pct), (D.index[-1], oik.iloc[-1]), xytext=(-8, 16),
                textcoords="offset points", color=GOLD, fontsize=9, fontweight="bold", ha="right",
                bbox=dict(boxstyle="round,pad=0.25", fc=BG, ec=GOLD, lw=.8))
    ax.xaxis.set_major_locator(matplotlib.dates.YearLocator(2)); ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%Y"))
    ax.set_title("Open Interest over time (k contracts)", loc="left"); ax.legend(loc="upper left", ncol=2, fontsize=8)
    # 2) buy-side table
    ax = fig.add_subplot(gs[3, :])
    hdr = ["Category", "Long", "Long %OI", "ΔLong 1W", "Long z", "Net", "Idx 6M", "Idx 36M"]
    colx = [.12, .28, .38, .49, .60, .71, .82, .93]
    rows, cols = [], []
    ext = lambda v: AMBER if (v >= 80 or v <= 20) else None
    for k, lab, _ in CATS:
        l = L[f"{k}_long"]; d1 = l - P[f"{k}_long"]; z = L[f"{k}_lz"]
        rows.append([fa(lab), f"{l:,.0f}", f"{l / L['oi'] * 100:.1f}%", fmt_k(d1), f"{z:+.2f}",
                     fmt_k(L[f"{k}_net"]), f"{L[f'{k}_idx6']:.0f}", f"{L[f'{k}_idx']:.0f}"])
        cols.append([None, None, None, cc(d1), AMBER if abs(z) > 1.5 else FG, cc(L[f"{k}_net"]),
                     ext(L[f"{k}_idx6"]), ext(L[f"{k}_idx"])])
    sa.draw_table(ax, hdr, rows, colx, colors=cols, fs=10.2)
    ax.set_title("Buy-side map by category (COT Index: 6M / 36M)", loc="left")
    # 3) MarketBulls methods: Legacy view, share of OI, seasonality
    sub = gs[4, :].subgridspec(1, 3, wspace=.38)
    ax = fig.add_subplot(sub[0, 0]); leg = [("Comm.", "com"), ("L.Spec", "ls"), ("Small", "nonrep")]; xl = np.arange(3)
    ax.bar(xl - .2, [L[f"{k}_idx6"] for _, k in leg], .38, color=AMBER, label="6M")
    ax.bar(xl + .2, [L[f"{k}_idx"] for _, k in leg], .38, color=BLUE, label="36M")
    for i, (_, k) in enumerate(leg):
        ax.text(i - .2, L[f"{k}_idx6"] + 2, f"{L[f'{k}_idx6']:.0f}", ha="center", color=FG, fontsize=8)
        ax.text(i + .2, L[f"{k}_idx"] + 2, f"{L[f'{k}_idx']:.0f}", ha="center", color=FG, fontsize=8)
    for g in (20, 80):
        ax.axhline(g, color=MUTED, lw=.8, ls=":")
    ax.set_ylim(0, 118); ax.set_xticks(xl); ax.set_xticklabels([n for n, _ in leg], fontsize=8)
    ax.set_title("Legacy COT Index", loc="left", fontsize=10); ax.legend(loc="upper right", ncol=2, fontsize=7)
    ax = fig.add_subplot(sub[0, 1]); shr = [L[f"{k}_oishare"] for k, _, _ in CATS]
    ax.barh([k.upper() for k, _, _ in CATS][::-1], shr[::-1], color=BLUE, alpha=.9)
    for i, v_ in enumerate(shr[::-1]):
        ax.text(v_ + 1, i, f"{v_:.0f}%", va="center", color=FG, fontsize=8)
    ax.set_xlim(0, max(shr) * 1.25); ax.set_title("Share of Open Interest", loc="left", fontsize=10)
    ax = fig.add_subplot(sub[0, 2]); dd = D.dropna(subset=["y"]).copy()
    dd["m"] = [(d + pd.Timedelta(days=3)).month for d in dd.index]
    mm_ = dd.groupby("m")["y"].mean().reindex(range(1, 13)) * 100; nxt_m = (last_date + pd.Timedelta(days=10)).month
    ax.bar(range(1, 13), mm_.values, color=[GOLD if m == nxt_m else MUTED for m in range(1, 13)], alpha=.9)
    ax.axhline(0, color=FG, lw=.6); ax.set_xticks(range(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND"), fontsize=8)
    ax.set_title("Seasonality (avg wk ret %)", loc="left", fontsize=10)
    # 3) category behaviour
    B = cat_behavior(D); names = [b["k"].upper() for b in B]
    ax = fig.add_subplot(gs[5, 0]); v = [b["contemp"] for b in B]
    ax.bar(names, v, color=[CHEAP if x > 0 else RICH for x in v], alpha=.9); ax.margins(y=.35)
    for i, x in enumerate(v):
        ax.text(i, x + (.02 if x >= 0 else -.02), f"{x:+.2f}", ha="center", va="bottom" if x >= 0 else "top", color=FG, fontsize=9)
    ax.axhline(0, color=FG, lw=.7); ax.set_title("Same-week: corr(Δnet, gold return)", loc="left")
    ax = fig.add_subplot(gs[5, 1]); xs = np.arange(len(B))
    for off, key, pk, lab, c in [(-.2, "ic", "p", "Net z", BLUE), (.2, "icl", "pl", "Long z", GOLD)]:
        vals = [b[key] for b in B]
        ax.bar(xs + off, vals, .38, color=c, alpha=.9, label=lab)
        for i, b in enumerate(B):
            star = "**" if b[pk] < .01 else ("*" if b[pk] < .05 else "")
            ax.text(i + off, vals[i] + (.003 if vals[i] >= 0 else -.003), f"{vals[i]:+.2f}{star}", ha="center",
                    va="bottom" if vals[i] >= 0 else "top", color=FG, fontsize=7.5)
    ax.margins(y=.45); ax.set_xticks(xs); ax.set_xticklabels(names); ax.axhline(0, color=FG, lw=.7)
    ax.set_title("Next-week rank IC (*p<.05)", loc="left"); ax.legend(loc="lower right", ncol=2, fontsize=8)
    # 4) forecast fan + card
    ax = fig.add_subplot(gs[6, 0]); hist = px.tail(120)
    ax.plot(hist.index, hist.values, color=GOLD, lw=1.7)
    xs_ = pd.date_range(hist.index[-1], periods=8, freq="D"); sp = np.linspace(0, 1, len(xs_))
    for (a, b), al in [(("lo95", "hi95"), .12), (("lo80", "hi80"), .20), (("lo50", "hi50"), .32)]:
        ax.fill_between(xs_, p0 * np.exp(mu * sp + sig * np.sqrt(sp) * F["q"][a]),
                        p0 * np.exp(mu * sp + sig * np.sqrt(sp) * F["q"][b]), color=BLUE, alpha=al, lw=0)
    tgt = p0 * np.exp(mu); col = CHEAP if mu > 0 else (RICH if mu < 0 else AMBER)
    ax.plot(xs_, p0 * np.exp(mu * sp), color=col, lw=2.2, ls="--"); ax.scatter([xs_[-1]], [tgt], color=col, s=50, zorder=5)
    ax.annotate(f"\\${tgt:,.0f}", (xs_[-1], tgt), xytext=(6, 0), textcoords="offset points", color=FG, fontsize=10,
                fontweight="bold", va="center")
    ax.set_xlim(hist.index[-80], xs_[-1] + pd.Timedelta(days=14))
    ax.set_title("Next-week fan (50/80/95%)", loc="left"); style_dates(ax, 1)
    ax = fig.add_subplot(gs[6, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False)
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=.03", transform=ax.transAxes,
                                fc=PANEL, ec=GRID, lw=1))
    dtxt, dcol = {"bull": ("BULLISH", CHEAP), "bear": ("BEARISH", RICH), "flat": ("NEUTRAL", AMBER)}[F["direction"]]
    if F["conf"] == 1 and F["direction"] != "flat":
        dtxt = "LEAN " + dtxt.split()[-1]              # no statistically proven skill -> say "lean", not a call
    ax.text(.5, .94, "CALIBRATED VIEW", ha="center", va="center", color=MUTED, fontsize=8.5)
    ax.text(.5, .81, dtxt, ha="center", va="center", color=dcol, fontsize=22 if len(dtxt) < 9 else 19, fontweight="bold")
    rl = {"bull": "Bullish", "bear": "Bearish"}[F["raw_dir"]]
    items = [("Raw COT lean", f"{rl} {F['raw_pct']:+.2f}%"), ("Target (Fri)", f"\\${tgt:,.0f}"),
             ("P(up)", f"{F['p_up'] * 100:.0f}%"),
             ("80% range", f"\\${p0 * np.exp(mu + sig * F['q']['lo80']):,.0f}–\\${p0 * np.exp(mu + sig * F['q']['hi80']):,.0f}"),
             ("Weekly σ", f"{sig * 100:.2f}%"), ("Models agree", f"{F['agree']} / 3")]
    for i, (a, b) in enumerate(items):
        y = .63 - i * .088
        ax.text(.07, y, a, color=MUTED, fontsize=9, va="center")
        ax.text(.93, y, b, color=FG, fontsize=10, fontweight="bold", va="center", ha="right")
    ax.text(.07, .09, "Reliability", color=MUTED, fontsize=9, va="center")
    ax.text(.93, .09, {1: "LOW", 2: "MEDIUM", 3: "HIGH"}[F["conf"]], color={1: RICH, 2: AMBER, 3: CHEAP}[F["conf"]],
            fontsize=12, fontweight="bold", va="center", ha="right")
    # 5) drivers + scorecard
    ax = fig.add_subplot(gs[7, 0]); gcs = sorted(F["gc"].items(), key=lambda kv: kv[1])
    vals = np.array([v_ for _, v_ in gcs])
    ax.barh([GROUP_SHORT[k] for k, _ in gcs], vals, color=[CHEAP if x > 0 else RICH for x in vals], alpha=.9)
    for i, x in enumerate(vals):
        ax.text(x + (.002 if x >= 0 else -.002), i, f"{x:+.3f}%", va="center", ha="left" if x >= 0 else "right", color=FG, fontsize=8.5)
    ax.axvline(0, color=FG, lw=.7); lim = max(abs(vals).max() * 1.6, .01); ax.set_xlim(-lim, lim)
    ax.set_title("Who pushes next week (raw signal)", loc="left")
    ax = fig.add_subplot(gs[7, 1]); ok = lambda c: CHEAP if c else AMBER
    rows = [["Rank IC", f"{V['ic']:+.3f}", f"p={V['ic_p']:.2f}"], ["Hit-rate", f"{V['hit'] * 100:.1f}%", f"p={V['hit_p']:.2f}"],
            ["IC last 52w", f"{V['ic52']:+.3f}", "recent"], ["Sharpe L/S | B&H", f"{V['sharpe']:.2f}", f"{V['sh_bh']:.2f}"],
            ["OOS weeks", f"{V['n']}", "walk-fwd"]]
    cols = [[None, None, ok(V["ic_p"] < .05)], [None, None, ok(V["hit_p"] < .05)], [None, cc(V["ic52"]), None],
            [None, cc(V["sharpe"]), None], [None, None, None]]
    sa.draw_table(ax, ["Out-of-sample", "Value", "Note"], rows, [.30, .64, .88], colors=cols, fs=10)
    ax.set_title("Model validation", loc="left")
    # 6) summary
    ax = fig.add_subplot(gs[8, :]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off"); ax.grid(False)
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=.03", transform=ax.transAxes,
                                fc=PANEL, ec=BLUE, lw=1.2))
    lines = summary_lines(D, V, F, last_date, px_date, ltr)
    ax.text(.985, .90, fa(f"خلاصه تحلیل و جهت‌گیری هفته آینده · داده {ltr('COT')} تا {ltr(f'{last_date:%Y-%m-%d}')}"), ha="right", va="center", color=GOLD, fontsize=11.5, fontweight="bold")
    for i, ln in enumerate(lines):
        ax.text(.985, .77 - i * .13, fa("• " + ln), ha="right", va="center", color=FG, fontsize=9.8)
    ax.text(.985, .06, fa(f"تحلیل آماری بر پایه داده‌های عمومی {ltr('CFTC')} است؛ {ltr('COT')} ابزار زمان‌بندی ورود نیست و توصیه سرمایه‌گذاری محسوب نمی‌شود."), ha="right",
            va="center", color=MUTED, fontsize=8.2)
    path = Path("out") / "gold_cot_dashboard.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=105)
    plt.close(fig)
    return path


def send_photo(token, chat, path, caption):
    import requests, time
    for _ in range(3):
        try:
            with open(path, "rb") as f:
                r = requests.post(f"https://api.telegram.org/bot{token}/sendPhoto",
                                  data={"chat_id": chat, "caption": caption}, files={"photo": f}, timeout=120)
            if r.ok:
                return True
            print("telegram:", r.status_code, r.text[:200])
        except Exception as e:
            print("telegram error:", e)
        time.sleep(4)
    return False


# ─────────────────────────────────── MAIN ──────────────────────────────────
def main():
    sa.set_style()
    demo = "--demo" in sys.argv
    print("🚀 SA Invest Gold COT Quant & Forecast")
    cot, px = demo_data() if demo else (load_cot_real(), load_prices_real())
    D = build_dataset(cot, px)
    D, info = walk_forward(D)
    V = validate(D)
    F = live_forecast(D, V, info, px)
    last_date = D.index[-1]
    sa.set_footer(f"Source: CFTC Disaggregated COT, COMEX/yfinance · SA Invest quant model · not investment advice")
    dash = img_dashboard(D, V, F, px, last_date)
    if "--all" in sys.argv:      # optional detailed pages for debugging
        img_positioning(D, px, last_date); img_table(D, last_date); img_behavior(D)
        img_forecast(D, V, F, px, last_date); img_validation(D, V)
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in F.items() if not isinstance(v, (dict, np.ndarray))})
    print(f"IC={V['ic']:+.3f} (p={V['ic_p']:.3f}) hit={V['hit']:.3f} R2={V['r2']:+.4f} n={V['n']}")
    if BOT_TOKEN and CHAT_ID and not demo:
        cap = (f"SA Invest · Gold COT Quant · آخرین داده COT: {last_date:%Y-%m-%d}\n\n" +
               "\n".join("• " + t for t in summary_lines(D, V, F, last_date, px.index[-1])))
        ok = send_photo(BOT_TOKEN, CHAT_ID, dash, cap[:1020])
        print("sent to Telegram" if ok else "telegram failed")
    else:
        print("image:", dash)


if __name__ == "__main__":
    main()
