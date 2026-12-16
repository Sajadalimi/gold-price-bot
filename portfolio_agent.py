#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SA Invest - Weekly Stock Portfolio Agent
Input : two weekly Excel files (Pouya screener + industry summary)
Model : fundamentals-first multi-factor score -> Black-Litterman
        -> factor/sector covariance -> Resampled Max-Sharpe + HRP + ERC ensemble
        -> max 10 stocks + fixed-income option (3%/month)
Output: one PNG sent to Telegram (no caption). Secrets: BOT_TOKEN, CHAT_ID
"""
import argparse, glob, json, os, re, sys, warnings
from datetime import date
import numpy as np
import pandas as pd
from scipy.stats import norm
import cvxpy as cp

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))

# ============================== CONFIG ====================================
CFG = dict(
    RF_MONTHLY=0.03,          # risk-free rate per month
    MAX_STOCKS=10,            # hard limit
    MIN_W=0.05,               # min weight of a held stock (within the stock part)
    MAX_W=0.25,               # max weight of one stock
    MAX_IND_W=0.30,           # max weight per industry (صنعت)
    MAX_GRP_W=0.50,           # max weight per sector group (بخش)
    MAX_PER_IND=2,            # max stocks from one industry
    MAX_PORT_VOL=0.10,        # logical-risk cap: monthly portfolio volatility
    FIXED_INCOME=0.03,        # fixed-income option: 3%/month, zero risk
    RISK_AVERSION=8.0,        # U = mu - 0.5*lambda*var -> stocks vs fixed income split
    BLEND=(0.6, 0.2, 0.2),    # final weights: resampled max-Sharpe / HRP / ERC
    MIN_AVG_VALUE_RIAL=1e11,  # min 90d avg traded value (rial)
    MIN_MCAP_RIAL=1e13,       # min market cap (rial)
    EXCLUDE_INDUSTRIES=("نامشخص",),
    POOL_SIZE=45,
    IC=0.10, BL_CONF=0.5, TAU=0.05,
    N_RESAMPLE=300,           # Michaud resampling draws
    EST_MONTHS=24,
    RHO_IND=0.20, RHO_GRP=0.05,
    MKT_RET_BLEND=(0.6, 0.4), # weights of 3Y and 1Y geometric monthly market return
    MKT_RET_CAP=0.12,
    SEED=7,
)
FACTOR_W = dict(value=.38, quality=.27, growth=.20, momentum=.05, tech=.05, flow=.03, liq=.02)

BRAND = "SA Invest"
FIG_W, FIG_H = 14, 19.2
ASPECT = FIG_H / FIG_W
NAVY, TEAL, GOLD, INK, GREY, LIGHT = "#0B2545", "#13A89E", "#C9A227", "#1B1F27", "#6B7280", "#F3F5F8"


# ============================== UTILITIES =================================
def norm_fa(s):
    if not isinstance(s, str):
        return s
    s = s.replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ").replace("\u200d", "")
    return re.sub(r"\s+", " ", s).strip()


def read_block(path, sheet, key):
    raw = pd.read_excel(path, sheet_name=sheet, header=None)
    r = next(i for i in range(min(40, len(raw))) if (raw.iloc[i].astype(str).str.strip() == key).any())
    hdr = [str(c).strip() for c in raw.iloc[r].tolist()]
    df = raw.iloc[r + 1:].copy()
    df.columns = hdr
    df = df.loc[:, [c for c in hdr if c not in ("nan", "None", "")]]
    df = df.dropna(subset=[key]).reset_index(drop=True)
    for c in df.columns:
        if c not in ("سهم", "نام", "نام شرکت", "بازار", "بخش", "صنعت", "pooyaIndustry", "تکنیکال"):
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def load_data(screener, industry):
    xl = pd.ExcelFile(screener)
    df = None
    for s in xl.sheet_names:
        t = read_block(screener, s, "سهم")
        if df is None:
            df = t
        else:
            new = ["سهم"] + [c for c in t.columns if c not in df.columns]
            df = df.merge(t[new], on="سهم", how="left")
    df["صنعت"] = df["صنعت"].map(norm_fa)
    df["بخش"] = df["بخش"].map(norm_fa)
    ind = read_block(industry, 0, "نام")
    ind["نام"] = ind["نام"].map(norm_fa)
    ind = ind.rename(columns=lambda c: "IND " + c if c != "نام" else "صنعت")
    return df.merge(ind, on="صنعت", how="left")


def date_from_name(*paths):
    for p in paths:
        m = re.search(r"(\d{4})[-_/](\d{2})[-_/](\d{2})", os.path.basename(p))
        if m:
            return "/".join(m.groups())
    return date.today().isoformat()


def rz(s):
    """rank-normal z-score, NaN -> 0 (neutral)."""
    s = pd.Series(s, dtype=float)
    n = s.notna().sum()
    if n < 5:
        return pd.Series(0.0, index=s.index)
    r = s.rank(pct=True)
    z = pd.Series(norm.ppf(np.clip(r - 0.5 / n, 0.002, 0.998)), index=s.index)
    return z.fillna(0.0)


def wavg(parts):
    num = sum(p.fillna(0) * w for p, w in parts)
    den = sum(p.notna().astype(float) * w for p, w in parts)
    return num / den.replace(0, np.nan)


# ============================== FILTER + FEATURES =========================
def build_universe(df):
    d = df.copy()
    ok = (
        d["قیمت"].notna() & d["Ret-1D"].notna()
        & (d["Avg Val-90D"] >= CFG["MIN_AVG_VALUE_RIAL"])
        & (d["ارزش بازار"] >= CFG["MIN_MCAP_RIAL"])
        & d[["Std Dev-36M", "Std Dev-60W", "Std Dev-90D"]].notna().any(axis=1)
        & d[["Beta-36M", "Beta-60W", "Beta-90D"]].notna().any(axis=1)
        & ~d["صنعت"].isin(CFG["EXCLUDE_INDUSTRIES"])
    )
    return d[ok].reset_index(drop=True)


def industry_relative(d, col):
    x = d[col].where(d[col] > 0)
    gmed = x.median()
    med = x.groupby(d["صنعت"]).transform("median")
    cnt = x.groupby(d["صنعت"]).transform("count")
    med = med.where(cnt >= 5, gmed)
    rel = np.log(x / med)
    return rel.fillna(rel.quantile(0.9))      # loss-making / negative equity -> penalised


def factor_scores(d):
    f = pd.DataFrame(index=d.index)
    # value: cheap vs own industry (PE, PB, PS, EV/EBIT, P/FCFF, P/FCFE) + earnings yield
    rel = [rz(industry_relative(d, c)) for c in ["P/E (ttm)", "P/B", "P/S", "EV/EBIT", "P/FCFF", "P/FCFE"]]
    ey = (1 / d["P/E (ttm)"]).where(d["P/E (ttm)"] > 0, 0).clip(0, 0.5)
    f["value"] = -(0.22 * rel[0] + 0.16 * rel[1] + 0.14 * rel[2] + 0.18 * rel[3] + 0.10 * rel[4] + 0.10 * rel[5]) + 0.10 * rz(ey)
    # quality: profitability (also vs industry), margins, leverage, liquidity, payout
    roe_rel = d["ROE"] - d["ROE"].groupby(d["صنعت"]).transform("median")
    q = [rz(d["ROE"]), rz(roe_rel), rz(d["ROA"]), rz(d["GP Margin"]), rz(d["OP Margin"]), rz(d["NP Margin"]),
         rz(d["ICR"].clip(-5, 30)), -rz(d["Debt/Eq"].clip(0, 15)), rz(d["Current Ratio"].clip(0, 3)),
         rz(d["Quick Ratio"].clip(0, 3)), 0.5 * rz(d["Dividend Yield"]), 0.5 * rz(d["Payout Ratio"].clip(0, 1))]
    f["quality"] = pd.concat(q, axis=1).mean(axis=1)
    # growth: 1/3/5y revenue, net income, operating income + quarterly YoY
    gcols = ["Revenue 1-Yr GR", "Revenue 3-Yr GR", "Revenue 5-Yr GR", "NI 1-Yr GR", "NI 3-Yr GR", "NI 5-Yr GR",
             "OP 1-Yr GR", "OP 3-Yr GR", "OP 5-Yr GR", "Revenue Qtrly GR YoY", "NI Qtrly GR YoY", "OP Qtrly GR YoY"]
    f["growth"] = pd.concat([rz(d[c].clip(-1, 5)) for c in gcols], axis=1).mean(axis=1)
    f["momentum"] = pd.concat([rz(d["Ret-3M"]), rz(d["Ret-6M"]), rz(d["Ret-1Yr"])], axis=1).mean(axis=1)
    dist = d["قیمت"] / d["SMA-200D"] - 1                      # distance to 200-day MA
    f["tech"] = 0.6 * (-rz(dist)) + 0.2 * (-rz(d["RSI"])) + 0.2 * (-rz(d["MFI"]))
    f["flow"] = rz(d["IND Net Institutional"]) if "IND Net Institutional" in d else 0.0
    f["liq"] = rz(np.log(d["Avg Val-90D"]))
    f = f.apply(lambda s: (s - s.mean()) / (s.std() + 1e-9))
    comp = sum(f[k] * w for k, w in FACTOR_W.items())
    comp = ((comp - comp.mean()) / (comp.std() + 1e-9)).clip(-2.5, 2.5)
    return f, comp


# ============================== RISK MODEL ================================
def risk_model(d):
    v = pd.concat([d["Std Dev-36M"], d["Std Dev-60W"] * np.sqrt(52 / 12), d["Std Dev-90D"] * np.sqrt(21)], axis=1)
    vol = wavg([(v.iloc[:, 0], .5), (v.iloc[:, 1], .3), (v.iloc[:, 2], .2)])
    ind_med = vol.groupby(d["صنعت"]).transform("median").fillna(vol.median())
    vol = (0.8 * vol.fillna(ind_med) + 0.2 * ind_med).clip(0.04, 0.60)
    b = wavg([(d["Beta-36M"], .4), (d["Beta-60W"], .35), (d["Beta-90D"], .25)]).fillna(1.0)
    beta = (0.67 * b + 0.33).clip(0.2, 1.8)                      # Blume adjustment
    m = d["Std Dev-36M"].notna() & (d["Std Dev-36M"] < 0.4) & d["Beta-36M"].between(0, 2)
    A = np.c_[np.ones(m.sum()), d.loc[m, "Beta-36M"] ** 2]
    coef = np.linalg.lstsq(A, d.loc[m, "Std Dev-36M"] ** 2, rcond=None)[0]
    sig_m = float(np.clip(np.sqrt(max(coef[1], 1e-4)), 0.05, 0.15))
    idio = np.maximum(vol ** 2 - beta ** 2 * sig_m ** 2, 0.25 * vol ** 2)
    var = beta ** 2 * sig_m ** 2 + idio
    n = len(d)
    ind = pd.factorize(d["صنعت"])[0]; grp = pd.factorize(d["بخش"])[0]
    same_i = (ind[:, None] == ind[None, :]).astype(float)
    same_g = (grp[:, None] == grp[None, :]).astype(float)
    C = (1 - CFG["RHO_IND"] - CFG["RHO_GRP"]) * np.eye(n) + CFG["RHO_IND"] * same_i + CFG["RHO_GRP"] * same_g
    s = np.sqrt(idio.values)
    Sigma = sig_m ** 2 * np.outer(beta, beta) + C * np.outer(s, s)
    return dict(vol=np.sqrt(var).values, beta=beta.values, Sigma=Sigma + 1e-9 * np.eye(n), sig_m=sig_m)


# ============================== EXPECTED RETURNS ==========================
def black_litterman(d, comp, rm):
    Sigma, vol = rm["Sigma"], rm["vol"]
    cap = d["ارزش بازار"].values; wm = cap / cap.sum()
    geo = lambda col: (1 + np.average(d[col].fillna(d[col].median()), weights=cap)) ** (1 / (36 if col == "Ret-3Yr" else 12)) - 1
    mu_m = CFG["MKT_RET_BLEND"][0] * geo("Ret-3Yr") + CFG["MKT_RET_BLEND"][1] * geo("Ret-1Yr")
    mu_m = float(np.clip(mu_m, CFG["RF_MONTHLY"] + 0.01, CFG["MKT_RET_CAP"]))
    delta = (mu_m - CFG["RF_MONTHLY"]) / float(wm @ Sigma @ wm)
    pi = CFG["RF_MONTHLY"] + delta * Sigma @ wm                  # CAPM-implied equilibrium returns
    alpha = CFG["IC"] * vol * comp.values                        # Grinold: alpha = IC * sigma * score
    tauS = CFG["TAU"] * Sigma
    Omega = np.diag(np.diag(tauS)) * CFG["BL_CONF"]
    mu = pi + tauS @ np.linalg.solve(tauS + Omega, alpha)        # BL posterior (P = I)
    return mu, pi, mu_m


# ============================== OPTIMIZER =================================
def tangency(mu, Sigma, ind, grp, min_w=0.0, max_w=None, max_ind=None, max_grp=None):
    n = len(mu); ex = mu - CFG["RF_MONTHLY"]
    if ex.max() <= 0:
        return None
    y, k = cp.Variable(n), cp.Variable()
    cons = [ex @ y == 1, cp.sum(y) == k, y >= min_w * k, k >= 0]
    if max_w: cons.append(y <= max_w * k)
    for lab, cap in ((ind, max_ind), (grp, max_grp)):
        if cap:
            for g in np.unique(lab):
                cons.append(cp.sum(y[np.where(lab == g)[0]]) <= cap * k)
    prob = cp.Problem(cp.Minimize(cp.quad_form(y, cp.psd_wrap(Sigma))), cons)
    try:
        prob.solve(solver=cp.CLARABEL)
    except Exception:
        return None
    if y.value is None or k.value is None or k.value <= 1e-9:
        return None
    w = np.maximum(y.value, 0) / k.value
    return w / w.sum()


def hrp(S):
    """Hierarchical Risk Parity (Lopez de Prado)."""
    from scipy.cluster.hierarchy import linkage, leaves_list
    from scipy.spatial.distance import squareform
    sd = np.sqrt(np.diag(S)); C = S / np.outer(sd, sd)
    D = np.sqrt(np.clip((1 - C) / 2, 0, 1)); np.fill_diagonal(D, 0)
    order = list(leaves_list(linkage(squareform(D, checks=False), "single")))
    w = pd.Series(1.0, index=order); items = [order]
    cv = lambda c: (lambda s_: (lambda iv: iv @ s_ @ iv)((1 / np.diag(s_)) / (1 / np.diag(s_)).sum()))(S[np.ix_(c, c)])
    while items:
        items = [i[j:k] for i in items if len(i) > 1 for j, k in ((0, len(i) // 2), (len(i) // 2, len(i)))]
        for a in range(0, len(items), 2):
            l, r = items[a], items[a + 1]
            vl, vr = cv(l), cv(r); al = 1 - vl / (vl + vr)
            w[l] *= al; w[r] *= 1 - al
    return w.sort_index().values


def erc(S):
    """Equal-Risk-Contribution (risk parity)."""
    n = len(S); x = cp.Variable(n)
    cp.Problem(cp.Minimize(0.5 * cp.quad_form(x, cp.psd_wrap(S)) - cp.sum(cp.log(x)) / n)).solve(solver=cp.CLARABEL)
    w = np.maximum(x.value, 1e-9); return w / w.sum()


def cap_renorm(w, lo, hi):
    w = np.asarray(w, float)
    for _ in range(100):
        w = np.clip(w, lo, hi); w = w / w.sum()
        if w.min() >= lo - 1e-9 and w.max() <= hi + 1e-9:
            break
    return w


def optimize(d, mu, Sigma, comp):
    rng = np.random.default_rng(CFG["SEED"])
    ex_sharpe = (mu - CFG["RF_MONTHLY"]) / np.sqrt(np.diag(Sigma))
    pool = pd.Series(ex_sharpe, index=d.index).nlargest(CFG["POOL_SIZE"]).index.values
    S, m = Sigma[np.ix_(pool, pool)], mu[pool]
    ind = pd.factorize(d.loc[pool, "صنعت"])[0]; grp = pd.factorize(d.loc[pool, "بخش"])[0]
    kw = dict(max_w=CFG["MAX_W"], max_ind=CFG["MAX_IND_W"], max_grp=CFG["MAX_GRP_W"])

    # Michaud resampling: perturb mu by estimation error, re-solve, average weights
    L = np.linalg.cholesky(S / CFG["EST_MONTHS"] + 1e-10 * np.eye(len(pool)))
    W, hits, ok = np.zeros(len(pool)), np.zeros(len(pool)), 0
    for _ in range(CFG["N_RESAMPLE"]):
        w = tangency(m + L @ rng.standard_normal(len(pool)), S, ind, grp, **kw)
        if w is not None:
            W += w; hits += (w > 0.01); ok += 1
    if ok == 0:
        raise RuntimeError("optimizer found no feasible portfolio with positive excess return")
    W /= ok; hits /= ok
    # cardinality <= MAX_STOCKS, at most MAX_PER_IND names per industry
    sel, cnt = [], {}
    for j in np.argsort(-W):
        if W[j] <= 1e-4 or len(sel) >= CFG["MAX_STOCKS"]:
            break
        if cnt.get(ind[j], 0) >= CFG["MAX_PER_IND"]:
            continue
        sel.append(j); cnt[ind[j]] = cnt.get(ind[j], 0) + 1
    sel = np.array(sel)

    S2, m2 = S[np.ix_(sel, sel)], m[sel]
    i2, g2 = ind[sel], grp[sel]
    w = None
    for kw2 in (dict(min_w=CFG["MIN_W"], **kw), dict(min_w=CFG["MIN_W"], max_w=CFG["MAX_W"], max_ind=.4, max_grp=.6),
                dict(min_w=0.02, max_w=0.30, max_ind=None, max_grp=None)):
        w = tangency(m2, S2, i2, g2, **kw2)
        if w is not None:
            break
    if w is None:
        w = W[sel] / W[sel].sum()
    b = CFG["BLEND"]                                              # ensemble: max-Sharpe + HRP + ERC
    w = cap_renorm(b[0] * w + b[1] * hrp(S2) + b[2] * erc(S2), CFG["MIN_W"], CFG["MAX_W"])
    return pd.Series(w, index=pool[sel]), pd.Series(hits, index=pool)


# ============================== REPORT METRICS ============================
def portfolio_report(d, w, mu, Sigma, rm, comp, f, freq):
    idx = w.index.values; wv = w.values
    S = Sigma[np.ix_(idx, idx)]; m = mu[idx]
    mu_p, var_p = float(wv @ m), float(wv @ S @ wv)
    vol_p = np.sqrt(var_p)
    # stocks vs fixed income (3%/month): utility-optimal share, capped by the volatility limit
    util = (mu_p - CFG["FIXED_INCOME"]) / (CFG["RISK_AVERSION"] * var_p)
    share = float(np.clip(min(util, CFG["MAX_PORT_VOL"] / vol_p), 0.0, 1.0))
    rc = wv * (S @ wv) / var_p
    tbl = d.loc[idx, ["سهم", "نام شرکت", "صنعت", "بخش", "قیمت", "P/E (ttm)", "ROE", "RSI"]].copy()
    tbl["w"] = wv * share
    tbl["w_risky"] = wv
    tbl["mu"] = m; tbl["vol"] = rm["vol"][idx]; tbl["beta"] = rm["beta"][idx]
    tbl["rc"] = rc; tbl["score"] = comp.loc[idx].values
    tbl["freq"] = freq.reindex(idx).fillna(0).values
    tbl = tbl.sort_values("w", ascending=False).reset_index(drop=True)
    tot_mu = share * mu_p + (1 - share) * CFG["FIXED_INCOME"]
    tot_vol = share * vol_p
    return dict(
        table=tbl, cash=1 - share, mu_risky=mu_p, vol_risky=vol_p, mu=tot_mu, vol=tot_vol,
        sharpe=(mu_p - CFG["RF_MONTHLY"]) / vol_p, beta=float(share * (wv @ rm["beta"][idx])),
        eff_n=1 / float((wv ** 2).sum()), sig_m=rm["sig_m"],
    )


# ============================== IMAGE =====================================
def _fa(txt):
    """Matplotlib >= 3.11 shapes RTL itself; older versions need reshaper + bidi."""
    import matplotlib
    txt = str(txt)
    try:
        newer = tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 11)
    except Exception:
        newer = False
    if newer:
        return txt
    import arabic_reshaper
    from bidi.algorithm import get_display
    return get_display(arabic_reshaper.reshape(txt))


def ensure_fonts():
    import matplotlib.font_manager as fm
    fdir = os.path.join(HERE, "assets", "fonts")
    os.makedirs(fdir, exist_ok=True)
    base = "https://raw.githubusercontent.com/rastikerdar/vazirmatn/master/fonts/ttf/"
    for fn in ("Vazirmatn-Regular.ttf", "Vazirmatn-Bold.ttf"):
        p = os.path.join(fdir, fn)
        if not os.path.exists(p):
            try:
                import requests
                open(p, "wb").write(requests.get(base + fn, timeout=60).content)
            except Exception as e:
                print("font download failed:", e)
        if os.path.exists(p):
            fm.fontManager.addfont(p)
    return "Vazirmatn"


def draw_logo(ax, x, y, h=0.11):
    """SA Invest logo + name. Uses assets/logo.png if present, else a vector mark."""
    from matplotlib.patches import FancyBboxPatch
    lp = os.path.join(HERE, "assets", "logo.png")
    if os.path.exists(lp):
        import matplotlib.image as mpimg
        img = mpimg.imread(lp); r = img.shape[1] / img.shape[0]
        ax.imshow(img, extent=(x, x + h * r * ASPECT, y, y + h), aspect="auto", zorder=5)
        ax.text(x + h * r * ASPECT + 0.012, y + h / 2, BRAND, color="white", fontsize=max(13, h * 500),
                fontweight="bold", va="center", ha="left")
        return
    wsq = h * ASPECT
    ax.add_patch(FancyBboxPatch((x, y), wsq, h, boxstyle="round,pad=0,rounding_size=0.006",
                                fc=GOLD, ec="none", zorder=5, transform=ax.transAxes))
    ax.text(x + wsq / 2, y + h / 2, "SA", color=NAVY, fontsize=max(12, h * 440), fontweight="bold", ha="center",
            va="center", zorder=6)
    ax.text(x + wsq + 0.012, y + h / 2, BRAND, color="white", fontsize=max(13, h * 500), fontweight="bold",
            va="center", ha="left")


def make_image(rep, data_date, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    fam = ensure_fonts()
    plt.rcParams.update({"font.family": [fam, "DejaVu Sans"], "axes.unicode_minus": False})
    t = rep["table"]; n = len(t)
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=110, facecolor="white")
    root = fig.add_axes([0, 0, 1, 1]); root.set_xlim(0, 1); root.set_ylim(0, 1); root.axis("off")

    root.add_patch(plt.Rectangle((0, 0.915), 1, 0.085, fc=NAVY, ec="none"))
    root.add_patch(plt.Rectangle((0, 0.912), 1, 0.003, fc=GOLD, ec="none"))
    draw_logo(root, 0.035, 0.930, h=0.052)
    root.text(0.965, 0.962, _fa("پرتفوی پیشنهادی سهام – هفتگی"), color="white", fontsize=25, fontweight="bold",
              ha="right", va="center")
    root.text(0.965, 0.932, _fa(f"داده‌های {data_date}  |  افق ۱ ماهه  |  نرخ بدون ریسک ۳٪ ماهانه"),
              color="#C8D3E3", fontsize=12.5, ha="right", va="center")

    cards = [
        ("بازده مورد انتظار ماهانه", f"{rep['mu']*100:.1f}%", TEAL),
        ("نوسان ماهانه پرتفوی", f"{rep['vol']*100:.1f}%", NAVY),
        ("نسبت شارپ (سهام)", f"{rep['sharpe']:.2f}", NAVY),
        ("بتای پرتفوی", f"{rep['beta']:.2f}", NAVY),
        ("درآمد ثابت (۳٪ ماهانه)", f"{rep['cash']*100:.0f}%", GOLD),
    ]
    cw, gap, y0, ch = 0.172, 0.0125, 0.815, 0.072
    for i, (lab, val, col) in enumerate(cards):
        x = 0.965 - (i + 1) * cw - i * gap
        root.add_patch(FancyBboxPatch((x, y0), cw, ch, boxstyle="round,pad=0,rounding_size=0.008", fc=LIGHT,
                                      ec="#E1E6EE", lw=1))
        root.add_patch(plt.Rectangle((x + cw - 0.006, y0 + 0.008), 0.004, ch - 0.016, fc=col, ec="none"))
        root.text(x + cw / 2, y0 + ch * 0.64, val, fontsize=24, fontweight="bold",
                  color=col if col != GOLD else "#8A6D0B", ha="center", va="center")
        root.text(x + cw / 2, y0 + ch * 0.20, _fa(lab), fontsize=10.5, color=GREY, ha="center", va="center")

    top, rowh = 0.790, 0.0325
    cols = [("ردیف", 0.965, "right"), ("نماد", 0.925, "right"), ("شرکت", 0.835, "right"), ("صنعت", 0.675, "right"),
            ("وزن", 0.510, "center"), ("بازده مورد انتظار", 0.435, "center"), ("نوسان", 0.345, "center"),
            ("بتا", 0.280, "center"), ("سهم از ریسک", 0.205, "center"), ("امتیاز", 0.120, "center"),
            ("پایداری", 0.055, "center")]
    root.add_patch(plt.Rectangle((0.03, top - 0.003), 0.94, rowh, fc=NAVY, ec="none"))
    for title, x, al in cols:
        root.text(x, top + rowh / 2 - 0.003, _fa(title), color="white", fontsize=10.5, fontweight="bold", ha=al, va="center")
    for i, r in t.iterrows():
        y = top - (i + 1) * rowh
        if i % 2 == 0:
            root.add_patch(plt.Rectangle((0.03, y - 0.003), 0.94, rowh, fc=LIGHT, ec="none"))
        vals = [str(i + 1), r["سهم"], norm_fa(r["نام شرکت"])[:20], r["صنعت"][:20], f"{r['w']*100:.1f}%",
                f"{r['mu']*100:.1f}%", f"{r['vol']*100:.0f}%", f"{r['beta']:.2f}", f"{r['rc']*100:.0f}%",
                f"{r['score']:+.1f}", f"{r['freq']*100:.0f}%"]
        for (title, x, al), v in zip(cols, vals):
            bold = title in ("نماد", "وزن")
            root.text(x, y + rowh / 2 - 0.003, _fa(v), fontsize=11.5 if bold else 10.5,
                      fontweight="bold" if bold else "normal", color=NAVY if bold else INK, ha=al, va="center")
    yb = top - (n + 1) * rowh
    if rep["cash"] > 0.005:
        root.add_patch(plt.Rectangle((0.03, yb - 0.003), 0.94, rowh, fc="#FBF6E5", ec="none"))
        root.text(0.925, yb + rowh / 2 - 0.003, _fa("درآمد ثابت – بازده ۳٪ ماهانه، بدون ریسک"), fontsize=10.5,
                  ha="right", va="center", color="#8A6D0B")
        root.text(0.510, yb + rowh / 2 - 0.003, _fa(f"{rep['cash']*100:.1f}%"), fontsize=11.5, fontweight="bold",
                  ha="center", va="center", color="#8A6D0B")
        root.text(0.435, yb + rowh / 2 - 0.003, _fa("3.0%"), fontsize=10.5, ha="center", va="center", color="#8A6D0B")

    ax1 = fig.add_axes([0.03, 0.075, 0.42, 0.34])
    labels = list(t["سهم"]) + (["درآمد ثابت"] if rep["cash"] > 0.005 else [])
    sizes = list(t["w"]) + ([rep["cash"]] if rep["cash"] > 0.005 else [])
    pal = ["#0B2545", "#13A89E", "#C9A227", "#3E6FB0", "#7BC6CC", "#8D99AE", "#E07A5F", "#5B8E7D", "#B08968", "#4A4E69", "#D9D9D9"]
    ax1.pie(sizes, colors=pal[:len(sizes)], startangle=90, counterclock=False,
            wedgeprops=dict(width=0.38, edgecolor="white", linewidth=2))
    ax1.text(0, 0.06, _fa("تخصیص"), ha="center", fontsize=15, fontweight="bold", color=NAVY)
    ax1.text(0, -0.12, _fa(f"{n} سهم"), ha="center", fontsize=11, color=GREY)
    ax1.legend([_fa(f"{l}  \u2066{s*100:.1f}%\u2069") for l, s in zip(labels, sizes)], loc="center left",
               bbox_to_anchor=(0.98, 0.5), frameon=False, fontsize=9.5, handlelength=1, handleheight=1)

    ax2 = fig.add_axes([0.60, 0.10, 0.33, 0.28])
    yy = np.arange(n)[::-1]
    ax2.barh(yy + 0.19, t["w_risky"] * 100, height=0.36, color=NAVY, label=_fa("وزن"))
    ax2.barh(yy - 0.19, t["rc"] * 100, height=0.36, color=GOLD, label=_fa("سهم از ریسک"))
    ax2.set_yticks(yy); ax2.set_yticklabels([_fa(s) for s in t["سهم"]], fontsize=10)
    ax2.xaxis.set_major_formatter(lambda v, p: f"{v:.0f}%"); ax2.tick_params(axis="x", labelsize=9, colors=GREY)
    for s in ("top", "right", "left"):
        ax2.spines[s].set_visible(False)
    ax2.spines["bottom"].set_color("#D5DAE3"); ax2.tick_params(axis="y", length=0)
    ax2.legend(frameon=False, fontsize=9.5, loc="lower right")
    ax2.set_title(_fa("وزن در برابر سهم از ریسک"), fontsize=12, color=NAVY, fontweight="bold", pad=10)

    root.add_patch(plt.Rectangle((0, 0), 1, 0.038, fc=NAVY, ec="none"))
    draw_logo(root, 0.03, 0.0065, h=0.026)
    root.text(0.965, 0.019, _fa("Black-Litterman · Resampled Max-Sharpe · HRP · ERC · ارزش بنیادی · حداکثر ۱۰ سهم · خروجی مدل، توصیه نیست"),
              color="#C8D3E3", fontsize=9.5, ha="right", va="center")
    fig.savefig(out_png, dpi=110, facecolor="white")
    plt.close(fig)
    return out_png


# ============================== TELEGRAM ==================================
def send_telegram(png):
    import requests
    tok, chat = os.getenv("BOT_TOKEN"), os.getenv("CHAT_ID")
    if not tok or not chat:
        print("BOT_TOKEN / CHAT_ID missing -> image saved only.")
        return False
    with open(png, "rb") as fh:
        r = requests.post(f"https://api.telegram.org/bot{tok}/sendPhoto", data={"chat_id": chat},
                          files={"photo": fh}, timeout=120)
    print("Telegram:", r.status_code, r.text[:120])
    return r.ok


# ============================== MAIN ======================================
def newest(pattern):
    fs = glob.glob(os.path.join(HERE, "data", pattern))
    if not fs:
        sys.exit(f"no file matching data/{pattern}")
    return max(fs, key=lambda p: (re.findall(r"\d{4}-\d{2}-\d{2}", p) or [""])[0] + str(os.path.getmtime(p)))


def run(screener, industry, out_dir, send=True):
    df = load_data(screener, industry)
    d = build_universe(df)
    print(f"universe: {len(df)} -> {len(d)} liquid")
    f, comp = factor_scores(d)
    rm = risk_model(d)
    mu, pi, mu_m = black_litterman(d, comp, rm)
    w, freq = optimize(d, mu, rm["Sigma"], comp)
    rep = portfolio_report(d, w, mu, rm["Sigma"], rm, comp, f, freq)
    print(f"mkt E[r]={mu_m:.3f}/mo  stocks E[r]={rep['mu_risky']:.3f} vol={rep['vol_risky']:.3f} "
          f"sharpe={rep['sharpe']:.2f} fixed-income={rep['cash']:.2f}")
    dd = date_from_name(screener, industry)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(HERE, "state"), exist_ok=True)
    png = make_image(rep, dd, os.path.join(out_dir, f"portfolio_{dd.replace('/', '-')}.png"))
    t = rep["table"]
    json.dump({"date": dd, "fixed_income": rep["cash"], "weights": dict(zip(t["سهم"], t["w"].round(4)))},
              open(os.path.join(HERE, "state", "last_portfolio.json"), "w"), ensure_ascii=False, indent=1)
    print(t[["سهم", "صنعت", "w", "mu", "vol", "beta", "rc", "score"]].round(3).to_string())
    if send:
        send_telegram(png)
    return rep, png


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--screener"); ap.add_argument("--industry")
    ap.add_argument("--out", default=os.path.join(HERE, "output"))
    ap.add_argument("--no-telegram", action="store_true")
    a = ap.parse_args()
    run(a.screener or newest("screener-data*.xlsx"), a.industry or newest("Industry-data*.xlsx"), a.out,
        send=not a.no_telegram)
