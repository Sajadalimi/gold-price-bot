#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SA Invest - Weekly Stock Portfolio Agent  (v3)
Input : two weekly Excel files (screener + industry)  [+ daily history via oxtapus for the Robust indicator]
Model : fundamentals-first multi-factor score (incl. valuation gap) -> Black-Litterman
        -> factor/sector covariance -> Resampled Max-Sharpe + HRP + ERC ensemble
        -> max 10 stocks (the ONLY constraint) + fixed-income option (3%/month)
        -> equilibrium price + intrinsic value + Robust-indicator confirmation
Output: several PNG pages sent to Telegram as one album (no caption). Secrets: BOT_TOKEN, CHAT_ID
"""
import argparse, glob, json, os, re, sys, warnings
from datetime import date
import numpy as np
import pandas as pd
from scipy.stats import norm
import cvxpy as cp

import valuation as VAL
import technicals as TECH

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))

# ============================== CONFIG ====================================
CFG = dict(
    RF_MONTHLY=0.03,          # risk-free rate per month
    MAX_STOCKS=10,            # the only portfolio constraint
    MIN_W=None, MAX_W=None, MAX_IND_W=None, MAX_GRP_W=None, MAX_PER_IND=None, MAX_PORT_VOL=None,  # no limits
    FIXED_INCOME=0.03,        # fixed-income option: 3%/month, zero risk
    RISK_AVERSION=8.0,        # U = mu - 0.5*lambda*var -> stocks vs fixed income split
    BLEND=(0.6, 0.2, 0.2),    # final weights: resampled max-Sharpe / HRP / ERC
    MIN_AVG_VALUE_RIAL=0, MIN_MCAP_RIAL=0,     # no liquidity / size filters
    EXCLUDE_INDUSTRIES=("نامشخص",),
    ROBUST_GATE=True,         # only stocks with a bullish Robust state enter the optimizer (if enough exist)
    ROBUST_MIN_POOL=14,       # if fewer confirmed stocks exist, best unconfirmed ones fill the pool
    CONFIRM_CANDIDATES=70,    # how many top candidates get a price history fetched
    HISTORY_DAYS=1000,
    POOL_SIZE=45,
    IC=0.10, BL_CONF=0.5, TAU=0.05,
    N_RESAMPLE=300, EST_MONTHS=24,
    RHO_IND=0.20, RHO_GRP=0.05,
    MKT_RET_BLEND=(0.6, 0.4), MKT_RET_CAP=0.12,
    SEED=7,
)
FACTOR_W = dict(value=.22, gap=.18, quality=.20, growth=.15, momentum=.04, tech=.12, flow=.05, liq=.04)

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
    df = df.merge(ind, on="صنعت", how="left")
    return df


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
    """weighted nan-aware average of [(series, weight), ...]."""
    num = sum(p.fillna(0) * w for p, w in parts)
    den = sum(p.notna().astype(float) * w for p, w in parts)
    return (num / den.replace(0, np.nan))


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



def factor_scores(d, val, tm):
    f = pd.DataFrame(index=d.index)
    # value: cheap vs own industry (PE, PB, PS, EV/EBIT, P/FCFF, P/FCFE) + earnings yield
    rel = [rz(industry_relative(d, c)) for c in ["P/E (ttm)", "P/B", "P/S", "EV/EBIT", "P/FCFF", "P/FCFE"]]
    ey = (1 / d["P/E (ttm)"]).where(d["P/E (ttm)"] > 0, 0).clip(0, 0.5)
    f["value"] = -(0.22 * rel[0] + 0.16 * rel[1] + 0.14 * rel[2] + 0.18 * rel[3] + 0.10 * rel[4] + 0.10 * rel[5]) + 0.10 * rz(ey)
    # valuation gap: average log mispricing vs equilibrium price and intrinsic value
    f["gap"] = rz(val["gap"].clip(-1.5, 1.5))
    roe_rel = d["ROE"] - d["ROE"].groupby(d["صنعت"]).transform("median")
    q = [rz(d["ROE"]), rz(roe_rel), rz(d["ROA"]), rz(d["GP Margin"]), rz(d["OP Margin"]), rz(d["NP Margin"]),
         rz(d["ICR"].clip(-5, 30)), -rz(d["Debt/Eq"].clip(0, 15)), rz(d["Current Ratio"].clip(0, 3)),
         rz(d["Quick Ratio"].clip(0, 3)), 0.5 * rz(d["Dividend Yield"]), 0.5 * rz(d["Payout Ratio"].clip(0, 1))]
    f["quality"] = pd.concat(q, axis=1).mean(axis=1)
    gcols = ["Revenue 1-Yr GR", "Revenue 3-Yr GR", "Revenue 5-Yr GR", "NI 1-Yr GR", "NI 3-Yr GR", "NI 5-Yr GR",
             "OP 1-Yr GR", "OP 3-Yr GR", "OP 5-Yr GR", "Revenue Qtrly GR YoY", "NI Qtrly GR YoY", "OP Qtrly GR YoY"]
    f["growth"] = pd.concat([rz(d[c].clip(-1, 5)) for c in gcols], axis=1).mean(axis=1)
    f["momentum"] = pd.concat([rz(d["Ret-3M"]), rz(d["Ret-6M"]), rz(d["Ret-1Yr"])], axis=1).mean(axis=1)
    f["tech"] = tm["tech_score"]                                  # advanced technical composite (Excel)
    f["flow"] = rz(d["IND Net Institutional"]) if "IND Net Institutional" in d else 0.0
    f["liq"] = rz(np.log(d["Avg Val-90D"].clip(lower=1)))
    f = f.apply(lambda s: (s - s.mean()) / (s.std() + 1e-9))
    comp = sum(f[k] * w for k, w in FACTOR_W.items())
    comp = ((comp - comp.mean()) / (comp.std() + 1e-9)).clip(-2.5, 2.5)
    return f, comp


# ============================== RISK MODEL ================================
def risk_model(d):
    # monthly volatility: blend of 36M (monthly), 60W (weekly) and 90D (daily) estimates
    v = pd.concat([d["Std Dev-36M"], d["Std Dev-60W"] * np.sqrt(52 / 12), d["Std Dev-90D"] * np.sqrt(21)], axis=1)
    vol = wavg([(v.iloc[:, 0], .5), (v.iloc[:, 1], .3), (v.iloc[:, 2], .2)])
    ind_med = vol.groupby(d["صنعت"]).transform("median").fillna(vol.median())
    vol = (0.8 * vol.fillna(ind_med) + 0.2 * ind_med).clip(0.04, 0.60)
    b = wavg([(d["Beta-36M"], .4), (d["Beta-60W"], .35), (d["Beta-90D"], .25)]).fillna(1.0)
    beta = (0.67 * b + 0.33).clip(0.2, 1.8)                      # Blume adjustment
    # market vol from cross-section: var_i = a + sigma_m^2 * beta_i^2
    m = d["Std Dev-36M"].notna() & (d["Std Dev-36M"] < 0.4) & d["Beta-36M"].between(0, 2)
    A = np.c_[np.ones(m.sum()), d.loc[m, "Beta-36M"] ** 2]
    coef = np.linalg.lstsq(A, d.loc[m, "Std Dev-36M"] ** 2, rcond=None)[0]
    sig_m = float(np.clip(np.sqrt(max(coef[1], 1e-4)), 0.05, 0.15))
    idio = np.maximum(vol ** 2 - beta ** 2 * sig_m ** 2, 0.25 * vol ** 2)
    var = beta ** 2 * sig_m ** 2 + idio
    # covariance = one-factor + (industry, sector) residual correlation blocks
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
    pi = CFG["RF_MONTHLY"] + delta * Sigma @ wm                  # equilibrium (CAPM-implied) returns
    alpha = CFG["IC"] * vol * comp.values                        # Grinold: alpha = IC * sigma * score
    tauS = CFG["TAU"] * Sigma
    Omega = np.diag(np.diag(tauS)) * CFG["BL_CONF"]
    mu = pi + tauS @ np.linalg.solve(tauS + Omega, alpha)        # BL posterior with P = I, q = pi + alpha
    return mu, pi, mu_m, delta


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
                idx = np.where(lab == g)[0]
                cons.append(cp.sum(y[idx]) <= cap * k)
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



def optimize(d, mu, Sigma, comp, allowed=None):
    """allowed: boolean Series (index = d.index) of stocks that may enter the pool (Robust confirmation)."""
    rng = np.random.default_rng(CFG["SEED"])
    ex_sharpe = pd.Series((mu - CFG["RF_MONTHLY"]) / np.sqrt(np.diag(Sigma)), index=d.index)
    if allowed is not None and CFG["ROBUST_GATE"]:
        ok = ex_sharpe[allowed.reindex(d.index).fillna(False)]
        if len(ok) < CFG["ROBUST_MIN_POOL"]:                      # not enough confirmed names: fill with best others
            rest = ex_sharpe.drop(ok.index).nlargest(CFG["ROBUST_MIN_POOL"] - len(ok))
            ok = pd.concat([ok, rest])
        ex_sharpe = ok
    pool = ex_sharpe.nlargest(CFG["POOL_SIZE"]).index.values
    S, m = Sigma[np.ix_(pool, pool)], mu[pool]
    ind = pd.factorize(d.loc[pool, "صنعت"])[0]; grp = pd.factorize(d.loc[pool, "بخش"])[0]
    kw = dict(max_w=CFG["MAX_W"], max_ind=CFG["MAX_IND_W"], max_grp=CFG["MAX_GRP_W"])
    L = np.linalg.cholesky(S / CFG["EST_MONTHS"] + 1e-10 * np.eye(len(pool)))
    W, hits, ok_n = np.zeros(len(pool)), np.zeros(len(pool)), 0
    for _ in range(CFG["N_RESAMPLE"]):                             # Michaud resampling
        w = tangency(m + L @ rng.standard_normal(len(pool)), S, ind, grp, **kw)
        if w is not None:
            W += w; hits += (w > 0.01); ok_n += 1
    if ok_n == 0:
        raise RuntimeError("optimizer found no feasible portfolio with positive excess return")
    W /= ok_n; hits /= ok_n
    sel, cnt = [], {}
    for j in np.argsort(-W):                                       # cardinality <= MAX_STOCKS
        if W[j] <= 1e-4 or len(sel) >= CFG["MAX_STOCKS"]:
            break
        if CFG["MAX_PER_IND"] and cnt.get(ind[j], 0) >= CFG["MAX_PER_IND"]:
            continue
        sel.append(j); cnt[ind[j]] = cnt.get(ind[j], 0) + 1
    sel = np.array(sel)
    S2, m2 = S[np.ix_(sel, sel)], m[sel]
    w = None
    for kw2 in (dict(min_w=CFG["MIN_W"] or 0.0, **kw), dict(min_w=0.0)):
        w = tangency(m2, S2, ind[sel], grp[sel], **kw2)
        if w is not None:
            break
    if w is None:
        w = W[sel] / W[sel].sum()
    b = CFG["BLEND"]                                               # ensemble: max-Sharpe + HRP + ERC
    w = cap_renorm(b[0] * w + b[1] * hrp(S2) + b[2] * erc(S2), CFG["MIN_W"] or 0.0, CFG["MAX_W"] or 1.0)
    return pd.Series(w, index=pool[sel]), pd.Series(hits, index=pool)


def portfolio_report(d, w, mu, Sigma, rm, comp, f, freq):
    idx = w.index.values; wv = w.values
    S = Sigma[np.ix_(idx, idx)]; m = mu[idx]
    mu_p, var_p = float(wv @ m), float(wv @ S @ wv)
    vol_p = np.sqrt(var_p)
    util = (mu_p - CFG["FIXED_INCOME"]) / (CFG["RISK_AVERSION"] * var_p)     # utility-optimal stock share
    cap_v = CFG["MAX_PORT_VOL"] / vol_p if CFG["MAX_PORT_VOL"] else 1.0
    share = float(np.clip(min(util, cap_v), 0.0, 1.0))
    rc = wv * (S @ wv) / var_p
    tbl = d.loc[idx, ["سهم", "نام شرکت", "صنعت", "بخش", "قیمت"]].copy()
    tbl["i"] = idx
    tbl["w"] = wv * share; tbl["w_risky"] = wv
    tbl["mu"] = m; tbl["vol"] = rm["vol"][idx]; tbl["beta"] = rm["beta"][idx]
    tbl["rc"] = rc; tbl["score"] = comp.loc[idx].values
    tbl["freq"] = freq.reindex(idx).fillna(0).values
    tbl = tbl.sort_values("w", ascending=False).reset_index(drop=True)
    return dict(
        table=tbl, cash=1 - share, mu_risky=mu_p, vol_risky=vol_p,
        mu=share * mu_p + (1 - share) * CFG["FIXED_INCOME"], vol=share * vol_p,
        sharpe=(mu_p - CFG["RF_MONTHLY"]) / vol_p, beta=float(share * (wv @ rm["beta"][idx])),
        eff_n=1 / float((wv ** 2).sum()), sig_m=rm["sig_m"],
    )


def newest(pattern):
    fs = glob.glob(os.path.join(HERE, "data", pattern))
    if not fs:
        sys.exit(f"no file matching data/{pattern}")
    return max(fs, key=lambda p: (re.findall(r"\d{4}-\d{2}-\d{2}", p) or [""])[0] + str(os.path.getmtime(p)))


def run(screener, industry, out_dir, send=True, history=True):
    import analytics, report
    df = load_data(screener, industry)
    d = build_universe(df)
    print(f"universe: {len(df)} -> {len(d)} stocks with valid data")
    rm = risk_model(d)
    val, vmeta = VAL.value_stocks(d, rm["beta"])                 # equilibrium price + intrinsic value
    tm = TECH.tech_models(d)                                     # technical models + technical equilibrium
    f, comp = factor_scores(d, val, tm)
    mu, pi, mu_m, delta = black_litterman(d, comp, rm)

    # ---- Robust indicator confirmation (daily + weekly) on the best candidates
    ex_sh = pd.Series((mu - CFG["RF_MONTHLY"]) / np.sqrt(np.diag(rm["Sigma"])), index=d.index)
    cand = ex_sh.nlargest(CFG["CONFIRM_CANDIDATES"]).index
    hist = TECH.fetch_history(list(d.loc[cand, "سهم"]), CFG["HISTORY_DAYS"]) if history else {}
    conf = TECH.robust_confirmation(list(d.loc[cand, "سهم"]), hist) if hist else pd.DataFrame()
    proxy = TECH.proxy_confirmation(d)
    proxy = proxy[~proxy.index.duplicated()]
    conf = pd.concat([conf, proxy.drop(conf.index, errors="ignore")]) if len(conf) else proxy
    src = "oxtapus" if hist else "excel"
    print(f"Robust confirmation source: {src}; bullish among candidates: "
          f"{int((conf.reindex(d.loc[cand, 'سهم'])['r_state'] == TECH.UP).sum())}/{len(cand)}")
    allowed = pd.Series((conf.reindex(d["سهم"])["r_state"] == TECH.UP).values, index=d.index)

    w, freq = optimize(d, mu, rm["Sigma"], comp, allowed)
    rep = portfolio_report(d, w, mu, rm["Sigma"], rm, comp, f, freq)
    print(f"mkt E[r]={mu_m:.3f}/mo  stocks E[r]={rep['mu_risky']:.3f} vol={rep['vol_risky']:.3f} "
          f"sharpe={rep['sharpe']:.2f} fixed-income={rep['cash']:.2f}")
    dd = date_from_name(screener, industry)
    ctx = dict(date=dd, d=d, val=val, vmeta=vmeta, tm=tm, f=f, comp=comp, conf=conf, hist=hist, src=src, rep=rep,
               w=w, mu=mu, rm=rm, mu_m=mu_m, delta=delta, n_all=len(df), n_univ=len(d), cfg=CFG, fw=FACTOR_W)
    ctx["an"] = analytics.analyze(ctx)
    os.makedirs(out_dir, exist_ok=True)
    pages = report.build_pages(ctx, out_dir)
    os.makedirs(os.path.join(HERE, "state"), exist_ok=True)
    t = rep["table"]
    json.dump({"date": dd, "fixed_income": rep["cash"], "weights": dict(zip(t["سهم"], t["w"].round(4)))},
              open(os.path.join(HERE, "state", "last_portfolio.json"), "w"), ensure_ascii=False, indent=1)
    print(t[["سهم", "صنعت", "w", "mu", "vol", "beta", "rc", "score"]].round(3).to_string())
    if send:
        send_telegram(pages)
    return ctx, pages


def send_telegram(pngs):
    """Send all pages as ONE album (no caption). Secrets: BOT_TOKEN, CHAT_ID."""
    import requests
    tok, chat = os.getenv("BOT_TOKEN"), os.getenv("CHAT_ID")
    if not tok or not chat:
        print("BOT_TOKEN / CHAT_ID missing -> images saved only.")
        return False
    pngs = list(pngs)[:10]
    files, media = {}, []
    for i, p in enumerate(pngs):
        files[f"p{i}"] = open(p, "rb")
        media.append({"type": "photo", "media": f"attach://p{i}"})
    r = requests.post(f"https://api.telegram.org/bot{tok}/sendMediaGroup",
                      data={"chat_id": chat, "media": json.dumps(media)}, files=files, timeout=300)
    print("Telegram:", r.status_code, r.text[:150])
    return r.ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--screener"); ap.add_argument("--industry")
    ap.add_argument("--out", default=os.path.join(HERE, "output"))
    ap.add_argument("--no-telegram", action="store_true")
    ap.add_argument("--no-history", action="store_true", help="skip price-history download (Robust uses Excel proxy)")
    a = ap.parse_args()
    run(a.screener or newest("screener-data*.xlsx"), a.industry or newest("Industry-data*.xlsx"), a.out,
        send=not a.no_telegram, history=not a.no_history)