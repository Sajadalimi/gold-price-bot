# -*- coding: utf-8 -*-
"""
Fundamental valuation layer (all inputs come from the screener Excel)

قیمت تعادلی (equilibrium price)  = market-implied: how the whole market prices growth, profitability, leverage and
                                   risk. Four cross-sectional robust regressions of log(multiple):
                                   P/E, P/B, P/S, EV/EBIT  ->  fair multiple x per-share base  -> blended by R^2.
ارزش ذاتی (intrinsic value)      = cash-flow based, 5-year fade + terminal value:
                                   DDM, FCFE-DCF, FCFF-DCF (WACC), Residual Income (Edwards-Bell-Ohlson).

Nominal-rial consistency: rf = 3%/month  ->  rf_ann = 1.03^12 - 1 (also the inflation proxy).
  Ke   = (1+rf_ann)(1+beta*ERP_real) - 1          g_T = (1+rf_ann)(1+g_real) - 1
"""
import numpy as np
import pandas as pd

V = dict(
    RF_MONTHLY=0.03, ERP_REAL=0.10, G_REAL=0.03, KD_SPREAD=0.05, TAX=0.25, ROE_FADE=0.60, YEARS=5,
    W_INT=dict(ddm=0.15, fcfe=0.25, fcff=0.25, ri=0.35),
    CLIP=(0.15, 3.0),                       # each model value limited to 0.15x ... 3x of price (beyond = model error)
)


def _g(d, col):
    return d[col] if col in d else pd.Series(np.nan, index=d.index)


def growth_estimate(d, gT):
    """Blend of sustainable growth (ROE x retention), 3-5y CAGRs and the latest year, faded later."""
    sust = d["ROE"].clip(-0.5, 1.2) * (1 - d["Payout Ratio"].clip(0, 1).fillna(0.3))
    hist = pd.concat([d[c] for c in ["Revenue 3-Yr GR", "Revenue 5-Yr GR", "NI 3-Yr GR", "NI 5-Yr GR",
                                     "OP 3-Yr GR", "OP 5-Yr GR"]], axis=1).clip(-0.3, 1.5).median(axis=1)
    rec = pd.concat([d["Revenue 1-Yr GR"].clip(-0.5, 1.5), d["NI 1-Yr GR"].clip(-0.5, 1.5)], axis=1).mean(axis=1)
    parts = pd.concat([sust * 0.35, hist * 0.45, rec * 0.20], axis=1)
    w = pd.concat([sust.notna() * 0.35, hist.notna() * 0.45, rec.notna() * 0.20], axis=1)
    g0 = (parts.fillna(0).sum(axis=1) / w.sum(axis=1).replace(0, np.nan)).fillna(gT)
    return g0.clip(-0.2, 0.9)


def _pv_stream(c0, g0, gT, ke, years):
    """PV of a cash flow growing from g0 (fading linearly to gT) for `years`, plus Gordon terminal value."""
    cf, pv = c0.copy(), 0.0
    for t in range(1, years + 1):
        gt = g0 + (gT - g0) * t / years
        cf = cf * (1 + gt)
        pv = pv + cf / (1 + ke) ** t
    tv = cf * (1 + gT) / (ke - gT)
    return pv + tv / (1 + ke) ** years


def _residual_income(b0, roe0, payout, ke, gT, years, w):
    b, pv, roe = b0.copy(), 0.0, roe0.clip(-0.3, 1.2)
    ri = 0.0
    for t in range(1, years + 1):
        roe_t = ke + (roe - ke) * w if t > 1 else roe
        ri = (roe_t - ke) * b
        pv = pv + ri / (1 + ke) ** t
        b = b * (1 + roe_t * (1 - payout))
        roe = roe_t
    tv = w * ri / (1 + ke - w)                    # residual income fades with persistence w
    return b0 + pv + tv / (1 + ke) ** years


def _robust_ols(X, y, trim=2.5):
    ok = y.notna() & X.notna().all(axis=1)
    A = X.values.astype(float)
    b = np.linalg.lstsq(A[ok], y[ok], rcond=None)[0]
    res = y - A @ b
    keep = ok & (res.abs() < trim * res[ok].std())
    b = np.linalg.lstsq(A[keep], y[keep], rcond=None)[0]
    pred = pd.Series(A @ b, index=X.index)
    r = (y - pred)[keep]
    r2 = 1 - (r ** 2).sum() / ((y[keep] - y[keep].mean()) ** 2).sum()
    return pred, float(r2), float(r.std()), int(keep.sum())


def value_stocks(d, beta):
    """d: universe frame (screener + industry). beta: array aligned with d (model beta)."""
    rf_a = (1 + V["RF_MONTHLY"]) ** 12 - 1
    gT = (1 + rf_a) * (1 + V["G_REAL"]) - 1
    price = d["قیمت"].astype(float)
    b = pd.Series(np.asarray(beta, float), index=d.index)
    ke = ((1 + rf_a) * (1 + b * V["ERP_REAL"]) - 1).clip(lower=gT + 0.04)
    g0 = growth_estimate(d, gT)
    pe, pb, ps = (d[c].where(d[c] > 0) for c in ("P/E (ttm)", "P/B", "P/S"))
    evx, pfe, pff = d["EV/EBIT"].where(d["EV/EBIT"] > 0), d["P/FCFE"].where(d["P/FCFE"] > 0), d["P/FCFF"].where(d["P/FCFF"] > 0)
    eps, bvps, sps = price / pe, price / pb, price / ps
    de = d["Debt/Eq"].clip(0, 10).fillna(d["Debt/Eq"].median())
    debt_ps = de * bvps
    payout = d["Payout Ratio"].clip(0, 1).fillna(0.3)
    out = pd.DataFrame(index=d.index)
    out["ke"], out["g0"], out["gT"] = ke, g0, gT

    # ---------------- intrinsic value: cash-flow models ----------------
    dps = (price * d["Dividend Yield"]).where(d["Dividend Yield"] > 0)
    out["int_ddm"] = _pv_stream(dps, g0, gT, ke, V["YEARS"])
    out["int_fcfe"] = _pv_stream(price / pfe, g0, gT, ke, V["YEARS"])
    wd = (de / (1 + de)).clip(0, 0.6)
    kd = (1 + rf_a) * (1 + V["KD_SPREAD"]) - 1
    wacc = ((1 - wd) * ke + wd * kd * (1 - V["TAX"])).clip(lower=gT + 0.04)
    out["int_fcff"] = _pv_stream(price / pff, g0, gT, wacc, V["YEARS"]) - debt_ps
    out["int_ri"] = _residual_income(bvps, d["ROE"], payout, ke, gT, V["YEARS"], V["ROE_FADE"])
    lo, hi = V["CLIP"]
    for k in ("ddm", "fcfe", "fcff", "ri"):
        out[f"int_{k}"] = out[f"int_{k}"].where((out[f"int_{k}"] > lo * price) & np.isfinite(out[f"int_{k}"]))
        out[f"int_{k}"] = out[f"int_{k}"].clip(upper=hi * price)
    w = pd.DataFrame({k: out[f"int_{k}"].notna() * v for k, v in V["W_INT"].items()})
    num = sum(out[f"int_{k}"].fillna(0) * V["W_INT"][k] for k in V["W_INT"])
    out["intrinsic"] = num / w.sum(axis=1).replace(0, np.nan)
    out["n_int"] = w.gt(0).sum(axis=1)
    cols = pd.concat([out[f"int_{k}"] for k in V["W_INT"]], axis=1)
    out["int_lo"], out["int_hi"] = cols.min(axis=1), cols.max(axis=1)

    # ---------------- equilibrium price: market-implied regressions ----------------
    base = pd.DataFrame({"roe": d["ROE"].clip(-0.3, 1.5), "roa": d["ROA"].clip(-0.3, 1.5), "g0": g0,
                         "opm": d["OP Margin"].clip(-0.5, 1), "npm": d["NP Margin"].clip(-0.5, 1),
                         "lev": np.log1p(de), "beta": b, "payout": payout,
                         "size": np.log(d["ارزش بازار"].clip(lower=1e9))})
    base = base.fillna(base.median())
    dum = pd.get_dummies(d["بخش"], drop_first=True).astype(float)
    specs = {
        "pe": (np.log(pe.where((pe > 1) & (pe < 80))), ["roe", "g0", "opm", "lev", "beta", "payout", "size"]),
        "pb": (np.log(pb.where((pb > 0.1) & (pb < 40))), ["roe", "g0", "lev", "beta", "payout", "size"]),
        "ps": (np.log(ps.where((ps > 0.05) & (ps < 30))), ["npm", "opm", "g0", "lev", "beta", "size"]),
        "ev": (np.log(evx.where((evx > 0.5) & (evx < 60))), ["roa", "g0", "opm", "lev", "beta", "size"]),
    }
    ev_ps = price + debt_ps
    info = {}
    for k, (y, feats) in specs.items():
        X = pd.concat([pd.Series(1.0, index=d.index, name="c"), base[feats], dum], axis=1)
        pred, r2, sd, n = _robust_ols(X, y)
        fm = np.exp(pred)
        if k == "pe":   val = eps * fm
        elif k == "pb": val = bvps * fm
        elif k == "ps": val = sps * fm
        else:           val = (ev_ps / evx) * fm - debt_ps
        out[f"eq_{k}"] = val.where(val > lo * price).clip(upper=hi * price)
        out[f"fm_{k}"] = fm
        info[k] = dict(r2=r2, sd=sd, n=n)
    ew = {k: max(info[k]["r2"], 0.05) for k in info}
    wsum = sum(out[f"eq_{k}"].notna() * ew[k] for k in ew)
    out["equilibrium"] = sum(out[f"eq_{k}"].fillna(0) * ew[k] for k in ew) / wsum.replace(0, np.nan)
    sd_all = sum(info[k]["sd"] * ew[k] for k in ew) / sum(ew.values())
    out["eq_lo"], out["eq_hi"] = out["equilibrium"] * np.exp(-sd_all), out["equilibrium"] * np.exp(sd_all)

    # ---------------- combined view ----------------
    out["price"] = price
    out["eq_up"] = out["equilibrium"] / price - 1
    out["int_up"] = out["intrinsic"] / price - 1
    both = pd.concat([np.log(out["equilibrium"] / price), np.log(out["intrinsic"] / price)], axis=1)
    out["gap"] = both.mean(axis=1)                       # average log mispricing (used as a factor)
    out["fair"] = np.exp(np.log(out[["equilibrium", "intrinsic"]]).mean(axis=1))
    out["fair_up"] = out["fair"] / price - 1
    meta = dict(rf_ann=rf_a, gT=gT, erp=V["ERP_REAL"], g_real=V["G_REAL"], ke_med=float(ke.median()),
                g0_med=float(g0.median()), reg=info, wd_med=float(wd.median()))
    return out, meta