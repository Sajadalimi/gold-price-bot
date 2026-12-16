# -*- coding: utf-8 -*-
"""Statistical / probabilistic analysis of the proposed portfolio."""
import numpy as np
import pandas as pd
import cvxpy as cp
from scipy.stats import norm, skew, kurtosis


def _min_var(m, S, target=None):
    n = len(m); w = cp.Variable(n)
    cons = [cp.sum(w) == 1, w >= 0] + ([m @ w == target] if target is not None else [])
    cp.Problem(cp.Minimize(cp.quad_form(w, cp.psd_wrap(S))), cons).solve(solver=cp.CLARABEL)
    return None if w.value is None else np.maximum(w.value, 0)


def frontier(m, S, rf, npts=30):
    w0 = _min_var(m, S)
    lo, hi = float(m @ w0), float(m.max())
    pts = []
    for t in np.linspace(lo, hi * 0.999, npts):
        w = _min_var(m, S, t)
        if w is not None:
            pts.append((float(np.sqrt(w @ S @ w)), float(m @ w)))
    pts = np.array(pts)
    sh = (pts[:, 1] - rf) / pts[:, 0]
    k = int(np.argmax(sh))
    return pts, pts[k], float(sh[k])


def analyze(ctx):
    rep, w, mu, rm, cfg = ctx["rep"], ctx["w"], ctx["mu"], ctx["rm"], ctx["cfg"]
    d = ctx["d"]
    idx = w.index.values; wv = w.values
    Sg = rm["Sigma"]; S = Sg[np.ix_(idx, idx)]; m = mu[idx]
    share = 1 - rep["cash"]; fi = cfg["FIXED_INCOME"]; rf = cfg["RF_MONTHLY"]
    rng = np.random.default_rng(cfg["SEED"])
    n, dfree = 60000, 5
    L = np.linalg.cholesky(S + 1e-12 * np.eye(len(idx)))
    z = rng.standard_normal((n, len(idx))) @ L.T
    chi = rng.chisquare(dfree, size=n)
    z *= (np.sqrt(dfree / chi) / np.sqrt(dfree / (dfree - 2)))[:, None]   # multivariate Student-t, same covariance
    rs = np.maximum(m + z, -0.95)
    rp = share * (rs @ wv) + (1 - share) * fi
    p5 = np.percentile(rp, 5)
    an = dict(rp=rp, mean=rp.mean(), std=rp.std(), skew=float(skew(rp)), kurt=float(kurtosis(rp)),
              var95=p5, var99=np.percentile(rp, 1), cvar95=float(rp[rp <= p5].mean()),
              p_loss=float((rp < 0).mean()), p_below_fi=float((rp < fi).mean()),
              pct={q: float(np.percentile(rp, q)) for q in (5, 25, 50, 75, 95)},
              probs=[(">0", float((rp > 0).mean())), (">3", float((rp > 0.03).mean())),
                     (">10", float((rp > 0.10).mean())), (">20", float((rp > 0.20).mean())),
                     ("<-5", float((rp < -0.05).mean())), ("<-10", float((rp < -0.10).mean()))])
    # estimation-error view of the expected return
    mu_p = float(wv @ m); var_p = float(wv @ S @ wv)
    se = np.sqrt(var_p / cfg["EST_MONTHS"])
    an.update(mu_p=mu_p, vol_p=np.sqrt(var_p), se=se, ci=(mu_p - 1.96 * se, mu_p + 1.96 * se),
              p_mu_gt_rf=float(norm.cdf((mu_p - rf) / se)))
    # structure
    sd = np.sqrt(np.diag(S)); an["corr"] = S / np.outer(sd, sd)
    beta = rm["beta"][idx]; sm = rm["sig_m"]
    sys_var = (beta ** 2) * sm ** 2
    an["sys_share"] = sys_var / sd ** 2
    port_sys = (wv @ beta) ** 2 * sm ** 2
    an.update(sys_port=float(port_sys / var_p), dr=float((wv @ sd) / np.sqrt(var_p)), eff_n=1 / float((wv ** 2).sum()),
              hhi=float((wv ** 2).sum()))
    # efficient frontier of the 10 chosen names (long-only), CML and the final portfolio
    try:
        pts, tang, sh = frontier(m, S, rf)
        an.update(front=pts, tang=tang, tang_sharpe=sh)
    except Exception as e:
        print("frontier failed:", e); an.update(front=None, tang=None, tang_sharpe=np.nan)
    an["stocks_pts"] = np.c_[sd, m]
    return an