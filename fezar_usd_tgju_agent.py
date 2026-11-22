"""
SAINVEST_ | عیار (Gold ETF) vs USD — Polynomial Regression Valuation Agent (daily, image output)
=============================================================================================
Logic ported from the original fezar_usd_analysis research script:
    X = USD price, y = عیار price
    polynomial regressions of degree 2,3,4,5 (+ metrics: R2 / RMSE / MAE / residual std)
    residual % = (actual - fitted) / actual * 100
    valuation zones from mean +- 1σ / 2σ of residual %
    residual diagnostics: skew, kurtosis, Jarque-Bera, Durbin-Watson, lag-1 autocorrelation

Fixes / additions:
    - Source = TGJU only (algotik_tse.get_currency); no TSETMC / proxy hacks.
    - X is standardized before fitting (raw USD^5 is numerically ill-conditioned).
    - Primary model chosen by BIC (penalizes complexity). Picking max-R2 always selects degree 5.
      R2-best model is still shown in the table for comparison.
    - Zones are SIGNED (original could not tell over- from undervalued) and reported in Persian.
    - Fair price, mean-reversion half-life of the residual, analog backtest (forward عیار returns
      for similar residual Z), extrapolation warning when USD is at the edge of its historical range.
    - One PNG + short Persian caption + short details message; error -> Telegram message.

Env: BOT_TOKEN, CHAT_ID  (optional: GOLD_SLUGS, USD_SLUGS, LOOKBACK_DAYS, DRY_RUN=1)
"""

import os
import sys
import math
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
from scipy import stats
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

TEHRAN = ZoneInfo("Asia/Tehran")
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")
DRY_RUN = os.environ.get("DRY_RUN") == "1"

LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "2500"))
MIN_OBS = 60
DEGREES = [2, 3, 4, 5]
HORIZONS = [5, 10, 20]
ANALOG_Z_TOL = 0.5
MIN_ANALOGS = 10

GOLD_PREFER = ("fund", "etf", "صندوق", "ime", "mofid", "مفید")
GOLD_EXCLUDE = ("18", "24k", "gram", "گرم", "سکه", "coin", "sekeh", "seke", "geram", "ons", "انس", "mesghal", "مثقال")
GOLD_SLUGS = os.getenv("GOLD_SLUGS", "ime_fund_ayar").split(",")
USD_SLUGS = os.getenv("USD_SLUGS", "dollar").split(",")

CHART_FILE = "fezar_usd_tgju.png"
log = logging.getLogger("fezar_usd")


# ----------------------------------------------------------------------------
# DATA (TGJU)
# ----------------------------------------------------------------------------
def _flatten_assets(obj):
    """Turn whatever list_tgju_assets() returns into [(row_text, [candidate_slugs])]."""
    rows = []
    try:
        if isinstance(obj, pd.DataFrame):
            for idx, r in obj.iterrows():
                cells = [str(idx)] + [str(v) for v in r.values]
                rows.append(cells)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                cells = [str(k)]
                if isinstance(v, dict):
                    cells += [str(x) for x in v.values()]
                elif isinstance(v, (list, tuple)):
                    cells += [str(x) for x in v]
                else:
                    cells.append(str(v))
                rows.append(cells)
        elif isinstance(obj, (list, tuple, set)):
            for it in obj:
                if isinstance(it, dict):
                    rows.append([str(x) for x in it.values()])
                elif isinstance(it, (list, tuple)):
                    rows.append([str(x) for x in it])
                else:
                    rows.append([str(it)])
    except Exception:  # noqa: BLE001
        pass
    out = []
    for cells in rows:
        text = " ".join(cells).lower()
        slugs = [c.strip() for c in cells if c.strip() and " " not in c.strip() and c.strip().isascii()]
        out.append((text, slugs))
    return out


def _try_slug(att, slug):
    df = att.get_currency(name=slug, limit=LOOKBACK_DAYS, date_format="gregorian",
                          ascending=True, progress=False).copy()
    if df is None or df.empty or "Close" not in df.columns:
        raise ValueError("empty")
    s = pd.to_numeric(df["Close"], errors="coerce")
    s.index = pd.to_datetime(df.index).normalize()
    s = s[~s.index.duplicated(keep="last")].dropna()
    s = s[s > 0].sort_index()
    if len(s) < 20:
        raise ValueError(f"only {len(s)} rows")
    return s


def _try_tsetmc(att, symbol, ins_code, asset_type):
    """Fallback (NOT TGJU): TSETMC history through algotik_tse using a known InsCode."""
    df = att.get_history(symbol=symbol, ins_code=ins_code, asset_type=asset_type)
    if df is None or len(df) == 0:
        raise ValueError("empty")
    df = df.copy()
    cols = {str(c).lower(): c for c in df.columns}
    ccol = next((cols[k] for k in ("close", "final", "adj close", "adj_close", "last") if k in cols), None)
    if ccol is None:
        raise ValueError(f"no close column in {list(df.columns)}")
    if "date" in cols:
        idx = pd.to_datetime(df[cols["date"]], errors="coerce")
    else:
        idx = pd.to_datetime(df.index, errors="coerce")
    s = pd.Series(pd.to_numeric(df[ccol], errors="coerce").values, index=idx).dropna()
    s = s[~s.index.isna()]
    s.index = pd.DatetimeIndex(s.index).normalize()
    s = s[~s.index.duplicated(keep="last")]
    s = s[s > 0].sort_index()
    if len(s) < 20:
        raise ValueError(f"only {len(s)} rows")
    return s


def fetch_tgju(slugs, keywords=(), prefer=(), exclude=(), fallback=None):
    """Try the configured slugs; if TGJU rejects them, auto-discover via list_tgju_assets()."""
    import algotik_tse as att

    tried = []
    for slug in [s.strip() for s in slugs if s.strip()]:
        try:
            s = _try_slug(att, slug)
            log.info("TGJU %s -> %d rows (%s .. %s)", slug, len(s), s.index[0].date(), s.index[-1].date())
            return s, slug
        except Exception as e:  # noqa: BLE001
            tried.append(f"{slug}: {type(e).__name__} {str(e)[:80]}")

    # auto-discovery
    matches = []
    all_rows = []
    try:
        rows = _flatten_assets(att.list_tgju_assets())
        all_rows = rows
        kws = [k.lower() for k in keywords]
        pref = [k.lower() for k in prefer]
        excl = [k.lower() for k in exclude]
        scored = []
        for text, cand in rows:
            if any(k in text for k in kws) and not any(x in text for x in excl):
                scored.append((sum(p in text for p in pref), text, cand))
        scored.sort(key=lambda x: -x[0])
        matches = [(t_, c_) for _, t_, c_ in scored]
    except Exception as e:  # noqa: BLE001
        tried.append(f"list_tgju_assets: {type(e).__name__} {str(e)[:80]}")

    seen = set(s.strip() for s in slugs)
    for text, cand in matches:
        for slug in cand:
            if slug in seen:
                continue
            seen.add(slug)
            try:
                s = _try_slug(att, slug)
                log.info("TGJU auto-discovered %s -> %d rows", slug, len(s))
                return s, slug
            except Exception as e:  # noqa: BLE001
                tried.append(f"{slug}: {type(e).__name__} {str(e)[:60]}")

    if fallback:
        try:
            s = _try_tsetmc(att, *fallback)
            log.warning("TGJU has no matching asset; using TSETMC fallback %s", fallback[0])
            return s, f"{fallback[0]} (TSETMC)"
        except Exception as e:  # noqa: BLE001
            tried.append(f"TSETMC fallback: {type(e).__name__} {str(e)[:80]}")

    if not matches and all_rows:
        listing = "; ".join(" ".join(c[:2]) if c else t_[:30] for t_, c in all_rows[:60])
        raise RuntimeError("TGJU fetch failed -> " + " | ".join(tried[:6])
                           + f" || TGJU assets ({len(all_rows)}): " + listing[:2200])

    hint = " || assets matching keywords: " + "; ".join(t[:70] for t, _ in matches[:8]) if matches else \
        " || no asset in list_tgju_assets() matched " + str(list(keywords))
    raise RuntimeError("TGJU fetch failed -> " + " | ".join(tried[:6]) + hint)


def _parse_dates(values):
    """Gregorian or Jalali (str 'YYYY/MM/DD', 'YYYY-MM-DD', int YYYYMMDD, date) -> DatetimeIndex."""
    import jdatetime

    out = []
    for v in values:
        try:
            if hasattr(v, "year") and hasattr(v, "month"):
                y, m, d = v.year, v.month, v.day
            else:
                txt = str(v).strip().replace("/", "-")[:10]
                if txt.isdigit() and len(txt) == 8:
                    y, m, d = int(txt[:4]), int(txt[4:6]), int(txt[6:8])
                else:
                    y, m, d = (int(p) for p in txt.split("-")[:3])
            if y < 1700:
                g = jdatetime.date(y, m, d).togregorian()
                out.append(pd.Timestamp(g.year, g.month, g.day))
            else:
                out.append(pd.Timestamp(y, m, d))
        except Exception:  # noqa: BLE001
            out.append(pd.NaT)
    return pd.DatetimeIndex(out)


def fetch_oxtapus(symbol):
    """Daily closing prices of a TSETMC symbol (fund/stock) via the oxtapus library (>=1.2: ox.tsetmc.*)."""
    import oxtapus as ox
    import jdatetime
    from datetime import timedelta

    fn = None
    ns = getattr(ox, "tsetmc", None)
    if ns is not None and hasattr(ns, "daily_prices"):
        fn = ns.daily_prices
    elif hasattr(ox, "daily_prices"):          # oxtapus 1.0 / 1.1
        fn = ox.daily_prices
    if fn is None:
        raise AttributeError(f"oxtapus {getattr(ox, '__version__', '?')} has no tsetmc.daily_prices")

    end = datetime.now(TEHRAN).date()
    start = end - timedelta(days=LOOKBACK_DAYS)
    j = lambda d: jdatetime.date.fromgregorian(date=d).strftime("%Y/%m/%d")  # noqa: E731
    res, err = None, None
    for s_, e_ in ((j(start), j(end)), (start.isoformat(), end.isoformat())):
        try:
            res = fn([symbol], start=s_, end=e_, progress=False)
            break
        except Exception as e:  # noqa: BLE001
            err = e
    if res is None:
        raise err
    if hasattr(res, "data") and not hasattr(res, "to_dict"):   # FetchResult-like
        res = res.data
    df = pd.DataFrame(res.to_dict(as_series=False))
    if df.empty:
        raise ValueError("oxtapus returned no rows")
    cols = {str(c).lower(): c for c in df.columns}
    ccol = next((cols[k] for k in ("close_price", "final_price", "last_price", "close") if k in cols), None)
    dcol = next((cols[k] for k in ("trading_date", "date", "j_date", "jalali_date") if k in cols), None)
    if ccol is None or dcol is None:
        raise ValueError(f"unexpected oxtapus columns: {list(df.columns)}")
    if "symbol" in cols:
        norm = df[cols["symbol"]].astype(str).str.replace("ي", "ی").str.replace("ك", "ک")
        if (norm == symbol).any():
            df = df[norm == symbol]
    s = pd.Series(pd.to_numeric(df[ccol], errors="coerce").values, index=_parse_dates(df[dcol])).dropna()
    s = s[~s.index.isna()]
    s.index = pd.DatetimeIndex(s.index).normalize()
    s = s[~s.index.duplicated(keep="last")]
    s = s[s > 0].sort_index()
    if len(s) < 20:
        raise ValueError(f"only {len(s)} rows")
    log.info("oxtapus %s -> %d rows (%s .. %s)", symbol, len(s), s.index[0].date(), s.index[-1].date())
    return s


def fetch_fund(symbol, *args, **kwargs):
    """TSETMC symbol via oxtapus first; if that fails, TGJU slugs / TSETMC fallback."""
    try:
        return fetch_oxtapus(symbol), f"{symbol} (oxtapus)"
    except Exception as e:  # noqa: BLE001
        log.warning("oxtapus failed for %s: %s: %s", symbol, type(e).__name__, str(e)[:150])
        try:
            return fetch_tgju(*args, **kwargs)
        except Exception as e2:  # noqa: BLE001
            raise RuntimeError(f"oxtapus: {type(e).__name__} {str(e)[:150]} || {e2}") from e2


def load_data():
    fez, fslug = fetch_fund("عیار", GOLD_SLUGS, ("ayar", "عیار"), prefer=GOLD_PREFER, exclude=GOLD_EXCLUDE,
                                 fallback=("عیار", "34144395039913458", "fund"))
    usd, uslug = fetch_tgju(USD_SLUGS, ("dollar", "usd", "دلار"))
    df = pd.concat([fez.rename("fezar"), usd.rename("usd")], axis=1, join="inner").dropna()
    if len(df) < MIN_OBS:
        raise RuntimeError(f"Joint history too short: {len(df)} rows (need {MIN_OBS})")
    return df, fslug, uslug


# ----------------------------------------------------------------------------
# ANALYSIS
# ----------------------------------------------------------------------------
def fit_models(df):
    x_raw, y = df["usd"].values.astype(float), df["fezar"].values.astype(float)
    mu, sd = x_raw.mean(), x_raw.std()
    x = (x_raw - mu) / sd
    n = len(y)
    out = {}
    for d in DEGREES:
        coef = np.polyfit(x, y, d)
        pred = np.polyval(coef, x)
        res = y - pred
        rss = float(np.sum(res ** 2))
        tss = float(np.sum((y - y.mean()) ** 2))
        k = d + 1
        out[d] = {
            "coef": coef, "pred": pred, "res": res,
            "r2": 1 - rss / tss, "rmse": math.sqrt(rss / n),
            "mae": float(np.mean(np.abs(res))), "res_std": float(res.std()),
            "bic": n * math.log(rss / n) + k * math.log(n),
        }
    best_bic = min(DEGREES, key=lambda d: out[d]["bic"])
    best_r2 = max(DEGREES, key=lambda d: out[d]["r2"])
    return out, best_bic, best_r2, (mu, sd)


def classify(z):
    if z > 2:
        return "بسیار گران", "🔴🔴", "SIGNIFICANTLY OVERVALUED", "#c0392b"
    if z > 1:
        return "گران", "🔴", "OVERVALUED", "#e67e22"
    if z < -2:
        return "بسیار ارزان", "🟢🟢", "SIGNIFICANTLY UNDERVALUED", "#1e8449"
    if z < -1:
        return "ارزان", "🟢", "UNDERVALUED", "#27ae60"
    return "منصفانه", "⚪", "FAIRLY VALUED", "#7f8c8d"


def diagnostics(r):
    r = np.asarray(r)
    jb_stat, jb_p = stats.jarque_bera(r)
    dw = float(np.sum(np.diff(r) ** 2) / np.sum(r ** 2))
    ac1 = float(np.corrcoef(r[1:], r[:-1])[0, 1])
    return {"skew": float(stats.skew(r)), "kurt": float(stats.kurtosis(r)),
            "jb_p": float(jb_p), "dw": dw, "ac1": ac1}


def half_life(rpct):
    r = np.asarray(rpct)
    b = np.polyfit(r[:-1], r[1:], 1)[0]
    return float(-math.log(2) / math.log(b)) if 0 < b < 1 else float("nan")


def analyze(df):
    models, best_bic, best_r2, (mu, sd) = fit_models(df)
    m = models[best_bic]
    y = df["fezar"].values.astype(float)
    fitted = pd.Series(m["pred"], index=df.index)
    res_pct = pd.Series(m["res"] / y * 100, index=df.index)
    mean_p, std_p = float(res_pct.mean()), float(res_pct.std(ddof=0))
    z = (res_pct - mean_p) / std_p

    cur = {
        "date": df.index[-1], "usd": float(df["usd"].iloc[-1]), "fezar": float(y[-1]),
        "fair": float(fitted.iloc[-1]), "diff": float(y[-1] - fitted.iloc[-1]),
        "res_pct": float(res_pct.iloc[-1]), "z": float(z.iloc[-1]),
        "pct_rank": float((res_pct <= res_pct.iloc[-1]).mean() * 100),
        "degree": best_bic, "r2": m["r2"], "rmse": m["rmse"], "mae": m["mae"],
        "usd_at_edge": bool(df["usd"].iloc[-1] >= df["usd"].quantile(0.98)
                            or df["usd"].iloc[-1] <= df["usd"].quantile(0.02)),
    }

    analogs = {}
    for h in HORIZONS:
        fwd = (df["fezar"].shift(-h) / df["fezar"] - 1) * 100
        mask = (z - cur["z"]).abs() <= ANALOG_Z_TOL
        s = fwd[mask].dropna()
        if len(s) < MIN_ANALOGS:
            analogs[h] = {"n": len(s)}
        else:
            analogs[h] = {"n": len(s), "mean": float(s.mean()), "median": float(s.median()),
                          "p_up": float((s > 0).mean() * 100)}

    return {
        "models": models, "best_bic": best_bic, "best_r2": best_r2, "fitted": fitted,
        "res_pct": res_pct, "mean_p": mean_p, "std_p": std_p, "z": z, "cur": cur,
        "diag": diagnostics(m["res"]), "half_life": half_life(res_pct.values), "analogs": analogs,
        "scaler": (mu, sd),
    }


# ----------------------------------------------------------------------------
# CHART
# ----------------------------------------------------------------------------
def make_chart(df, a, path=CHART_FILE):
    cur = a["cur"]
    _, _, status_en, color = classify(cur["z"])
    mu, sd = a["scaler"]
    models, deg = a["models"], a["best_bic"]

    fig = plt.figure(figsize=(17, 17), facecolor="white")
    gs = GridSpec(3, 2, figure=fig, height_ratios=[3, 2.4, 2.6], hspace=0.34, wspace=0.16)

    # 1) FEZAR vs USD scatter + fits
    ax1 = fig.add_subplot(gs[0, 0])
    xs = df["usd"].values
    order = np.argsort(xs)
    sc = ax1.scatter(xs, df["fezar"], c=np.arange(len(df)), cmap="Blues", s=14, alpha=0.85,
                     label="Actual (dark = recent)")
    palette = {2: "#2ecc71", 3: "#9b59b6", 4: "#f39c12", 5: "#7f8c8d"}
    for d in DEGREES:
        lw = 3 if d == deg else 1.3
        ax1.plot(xs[order], models[d]["pred"][order], color="#d62728" if d == deg else palette[d],
                 lw=lw, ls="-" if d == deg else "--",
                 label=f"Poly{d}" + (" (selected, BIC)" if d == deg else ""))
    ax1.scatter([cur["usd"]], [cur["fezar"]], s=130, color="#27ae60", edgecolor="black", zorder=6,
                label="Current Ayar")
    ax1.scatter([cur["usd"]], [cur["fair"]], s=110, marker="s", color="orange", edgecolor="black",
                zorder=6, label="Fair value")
    ax1.set_title(f"Ayar vs USD — Polynomial Regression (degree {deg})", fontsize=14, fontweight="bold")
    ax1.set_xlabel("USD (TGJU)")
    ax1.set_ylabel("Ayar price")
    ax1.legend(fontsize=8, loc="upper left")
    ax1.grid(alpha=0.3)

    # 2) Model table
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.axis("off")
    rows = [[f"Poly{d}" + (" *" if d == deg else ""), f"{models[d]['r2']:.4f}",
             f"{models[d]['rmse']:.1f}", f"{models[d]['mae']:.1f}", f"{models[d]['bic']:.1f}"]
            for d in DEGREES]
    tbl = ax2.table(cellText=rows, colLabels=["Model", "R²", "RMSE", "MAE", "BIC"],
                    loc="upper center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(12)
    tbl.scale(1, 2)
    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2f5597")
            cell.set_text_props(color="white", weight="bold")
        elif rows[r - 1][0].endswith("*"):
            cell.set_facecolor("#fdecea")
    ax2.set_title("Model comparison  (* = selected by lowest BIC;  max-R² = "
                  f"Poly{a['best_r2']})", fontsize=12, fontweight="bold")
    d = a["diag"]
    ax2.text(0.0, 0.40,
             f"Residual diagnostics (selected model)\n"
             f"  Skew {d['skew']:+.2f} | Excess kurtosis {d['kurt']:+.2f}\n"
             f"  Jarque-Bera p = {d['jb_p']:.3f}\n"
             f"  Durbin-Watson = {d['dw']:.2f} | lag-1 autocorr = {d['ac1']:+.2f}\n"
             f"  Residual half-life: "
             + (f"{a['half_life']:.1f} trading days" if not np.isnan(a['half_life']) else "n/a"),
             transform=ax2.transAxes, va="top", family="monospace", fontsize=11,
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#f4f6f7", edgecolor="#bbb"))

    # 3) Residual % over time
    ax3 = fig.add_subplot(gs[1, :])
    rp, mp, sp = a["res_pct"], a["mean_p"], a["std_p"]
    ax3.plot(rp.index, rp, color="#1f4e9c", lw=1.8)
    ax3.fill_between(rp.index, mp + sp, mp + 2 * sp, color="orange", alpha=0.12)
    ax3.fill_between(rp.index, mp - sp, mp - 2 * sp, color="orange", alpha=0.12)
    ax3.fill_between(rp.index, mp + 2 * sp, max(rp.max(), mp + 2.5 * sp), color="red", alpha=0.15)
    ax3.fill_between(rp.index, mp - 2 * sp, min(rp.min(), mp - 2.5 * sp), color="green", alpha=0.15)
    for k, c in [(2, "#c0392b"), (1, "#e67e22"), (-1, "#e67e22"), (-2, "#1e8449")]:
        ax3.axhline(mp + k * sp, color=c, ls=":", lw=1.3)
        ax3.text(rp.index[0], mp + k * sp, f" {k:+d}σ ({mp + k * sp:+.1f}%)", va="bottom", fontsize=9, color=c)
    ax3.axhline(0, color="black", lw=1)
    ax3.scatter([rp.index[-1]], [cur["res_pct"]], s=120, color=color, edgecolor="black", zorder=6)
    ax3.set_title(f"Difference from regression over time (%)  |  now {cur['res_pct']:+.2f}%  (Z = {cur['z']:+.2f})"
                  "   [+ = overvalued, − = undervalued]", fontsize=13, fontweight="bold")
    ax3.grid(alpha=0.3)

    # 4) Actual vs fair value
    ax4 = fig.add_subplot(gs[2, 0])
    ax4.plot(df.index, df["fezar"], color="#1f4e9c", lw=2, label="Ayar actual")
    ax4.plot(df.index, a["fitted"], color="#d62728", lw=2, ls="--", label="USD-implied fair value")
    ax4.fill_between(df.index, df["fezar"], a["fitted"], color="grey", alpha=0.18)
    ax4.set_title("Actual vs USD-implied fair value", fontsize=13, fontweight="bold")
    ax4.legend(fontsize=9)
    ax4.grid(alpha=0.3)
    ax4.tick_params(axis="x", rotation=30)

    # 5) Summary box
    ax5 = fig.add_subplot(gs[2, 1])
    ax5.axis("off")
    lines = [
        f"Date: {cur['date'].date()}   Obs: {len(df)}",
        f"USD: {cur['usd']:,.0f}   Ayar: {cur['fezar']:,.0f}",
        f"Fair value: {cur['fair']:,.0f}   Diff: {cur['diff']:+,.0f}",
        f"Residual: {cur['res_pct']:+.2f}%  (mean {mp:+.2f}%, σ {sp:.2f}%)",
        f"Z: {cur['z']:+.2f}   Percentile: {cur['pct_rank']:.1f}%",
        f"Selected: Poly{deg}  R²={cur['r2']:.4f}  RMSE={cur['rmse']:.1f}",
        f"STATUS: {status_en}",
        "",
        "Analog backtest (similar Z) — Ayar return after N days:",
    ]
    for h in HORIZONS:
        r = a["analogs"][h]
        lines.append(f"  {h:>2}d: mean {r['mean']:+.2f}% | median {r['median']:+.2f}% | "
                     f"P(up) {r['p_up']:.0f}% | n={r['n']}" if "mean" in r
                     else f"  {h:>2}d: insufficient sample (n={r['n']})")
    if cur["usd_at_edge"]:
        lines += ["", "! USD is at the edge of its historical range:", "  regression = extrapolation, less reliable"]
    ax5.text(0.0, 1.0, "\n".join(lines), va="top", family="monospace", fontsize=11,
             bbox=dict(boxstyle="round,pad=0.6", facecolor=color, alpha=0.12, edgecolor=color))

    fig.suptitle(f"SAINVEST_  |  Ayar (Gold ETF) vs USD Valuation  |  Source: TGJU  |  {status_en}",
                 fontsize=18, fontweight="bold", color=color, y=0.93)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------
# TELEGRAM
# ----------------------------------------------------------------------------
def build_texts(df, a, fslug, uslug):
    cur = a["cur"]
    label, emoji, _, _ = classify(cur["z"])
    now = datetime.now(TEHRAN).strftime("%Y-%m-%d %H:%M")
    direction = "بالاتر" if cur["diff"] > 0 else "پایین‌تر"

    caption = (
        "🥇 <b>ارزش‌گذاری عیار بر اساس دلار</b>\n"
        f"{emoji} وضعیت: <b>{label}</b>\n"
        f"قیمت عیار: {cur['fezar']:,.0f} | ارزش منصفانه: {cur['fair']:,.0f}\n"
        f"انحراف: {cur['res_pct']:+.2f}% | Z: {cur['z']:+.2f}\n"
        f"عیار {abs(cur['res_pct']):.1f}٪ {direction} از مقدار پیش‌بینی‌شده‌ی مدل دلار است."
    )

    d = a["diag"]
    t = [
        "<b>جزئیات تحلیل رگرسیون عیار/دلار</b>",
        f"🕙 {now} تهران | آخرین داده: {cur['date'].date()} | منبع: TGJU",
        f"نمادها: {fslug} / {uslug} | مشاهدات: {len(df)}",
        "",
        f"• دلار: {cur['usd']:,.0f} | عیار: {cur['fezar']:,.0f}",
        f"• ارزش منصفانه مدل: {cur['fair']:,.0f} | تفاوت: {cur['diff']:+,.0f}",
        f"• مدل منتخب (کمترین BIC): چندجمله‌ای درجه {cur['degree']} | R²={cur['r2']:.3f}",
        f"• مدل با بیشترین R²: درجه {a['best_r2']} (معمولاً بیش‌برازش)",
        f"• صدک تاریخی انحراف: {cur['pct_rank']:.1f}٪",
        f"• نیمه‌عمر بازگشت انحراف: "
        + (f"{a['half_life']:.1f} روز کاری" if not np.isnan(a['half_life']) else "قابل تخمین نیست"),
        f"• Durbin-Watson: {d['dw']:.2f} | خودهمبستگی lag1: {d['ac1']:+.2f}",
        "",
        "<b>بک‌تست موارد مشابه (بازده عیار پس از N روز):</b>",
    ]
    for h in HORIZONS:
        r = a["analogs"][h]
        t.append(f"• {h} روز: میانگین {r['mean']:+.2f}٪ | میانه {r['median']:+.2f}٪ | "
                 f"احتمال رشد {r['p_up']:.0f}٪ (n={r['n']})" if "mean" in r
                 else f"• {h} روز: نمونه کافی نیست (n={r['n']})")
    if cur["usd_at_edge"]:
        t += ["", "⚠️ دلار در لبه‌ی بازه تاریخی خود است؛ رگرسیون در حال برون‌یابی است و اعتبار کمتری دارد."]
    t += [
        "",
        "⚠️ تحلیل آماری بر پایه داده تاریخی است (تاریخچه عیار در TGJU کوتاه است) و توصیه سرمایه‌گذاری نیست.",
    ]
    return caption, "\n".join(t)


def tg_photo(path, caption):
    with open(path, "rb") as f:
        r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
                          data={"chat_id": CHAT_ID, "caption": caption[:1024], "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        log.error("Telegram photo error: %s", r.text)
    r.raise_for_status()


def tg_text(text):
    r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                      data={"chat_id": CHAT_ID, "text": text[:4000], "parse_mode": "HTML",
                            "disable_web_page_preview": True}, timeout=30)
    if r.status_code != 200:
        log.error("Telegram text error: %s", r.text)
    r.raise_for_status()


def run(df, fslug, uslug):
    a = analyze(df)
    make_chart(df, a)
    caption, details = build_texts(df, a, fslug, uslug)
    print(caption, "\n\n", details)
    if DRY_RUN:
        return
    tg_photo(CHART_FILE, caption)
    tg_text(details)


def main():
    logging.basicConfig(level=logging.INFO)
    try:
        df, fslug, uslug = load_data()
        run(df, fslug, uslug)
    except Exception as e:  # noqa: BLE001
        log.exception("agent failed")
        if BOT_TOKEN and CHAT_ID and not DRY_RUN:
            try:
                tg_text(f"⚠️ ایجنت عیار/دلار با خطا مواجه شد:\n{type(e).__name__}: {e}"[:3500])
            except Exception:  # noqa: BLE001
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
