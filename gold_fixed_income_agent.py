"""
SAINVEST_ | Gold ETF (عیار) / Fixed-Income Fund (کارا) Ratio Agent  — daily, image output
=========================================================================================
Logic ported 1:1 from the original research script
(gold_fixed_income_analysis.py):
    ratio = عیار / کارا
    polynomial regression (degree 2 = primary, linear + degree 3 for comparison) on time index
    deviation % = (ratio - fit) / fit * 100
    +-1 / +-2 standard-deviation bands around the fit
    zone classification, 20-day rolling Z-score, Bollinger bands on the ratio

Added on top of the original:
    - Data source = TGJU (via algotik_tse.get_currency), no TSETMC (blocked from GitHub IPs)
    - Walk-forward (no-lookahead) Z-score: at every day the regression is fit ONLY on past data
    - Analog backtest on the walk-forward Z: what the ratio did 5/10/20 trading days later
      in historically similar situations (probability + mean/median)
    - Percentile rank of the current deviation, rebased price panel, model-comparison table
    - Single high-quality PNG + short Persian caption + short details message
    - Failure -> Telegram error message instead of silent crash

Env vars: BOT_TOKEN, CHAT_ID   (optional: GOLD_SLUGS, FIXED_SLUGS, LOOKBACK_DAYS, DRY_RUN)
"""
import tse_cache  # noqa
import os
import sys
import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

# ----------------------------------------------------------------------------
# CONFIG
# ----------------------------------------------------------------------------
TEHRAN = ZoneInfo("Asia/Tehran")
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")
DRY_RUN = os.environ.get("DRY_RUN") == "1"

LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "2500"))
MIN_OBS = 60                      # minimum joint observations
WF_MIN_TRAIN = 40                 # minimum training window for walk-forward fit
PRIMARY_DEGREE = 2
ROLL = 20
HORIZONS = [5, 10, 20]            # trading days
ANALOG_Z_TOL = 0.5
MIN_ANALOGS = 10

# TGJU slugs. عیار is confirmed (ime_fund_ayar). The کارا slug is tried in order;
# override with the FIXED_SLUGS env var (comma separated) once you know the exact one.
GOLD_PREFER = ("fund", "etf", "صندوق", "ime", "mofid", "مفید")
GOLD_EXCLUDE = ("18", "24k", "gram", "گرم", "سکه", "coin", "sekeh", "seke", "geram", "ons", "انس", "mesghal", "مثقال")
GOLD_SLUGS = os.getenv("GOLD_SLUGS", "ime_fund_ayar").split(",")
FIXED_SLUGS = os.getenv("FIXED_SLUGS", "kara,fund_kara,ime_fund_kara,bourse_kara").split(",")

CHART_FILE = "gold_fixed_income_ratio.png"

log = logging.getLogger("gold_fixed")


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
    gold, gslug = fetch_fund("عیار", GOLD_SLUGS, ("ayar", "عیار"), prefer=GOLD_PREFER, exclude=GOLD_EXCLUDE,
                                 fallback=("عیار", "34144395039913458", "fund"))
    fixed, fslug = fetch_fund("کارا", FIXED_SLUGS, ("kara", "کارا"),
                                fallback=("کارا", "71843282162462661", "fund"))
    df = pd.concat([gold.rename("gold"), fixed.rename("fixed")], axis=1, join="inner").dropna()
    if len(df) < MIN_OBS:
        raise RuntimeError(f"Joint history too short: {len(df)} rows (need {MIN_OBS})")
    df["ratio"] = df["gold"] / df["fixed"]
    return df, gslug, fslug


# ----------------------------------------------------------------------------
# ANALYSIS
# ----------------------------------------------------------------------------
def fit_poly(y, deg, t=None):
    t = np.arange(len(y)) if t is None else t
    coef = np.polyfit(t, y, deg)
    return coef, np.polyval(coef, t)


def model_comparison(ratio):
    y = ratio.values
    out = {}
    for name, deg in [("Linear", 1), ("Poly2", 2), ("Poly3", 3)]:
        _, pred = fit_poly(y, deg)
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        out[name] = {
            "deg": deg,
            "pred": pred,
            "r2": 1 - ss_res / ss_tot if ss_tot > 0 else np.nan,
            "rmse": float(np.sqrt(ss_res / len(y))),
        }
    return out


def walk_forward_z(ratio, deg=PRIMARY_DEGREE):
    """Z-score of each day's deviation using a regression fit ONLY on earlier days."""
    y = ratio.values
    n = len(y)
    z = np.full(n, np.nan)
    for i in range(WF_MIN_TRAIN, n):
        t_tr = np.arange(i)
        coef = np.polyfit(t_tr, y[:i], deg)
        res_tr = (y[:i] - np.polyval(coef, t_tr)) / np.polyval(coef, t_tr) * 100
        sd = res_tr.std(ddof=1)
        pred = np.polyval(coef, i)
        dev = (y[i] - pred) / pred * 100
        z[i] = (dev - res_tr.mean()) / sd if sd > 0 else np.nan
    return pd.Series(z, index=ratio.index)


def classify(z):
    if z >= 2:
        return "بسیار گران", "🔴🔴"
    if z >= 1:
        return "گران", "🔴"
    if z <= -2:
        return "بسیار ارزان", "🟢🟢"
    if z <= -1:
        return "ارزان", "🟢"
    return "نرمال", "⚪"


def analyze(df):
    ratio = df["ratio"]
    models = model_comparison(ratio)
    fit = pd.Series(models["Poly2"]["pred"], index=ratio.index)

    dev_pct = (ratio - fit) / fit * 100
    dev_mean, dev_std = float(dev_pct.mean()), float(dev_pct.std(ddof=1))
    z = (dev_pct - dev_mean) / dev_std

    roll_mean = ratio.rolling(ROLL).mean()
    roll_std = ratio.rolling(ROLL).std()
    roll_z = (ratio - roll_mean) / roll_std
    bb_up, bb_lo = roll_mean + 2 * roll_std, roll_mean - 2 * roll_std

    wf = walk_forward_z(ratio)

    cur = {
        "date": ratio.index[-1],
        "gold": float(df["gold"].iloc[-1]),
        "fixed": float(df["fixed"].iloc[-1]),
        "ratio": float(ratio.iloc[-1]),
        "fit": float(fit.iloc[-1]),
        "dev_pct": float(dev_pct.iloc[-1]),
        "z": float(z.iloc[-1]),
        "wf_z": float(wf.iloc[-1]) if not np.isnan(wf.iloc[-1]) else np.nan,
        "roll_z": float(roll_z.iloc[-1]) if not np.isnan(roll_z.iloc[-1]) else np.nan,
        "pct_rank": float((dev_pct <= dev_pct.iloc[-1]).mean() * 100),
        "r2": models["Poly2"]["r2"],
        "rmse": models["Poly2"]["rmse"],
    }

    # Analog backtest on walk-forward Z (no lookahead)
    analogs = {}
    ref_z = cur["wf_z"]
    for h in HORIZONS:
        if np.isnan(ref_z):
            analogs[h] = None
            continue
        fwd = ratio.shift(-h) / ratio - 1
        mask = (wf - ref_z).abs() <= ANALOG_Z_TOL
        s = (fwd[mask]).dropna() * 100
        if len(s) < MIN_ANALOGS:
            analogs[h] = {"n": len(s)}
            continue
        analogs[h] = {
            "n": len(s),
            "mean": float(s.mean()),
            "median": float(s.median()),
            "p_up": float((s > 0).mean() * 100),
            "p25": float(s.quantile(0.25)),
            "p75": float(s.quantile(0.75)),
        }

    zone_counts = pd.cut(
        z, [-np.inf, -2, -1, 1, 2, np.inf],
        labels=["بسیار ارزان", "ارزان", "نرمال", "گران", "بسیار گران"],
    ).value_counts(normalize=True) * 100

    return {
        "models": models, "fit": fit, "dev_pct": dev_pct, "dev_mean": dev_mean, "dev_std": dev_std,
        "z": z, "roll_z": roll_z, "bb_up": bb_up, "bb_lo": bb_lo, "roll_mean": roll_mean,
        "wf": wf, "cur": cur, "analogs": analogs, "zone_counts": zone_counts,
    }


# ----------------------------------------------------------------------------
# CHART
# ----------------------------------------------------------------------------
def make_chart(df, a, path=CHART_FILE):
    cur = a["cur"]
    ratio, fit, std = df["ratio"], a["fit"], a["dev_std"]
    label, _ = classify(cur["z"])
    status_color = {"بسیار گران": "#c0392b", "گران": "#e67e22", "نرمال": "#7f8c8d",
                    "ارزان": "#27ae60", "بسیار ارزان": "#1e8449"}[label]
    en = {"بسیار گران": "VERY EXPENSIVE", "گران": "EXPENSIVE", "نرمال": "NORMAL",
          "ارزان": "CHEAP", "بسیار ارزان": "VERY CHEAP"}[label]

    plt.style.use("default")
    fig = plt.figure(figsize=(16, 19), facecolor="white")
    gs = GridSpec(4, 2, figure=fig, height_ratios=[3.2, 2, 1.7, 2.4], hspace=0.38, wspace=0.18)

    # 1) Ratio + regressions + bands
    ax1 = fig.add_subplot(gs[0, :])
    ax1.plot(ratio.index, ratio, color="#1f4e9c", lw=2, label="Ayar / Kara ratio")
    ax1.plot(fit.index, fit, color="#d62728", lw=3, label=f"Poly2 fit (R²={a['models']['Poly2']['r2']:.4f})")
    ax1.plot(fit.index, a["models"]["Linear"]["pred"], color="#ff9f1c", lw=1.6, ls=":",
             label=f"Linear (R²={a['models']['Linear']['r2']:.4f})")
    ax1.plot(fit.index, a["models"]["Poly3"]["pred"], color="#7b2cbf", lw=1.6, ls="-.",
             label=f"Poly3 (R²={a['models']['Poly3']['r2']:.4f})")
    for k, c, al in [(1, "#f39c12", 0.14), (2, "#e74c3c", 0.09)]:
        up, lo = fit * (1 + k * std / 100), fit * (1 - k * std / 100)
        ax1.fill_between(fit.index, lo, up, color=c, alpha=al, label=f"±{k}σ band")
    ax1.scatter([ratio.index[-1]], [cur["ratio"]], s=140, color=status_color, zorder=6, edgecolor="black")
    ax1.annotate(f"{cur['ratio']:.4f}", (ratio.index[-1], cur["ratio"]), textcoords="offset points",
                 xytext=(-10, 14), ha="right", fontsize=11, fontweight="bold")
    ax1.set_title(f"Gold ETF (Ayar) / Fixed-Income Fund (Kara) — Regression & Valuation   |   {en}",
                  fontsize=16, fontweight="bold", color=status_color)
    ax1.legend(loc="upper left", ncol=3, fontsize=10, framealpha=0.95)
    ax1.grid(alpha=0.3)

    # 2) Deviation %
    ax2 = fig.add_subplot(gs[1, :], sharex=ax1)
    dev = a["dev_pct"]
    ax2.plot(dev.index, dev, color="#1f4e9c", lw=1.8)
    ax2.fill_between(dev.index, 0, dev, color="#6495ed", alpha=0.2)
    m = a["dev_mean"]
    for k, c in [(2, "#c0392b"), (1, "#e67e22"), (-1, "#58d68d"), (-2, "#1e8449")]:
        ax2.axhline(m + k * std, color=c, ls="--", lw=1.3)
        ax2.text(dev.index[0], m + k * std, f" {k:+d}σ ({m + k * std:+.1f}%)", va="bottom", fontsize=9, color=c)
    ax2.axhline(0, color="black", lw=1)
    ax2.scatter([dev.index[-1]], [cur["dev_pct"]], s=110, color=status_color, zorder=6, edgecolor="black")
    ax2.set_title(f"Deviation from Poly2 fit (%)   |   now {cur['dev_pct']:+.2f}%  (Z={cur['z']:+.2f})",
                  fontsize=13, fontweight="bold")
    ax2.grid(alpha=0.3)

    # 3) Z-scores
    ax3 = fig.add_subplot(gs[2, :], sharex=ax1)
    ax3.plot(a["roll_z"].index, a["roll_z"], color="#7b2cbf", lw=1.4, label=f"{ROLL}d rolling Z")
    ax3.plot(a["wf"].index, a["wf"], color="#2c3e50", lw=1.4, label="Walk-forward Z (no lookahead)")
    for v, c in [(2, "#c0392b"), (-2, "#1e8449")]:
        ax3.axhline(v, color=c, ls="--", lw=1.2)
    ax3.axhline(0, color="black", lw=0.8)
    ax3.set_title("Z-scores", fontsize=13, fontweight="bold")
    ax3.legend(loc="upper left", fontsize=9)
    ax3.grid(alpha=0.3)

    # 4a) Rebased prices
    ax4 = fig.add_subplot(gs[3, 0])
    ax4.plot(df.index, df["gold"] / df["gold"].iloc[0] * 100, color="#d4a017", lw=2, label="Ayar (gold ETF)")
    ax4.plot(df.index, df["fixed"] / df["fixed"].iloc[0] * 100, color="#2e86c1", lw=2, label="Kara (fixed income)")
    ax4.set_title("Rebased to 100", fontsize=13, fontweight="bold")
    ax4.legend(fontsize=9)
    ax4.grid(alpha=0.3)
    ax4.tick_params(axis="x", rotation=30)

    # 4b) Summary table
    ax5 = fig.add_subplot(gs[3, 1])
    ax5.axis("off")
    lines = [
        f"Date: {cur['date'].date()}    Observations: {len(df)}",
        f"Ayar: {cur['gold']:,.0f}    Kara: {cur['fixed']:,.0f}",
        f"Ratio: {cur['ratio']:.4f}    Fit: {cur['fit']:.4f}",
        f"Deviation: {cur['dev_pct']:+.2f}%   (σ = {std:.2f}%)",
        f"Z (in-sample): {cur['z']:+.2f}    Z (walk-fwd): "
        + (f"{cur['wf_z']:+.2f}" if not np.isnan(cur['wf_z']) else "n/a"),
        f"Percentile of deviation: {cur['pct_rank']:.1f}%",
        f"Poly2  R²={cur['r2']:.4f}   RMSE={cur['rmse']:.4f}",
        "",
        "Analog backtest (ratio change after N trading days):",
    ]
    for h in HORIZONS:
        r = a["analogs"].get(h)
        if r and "mean" in r:
            lines.append(f"  {h:>2}d: mean {r['mean']:+.2f}% | median {r['median']:+.2f}% | "
                         f"P(ratio up) {r['p_up']:.0f}% | n={r['n']}")
        else:
            lines.append(f"  {h:>2}d: insufficient sample")
    ax5.text(0.0, 1.0, "\n".join(lines), va="top", ha="left", family="monospace", fontsize=11,
             bbox=dict(boxstyle="round,pad=0.6", facecolor=status_color, alpha=0.12, edgecolor=status_color))

    fig.suptitle("SAINVEST_  |  Daily Ayar / Kara Ratio Report  |  Source: TGJU",
                 fontsize=19, fontweight="bold", y=0.995)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------
# TELEGRAM TEXT
# ----------------------------------------------------------------------------
def build_texts(df, a, gslug, fslug):
    cur = a["cur"]
    label, emoji = classify(cur["z"])
    now = datetime.now(TEHRAN).strftime("%Y-%m-%d %H:%M")

    if cur["z"] >= 1:
        meaning = "صندوق طلا نسبت به صندوق درآمد ثابت گران‌تر از روند تاریخی است."
    elif cur["z"] <= -1:
        meaning = "صندوق طلا نسبت به صندوق درآمد ثابت ارزان‌تر از روند تاریخی است."
    else:
        meaning = "نسبت عیار/کارا نزدیک به روند تاریخی است."

    caption = (
        "📊 <b>نسبت عیار / کارا</b>\n"
        f"{emoji} وضعیت: <b>{label}</b>\n"
        f"نسبت: {cur['ratio']:.4f} | انحراف از رگرسیون: {cur['dev_pct']:+.2f}% | Z: {cur['z']:+.2f}\n"
        f"{meaning}"
    )

    d = [
        "<b>جزئیات تحلیل عیار / کارا</b>",
        f"🕙 {now} تهران | آخرین داده: {cur['date'].date()} | منبع: TGJU",
        f"نمادها: {gslug} / {fslug} | تعداد مشاهدات: {len(df)}",
        "",
        f"• قیمت عیار: {cur['gold']:,.0f} | قیمت کارا: {cur['fixed']:,.0f}",
        f"• نسبت فعلی: {cur['ratio']:.4f} | مقدار خط رگرسیون: {cur['fit']:.4f}",
        f"• Z درون‌نمونه: {cur['z']:+.2f}"
        + (f" | Z والک‌فوروارد (بدون Lookahead): {cur['wf_z']:+.2f}" if not np.isnan(cur['wf_z']) else ""),
        f"• صدک تاریخی انحراف: {cur['pct_rank']:.1f}٪",
        f"• مدل: چندجمله‌ای درجه ۲ (R²={cur['r2']:.3f})",
        "",
        "<b>بک‌تست موارد مشابه (تغییر نسبت پس از N روز کاری):</b>",
    ]
    for h in HORIZONS:
        r = a["analogs"].get(h)
        if r and "mean" in r:
            d.append(f"• {h} روز: میانگین {r['mean']:+.2f}٪ | میانه {r['median']:+.2f}٪ | "
                     f"احتمال افزایش نسبت {r['p_up']:.0f}٪ (n={r['n']})")
        else:
            d.append(f"• {h} روز: نمونه کافی نیست")
    d += [
        "",
        "نسبت بالا = عیار نسبت به کارا گران‌تر؛ نسبت پایین = عیار نسبت به کارا ارزان‌تر.",
        "⚠️ تحلیل آماری بر پایه داده تاریخی است و توصیه سرمایه‌گذاری نیست.",
    ]
    return caption, "\n".join(d)


def tg_photo(path, caption):
    with open(path, "rb") as f:
        r = requests.post(
            f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
            data={"chat_id": CHAT_ID, "caption": caption[:1024], "parse_mode": "HTML"},
            files={"photo": f}, timeout=60,
        )
    if r.status_code != 200:
        log.error("Telegram photo error: %s", r.text)
    r.raise_for_status()


def tg_text(text):
    r = requests.post(
        f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
        data={"chat_id": CHAT_ID, "text": text[:4000], "parse_mode": "HTML",
              "disable_web_page_preview": True}, timeout=30,
    )
    if r.status_code != 200:
        log.error("Telegram text error: %s", r.text)
    r.raise_for_status()


# ----------------------------------------------------------------------------
# MAIN
# ----------------------------------------------------------------------------
def run(df, gslug, fslug):
    a = analyze(df)
    make_chart(df, a)
    caption, details = build_texts(df, a, gslug, fslug)
    print(caption, "\n\n", details)
    if DRY_RUN:
        return
    tg_photo(CHART_FILE, caption)
    tg_text(details)


def main():
    logging.basicConfig(level=logging.INFO)
    try:
        df, gslug, fslug = load_data()
        run(df, gslug, fslug)
    except Exception as e:  # noqa: BLE001
        log.exception("agent failed")
        if BOT_TOKEN and CHAT_ID and not DRY_RUN:
            try:
                tg_text(f"⚠️ ایجنت عیار/کارا با خطا مواجه شد:\n{type(e).__name__}: {e}"[:3500])
            except Exception:  # noqa: BLE001
                pass
        sys.exit(1)


if __name__ == "__main__":
    main()
