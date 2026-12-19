#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SA Invest | TEPIX in USD (Daily)  -  Log-Linear Trend & +-1/+-2 sigma Bands
==========================================================================
File     : tepix_usd_trend_agent.py   (repo root)
Workflow : .github/workflows/tepix_usd_trend_agent.yml  (weekly cron)

Idea     : ratio = TEPIX / USD(Toman), DAILY series from 1400/01/01 (2021-03-21).
           ln(ratio) = a + b*t (t = calendar days), residual sigma,
           bands = trend * exp(k*sigma), k = -2,-1,+1,+2, Z-score and SD targets.

Data     : TEPIX -> TSETMC / TGJU / algotik (merged)   USD -> TGJU / algotik (merged), local cache in data/
Output   : ONE image -> Telegram + a short 2-3 line Persian caption. SA Invest logo + name on the image.
ENV      : BOT_TOKEN, CHAT_ID   |  Logo: assets/logo.png (text mark if missing)
"""
import os
import re
import sys
import time
import warnings
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

warnings.filterwarnings("ignore")

# ============================== SETTINGS ====================================
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

TSETMC_INDEX_CODE = "32097828799138957"          # شاخص کل
TGJU_USD_SLUG = os.environ.get("TGJU_USD_SLUG", "price_dollar_rl")
DATA_DIR = Path(os.environ.get("DATA_DIR", "data"))
SEED_FILE = DATA_DIR / "tepix_usd_seed.csv"
LOGO_PATH = Path("assets/logo.png")
OUT_PNG = Path("out/tepix_usd_trend.png")
BRAND = "SA Invest"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36"

# cream / gold theme (same look as the reference chart)
BG, PANEL, INK, GRID = "#ffffff", "#fcfbf7", "#1d1d1b", "#00000012"
GOLD, TREND = "#a8832f", "#4a2c1a"
C2U, C1U, C1D, C2D = "#7b1f1f", "#c26a2a", "#5f8a2e", "#2f5d2a"
BOX_BG, BOX_EC = "#f8f6ee", "#b08d4a"


# ============================== JALALI HELPERS ==============================
def g2j(gy, gm, gd):
    g_dm = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    gy2 = gy + 1 if gm > 2 else gy
    days = 355666 + 365 * gy + (gy2 + 3) // 4 - (gy2 + 99) // 100 + (gy2 + 399) // 400 + gd + g_dm[gm - 1]
    jy = -1595 + 33 * (days // 12053)
    days %= 12053
    jy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        jy += (days - 1) // 365
        days = (days - 1) % 365
    if days < 186:
        jm, jd = 1 + days // 31, 1 + days % 31
    else:
        jm, jd = 7 + (days - 186) // 30, 1 + (days - 186) % 30
    return jy, jm, jd


def jquarter(ts):
    jy, jm, _ = g2j(ts.year, ts.month, ts.day)
    return jy, (jm - 1) // 3 + 1


def qlabel(jy, q):
    return f"{jy}Q{q}"


# ============================== DATA ========================================
def _cache_read(name):
    p = DATA_DIR / name
    if p.exists():
        try:
            return pd.read_csv(p, parse_dates=["Date"]).set_index("Date")["Close"].sort_index()
        except Exception as e:  # noqa: BLE001
            print(f"cache {name} unreadable: {e}")
    return None


def _cache_write(name, s):
    try:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        s.rename("Close").to_csv(DATA_DIR / name, index_label="Date")
    except Exception as e:  # noqa: BLE001
        print(f"cache {name} not written: {e}")


def _merge(cache, live):
    s = pd.concat([cache, live]) if cache is not None else live
    return s[~s.index.duplicated(keep="last")].sort_index()


TEPIX_SLUGS = [x for x in [os.environ.get("TGJU_TEPIX_SLUG", "").strip()] if x] or \
    ["tse_index", "tepix", "tedpix", "bourse", "tse"]
MIN_ROWS = 500


def _tgju_close(slug):
    """Daily close series from the TGJU table API (values as TGJU gives them)."""
    url = f"https://api.tgju.org/v1/market/indicator/summary-table-data/{slug}"
    hdr = {"User-Agent": UA, "Accept": "application/json", "Referer": "https://www.tgju.org/"}
    rows, start = [], 0
    while True:
        r = requests.get(url, params={"lang": "fa", "order_dir": "asc", "start": start, "length": 2000,
                                      "convert_to_ad": 1, "_": int(time.time() * 1000)},
                         headers=hdr, timeout=25)
        r.raise_for_status()
        js = r.json()
        data = js.get("data") or []
        rows += data
        start += len(data)
        if not data or start >= int(js.get("recordsFiltered") or js.get("recordsTotal") or 0):
            break
    rec = {}
    for row in rows:
        cells = [re.sub(r"<[^>]+>", "", str(c)).replace(",", "").replace("٬", "").strip() for c in row]
        d = next((c for c in cells if len(c) == 10 and c[:2] in ("19", "20") and c[4] == "/"), None)
        if d is None or len(cells) < 4:
            continue
        try:
            rec[pd.Timestamp(d.replace("/", "-"))] = float(cells[3])      # close
        except ValueError:
            pass
    s = pd.Series(rec, dtype=float).sort_index()
    return s[s > 0]


def _algotik_close(name):
    import algotik_tse as att
    df = att.get_currency(name=name, limit=6000, date_format="gregorian", ascending=True, progress=False).copy()
    idx = pd.DatetimeIndex(pd.to_datetime(df.index)).normalize()
    s = pd.Series(pd.to_numeric(df["Close"], errors="coerce").values, index=idx).dropna()
    return s[s > 0]


def _tsetmc_close():
    url = f"https://cdn.tsetmc.com/api/Index/GetIndexB2History/{TSETMC_INDEX_CODE}"
    r = requests.get(url, headers={"User-Agent": UA, "Accept": "application/json"}, timeout=(10, 30))
    r.raise_for_status()
    raw = pd.DataFrame(r.json()["indexB2"])
    s = pd.Series(pd.to_numeric(raw["xNivInuClMresIbs"], errors="coerce").values,
                  index=pd.to_datetime(raw["dEven"].astype(str), format="%Y%m%d")).dropna()
    return s[s > 0]


def _first_good(label, sources, norm=lambda x: x):
    """Query every source, normalise units, and merge: newest source wins on overlaps,
    older sources fill earlier dates (longest possible history)."""
    cands, errs = [], []
    for name, fn in sources:
        try:
            x = norm(fn())
            if len(x) < MIN_ROWS:
                raise ValueError(f"only {len(x)} rows")
            cands.append((x.index[-1], len(x), name, x))
            print(f"[{label}] {name}: {x.index[0]:%Y-%m-%d} -> {x.index[-1]:%Y-%m-%d} rows={len(x)}")
        except Exception as e:  # noqa: BLE001
            errs.append(f"{name}: {type(e).__name__}: {str(e)[:100]}")
            print(f"[{label}] {name} failed: {errs[-1]}")
    if not cands:
        return None, errs
    cands.sort(key=lambda t: (t[0], t[1]), reverse=True)
    out = cands[0][3]
    for c in cands[1:]:
        out = out.combine_first(c[3])
    out = out.sort_index()
    print(f"[{label}] merged: {out.index[0]:%Y-%m-%d} -> {out.index[-1]:%Y-%m-%d} rows={len(out)}")
    return out, errs


def _to_toman(x):
    return x / 10.0 if float(x.iloc[-1]) > 1_000_000 else x               # Rial -> Toman


def fetch_tepix():
    cache = _cache_read("tepix_daily.csv")
    sources = [("tsetmc", _tsetmc_close)]
    sources += [(f"tgju:{sl}", (lambda sl=sl: _tgju_close(sl))) for sl in TEPIX_SLUGS]
    sources += [("algotik", lambda: _algotik_close("tepix"))]
    live, errs = _first_good("TEPIX", sources)
    if live is None:
        if cache is None:
            raise RuntimeError("TEPIX: all sources failed\n" + "\n".join(errs))
        print("[TEPIX] live failed -> cache only")
        return cache
    s = _merge(cache, live)
    _cache_write("tepix_daily.csv", s)
    return s


def fetch_usd_toman():
    cache = _cache_read("usd_daily.csv")
    sources = [(f"tgju:{TGJU_USD_SLUG}", lambda: _tgju_close(TGJU_USD_SLUG)),
               ("algotik", lambda: _algotik_close("dollar"))]
    live, errs = _first_good("USD", sources, norm=_to_toman)
    if live is None:
        if cache is None:
            raise RuntimeError("USD: all sources failed\n" + "\n".join(errs))
        print("[USD] live failed -> cache only")
        return cache
    s = _merge(cache, live)
    _cache_write("usd_daily.csv", s)
    return s


START_DATE = pd.Timestamp("2021-03-21")          # 1400/01/01


def jstr(ts):
    jy, jm, jd = g2j(ts.year, ts.month, ts.day)
    return f"{jy}/{jm:02d}/{jd:02d}"


def daily_ratio():
    tepix, usd = fetch_tepix(), fetch_usd_toman()
    d = pd.concat([tepix.rename("t"), usd.rename("u")], axis=1).dropna()
    d = d[d.index >= START_DATE]
    ratio = (d["t"] / d["u"]).rename("ratio")
    ratio = ratio[ratio > 0]
    print(f"[ratio] {jstr(ratio.index[0])} -> {jstr(ratio.index[-1])}  days={len(ratio)}")
    return ratio


# ============================== MODEL =======================================
def model(r):
    dates = r.index
    t = np.asarray((dates - dates[0]).days, dtype=float)
    y = np.log(r.values)
    b, a = np.polyfit(t, y, 1)
    fit = a + b * t
    res = y - fit
    sigma = float(res.std(ddof=2))
    r2 = float(1 - (res ** 2).sum() / ((y - y.mean()) ** 2).sum())
    trend = np.exp(fit)
    q = r.to_frame("ratio")
    cur, tr_now = float(q["ratio"].iloc[-1]), float(trend[-1])
    z = float(np.log(cur / tr_now) / sigma)
    if z <= -2:
        status = "Deep Value"
    elif z <= -1:
        status = "Undervalued"
    elif z < 1:
        status = "Fair Value"
    elif z < 2:
        status = "Overvalued"
    else:
        status = "Extreme"
    return dict(t=t, y=q["ratio"].values, trend=trend, sigma=sigma, r2=r2,
                cagr=float(np.exp(b * 365.25) - 1), cur=cur, tr_now=tr_now, z=z, status=status,
                n=len(q), first=jstr(dates[0]), last=jstr(dates[-1]), dates=dates)


# ============================== CHART =======================================
def brand(fig):
    fw, fh = fig.get_size_inches()
    h = 0.55 / fh
    y0 = 1 - 0.62 / fh
    x_right = 0.985
    logo = None
    if LOGO_PATH.exists():
        try:
            logo = plt.imread(str(LOGO_PATH))
        except Exception:  # noqa: BLE001
            logo = None
    if logo is not None:
        w = min(h * fh / fw * logo.shape[1] / logo.shape[0], 0.14)
        ax = fig.add_axes([x_right - w, y0, w, h]); ax.imshow(logo); ax.axis("off")
    else:
        w = h * fh / fw
        fig.add_artist(FancyBboxPatch((x_right - w, y0), w, h, boxstyle="round,pad=0,rounding_size=.008",
                                      transform=fig.transFigure, fc=TREND, ec="none"))
        fig.text(x_right - w / 2, y0 + h / 2, "SA", ha="center", va="center", fontsize=15,
                 fontweight="bold", color="#f5e9c8")
    fig.text(x_right - w - 0.01, y0 + h / 2, BRAND, ha="right", va="center", fontsize=15,
             fontweight="bold", color=TREND)


def build_chart(M, path=OUT_PNG):
    path.parent.mkdir(exist_ok=True, parents=True)
    fig = plt.figure(figsize=(13, 7.6), facecolor=BG)
    ax = fig.add_axes([0.065, 0.12, 0.915, 0.74], facecolor=PANEL)
    t, s = M["t"], M["sigma"]
    tr = M["trend"]
    ax.fill_between(t, tr * np.exp(s), tr * np.exp(2 * s), color=C2U, alpha=0.10, lw=0)
    ax.fill_between(t, tr * np.exp(-2 * s), tr * np.exp(-s), color=C2D, alpha=0.10, lw=0)
    ax.fill_between(t, tr * np.exp(-s), tr * np.exp(s), color="#d9c9a0", alpha=0.35, lw=0)
    ax.plot(t, tr * np.exp(2 * s), color=C2U, lw=1.4, ls="--", label="+2σ")
    ax.plot(t, tr * np.exp(s), color=C1U, lw=1.2, ls=":", label="+1σ")
    ax.plot(t, tr * np.exp(-s), color=C1D, lw=1.2, ls=":", label="-1σ")
    ax.plot(t, tr * np.exp(-2 * s), color=C2D, lw=1.4, ls="--", label="-2σ")
    ax.plot(t, tr, color=TREND, lw=2.2, label="Trend")
    ax.plot(t, M["y"], color=GOLD, lw=1.6)

    ax.set_yscale("log")
    ax.yaxis.set_major_locator(LogLocator(base=10))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"$10^{{{int(round(np.log10(v)))}}}$"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="both", color=GRID, lw=0.7)
    ax.set_xlim(-8, float(t[-1]) + 20)
    ax.set_ylim(float((tr * np.exp(-2 * s)).min()) * 0.45, float((tr * np.exp(2 * s)).max()) * 1.15)
    ticks, labs, prev = [], [], None
    for i, ts in enumerate(M["dates"]):
        jy, jm, _ = g2j(ts.year, ts.month, ts.day)
        if (jy, jm) != prev and jm in (1, 4, 7, 10):
            ticks.append(t[i]); labs.append(f"{jy}/{jm:02d}")
        prev = (jy, jm)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labs, rotation=40, ha="right", fontsize=8.5, color=INK)
    ax.set_xlabel("Persian Date (Year/Month)", color=INK, fontweight="bold", fontsize=10)
    ax.set_ylabel("TEPIX in USD (Index / USD Toman)", color=INK, fontweight="bold", fontsize=10)
    for sp in ax.spines.values():
        sp.set_color(INK); sp.set_linewidth(0.8)

    fig.text(0.065, 0.945, f"TEPIX in USD (Daily): Log-Linear Trend & ±1σ/±2σ Bands  |  {M['first']} to {M['last']}",
             fontsize=14.5, fontweight="bold", color=INK, ha="left", va="center")

    st = [("TEPIX USD STATISTICS", None),
          None,
          ("Current Actual:", f"{M['cur']:.2f}"),
          ("Trend Value:", f"{M['tr_now']:.2f}"),
          ("R-Squared:", f"{M['r2']:.4f}"),
          ("Annual CAGR:", f"{M['cagr'] * 100:.2f}%"),
          ("Residual Std (σ):", f"{s:.4f}"),
          ("Data Points:", f"{M['n']} Days"),
          ("Span:", f"{M['first']} - {M['last']}"),
          None,
          ("VALUATION / Z-SCORE", None),
          ("Z-Score:", f"{M['z']:+.2f}"),
          ("Status:", M["status"]),
          None,
          ("SD TARGETS (CURRENT)", None),
          ("+2σ Upper:", f"{M['tr_now'] * np.exp(2 * s):.2f}"),
          ("+1σ:", f"{M['tr_now'] * np.exp(s):.2f}"),
          ("-1σ:", f"{M['tr_now'] * np.exp(-s):.2f}"),
          ("-2σ Deep Value:", f"{M['tr_now'] * np.exp(-2 * s):.2f}")]
    bw, bh = 0.27, 0.50
    ymin, ymax = ax.get_ylim()
    xmin, xmax = ax.get_xlim()
    fx = (t - xmin) / (xmax - xmin)
    fy = (np.log(M["y"]) - np.log(ymin)) / (np.log(ymax) - np.log(ymin))
    best = None
    for name, x0, y0 in (("UL", 0.012, 1 - bh - 0.02), ("LL", 0.012, 0.02),
                         ("UR", 1 - bw - 0.012, 1 - bh - 0.02), ("LR", 1 - bw - 0.012, 0.02)):
        hit = int(((fx > x0 - 0.01) & (fx < x0 + bw + 0.01) & (fy > y0 - 0.02) & (fy < y0 + bh + 0.02)).sum())
        if best is None or hit < best[0]:
            best = (hit, x0, y0)
    _, bx0, by0 = best
    ax.add_patch(FancyBboxPatch((bx0, by0), bw, bh, boxstyle="round,pad=0.008,rounding_size=0.015",
                                fc=BOX_BG, ec=BOX_EC, lw=1.3, transform=ax.transAxes, zorder=8))
    tx0 = bx0 + 0.013
    y = by0 + bh - 0.03
    step = bh / (len(st) + 0.6)
    for item in st:
        if item is None:
            ax.plot([tx0, bx0 + bw - 0.012], [y + step * 0.5] * 2, transform=ax.transAxes, color="#8a7a55",
                    lw=0.6, zorder=9)
        else:
            k, v = item
            ax.text(tx0, y, k, transform=ax.transAxes, fontsize=7.0, family="monospace",
                    fontweight="bold", color=INK, va="center", zorder=9)
            if v is not None:
                ax.text(bx0 + bw - 0.015, y, v, transform=ax.transAxes, fontsize=7.0, family="monospace",
                        fontweight="bold", color=INK, va="center", ha="right", zorder=9)
        y -= step
    brand(fig)
    fig.savefig(path, dpi=170, facecolor=BG)
    plt.close(fig)
    return path


# ============================== TELEGRAM (image only) =======================
STATUS_FA = {"Deep Value": "بسیار ارزان (زیر ۲- انحراف معیار)",
             "Undervalued": "ارزان‌تر از روند بلندمدت",
             "Fair Value": "نزدیک به روند بلندمدت",
             "Overvalued": "گران‌تر از روند بلندمدت",
             "Extreme": "بسیار گران (بالای ۲+ انحراف معیار)"}


def caption(M):
    return (f"📊 <b>شاخص کل به دلار (روزانه)</b> | Z-Score: <b>{M['z']:+.2f}</b>\n"
            f"{STATUS_FA[M['status']]}\n"
            f"روند لگاریتمی از ۱۴۰۰ با باندهای ±۱ و ±۲ انحراف معیار")


def tg_photo(path, cap=""):
    with open(path, "rb") as f:
        r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
                          data={"chat_id": CHAT_ID, "caption": cap[:1024], "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


def main():
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError("BOT_TOKEN / CHAT_ID are not set")
    M = model(daily_ratio())
    print(f"n={M['n']} R2={M['r2']:.4f} sigma={M['sigma']:.4f} z={M['z']:+.2f} {M['status']}")
    tg_photo(build_chart(M), caption(M))
    print("Sent.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:  # noqa: BLE001
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
