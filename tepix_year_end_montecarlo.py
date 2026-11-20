#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tepix_year_end_montecarlo.py
TEPIX (شاخص کل) | GBM + Monte Carlo year-end forecast -> Telegram (chart + short Persian caption)

Method (identical to the published post):
  * Calibration window : 1397/01/05 -> last observed close, daily closes of TEPIX
  * log returns r_i = ln(S_i / S_{i-1})                         (n = 2,013 in the post)
  * alpha (annual log drift) = sum(r_i) / years                 -> "Geometric drift" = exp(alpha) - 1
  * sigma (annual vol)       = std(r_i) * sqrt(n / years)
  * Forecast: 50,000 paths from the LAST observed index to the last day of the current Jalali year,
    steps = round(calendar_days * n / calendar_span)  (80 steps / 125 days in the post)
        S_end = S0 * exp(alpha*T + sigma*sqrt(T)*Z),  Z ~ N(0,1), T = calendar_days / 365.25
  * Full-year return = S_end / (last close before 1 Farvardin) - 1
  * Separate "historical in-sample" simulation: 50,000 paths from the first observation with the same
    full-sample parameters (NOT a past forecast).

Env:  BOT_TOKEN, CHAT_ID   (Telegram)         DRY_RUN=1  -> no send, save PNG + print caption
      DATA_DIR (default ./data)   THEME=dark|light (default dark)   N_PATHS (default 50000)
CLI:  --update-cache   fetch live data, write data/tepix_history.csv, exit (run this locally if
                       GitHub Actions cannot reach TSETMC)
"""
import os
import sys
import time
import datetime as dt

import re
import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Patch
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

# ----------------------------------------------------------------------------- config
CALIB_START_J = (1397, 1, 5)
N_PATHS = int(os.environ.get("N_PATHS", "50000"))
SEED = 1405
DATA_DIR = os.environ.get("DATA_DIR", "data")
CACHE_FILE = os.path.join(DATA_DIR, "tepix_history.csv")
LOCAL_TXT = os.path.join(DATA_DIR, "TEPIX_D_IDX.txt")
OUT_PNG = os.environ.get("OUT_PNG", "tepix_year_end_montecarlo.png")
THEME = os.environ.get("THEME", "dark").lower()
TSETMC_INDEX_CODE = "32097828799138957"   # شاخص کل
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36"

PALETTES = {
    "dark": dict(bg="#0a111a", card="#111b27", edge="#233246", text="#f1f5f9", muted="#9aa7b8",
                 grid="#1d2a3a", orange="#f5b04c", cyan="#5fd4e8", blue="#3b82c4", green="#86e3b6"),
    "light": dict(bg="#faf6ee", card="#ffffff", edge="#d9d2c3", text="#1c2430", muted="#5c6673",
                  grid="#e6dfd0", orange="#c9791a", cyan="#0a8fa8", blue="#2f6fb0", green="#1f9d73"),
}
PAL = PALETTES.get(THEME, PALETTES["dark"])


# ----------------------------------------------------------------------------- Jalali calendar
def g2j(gy, gm, gd):
    g_d_m = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]
    gy2 = gy + 1 if gm > 2 else gy
    days = (355666 + 365 * gy + (gy2 + 3) // 4 - (gy2 + 99) // 100 + (gy2 + 399) // 400
            + gd + g_d_m[gm - 1])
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


def j2g(jy, jm, jd):
    jy += 1595
    days = (-355668 + 365 * jy + (jy // 33) * 8 + ((jy % 33) + 3) // 4 + jd
            + ((jm - 1) * 31 if jm < 7 else (jm - 7) * 30 + 186))
    gy = 400 * (days // 146097)
    days %= 146097
    if days > 36524:
        days -= 1
        gy += 100 * (days // 36524)
        days %= 36524
        if days >= 365:
            days += 1
    gy += 4 * (days // 1461)
    days %= 1461
    if days > 365:
        gy += (days - 1) // 365
        days = (days - 1) % 365
    gd = days + 1
    leap = (gy % 4 == 0 and gy % 100 != 0) or gy % 400 == 0
    sal = [0, 31, 29 if leap else 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    gm = 0
    while gm < 13 and gd > sal[gm]:
        gd -= sal[gm]
        gm += 1
    return gy, gm, gd


def jdate(ts):
    return g2j(ts.year, ts.month, ts.day)


def jstr(ts):
    y, m, d = jdate(ts)
    return f"{y}/{m:02d}/{d:02d}"


def jts(y, m, d):
    return pd.Timestamp(*j2g(y, m, d))


# ----------------------------------------------------------------------------- data
def _to_ts(v):
    """Gregorian or Jalali (yyyymmdd int / 'yyyy/mm/dd' str) -> Timestamp."""
    s = str(v).strip().replace("-", "/")
    if s.isdigit() and len(s) == 8:
        y, m, d = int(s[:4]), int(s[4:6]), int(s[6:])
    else:
        parts = s.split(" ")[0].split("/")
        if len(parts) != 3:
            return pd.NaT
        y, m, d = (int(p) for p in parts)
    if y < 1700:
        y, m, d = j2g(y, m, d)
    return pd.Timestamp(y, m, d)


def parse_local(path):
    df = pd.read_csv(path, sep=None, engine="python")
    df.columns = [str(c).strip().strip("<>").lower().replace(" ", "").replace("_", "") for c in df.columns]
    dcol = next((c for c in ("dtyyyymmdd", "date", "jdate", "dateen", "تاریخ") if c in df.columns), None)
    ccol = next((c for c in ("close", "closing", "adjclose", "last", "قیمتپایانی") if c in df.columns), None)
    if dcol is None or ccol is None:
        raise ValueError(f"{path}: need date/close columns, got {list(df.columns)}")
    out = pd.DataFrame({"date": df[dcol].map(_to_ts),
                        "close": pd.to_numeric(df[ccol].astype(str).str.replace(",", ""), errors="coerce")})
    return out.dropna()


def fetch_live():
    url = f"https://cdn.tsetmc.com/api/Index/GetIndexB2History/{TSETMC_INDEX_CODE}"
    last_err = None
    for attempt in range(3):
        try:
            r = requests.get(url, headers={"User-Agent": UA, "Accept": "application/json"}, timeout=40)
            r.raise_for_status()
            rows = r.json()["indexB2"]
            df = pd.DataFrame(rows)
            out = pd.DataFrame({
                "date": pd.to_datetime(df["dEven"].astype(str), format="%Y%m%d"),
                "close": pd.to_numeric(df["xNivInuClMresIbs"], errors="coerce")})
            out = out.dropna()
            if len(out) < 500:
                raise ValueError(f"too few rows from TSETMC: {len(out)}")
            return out
        except Exception as e:                      # noqa: BLE001
            last_err = e
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"live fetch failed: {last_err}")


def load_data(update_only=False):
    frames = []
    for p in (LOCAL_TXT, CACHE_FILE):
        if os.path.exists(p):
            try:
                frames.append(parse_local(p))
                print(f"[data] loaded {p}")
            except Exception as e:                  # noqa: BLE001
                print(f"[data] could not read {p}: {e}")
    source = "cache/file"
    try:
        frames.append(fetch_live())
        source = "TSETMC live"
        print("[data] live TSETMC OK")
    except Exception as e:                          # noqa: BLE001
        print(f"[data] WARNING live fetch failed -> using local files only ({e})")
        if update_only:
            raise SystemExit("update-cache failed: no live data")
    if not frames:
        raise SystemExit("No data: live fetch failed and no data/TEPIX_D_IDX.txt or cache found")
    df = (pd.concat(frames).drop_duplicates("date", keep="last").sort_values("date"))
    df = df[df["close"] > 0].reset_index(drop=True)
    if source == "TSETMC live":
        os.makedirs(DATA_DIR, exist_ok=True)
        df.to_csv(CACHE_FILE, index=False)
        print(f"[data] cache updated: {CACHE_FILE} ({len(df)} rows)")
    return df, source


# ----------------------------------------------------------------------------- model
def run_model(df):
    start = jts(*CALIB_START_J)
    d = df[df["date"] >= start].reset_index(drop=True)
    dates, close = d["date"], d["close"].to_numpy(float)
    if len(close) < 300:
        raise SystemExit(f"Not enough data after {start.date()}: {len(close)} rows")
    logret = np.diff(np.log(close))
    n = len(logret)
    span_days = (dates.iloc[-1] - dates.iloc[0]).days
    years = span_days / 365.25
    alpha = logret.sum() / years
    steps_per_year = n / years
    sigma = logret.std(ddof=1) * np.sqrt(steps_per_year)
    gdrift = np.expm1(alpha)

    last = dates.iloc[-1]
    s0 = close[-1]
    jy = jdate(last)[0]
    end = jts(jy + 1, 1, 1) - pd.Timedelta(days=1)
    if (end - last).days < 7:                       # year practically over -> next year
        jy += 1
        end = jts(jy + 1, 1, 1) - pd.Timedelta(days=1)
    year_start = jts(jy, 1, 1)
    cal_days = (end - last).days
    T = cal_days / 365.25
    steps = max(1, int(round(cal_days * n / span_days)))
    dtf = T / steps

    rng = np.random.default_rng(SEED)

    # ---- forward forecast (restarted at the latest observed index)
    inc = alpha * dtf + sigma * np.sqrt(dtf) * rng.standard_normal((N_PATHS, steps), dtype=np.float64)
    cum = np.concatenate([np.zeros((N_PATHS, 1)), np.cumsum(inc, axis=1)], axis=1)
    fpaths = s0 * np.exp(cum)
    terminal = fpaths[:, -1]
    fq = {p: np.percentile(fpaths, p, axis=0) for p in (5, 25, 50, 75, 95)}

    ref_rows = d[d["date"] < year_start]
    if len(ref_rows):
        ref, ref_date = float(ref_rows["close"].iloc[-1]), ref_rows["date"].iloc[-1]
    else:
        ref, ref_date = float(close[0]), dates.iloc[0]
    ret = terminal / ref - 1.0
    pct = {p: float(np.percentile(terminal, p)) for p in (5, 25, 50, 75, 95)}
    pret = {p: pct[p] / ref - 1.0 for p in pct}

    # ---- historical in-sample simulation (separate; full-sample parameters)
    dth = years / n
    idx = np.unique(np.linspace(0, n, 260).astype(int))
    hist_chunks, sample_paths = [], []
    chunk = 5000
    hrng = np.random.default_rng(SEED + 1)
    for k in range(0, N_PATHS, chunk):
        m = min(chunk, N_PATHS - k)
        z = hrng.standard_normal((m, n), dtype=np.float32)
        c = np.cumsum(alpha * dth + sigma * np.sqrt(dth) * z, axis=1, dtype=np.float64)
        c = np.concatenate([np.zeros((m, 1)), c], axis=1)[:, idx]
        hist_chunks.append(c)
        if k == 0:
            sample_paths = close[0] * np.exp(c[:25])
    hc = close[0] * np.exp(np.concatenate(hist_chunks, axis=0))
    hq = {p: np.percentile(hc, p, axis=0) for p in (5, 50, 95)}

    fdates = [last + pd.Timedelta(days=cal_days * i / steps) for i in range(steps + 1)]
    return dict(dates=dates, close=close, n=n, years=years, alpha=alpha, sigma=sigma, gdrift=gdrift,
                last=last, s0=s0, jy=jy, end=end, year_start=year_start, cal_days=cal_days, steps=steps,
                terminal=terminal, ret=ret, pct=pct, pret=pret, ref=ref, ref_date=ref_date,
                p_below=float((terminal < s0).mean()), ytd=s0 / ref - 1.0,
                fdates=fdates, fq=fq, fpaths=fpaths[:60], hidx=idx, hq=hq, hsample=sample_paths)


# ----------------------------------------------------------------------------- chart
W, H = 1280, 1152


def build_chart(r, path):
    P = PAL
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": P["text"]})
    fig = plt.figure(figsize=(W / 100, H / 100), dpi=100, facecolor=P["bg"])

    def rect(x0, y0, x1, y1):
        return [x0 / W, 1 - y1 / H, (x1 - x0) / W, (y1 - y0) / H]

    def T(x, y, s, size=8, color=None, ha="left", weight="normal"):
        fig.text(x / W, 1 - y / H, s, fontsize=size, color=color or P["text"], ha=ha, va="center",
                 fontweight=weight)

    def card(x0, y0, x1, y1):
        fig.add_artist(FancyBboxPatch((x0 / W, 1 - y1 / H), (x1 - x0) / W, (y1 - y0) / H,
                                      boxstyle="round,pad=0,rounding_size=0.008", transform=fig.transFigure,
                                      facecolor=P["card"], edgecolor=P["edge"], linewidth=1))

    def style(ax):
        ax.set_facecolor(P["card"])
        for s in ax.spines.values():
            s.set_color(P["edge"])
        ax.tick_params(colors=P["muted"], labelsize=7.5, length=3)
        ax.grid(color=P["grid"], linewidth=0.7)
        ax.set_axisbelow(True)

    M = 1e6
    dates, close = r["dates"], r["close"]
    jy = r["jy"]
    pct, pret = r["pct"], r["pret"]
    fmt_pct = lambda v: f"{v * 100:+.1f}%"

    # ---- header
    T(66, 37, "TEPIX | Historical GBM Scenarios & Year-End %d Forecast" % jy, 16, weight="bold")
    T(66, 67, "Historical in-sample comparison and forward forecast are separate simulations.", 9.5, P["muted"])
    T(1222, 67, "MONTE CARLO / GBM", 9.5, P["cyan"], "right", "bold")
    T(66, 98, f"CALIBRATION: {CALIB_START_J[0]}/{CALIB_START_J[1]:02d}/{CALIB_START_J[2]:02d} - "
              f"{jstr(r['last'])} | {N_PATHS:,} PATHS PER SIMULATION", 7, P["muted"])
    T(1222, 98, "Solar Hijri dates | M = 1,000,000 index points", 7, P["muted"], "right")

    cards = [("LATEST OBSERVED INDEX", f"{r['s0']:,.0f}", P["orange"], f"As of {jstr(r['last'])}"),
             ("MEDIAN YEAR-END INDEX", f"{pct[50] / M:.3f} M", P["cyan"], "50th percentile of forecast values"),
             ("90% YEAR-END INDEX INTERVAL", f"{pct[5] / M:.2f} - {pct[95] / M:.2f} M", P["green"],
              "P05-P95; not guaranteed limits"),
             ("90% FULL-YEAR RETURN INTERVAL", f"{fmt_pct(pret[5])} to {fmt_pct(pret[95])}", P["green"],
              f"Relative to the last pre-{jy} close")]
    for i, (lab, val, col, sub) in enumerate(cards):
        x0 = 57 + i * 292
        x1 = x0 + 288
        card(x0, 108, x1, 209)
        cx = (x0 + x1) / 2
        T(cx, 134, lab, 8, P["muted"], "center")
        T(cx, 164, val, 15, col, "center", "bold")
        T(cx, 190, sub, 6.5, P["muted"], "center")

    # ---- panel 1 : full history, log scale
    T(96, 235, "1. Historical GBM Scenarios vs. Observed TEPIX | Separate Forward Forecast", 11.5, weight="bold")
    ax = fig.add_axes(rect(96, 259, 1222, 476))
    style(ax)
    hx = list(dates.iloc[r["hidx"]])
    for pth in r["hsample"]:
        ax.plot(hx, pth / M, color=P["blue"], alpha=0.07, lw=0.6)
    ax.fill_between(hx, r["hq"][5] / M, r["hq"][95] / M, color=P["blue"], alpha=0.28, lw=0)
    ax.plot(hx, r["hq"][5] / M, color=P["blue"], lw=0.8, alpha=0.8)
    ax.plot(hx, r["hq"][95] / M, color=P["blue"], lw=0.8, alpha=0.8)
    ax.plot(hx, r["hq"][50] / M, color=P["cyan"], lw=1.4, ls="--", alpha=0.9)
    ax.plot(dates, close / M, color=P["orange"], lw=1.4)
    fd = r["fdates"]
    ax.fill_between(fd, r["fq"][5] / M, r["fq"][95] / M, color=P["cyan"], alpha=0.30, lw=0)
    ax.plot(fd, r["fq"][50] / M, color=P["cyan"], lw=1.4, ls="--")
    ax.axvline(r["last"], color=P["text"], lw=0.9, ls=":")
    ax.axvspan(r["last"], r["end"], color=P["cyan"], alpha=0.05, lw=0)
    ax.scatter([r["last"]], [r["s0"] / M], color=P["orange"], s=14, zorder=5)
    ax.set_yscale("log")
    lo = min(r["hq"][5].min(), close.min()) / M * 0.85
    hi = max(r["hq"][95].max(), r["fq"][95].max()) / M * 1.6
    ax.set_ylim(lo, hi)
    ax.set_yticks([v for v in (0.1, 1, 10) if lo <= v <= hi])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    y0j = jdate(dates.iloc[0])[0]
    ticks = [jts(y, 1, 1) for y in range(y0j, jy + 2)]
    ax.set_xticks(ticks)
    ax.set_xticklabels([str(y) for y in range(y0j, jy + 2)])
    ax.set_xlim(dates.iloc[0], r["end"])
    ax.set_ylabel("Index / 1,000,000 [log scale]", fontsize=7.5, color=P["muted"])
    handles = [Line2D([], [], color=P["orange"], lw=1.4), Patch(color=P["blue"], alpha=0.35),
               Line2D([], [], color=P["cyan"], lw=1.4, ls="--"), Patch(color=P["cyan"], alpha=0.4),
               Line2D([], [], color=P["cyan"], lw=1.4, ls="--")]
    ax.legend(handles, ["Observed TEPIX", "Historical 90% band", "Historical median", "Forecast 90% band",
                        "Forecast median"], loc="upper left", ncol=5, fontsize=6.5, frameon=False,
              labelcolor=P["text"], handlelength=1.8, columnspacing=1.2)
    T(96, 510, "Left: IN-SAMPLE historical simulation, not a past forecast. "
               "Right: forecast restarted at the latest observed index.", 6.8, P["muted"])

    # ---- panel 2 : current year
    T(96, 532, f"2. Year {jy}: Observed TEPIX and Forecast Range", 11.5, weight="bold")
    ax2 = fig.add_axes(rect(96, 560, 755, 815))
    style(ax2)
    cur = dates[dates >= r["year_start"]]
    cx = [r["year_start"]] + list(cur)
    cy = [r["ref"] / M] + list(close[-len(cur):] / M) if len(cur) else [r["ref"] / M]
    for pth in r["fpaths"]:
        ax2.plot(fd, pth / M, color=P["blue"], alpha=0.07, lw=0.6)
    ax2.fill_between(fd, r["fq"][5] / M, r["fq"][95] / M, color=P["blue"], alpha=0.30, lw=0)
    ax2.fill_between(fd, r["fq"][25] / M, r["fq"][75] / M, color=P["cyan"], alpha=0.30, lw=0)
    ax2.plot(fd, r["fq"][50] / M, color=P["cyan"], lw=2)
    ax2.plot(cx, cy, color=P["orange"], lw=1.8)
    ax2.scatter([r["last"]], [r["s0"] / M], color=P["orange"], s=22, zorder=5)
    ax2.axvline(r["last"], color=P["text"], lw=0.9, ls="--")
    ax2.axvspan(r["last"], r["end"], color=P["cyan"], alpha=0.06, lw=0)
    for p, c in ((5, P["blue"]), (25, P["cyan"]), (50, P["text"]), (75, P["cyan"]), (95, P["blue"])):
        ax2.scatter([r["end"]], [pct[p] / M], color=c, s=10, zorder=6, clip_on=False)
    mt = [jts(jy, m, 1) for m in (1, 4, 7, 10)] + [r["end"]]
    ax2.set_xticks(mt)
    ax2.set_xticklabels([f"{jy}/{m:02d}/01" if m == 1 else f"{jy}/{m:02d}" for m in (1, 4, 7, 10)]
                        + [jstr(r["end"])])
    ax2.tick_params(axis="x", labelsize=6)
    ax2.set_xlim(r["year_start"], r["end"] + pd.Timedelta(days=2))
    ax2.set_ylim(min(cy) * 0.62 if cy else 0, max(r["fq"][95].max() / M, max(cy)) * 1.12)
    ax2.set_ylabel("Index / 1,000,000", fontsize=7.5, color=P["muted"])
    ax2.text(0.025, 0.955, "OBSERVED DATA", transform=ax2.transAxes, fontsize=6.5, color=P["orange"], va="center")
    ax2.text(0.975, 0.955, "FORECAST", transform=ax2.transAxes, fontsize=6.5, color=P["cyan"], va="center",
             ha="right")
    h2 = [Line2D([], [], color=P["orange"], lw=1.8), Line2D([], [], color=P["cyan"], lw=2),
          Patch(color=P["cyan"], alpha=0.4), Patch(color=P["blue"], alpha=0.4)]
    ax2.legend(h2, ["Observed", "Median", "50% interval", "90% interval"], loc="lower left", ncol=4,
               fontsize=6.5, frameon=False, labelcolor=P["text"])
    T(425, 845, f"Forecast: {jstr(r['last'])} - {jstr(r['end'])} | {r['cal_days']} calendar days", 7.5,
      P["muted"], "center")

    # ---- panel 3 : table
    T(838, 532, f"3. Year-End Index and Returns", 11.5, weight="bold")
    card(838, 560, 1222, 815)
    for x, s in ((896, "Percentile"), (1030, "Index points"), (1157, "Annual return")):
        T(x, 579, s, 7.5, P["muted"], "center")
    for i, p in enumerate((5, 25, 50, 75, 95)):
        y = 608 + i * 30
        col = P["cyan"] if p == 50 else P["text"]
        wgt = "bold" if p == 50 else "normal"
        T(896, y, f"P{p:02d}", 9, col, "center", wgt)
        T(1030, y, f"{pct[p]:,.0f}", 9, col, "center", wgt)
        T(1157, y, fmt_pct(pret[p]), 9, col, "center", wgt)
        if i < 4:
            fig.add_artist(plt.Line2D([860 / W, 1200 / W], [1 - (y + 16) / H] * 2, color=P["edge"], lw=0.7,
                                      transform=fig.transFigure))
    T(1030, 768, "Full-year return reference index", 7.5, P["muted"], "center")
    T(1030, 789, f"{r['ref']:,.2f} | {jstr(r['ref_date'])}", 7.5, P["orange"], "center")
    T(1030, 845, f"Median annual return: {fmt_pct(pret[50])} | Observed YTD: {r['ytd'] * 100:+.2f}%", 7.5,
      P["text"], "center")

    # ---- panel 4 : histogram
    T(96, 888, f"4. Simulated Full-Year {jy} TEPIX Return Distribution", 11.5, weight="bold")
    ax4 = fig.add_axes(rect(96, 912, 755, 1038))
    style(ax4)
    rp = r["ret"] * 100
    lo4, hi4 = np.percentile(rp, 0.3), np.percentile(rp, 99.5)
    ax4.hist(rp, bins=np.linspace(lo4, hi4, 90), density=True, color=P["blue"], alpha=0.95, edgecolor=P["card"],
             linewidth=0.3)
    ax4.axvspan(pret[5] * 100, pret[95] * 100, color=P["cyan"], alpha=0.08, lw=0)
    for p in (5, 95):
        ax4.axvline(pret[p] * 100, color=P["blue"], lw=1.2, ls="--")
    ax4.axvline(pret[50] * 100, color=P["cyan"], lw=1.8)
    ax4.axvline(r["ytd"] * 100, color=P["orange"], lw=1.2, ls=":")
    ax4.set_xlim(lo4, hi4)
    ax4.set_ylim(0, ax4.get_ylim()[1] * 1.22)
    ax4.set_ylabel("Density", fontsize=7.5, color=P["muted"])
    ax4.set_xlabel(f"Full-year {jy} TEPIX return (%)", fontsize=7.5, color=P["muted"])
    ax4.text(0.985, 0.92, f"P(year-end index < latest index) = {r['p_below'] * 100:.1f}%",
             transform=ax4.transAxes, fontsize=7, color=P["orange"], ha="right", va="center")

    # ---- method
    T(838, 888, "Method and Limitations", 11.5, weight="bold")
    lines = [f"GBM | {r['n']:,} log returns | {N_PATHS:,} paths per simulation",
             f"Geometric drift: {r['gdrift'] * 100:.2f}% | Annual volatility: {r['sigma'] * 100:.2f}%",
             f"Forecast: {r['steps']} steps | {r['cal_days']} calendar days",
             "Historical scenarios use full-sample fitted parameters.",
             "Historical fit is not an out-of-sample prediction test.",
             "Bands are pointwise, not whole-path guarantees.",
             "Fixed GBM excludes regime shifts and market closures.",
             "Index performance is not an investor's net return."]
    for i, s in enumerate(lines):
        T(838, 916 + i * 17.5, s, 6.8, P["muted"])

    fig.add_artist(plt.Line2D([66 / W, 1222 / W], [1 - 1090 / H] * 2, color=P["edge"], lw=0.8,
                              transform=fig.transFigure))
    T(66, 1110, "Model-based scenarios only. Not a guaranteed forecast or investment advice.", 6.8, P["muted"])
    T(1222, 1110, "SOURCE: TSETMC TEPIX daily index | Close column | Index points", 6.5, P["muted"], "right")

    fig.savefig(path, dpi=150, facecolor=P["bg"])
    plt.close(fig)


# ----------------------------------------------------------------------------- caption / telegram
def fa(s):
    s = re.sub(r"(?<=\d)\.(?=\d)", "٫", str(s))
    return (s.translate(str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹"))
            .replace(",", "٬").replace("%", "٪"))


def build_caption(r, source):
    pct, pret = r["pct"], r["pret"]
    M = 1e6
    txt = (f"📊 پیش‌بینی شاخص کل تا پایان {r['jy']} (GBM + مونت‌کارلو)\n\n"
           f"آخرین شاخص ({jstr(r['last'])}): {r['s0']:,.0f}\n"
           f"میانهٔ پایان سال: {pct[50]:,.0f} ({pret[50] * 100:+.1f}% نسبت به پایان سال قبل)\n"
           f"بازهٔ ۹۰٪: {pct[5] / M:.2f} تا {pct[95] / M:.2f} میلیون\n"
           f"بازده از ابتدای سال: {r['ytd'] * 100:+.1f}%\n"
           f"احتمال پایان سال زیر شاخص امروز: {r['p_below'] * 100:.1f}%\n\n"
           f"رشد پایهٔ سالانه {r['gdrift'] * 100:.1f}% | نوسان سالانه {r['sigma'] * 100:.1f}% | "
           f"{N_PATHS:,} مسیر\n"
           f"سناریوی مدل‌محور است؛ پیش‌بینی قطعی یا توصیهٔ سرمایه‌گذاری نیست.")
    age = (pd.Timestamp.now().normalize() - r["last"]).days
    if age > 6:
        txt += f"\n\n⚠️ آخرین داده بازار مربوط به {jstr(r['last'])} است (داده به‌روز نشده)."
    return fa(txt)[:1024]


def send_telegram(png, caption):
    token = os.environ.get("BOT_TOKEN", "").strip()
    chat = os.environ.get("CHAT_ID", "").strip()
    if not token or not chat:
        raise SystemExit("BOT_TOKEN / CHAT_ID not set")
    with open(png, "rb") as f:
        resp = requests.post(f"https://api.telegram.org/bot{token}/sendPhoto",
                             data={"chat_id": chat, "caption": caption}, files={"photo": f}, timeout=90)
    if not resp.ok:
        raise SystemExit(f"Telegram error {resp.status_code}: {resp.text[:300]}")
    print("[telegram] sent")


def main():
    update_only = "--update-cache" in sys.argv
    df, source = load_data(update_only)
    if update_only:
        print("cache updated, done")
        return
    r = run_model(df)
    print(f"[model] n={r['n']} drift={r['gdrift']:.2%} vol={r['sigma']:.2%} steps={r['steps']} "
          f"days={r['cal_days']} P50={r['pct'][50]:,.0f} P(<now)={r['p_below']:.1%} data={source}")
    build_chart(r, OUT_PNG)
    cap = build_caption(r, source)
    if os.environ.get("DRY_RUN") == "1":
        print(cap)
        print(f"[dry-run] chart saved to {OUT_PNG}")
        return
    send_telegram(OUT_PNG, cap)


if __name__ == "__main__":
    main()
