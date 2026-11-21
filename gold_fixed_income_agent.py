#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SAINVEST_ | Gold ETF (عیار) / Fixed Income (کارا) Ratio Agent
=============================================================
File     : gold_fixed_income_agent.py  (repo root)
Workflow : .github/workflows/gold_fixed_income_agent.yml

Logic (same as the original script):
    Ratio = Close(عیار) / Close(کارا)            (inner-merge on date, from 1400-01-01)
    Regression of Ratio on trading-day index: Linear, Poly2 (primary), Poly3, Ridge(deg 2)
    Deviation% = (Ratio - Poly2) / Poly2 * 100 ; bands = Poly2 * (1 +- k*std/100), k = 1,2
    Zones, 20-day rolling Z-Score, Bollinger Bands (20, 2)

Data     : TGJU (api.tgju.org summary-table-data) -> fallback algotik_tse -> fallback finpy_tse
Output   : ONE detailed chart image (PNG) + short Persian caption -> Telegram
           (no channel handle at the end of messages)

ENV:
    BOT_TOKEN, CHAT_ID         (required)
    TGJU_AYAR_SLUG             (optional) TGJU slug of عیار   (default tries: ime_fund_ayar)
    TGJU_KARA_SLUG             (optional) TGJU slug of کارا   (default tries a few candidates)
"""
import os
import re
import sys
import warnings
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
import requests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

warnings.filterwarnings("ignore")

# ============================== SETTINGS ====================================
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

START_DATE = pd.Timestamp("2021-03-21")      # = 1400-01-01 (Jalali), as in the original
START_J = "1400-01-01"
STALE_DAYS = 7
ROLL = 20
MIN_ROWS = 100            # absolute minimum to run the model
MIN_ACCEPT = 400          # a source with fewer rows is kept only as a last resort (tgju history is short)

AYAR_NAME = "عیار"
AYAR_INS = os.environ.get("AYAR_INS_CODE", "").strip() or "34144395039913458"
KARA_NAME = "کارا"
KARA_INS = os.environ.get("KARA_INS_CODE", "").strip() or "71843282162462661"   # TSETMC InsCode of کارا (tsetmc.com/instInfo/<code>)
AYAR_SLUGS = [s for s in [os.environ.get("TGJU_AYAR_SLUG", "").strip()] if s] or ["ime_fund_ayar"]
KARA_SLUGS = [s for s in [os.environ.get("TGJU_KARA_SLUG", "").strip()] if s]

TZ_TEHRAN = timezone(timedelta(hours=3, minutes=30))
OUT_PNG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gold_fixed_income.png")

HEADERS = {
    "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "fa-IR,fa;q=0.9,en;q=0.8",
    "Referer": "https://www.tgju.org/",
}

# brand: cream theme, English labels in the image (Persian only in the caption)
BG, PANEL, INK, GRID = "#faf6ec", "#fffdf7", "#1d1d1b", "#00000014"
TEAL, RED, GOLD, GREEN, PURPLE, BLUE = "#1f9d8a", "#d9534f", "#c9a227", "#2e8b57", "#7b5ea7", "#2f6fb5"


# ============================== DATA ========================================
_TAG = re.compile(r"<[^>]+>")
_AD_DATE = re.compile(r"^(19|20)\d\d/\d\d/\d\d$")


def _clean(x):
    return _TAG.sub("", str(x)).replace(",", "").replace("٬", "").strip()


def _num(x):
    try:
        return float(_clean(x))
    except ValueError:
        return np.nan


def _rows_to_close(rows):
    """TGJU row = [open, low, high, close, change, pct, date_AD, date_Jalali]."""
    recs = []
    for r in rows:
        cells = [_clean(c) for c in r]
        date = next((c for c in cells if _AD_DATE.match(c)), None)
        if date is None or len(cells) < 4:
            continue
        recs.append((pd.Timestamp(date.replace("/", "-")), _num(cells[3])))
    s = pd.Series(dict(recs), dtype=float).sort_index()
    s = s[~s.index.duplicated(keep="last")].replace(0, np.nan).dropna()
    return s


def fetch_tgju(slug, page=2000):
    url = f"https://api.tgju.org/v1/market/indicator/summary-table-data/{slug}"
    rows, start = [], 0
    while True:
        params = {"lang": "fa", "order_dir": "asc", "start": start, "length": page,
                  "from": "", "to": "", "convert_to_ad": 1}
        r = requests.get(url, params=params, headers=HEADERS, timeout=30)
        r.raise_for_status()
        js = r.json()
        data = js.get("data") or []
        rows.extend(data)
        start += len(data)
        total = js.get("recordsFiltered") or js.get("recordsTotal") or 0
        if not data or start >= int(total or 0):
            break
    return _rows_to_close(rows)


def _df_to_close(df):
    """Generic: DataFrame (Date column or DatetimeIndex, Close column) -> Close Series."""
    df = df.copy()
    if "Date" in df.columns:
        idx = df["Date"]
    else:
        idx = df.index
    idx = pd.Series(idx).astype(str).str[:10].str.replace("/", "-")
    if int(idx.iloc[0][:4]) < 1700:                      # Jalali strings
        import jdatetime
        idx = idx.map(lambda s: pd.Timestamp(jdatetime.date(*[int(p) for p in s.split("-")]).togregorian()))
    df.index = pd.DatetimeIndex(pd.to_datetime(idx)).normalize()
    col = "Adj Close" if "Adj Close" in df.columns else "Close"
    s = pd.to_numeric(df[col], errors="coerce")
    s = s[~s.index.duplicated(keep="last")].sort_index().replace(0, np.nan).dropna()
    return s


def _norm(t):
    return str(t).replace("ي", "ی").replace("ك", "ک").replace("\u200c", " ").strip()


def lookup_ins_code(name):
    """Find the TSETMC InsCode of a fund symbol through algotik_tse.list_listed_funds()."""
    import algotik_tse as att
    df = att.list_listed_funds()
    target = _norm(name)
    code_cols = [c for c in df.columns if "ins" in str(c).lower() and "code" in str(c).lower()] or \
                [c for c in df.columns if "code" in str(c).lower() or "id" in str(c).lower()]
    for _, row in df.iterrows():
        if any(_norm(v) == target for v in row.values if isinstance(v, str)):
            for c in code_cols:
                v = str(row[c]).strip()
                if v.isdigit() and len(v) >= 10:
                    print(f"lookup: {name} -> InsCode {v}", flush=True)
                    return v
    raise RuntimeError(f"InsCode of {name} not found in list_listed_funds()")


def fetch_algotik(name, ins_code=None):
    import algotik_tse as att
    if not ins_code:
        ins_code = lookup_ins_code(name)
    kw = dict(symbol=name, asset_type="fund")
    if ins_code:
        kw["ins_code"] = ins_code
    return _df_to_close(att.get_history(**kw))


def fetch_finpy(name):
    import finpy_tse as fpy
    import jdatetime
    end_j = jdatetime.date.today().strftime("%Y-%m-%d")
    df = fpy.Get_Price_History(stock=name, start_date=START_J, end_date=end_j, ignore_date=False,
                               adjust_price=True, show_weekday=False, double_date=True)
    return _df_to_close(df)


SOURCE_TIMEOUT = 60      # seconds per source: tsetmc-based libs can hang on GitHub IPs


def _with_timeout(fn, seconds=SOURCE_TIMEOUT):
    import signal

    def _raise(*_):
        raise TimeoutError(f"no response within {seconds}s")

    old = signal.signal(signal.SIGALRM, _raise)
    signal.alarm(seconds)
    try:
        return fn()
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)


def fetch_close(label, name, slugs, ins_code=None):
    errors, best = [], None
    tries = [(f"tgju:{s}", (lambda s=s: fetch_tgju(s))) for s in slugs]
    tries += [("algotik_tse", lambda: fetch_algotik(name, ins_code)),
              ("finpy_tse", lambda: fetch_finpy(name))]
    for src, fn in tries:
        try:
            print(f"{label}: trying {src} ...", flush=True)
            s = _with_timeout(fn)
            s = s[s.index >= START_DATE]
            print(f"{label}: {src} -> {len(s)} rows"
                  + (f" ({s.index[0]:%Y-%m-%d} -> {s.index[-1]:%Y-%m-%d})" if len(s) else ""), flush=True)
            if len(s) >= MIN_ACCEPT:
                return s, src
            if len(s) >= MIN_ROWS and (best is None or len(s) > len(best[0])):
                best = (s, src)
            errors.append(f"{label}/{src}: only {len(s)} rows")
        except Exception as e:  # noqa: BLE001
            errors.append(f"{label}/{src}: {type(e).__name__}: {str(e)[:100]}")
            print(errors[-1], flush=True)
    if best is not None:
        print(f"{label}: using short history from {best[1]} ({len(best[0])} rows)", flush=True)
        return best
    raise RuntimeError("\n".join(errors))


# ============================== MODEL =======================================
def _poly_fit(x, y, deg):
    p = np.polynomial.Polynomial.fit(x, y, deg)
    return p(x)


def _ridge_poly2(x, y, alpha=1.0):
    X = np.column_stack([x, x ** 2])
    xm, ym = X.mean(axis=0), y.mean()
    Xc = X - xm
    beta = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(2), Xc.T @ (y - ym))
    return ym + Xc @ beta


def r2_rmse(y, p):
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    return 1 - ss_res / ss_tot, float(np.sqrt(ss_res / len(y)))


ZONES = {
    "Extremely Overvalued": ("بسیار گران (طلا نسبت به درآمد ثابت)", RED),
    "Overvalued": ("گران (طلا نسبت به درآمد ثابت)", GOLD),
    "Normal": ("نرمال", "#8a8470"),
    "Undervalued": ("ارزان (طلا نسبت به درآمد ثابت)", GREEN),
    "Extremely Undervalued": ("بسیار ارزان (طلا نسبت به درآمد ثابت)", TEAL),
}


def analyse(gold, kara):
    df = pd.concat([gold.rename("Gold"), kara.rename("Kara")], axis=1, join="inner").dropna()
    if len(df) < MIN_ROWS:
        raise RuntimeError(f"Merged data too short: {len(df)} rows")
    df["Ratio"] = df["Gold"] / df["Kara"]
    x = np.arange(len(df), dtype=float)
    y = df["Ratio"].values

    lin = _poly_fit(x, y, 1)
    p2 = _poly_fit(x, y, 2)
    p3 = _poly_fit(x, y, 3)
    rdg = _ridge_poly2(x, y)
    metrics = {k: r2_rmse(y, v) for k, v in (("Linear", lin), ("Poly2", p2), ("Poly3", p3), ("Ridge2", rdg))}

    df["Linear"], df["Poly2"], df["Poly3"] = lin, p2, p3
    df["Dev"] = df["Ratio"] - df["Poly2"]
    df["DevPct"] = df["Dev"] / df["Poly2"] * 100
    mean_dev, std_dev = float(df["DevPct"].mean()), float(df["DevPct"].std())
    for k in (1, 2):
        df[f"U{k}"] = df["Poly2"] * (1 + k * std_dev / 100)
        df[f"L{k}"] = df["Poly2"] * (1 - k * std_dev / 100)

    d = df["DevPct"]
    df["Zone"] = "Normal"
    df.loc[d > 2 * std_dev, "Zone"] = "Extremely Overvalued"
    df.loc[(d > std_dev) & (d <= 2 * std_dev), "Zone"] = "Overvalued"
    df.loc[d < -2 * std_dev, "Zone"] = "Extremely Undervalued"
    df.loc[(d < -std_dev) & (d >= -2 * std_dev), "Zone"] = "Undervalued"

    df["MA"] = df["Ratio"].rolling(ROLL).mean()
    df["SD"] = df["Ratio"].rolling(ROLL).std()
    df["Z"] = (df["Ratio"] - df["MA"]) / df["SD"]
    df["BBU"], df["BBL"] = df["MA"] + 2 * df["SD"], df["MA"] - 2 * df["SD"]

    last = df.iloc[-1]
    return dict(df=df, metrics=metrics, mean_dev=mean_dev, std_dev=std_dev,
                last=last, last_date=df.index[-1], n=len(df))


# ============================== CHART =======================================
def _style(ax):
    ax.set_facecolor(PANEL)
    ax.grid(True, color=GRID, linewidth=0.8)
    for sp in ax.spines.values():
        sp.set_color(INK)
    ax.tick_params(colors=INK, labelsize=9)


def build_chart(R, path=OUT_PNG):
    df, M, sd = R["df"], R["metrics"], R["std_dev"]
    last = R["last"]
    zone_fa, zone_col = ZONES[last["Zone"]]
    fig = plt.figure(figsize=(14, 21), facecolor=BG)
    gs = fig.add_gridspec(6, 1, height_ratios=[0.55, 3.0, 1.6, 1.4, 1.9, 1.7], hspace=0.34)

    # ---- stat strip
    a0 = fig.add_subplot(gs[0])
    a0.axis("off")
    cells = [("RATIO", f"{last['Ratio']:.3f}"),
             ("POLY2 FIT", f"{last['Poly2']:.3f}"),
             ("DEVIATION", f"{last['DevPct']:+.2f}%"),
             ("ZONE", last["Zone"]),
             ("Z (20D)", f"{last['Z']:+.2f}" if pd.notna(last["Z"]) else "n/a"),
             ("R² / RMSE", f"{M['Poly2'][0]:.3f} / {M['Poly2'][1]:.3f}")]
    w = 1 / len(cells)
    for i, (k, v) in enumerate(cells):
        a0.add_patch(FancyBboxPatch((i * w + 0.006, 0.08), w - 0.012, 0.84, boxstyle="round,pad=0.005,rounding_size=0.02",
                                    transform=a0.transAxes, fc=PANEL, ec="#00000022"))
        a0.text(i * w + w / 2, 0.70, k, transform=a0.transAxes, ha="center", fontsize=9, color="#6b6657")
        col = zone_col if k == "ZONE" else INK
        a0.text(i * w + w / 2, 0.30, v, transform=a0.transAxes, ha="center", fontsize=13 if k != "ZONE" else 11,
                fontweight="bold", color=col)
    a0.set_title(f"SAINVEST_  |  GOLD ETF (AYAR) / FIXED INCOME (KARA) RATIO   —   {R['last_date']:%Y-%m-%d}",
                 color=INK, fontsize=15, fontweight="bold", pad=10)

    # ---- 1) ratio + regressions + bands
    a1 = fig.add_subplot(gs[1])
    _style(a1)
    a1.fill_between(df.index, df["L2"], df["U2"], color="#c8c8c8", alpha=0.25, lw=0)
    a1.plot(df.index, df["U2"], color=RED, lw=1.0, ls=":", label="+2 Std")
    a1.plot(df.index, df["L2"], color=GREEN, lw=1.0, ls=":", label="-2 Std")
    a1.plot(df.index, df["U1"], color=GOLD, lw=1.0, ls=":", label="+1 Std")
    a1.plot(df.index, df["L1"], color=BLUE, lw=1.0, ls=":", label="-1 Std")
    a1.plot(df.index, df["Linear"], color=GOLD, lw=1.6, ls=":", label="Linear")
    a1.plot(df.index, df["Poly3"], color=PURPLE, lw=1.6, ls="-.", label="Poly (deg 3)")
    a1.plot(df.index, df["Poly2"], color=RED, lw=2.6, label="Poly (deg 2)")
    a1.plot(df.index, df["Ratio"], color=BLUE, lw=1.8, label="Actual Ratio")
    a1.scatter([R["last_date"]], [last["Ratio"]], color=INK, s=35, zorder=5)
    a1.annotate(f"{last['Ratio']:.3f}", (R["last_date"], last["Ratio"]), textcoords="offset points",
                xytext=(-6, 9), fontsize=10, color=INK, ha="right")
    a1.set_ylabel("Ayar / Kara", color=INK)
    a1.set_title("Ratio with Regression Models and Std Bands", color=INK, fontsize=11)
    a1.legend(loc="upper left", ncol=4, fontsize=8.5, framealpha=0.92)

    # ---- 2) deviation %
    a2 = fig.add_subplot(gs[2], sharex=a1)
    _style(a2)
    a2.fill_between(df.index, df["DevPct"], 0, color=BLUE, alpha=0.18, lw=0)
    a2.plot(df.index, df["DevPct"], color=BLUE, lw=1.6)
    for lvl, col, lab in ((2 * sd, RED, "Extremely Overvalued"), (sd, GOLD, "Overvalued"),
                          (-sd, "#7fbf7f", "Undervalued"), (-2 * sd, GREEN, "Extremely Undervalued")):
        a2.axhline(lvl, color=col, lw=1.1, ls="--")
        a2.text(df.index[0], lvl, f" {lab} ({lvl:+.1f}%)", color=col, fontsize=8, va="bottom")
    a2.axhline(0, color=INK, lw=1.2)
    a2.set_ylabel("Deviation (%)", color=INK)
    a2.set_title("Deviation from Polynomial (deg 2) Regression", color=INK, fontsize=11)

    # ---- 3) Z-score
    a3 = fig.add_subplot(gs[3], sharex=a1)
    _style(a3)
    a3.plot(df.index, df["Z"], color=PURPLE, lw=1.5)
    a3.axhline(2, color=RED, lw=1.1, ls="--")
    a3.axhline(-2, color=GREEN, lw=1.1, ls="--")
    a3.axhline(0, color=INK, lw=1.2)
    a3.set_ylabel("Z-Score", color=INK)
    a3.set_title(f"Z-Score ({ROLL}-day rolling)", color=INK, fontsize=11)

    # ---- 4) Bollinger
    a4 = fig.add_subplot(gs[4], sharex=a1)
    _style(a4)
    a4.fill_between(df.index, df["BBL"], df["BBU"], color="#c8c8c8", alpha=0.3, lw=0)
    a4.plot(df.index, df["BBU"], color=RED, lw=1.0, label="BB Upper")
    a4.plot(df.index, df["BBL"], color=GREEN, lw=1.0, label="BB Lower")
    a4.plot(df.index, df["MA"], color=GOLD, lw=1.8, label=f"{ROLL}-day MA")
    a4.plot(df.index, df["Ratio"], color=BLUE, lw=1.6, label="Ratio")
    a4.set_ylabel("Ratio", color=INK)
    a4.set_title("Ratio with Bollinger Bands", color=INK, fontsize=11)
    a4.legend(loc="upper left", ncol=4, fontsize=8.5, framealpha=0.92)

    # ---- 5) model comparison
    a5 = fig.add_subplot(gs[5], sharex=a1)
    _style(a5)
    a5.plot(df.index, df["Ratio"], color=BLUE, lw=1.3, alpha=0.9)
    a5.plot(df.index, df["Linear"], color=GOLD, lw=1.8, ls=":", label=f"Linear (R²={M['Linear'][0]:.4f})")
    a5.plot(df.index, df["Poly2"], color=RED, lw=2.0, label=f"Poly2 (R²={M['Poly2'][0]:.4f})")
    a5.plot(df.index, df["Poly3"], color=PURPLE, lw=1.8, ls="-.", label=f"Poly3 (R²={M['Poly3'][0]:.4f})")
    a5.set_ylabel("Ratio", color=INK)
    a5.set_title(f"Model Comparison  |  Ridge(deg 2) R²={M['Ridge2'][0]:.4f}  |  "
                 f"Mean Dev {R['mean_dev']:.2f}%  Std Dev {sd:.2f}%", color=INK, fontsize=11)
    a5.legend(loc="upper left", ncol=3, fontsize=8.5, framealpha=0.92)

    for a in (a1, a2, a3, a4):
        plt.setp(a.get_xticklabels(), visible=False)
    fig.savefig(path, dpi=130, bbox_inches="tight", facecolor=BG)
    plt.close(fig)
    return path


# ============================== TELEGRAM ====================================
def build_caption(R, src_note=""):
    last = R["last"]
    zone_fa, _ = ZONES[last["Zone"]]
    age = (pd.Timestamp(datetime.now(TZ_TEHRAN).date()) - R["last_date"]).days
    z = f"{last['Z']:+.2f}" if pd.notna(last["Z"]) else "—"
    txt = (
        "📊 <b>نسبت صندوق طلای عیار به درآمد ثابت کارا</b>\n"
        f"نسبت: <b>{last['Ratio']:.3f}</b> | رگرسیون درجه ۲: {last['Poly2']:.3f}\n"
        f"انحراف: <b>{last['DevPct']:+.2f}%</b> | Z-Score (۲۰ روزه): {z}\n"
        f"وضعیت: <b>{zone_fa}</b>\n"
        f"R² = {R['metrics']['Poly2'][0]:.3f}"
    )
    if age > STALE_DAYS:
        txt += f"\n⚠️ آخرین داده {age} روز قدیمی است."
    if R["n"] < MIN_ACCEPT:
        txt += f"\n⚠️ تاریخچه کوتاه است ({R['n']} روز معاملاتی)؛ نتیجه کم‌اعتبار است."
    return txt


def tg_photo(path, caption):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption[:1024], "parse_mode": "HTML"},
                          files={"photo": f}, timeout=90)
    if r.status_code != 200:
        print("Telegram photo error:", r.text)
    r.raise_for_status()


def tg_text(text):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    r = requests.post(url, data={"chat_id": CHAT_ID, "text": text[:4000], "disable_web_page_preview": True},
                      timeout=30)
    if r.status_code != 200:
        print("Telegram text error:", r.text)
    r.raise_for_status()


# ============================== MAIN ========================================
def main():
    if not BOT_TOKEN or not CHAT_ID:
        raise RuntimeError("BOT_TOKEN / CHAT_ID are not set")
    try:
        gold, s1 = fetch_close("AYAR", AYAR_NAME, AYAR_SLUGS, AYAR_INS)
        kara, s2 = fetch_close("KARA", KARA_NAME, KARA_SLUGS, KARA_INS)
    except Exception as e:  # noqa: BLE001
        msg = f"⚠️ ایجنت نسبت عیار/کارا نتوانست داده بگیرد.\n{e}"
        print(msg, file=sys.stderr)
        tg_text(msg)
        sys.exit(1)

    R = analyse(gold, kara)
    L = R["last"]
    print(f"n={R['n']} ratio={L['Ratio']:.4f} poly2={L['Poly2']:.4f} dev={L['DevPct']:+.2f}% "
          f"zone={L['Zone']} z={L['Z']:+.2f} R2={R['metrics']['Poly2'][0]:.4f}")
    tg_photo(build_chart(R), build_caption(R))
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
