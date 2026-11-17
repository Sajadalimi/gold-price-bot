"""
SAINVEST_ | Gold View Dashboard Agent  (gold_view_dashboard.py)
================================================================
Daily agent that reproduces the "Gold view" style dashboard:

    Macro drivers (ranked by impact, each as a 1Y percentile bar)
    + 4 sub-scores  : Macro / Price confirmation / Fair value / Positioning
    + final label   : e.g. "Bearish but stretched"
    + history       : change vs previous day / 1W / 1M + 90-day score chart

Output to Telegram:
    1) ONE image (dashboard)              -> sendPhoto
    2) short Persian caption              -> photo caption
    3) simple-but-professional Persian explanation -> sendMessage

Supersedes gold_view_agent.py (text only). Same data stack: yfinance + FRED CSV
+ CFTC (cot_reports). No API key needed.

Method (the reference platform's exact weights are not public -> tune
DRIVERS weights / thresholds after comparing a few days):
  * For every driver compute its percentile inside the trailing window
    (1Y daily, 3Y weekly for CFTC), then ORIENT it for gold:
        sign -1 (higher value is bad for gold)  -> p = 100 - percentile
        sign +1 (higher value is good for gold) -> p = percentile
    p0 = most bearish for gold, p100 = most bullish.
  * contribution = (p - 50) / 50  in [-1, +1]
    Bearish if p < 40, Bullish if p > 60, else Neutral.
  * Macro        = weighted mean of macro-driver contributions
    Price conf.  = 50% XAU percentile + 50% MA20/MA100 trend
    Fair value   = rolling 1Y OLS  log(gold) ~ real 10Y yield + log(DXY);
                   score = -z/2 (price below model -> positive)
    Positioning  = mean of CFTC managed-money %OI and options risk-reversal
  * View = 0.55 Macro + 0.20 Price + 0.15 Fair + 0.10 Positioning
"""

import os
import io
import sys
import warnings
import datetime as dt

import numpy as np
import pandas as pd
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch, Circle

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

PCT_WINDOW = 252          # 1Y of trading days
COT_WINDOW = 156          # 3Y of weekly COT reports
HISTORY_POINTS = 90       # points in the score history chart
FAIR_WINDOW = 252
IMG_PATH = "gold_view_dashboard.png"

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
RR_HISTORY_CSV = os.path.join(DATA_DIR, "gold_rr_history.csv")

BEAR_BELOW = 40           # oriented percentile < 40 -> Bearish
BULL_ABOVE = 60           # oriented percentile > 60 -> Bullish
STRETCHED_MACRO = 0.80    # |macro| >= this -> "stretched"

VIEW_WEIGHTS = {"macro": 0.55, "price": 0.20, "fair": 0.15, "pos": 0.10}

# sign: -1 => higher value is bearish for gold, +1 => higher value is bullish
DRIVERS = [
    dict(key="us3m",  name="US 3M",        fa="نرخ ۳ماهه آمریکا",         sign=-1, w=0.08, group="macro", fmt="{:.2f}%"),
    dict(key="dxy",   name="DXY",          fa="شاخص دلار",                sign=-1, w=0.16, group="macro", fmt="{:.2f}"),
    dict(key="carry", name="Gold carry",   fa="هزینه نگهداری (نرخ ۱ساله)", sign=-1, w=0.08, group="macro", fmt="{:.2f}%"),
    dict(key="real10", name="US 10Y real", fa="بازده حقیقی ۱۰ساله",        sign=-1, w=0.22, group="macro", fmt="{:.2f}%"),
    dict(key="us2y",  name="US 2Y",        fa="نرخ ۲ساله آمریکا",         sign=-1, w=0.10, group="macro", fmt="{:.2f}%"),
    dict(key="us10y", name="US 10Y",       fa="نرخ ۱۰ساله آمریکا",        sign=-1, w=0.08, group="macro", fmt="{:.2f}%"),
    dict(key="iv",    name="1M IV (GVZ)",  fa="نوسان ضمنی طلا (GVZ)",     sign=+1, w=0.06, group="macro", fmt="{:.1f}"),
    dict(key="rr",    name="1M risk rev.", fa="ریسک‌ریورسال آپشن",        sign=+1, w=0.0,  group="pos",   fmt="{:+.2f}", max_age=5),
    dict(key="cftc",  name="CFTC net %OI", fa="پوزیشن صندوق‌های CFTC",     sign=+1, w=0.0,  group="pos",   fmt="{:.1f}", max_age=14),
    dict(key="gold",  name="XAU",          fa="قیمت انس",                 sign=+1, w=0.0,  group="price", fmt="{:,.0f}"),
]

REASON = {
    "us3m":  ("نرخ کوتاه‌مدت بالا، هزینه فرصت نگهداری طلا را زیاد می‌کند", "نرخ کوتاه‌مدت پایین، نگهداری طلا را ارزان‌تر می‌کند"),
    "dxy":   ("دلار قوی روی طلا فشار می‌آورد", "دلار ضعیف از طلا حمایت می‌کند"),
    "carry": ("هزینه نگهداری طلا (نرخ بدون ریسک) بالاست", "هزینه نگهداری طلا پایین است"),
    "real10": ("بازده حقیقی بالا، طلا را در برابر اوراق کم‌جذاب می‌کند", "بازده حقیقی پایین، طلا را جذاب‌تر می‌کند"),
    "us2y":  ("انتظار نرخ‌های بالاتر برای مدت بیشتر", "انتظار نرخ‌های پایین‌تر"),
    "us10y": ("بازده بلندمدت بالا رقیب طلاست", "بازده بلندمدت پایین به نفع طلاست"),
    "iv":    ("آرامش بازار؛ تقاضای پناهگاه کم است", "نوسان/نگرانی بازار بالاست و تقاضای پناهگاه را زیاد می‌کند"),
    "rr":    ("آپشن‌های فروش گران‌تر از خرید؛ بازار نگران افت است", "آپشن‌های خرید گران‌تر؛ بازار دنبال صعود است"),
    "cftc":  ("صندوق‌های بزرگ پوزیشن خرید کمتری دارند", "صندوق‌های بزرگ پوزیشن خرید بیشتری دارند"),
    "gold":  ("قیمت در پایین بازه یک‌ساله است", "قیمت در بالای بازه یک‌ساله است"),
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def yf_close(tickers, years=3):
    import yfinance as yf
    for t in tickers:
        try:
            df = yf.download(t, period=f"{years}y", interval="1d",
                             auto_adjust=True, progress=False)
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            s = df["Close"].dropna().astype(float)
            s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
            s = s[~s.index.duplicated(keep="last")].sort_index()
            if len(s) > 200:
                print(f"  {t}: {len(s)} rows")
                return s
        except Exception as e:
            print(f"  {t} failed: {e}")
    return None


def fred_series(series_id, years=3):
    r = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}", timeout=30)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df = df.iloc[:, :2]
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    s = df.dropna().set_index("date")["value"].sort_index()
    return s[s.index >= pd.Timestamp.now() - pd.Timedelta(days=365 * years + 30)]


def _find_col(columns, include, exclude=()):
    for c in columns:
        cl = c.lower()
        if all(k in cl for k in include) and not any(k in cl for k in exclude):
            return c
    return None


def fetch_cftc_mm_pct_oi():
    """Managed-money net position as % of open interest (weekly, available from Friday)."""
    import cot_reports as cot
    year = dt.datetime.utcnow().year
    frames = []
    for y in range(year - 3, year + 1):
        try:
            frames.append(cot.cot_year(year=y, cot_report_type="disaggregated_fut"))
        except Exception as e:
            print(f"  COT {y} failed: {e}")
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    g = df[df["Market_and_Exchange_Names"].str.contains("GOLD - COMMODITY EXCHANGE INC.", na=False)].copy()
    if g.empty:
        return None
    g = g[g["Market_and_Exchange_Names"] == g["Market_and_Exchange_Names"].value_counts().idxmax()]
    date_col = next((c for c in ["Report_Date_as_YYYY-MM-DD", "Report_Date_as_MM_DD_YYYY",
                                 "As_of_Date_In_Form_YYMMDD"] if c in g.columns), None)
    if date_col is None:
        return None
    ex = ("change", "pct", "conc", "traders")
    long_c = _find_col(g.columns, ["m_money", "positions_long", "all"], ex)
    short_c = _find_col(g.columns, ["m_money", "positions_short", "all"], ex)
    oi_c = _find_col(g.columns, ["open_interest", "all"], ex)
    if not (long_c and short_c and oi_c):
        return None
    g[date_col] = pd.to_datetime(g[date_col], errors="coerce")
    g = g.dropna(subset=[date_col]).sort_values(date_col).drop_duplicates(date_col, keep="last")
    net = pd.to_numeric(g[long_c], errors="coerce") - pd.to_numeric(g[short_c], errors="coerce")
    oi = pd.to_numeric(g[oi_c], errors="coerce")
    s = (net / oi * 100).astype(float)
    # report is for Tuesday but released Friday -> shift to avoid lookahead
    s.index = pd.DatetimeIndex(g[date_col]) + pd.Timedelta(days=3)
    return s.dropna()


def fetch_gld_risk_reversal():
    """~1M, 5% OTM call IV minus 5% OTM put IV on GLD options, in vol points."""
    import yfinance as yf
    t = yf.Ticker("GLD")
    spot = float(t.history(period="5d")["Close"].dropna().iloc[-1])
    today = dt.date.today()
    exps = list(t.options)
    if not exps:
        return None
    best = min(exps, key=lambda e: abs((dt.date.fromisoformat(e) - today).days - 30))
    days = (dt.date.fromisoformat(best) - today).days
    if days < 12 or days > 60:
        return None
    ch = t.option_chain(best)

    def iv_near(df, strike):
        df = df[df["impliedVolatility"] > 0.05]
        if df.empty:
            return None
        row = df.iloc[(df["strike"] - strike).abs().argsort()[:1]]
        return float(row["impliedVolatility"].iloc[0])

    c, p = iv_near(ch.calls, spot * 1.05), iv_near(ch.puts, spot * 0.95)
    if c is None or p is None:
        return None
    return (c - p) * 100.0


def update_rr_history():
    """Append today's risk-reversal to a CSV (committed by the workflow) -> percentile needs history."""
    os.makedirs(DATA_DIR, exist_ok=True)
    hist = pd.DataFrame(columns=["date", "rr"])
    if os.path.exists(RR_HISTORY_CSV):
        hist = pd.read_csv(RR_HISTORY_CSV)
    try:
        rr = fetch_gld_risk_reversal()
    except Exception as e:
        print(f"  risk reversal failed: {e}")
        rr = None
    if rr is not None:
        today = dt.date.today().isoformat()
        hist = hist[hist["date"] != today]
        hist = pd.concat([hist, pd.DataFrame([{"date": today, "rr": rr}])], ignore_index=True)
        hist.to_csv(RR_HISTORY_CSV, index=False)
    if hist.empty:
        return None
    s = pd.Series(hist["rr"].astype(float).values, index=pd.to_datetime(hist["date"]))
    return s.sort_index()


def fetch_all():
    print("Fetching data...")
    S = {}
    S["gold"] = yf_close(["GC=F", "XAUUSD=X"])
    S["dxy"] = yf_close(["DX-Y.NYB", "DX=F"])
    S["iv"] = yf_close(["^GVZ"])
    for key, fid in [("us3m", "DGS3MO"), ("carry", "DGS1"), ("us2y", "DGS2"),
                     ("us10y", "DGS10"), ("real10", "DFII10")]:
        try:
            S[key] = fred_series(fid)
        except Exception as e:
            print(f"  FRED {fid} failed: {e}")
    if "us10y" not in S:  # fallback to yfinance
        tnx = yf_close(["^TNX"])
        if tnx is not None:
            S["us10y"] = tnx / 10.0 if tnx.median() > 20 else tnx
    if "us3m" not in S:
        irx = yf_close(["^IRX"])
        if irx is not None:
            S["us3m"] = irx / 10.0 if irx.median() > 20 else irx
    try:
        S["cftc"] = fetch_cftc_mm_pct_oi()
    except Exception as e:
        print(f"  CFTC failed: {e}")
    try:
        S["rr"] = update_rr_history()
    except Exception as e:
        print(f"  RR history failed: {e}")
    return {k: v for k, v in S.items() if v is not None and len(v) > 0}


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def fair_value_model(S, asof):
    if "gold" not in S:
        return None
    cols = {"gold": S["gold"]}
    if "real10" in S:
        cols["real"] = S["real10"]
    if "dxy" in S:
        cols["dxy"] = S["dxy"]
    if len(cols) < 2:
        return None
    df = pd.concat(cols, axis=1).sort_index().ffill()
    df = df[df.index <= asof].dropna().tail(FAIR_WINDOW)
    if len(df) < 120:
        return None
    y = np.log(df["gold"].values)
    X = [np.ones(len(df))]
    if "real" in df:
        X.append(df["real"].values)
    if "dxy" in df:
        X.append(np.log(df["dxy"].values))
    X = np.column_stack(X)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    sd = resid.std(ddof=1)
    if sd <= 0:
        return None
    z = float(resid[-1] / sd)
    fair_price = float(np.exp(y[-1] - resid[-1]))
    price = float(df["gold"].iloc[-1])
    return {"z": z, "fair_price": fair_price, "price": price,
            "dev_pct": (price / fair_price - 1) * 100,
            "score": float(np.clip(-z / 2.0, -1, 1))}


def compute_state(S, asof):
    rows = []
    for d in DRIVERS:
        s = S.get(d["key"])
        if s is None:
            continue
        s = s[s.index <= asof].dropna()
        if s.empty or (asof - s.index[-1]).days > d.get("max_age", 10):
            continue
        w = s.tail(COT_WINDOW if d["key"] == "cftc" else PCT_WINDOW)
        cur = float(w.iloc[-1])
        if len(w) >= 30:
            raw = ((w < cur).sum() + 0.5 * (w == cur).sum()) / len(w) * 100
            op = raw if d["sign"] > 0 else 100 - raw
        elif d["key"] == "rr":      # not enough RR history yet -> fixed-scale fallback
            op = 50 + 50 * float(np.tanh(cur / 3.0))
            raw = op
        else:
            continue
        label = "Bearish" if op < BEAR_BELOW else ("Bullish" if op > BULL_ABOVE else "Neutral")
        rows.append({**d, "value": cur, "raw_pct": raw, "op": op,
                     "contrib": (op - 50) / 50.0, "label": label})

    macro_rows = [r for r in rows if r["group"] == "macro"]
    if not macro_rows:
        return None
    wsum = sum(r["w"] for r in macro_rows)
    macro = sum(r["w"] * r["contrib"] for r in macro_rows) / wsum

    # price confirmation
    gold = S["gold"][S["gold"].index <= asof]
    g_row = next((r for r in rows if r["key"] == "gold"), None)
    trend = 0.0
    if len(gold) >= 100:
        trend = float(np.tanh((gold.tail(20).mean() / gold.tail(100).mean() - 1) / 0.03))
    price_conf = 0.5 * (g_row["contrib"] if g_row else 0.0) + 0.5 * trend

    fair = fair_value_model(S, asof)
    fair_score = fair["score"] if fair else None

    pos_rows = [r for r in rows if r["group"] == "pos"]
    pos = float(np.mean([r["contrib"] for r in pos_rows])) if pos_rows else None

    parts = {"macro": macro, "price": price_conf, "fair": fair_score, "pos": pos}
    wt = {k: VIEW_WEIGHTS[k] for k, v in parts.items() if v is not None}
    view = sum(parts[k] * wt[k] for k in wt) / sum(wt.values())
    view = float(np.clip(view, -1, 1))

    direction = "Bullish" if view > 0.25 else ("Bearish" if view < -0.25 else "Neutral")
    conviction = int(round(50 + abs(view) * 50))
    stretched = abs(macro) >= STRETCHED_MACRO and direction != "Neutral"

    if direction == "Neutral":
        label_en = "Neutral"
    elif stretched:
        label_en = f"{direction} but stretched"
    elif fair_score is not None and direction == "Bearish" and fair_score > 0.3:
        label_en = "Bearish but cheap vs fair value"
    elif fair_score is not None and direction == "Bullish" and fair_score < -0.3:
        label_en = "Bullish but rich vs fair value"
    else:
        label_en = direction

    return {"rows": rows, "macro": macro, "price": price_conf, "fair": fair_score,
            "fair_detail": fair, "pos": pos, "view": view, "direction": direction,
            "conviction": conviction, "stretched": stretched, "label_en": label_en,
            "trend": trend}


def history_and_deltas(S, n=HISTORY_POINTS):
    idx = S["gold"].index
    dates = list(idx[-n:])
    hist = []
    for d in dates:
        st = compute_state(S, d)
        hist.append((d, st["view"] if st else np.nan, st["macro"] if st else np.nan))
    deltas = {}
    for name, back in [("1D", 2), ("1W", 6), ("1M", 22)]:
        if len(idx) > back:
            st = compute_state(S, idx[-back])
            deltas[name] = {"macro": st["macro"], "view": st["view"],
                            "price": st["price"], "fair": st["fair"], "pos": st["pos"]} if st else None
    return hist, deltas


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------
BG, CARD, TRACK = "#0b0b10", "#121219", "#1d1d28"
RED, GREEN, PURPLE, GOLD = "#f26b6b", "#3ecf9e", "#8b5cf6", "#f5c242"
TXT, MUTED = "#ececf2", "#8b8b9a"


def _lab_color(label):
    return RED if label == "Bearish" else (GREEN if label == "Bullish" else PURPLE)


def _score_color(v):
    return GREEN if v is not None and v > 0.15 else (RED if v is not None and v < -0.15 else MUTED)


def render_chart(st, hist, deltas, price, date_str, path=IMG_PATH):
    fig = plt.figure(figsize=(9, 12.2), dpi=150, facecolor=BG)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 9)
    ax.set_ylim(12.2, 0)
    ax.axis("off")

    dircol = _lab_color(st["direction"])
    ax.text(0.4, 0.55, "Gold view", color=GOLD, fontsize=15, fontweight="bold", va="center")
    ax.text(8.6, 0.55, f"XAU ${price:,.0f}  |  {date_str}", color=MUTED, fontsize=10, ha="right", va="center")
    ax.text(0.4, 1.3, st["label_en"], color=dircol, fontsize=25, fontweight="bold", va="center")
    ax.text(0.4, 1.8, f"Conviction {st['conviction']}/100   |   View score {st['view']:+.2f}",
            color=MUTED, fontsize=10, va="center")

    # four sub-scores + deltas
    scores = [("Macro", "macro"), ("Price confirmation", "price"),
              ("Fair value", "fair"), ("Positioning", "pos")]
    xs = [0.4, 2.55, 4.85, 6.8]
    for (title, key), x in zip(scores, xs):
        v = st[key]
        ax.text(x, 2.2, title, color=MUTED, fontsize=8.5, va="center")
        ax.text(x, 2.55, "n/a" if v is None else f"{v:+.2f}", color=_score_color(v),
                fontsize=17, fontweight="bold", va="center")
        parts = []
        for dn in ("1D", "1W", "1M"):
            dv = (deltas.get(dn) or {}).get(key)
            if dv is not None:
                parts.append(f"{dn} {dv:+.2f}")
        if parts:
            ax.text(x, 2.88, "  ".join(parts[:3]), color=MUTED, fontsize=6.6, va="center")

    # driver card
    rows = sorted(st["rows"], key=lambda r: -abs(r["contrib"]))
    top, step = 3.55, 0.47
    card_h = 0.75 + step * len(rows)
    ax.add_patch(FancyBboxPatch((0.25, 3.2), 8.5, card_h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                facecolor=CARD, edgecolor="#23232f", linewidth=1))
    ax.text(0.45, 3.5, "Macro drivers", color=GOLD, fontsize=12, fontweight="bold", va="center")
    ax.text(8.55, 3.5, "ranked by current impact  (p0 = most bearish, p100 = most bullish)",
            color=MUTED, fontsize=7, ha="right", va="center")

    tx0, tx1 = 2.5, 6.4
    for i, r in enumerate(rows):
        y = top + 0.5 + i * step
        c = _lab_color(r["label"])
        ax.text(0.45, y, r["name"], color=TXT, fontsize=10.5, va="center")
        ax.add_patch(FancyBboxPatch((tx0, y - 0.07), tx1 - tx0, 0.14,
                                    boxstyle="round,pad=0,rounding_size=0.07", facecolor=TRACK, edgecolor="none"))
        cx = tx0 + (tx1 - tx0) * 0.5
        px = tx0 + (tx1 - tx0) * (r["op"] / 100.0)
        ax.add_patch(Rectangle((min(cx, px), y - 0.07), abs(px - cx), 0.14, facecolor=c, alpha=0.85, edgecolor="none"))
        ax.add_patch(Circle((px, y), 0.1, facecolor=c, edgecolor=BG, linewidth=1.2, zorder=5))
        ax.plot([cx, cx], [y - 0.13, y + 0.13], color="#3a3a4a", linewidth=0.8, zorder=1)
        ax.text(7.45, y, r["fmt"].format(r["value"]), color=TXT, fontsize=10, ha="right", va="center")
        ax.text(8.6, y - 0.06, r["label"], color=c, fontsize=8.5, fontweight="bold", ha="right", va="center")
        ax.text(8.6, y + 0.13, f"p{int(round(r['op']))}", color=MUTED, fontsize=7, ha="right", va="center")

    # history chart
    h_top = 3.2 + card_h + 0.45
    ax.text(0.4, h_top, f"View score - last {len(hist)} trading days", color=GOLD, fontsize=11,
            fontweight="bold", va="center")
    h_bottom = 11.55
    hax = fig.add_axes([0.08, (12.2 - h_bottom) / 12.2, 0.86, (h_bottom - h_top - 0.3) / 12.2], facecolor=CARD)
    d = [h[0] for h in hist]
    v = np.array([h[1] for h in hist], dtype=float)
    m = np.array([h[2] for h in hist], dtype=float)
    hax.axhline(0, color="#3a3a4a", linewidth=0.8)
    hax.axhline(0.25, color=GREEN, linewidth=0.5, linestyle=":", alpha=0.6)
    hax.axhline(-0.25, color=RED, linewidth=0.5, linestyle=":", alpha=0.6)
    hax.plot(d, m, color=PURPLE, linewidth=1.1, alpha=0.8, label="Macro")
    hax.plot(d, v, color=GOLD, linewidth=2.0, label="View")
    hax.fill_between(d, 0, v, where=v >= 0, color=GREEN, alpha=0.15)
    hax.fill_between(d, 0, v, where=v < 0, color=RED, alpha=0.15)
    hax.set_ylim(-1.05, 1.05)
    hax.tick_params(colors=MUTED, labelsize=7)
    for sp in hax.spines.values():
        sp.set_color("#23232f")
    hax.legend(loc="upper left", fontsize=7, facecolor=CARD, edgecolor="none", labelcolor=MUTED)

    ax.text(4.5, 11.95, "SAINVEST_  |  percentile model on 1Y window - statistical view, not investment advice",
            color=MUTED, fontsize=7, ha="center", va="center")
    fig.savefig(path, facecolor=BG)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Persian text
# ---------------------------------------------------------------------------
DIR_FA = {"Bullish": "صعودی", "Bearish": "نزولی", "Neutral": "خنثی"}
DIR_EMOJI = {"Bullish": "🟢", "Bearish": "🔴", "Neutral": "🟣"}


def label_fa(st):
    base = DIR_FA[st["direction"]]
    l = st["label_en"]
    if "stretched" in l:
        return f"{base} اما کشیده"
    if "cheap" in l:
        return "نزولی اما ارزان‌تر از ارزش منصفانه"
    if "rich" in l:
        return "صعودی اما گران‌تر از ارزش منصفانه"
    return base


def _sc(v):
    return "n/a" if v is None else f"{v:+.2f}"


def one_liner(st):
    d = st["direction"]
    if d == "Bearish" and st["stretched"]:
        return "فشار اصلی از سمت نرخ‌ها و دلار است؛ ولی چون بیشتر عوامل به انتهای بازه یک‌ساله رسیده‌اند، پولبک کوتاه‌مدت هم محتمل است."
    if d == "Bullish" and st["stretched"]:
        return "نرخ‌ها و دلار به نفع طلا هستند؛ اما چون عوامل به انتهای بازه رسیده‌اند، ریسک اصلاح کوتاه‌مدت بالاست."
    if d == "Bearish":
        return "عوامل کلان هنوز به ضرر طلا هستند و قیمت هم آن را تأیید می‌کند."
    if d == "Bullish":
        return "عوامل کلان به نفع طلا هستند و روند قیمت هم همراهی می‌کند."
    return "سیگنال‌ها هم‌جهت نیستند؛ فعلاً جهت غالب مشخصی وجود ندارد."


def build_caption(st, price, date_str):
    d = st["direction"]
    return (
        f"🥇 <b>دیدگاه روزانه طلا | SAINVEST_</b>\n"
        f"📅 {date_str}  |  انس: <code>${price:,.0f}</code>\n\n"
        f"{DIR_EMOJI[d]} <b>{label_fa(st)}</b>  (اطمینان <code>{st['conviction']}/100</code>)\n"
        f"ماکرو <code>{_sc(st['macro'])}</code> | تأیید قیمت <code>{_sc(st['price'])}</code> | "
        f"ارزش منصفانه <code>{_sc(st['fair'])}</code> | پوزیشن <code>{_sc(st['pos'])}</code>\n\n"
        f"{one_liner(st)}"
    )


def _interp(v, pos, neg, mid):
    if v is None:
        return "داده کافی نبود"
    return pos if v > 0.3 else (neg if v < -0.3 else mid)


def build_details(st, deltas):
    rows = st["rows"]
    macro_rows = [r for r in rows if r["group"] == "macro"]
    top = sorted(macro_rows, key=lambda r: -abs(r["contrib"]))[:3]
    d = st["direction"]
    sgn = 1 if d == "Bullish" else (-1 if d == "Bearish" else 0)
    opp = None
    if sgn != 0:
        cands = [r for r in rows if r["contrib"] * sgn < -0.15 and r["key"] != "gold"]
        opp = max(cands, key=lambda r: abs(r["contrib"])) if cands else None

    L = []
    L.append("<b>📌 توضیح ساده و حرفه‌ای دیدگاه طلا</b>")
    L.append("")
    L.append(f"<b>خلاصه:</b> {label_fa(st)}. {one_liner(st)}")
    L.append("<i>هر امتیاز بین -1 (کاملاً نزولی) تا +1 (کاملاً صعودی) است.</i>")
    L.append("")
    L.append("<b>چهار مؤلفه چه می‌گویند؟</b>")
    L.append(f"• ماکرو <code>{_sc(st['macro'])}</code>: " +
             _interp(st["macro"], "نرخ بهره و دلار به نفع طلا", "نرخ بهره و دلار علیه طلا", "عوامل کلان متعادل"))
    L.append(f"• تأیید قیمتی <code>{_sc(st['price'])}</code>: " +
             _interp(st["price"], "روند قیمت صعودی را تأیید می‌کند", "روند قیمت نزولی را تأیید می‌کند", "روند قیمت جهت مشخصی ندارد"))
    fd = st["fair_detail"]
    if fd:
        side = "پایین‌تر" if fd["dev_pct"] < 0 else "بالاتر"
        L.append(f"• ارزش منصفانه <code>{_sc(st['fair'])}</code>: قیمت حدود <code>{abs(fd['dev_pct']):.1f}%</code> "
                 f"{side} از ارزش مدل (<code>${fd['fair_price']:,.0f}</code>) است "
                 f"(Z=<code>{fd['z']:+.2f}</code>)؛ " +
                 _interp(st["fair"], "یعنی طلا نسبت به نرخ و دلار ارزان است", "یعنی طلا نسبت به نرخ و دلار گران است", "یعنی قیمت منطقی است"))
    else:
        L.append("• ارزش منصفانه: داده کافی نبود")
    L.append(f"• پوزیشن‌گیری <code>{_sc(st['pos'])}</code>: " +
             _interp(st["pos"], "جریان پوزیشن‌ها و آپشن‌ها صعودی است", "جریان پوزیشن‌ها و آپشن‌ها نزولی است", "پوزیشن‌ها خنثی‌اند"))
    L.append("")
    L.append("<b>مهم‌ترین عوامل امروز</b>")
    for r in top:
        reason = REASON[r["key"]][1 if r["contrib"] > 0 else 0]
        L.append(f"• {r['fa']}: <code>{r['fmt'].format(r['value'])}</code> (صدک <code>{int(round(r['op']))}</code>) - {reason}")
    if opp:
        reason = REASON[opp["key"]][1 if opp["contrib"] > 0 else 0]
        L.append(f"• عامل مخالف: {opp['fa']} (صدک <code>{int(round(opp['op']))}</code>) - {reason}")
    L.append("<i>صدک ۰ یعنی بدترین حالت برای طلا در یک سال گذشته و صدک ۱۰۰ یعنی بهترین حالت.</i>")

    cftc = next((r for r in rows if r["key"] == "cftc"), None)
    if cftc and (cftc["raw_pct"] >= 85 or cftc["raw_pct"] <= 15):
        L.append("")
        L.append("⚠️ پوزیشن صندوق‌های بزرگ در حد افراطی است؛ در چنین شرایطی برگشت ناگهانی محتمل‌تر می‌شود.")

    dl = []
    for name, fa in [("1D", "دیروز"), ("1W", "هفته قبل"), ("1M", "ماه قبل")]:
        x = (deltas.get(name) or {}).get("view")
        if x is not None:
            dl.append(f"{fa}: <code>{x:+.2f}</code>")
    if dl:
        L.append("")
        L.append(f"<b>روند امتیاز کلی</b> (امروز <code>{st['view']:+.2f}</code>) | " + " | ".join(dl))

    L.append("")
    L.append("<b>چه چیزی دیدگاه را عوض می‌کند؟</b>")
    if d == "Bearish":
        L.append("عقب‌نشینی دلار و بازده حقیقی، یا برگشت قیمت به بالای میانگین ۲۰ روزه، امتیاز را به سمت خنثی می‌برد.")
    elif d == "Bullish":
        L.append("قوی‌شدن دلار یا صعود بازده حقیقی، یا شکست روند قیمتی، امتیاز را به سمت خنثی می‌برد.")
    else:
        L.append("خروج امتیاز کلی از بازه ‎±0.25 دیدگاه را جهت‌دار می‌کند.")
    L.append("")
    L.append("⚠️ این گزارش خلاصه آماری بر پایه صدک‌های یک‌ساله است و توصیه خرید یا فروش نیست.")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Telegram
# ---------------------------------------------------------------------------
def send_photo(path, caption):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(path, "rb") as f:
        r = requests.post(url, data={"chat_id": CHAT_ID, "caption": caption[:1024], "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        print("Telegram error:", r.text)
    r.raise_for_status()


def send_message(text):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    chunks, max_len = [], 4000
    while text:
        if len(text) <= max_len:
            chunks.append(text)
            break
        cut = text.rfind("\n", 0, max_len)
        cut = cut if cut > 0 else max_len
        chunks.append(text[:cut])
        text = text[cut:]
    for c in chunks:
        r = requests.post(url, data={"chat_id": CHAT_ID, "text": c, "parse_mode": "HTML",
                                     "disable_web_page_preview": True}, timeout=30)
        if r.status_code != 200:
            print("Telegram error:", r.text)
        r.raise_for_status()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def run(S):
    asof = S["gold"].index[-1]
    st = compute_state(S, asof)
    if st is None or len([r for r in st["rows"] if r["group"] == "macro"]) < 4:
        raise RuntimeError("Not enough macro drivers available to build the view")
    hist, deltas = history_and_deltas(S)
    price = float(S["gold"].iloc[-1])
    date_str = asof.strftime("%Y-%m-%d")
    render_chart(st, hist, deltas, price, date_str)
    return st, deltas, price, date_str


def main():
    S = fetch_all()
    if "gold" not in S:
        raise RuntimeError("Gold price data unavailable")
    st, deltas, price, date_str = run(S)
    caption = build_caption(st, price, date_str)
    details = build_details(st, deltas)
    print(caption)
    print()
    print(details)
    if not BOT_TOKEN or not CHAT_ID:
        print("BOT_TOKEN/CHAT_ID not set -> not sending. Image saved to", IMG_PATH)
        return
    send_photo(IMG_PATH, caption)
    send_message(details)
    print("Sent to Telegram.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)
