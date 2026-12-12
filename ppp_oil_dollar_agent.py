#!/usr/bin/env python3
"""
SA Invest | PPP-Oil Dollar Agent
--------------------------------
Majlis Research Center monetary/PPP model corrected for oil exports (eq. 16/17):

    E_t = E_0 * [ (M_t/Y_t) / (M_0/Y_0) ]^0.95 * (XO_0 / XO_t)^0.65

E: free-market USD (toman)  M: liquidity (M2)  Y: real GDP  XO = Brent x oil exports (bbl/day)
Base year (0) = 1403 (values from the user's table).

Outputs (one Telegram album, no caption):
  1) 1405 dollar scenarios by oil-export volume
  2) Time series 1396-1405: model-implied vs actual dollar + gap (%)

Data: USD = oxtapus/TGJU | Brent = FRED (Yahoo fallback) | M2 & real GDP history = World Bank
(overridable in history_inputs.csv) | oil exports bpd = history_inputs.csv (edit with your source).
Env: BOT_TOKEN, CHAT_ID. Offline test: python ppp_oil_dollar_agent.py --demo
"""
from __future__ import annotations

import io
import json
import os
import sys
from datetime import date, timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIR = os.path.join(HERE, "assets", "fonts")
FONT_URL = "https://github.com/rastikerdar/vazirmatn/raw/master/fonts/ttf/"

# ----------------------------------------------------------------- fonts / Persian text
def setup_font() -> None:
    for name in ("Vazirmatn-Regular.ttf", "Vazirmatn-Bold.ttf"):
        path = os.path.join(FONT_DIR, name)
        if not os.path.exists(path):
            try:
                import requests

                os.makedirs(FONT_DIR, exist_ok=True)
                with open(path, "wb") as f:
                    f.write(requests.get(FONT_URL + name, timeout=60).content)
            except Exception as exc:
                print("font download failed:", exc, file=sys.stderr)
                continue
        font_manager.fontManager.addfont(path)
    plt.rcParams["font.family"] = ["Vazirmatn", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


try:
    import arabic_reshaper
    from bidi.algorithm import get_display

    def fa(s: str) -> str:
        return get_display(arabic_reshaper.reshape(s))
except Exception:
    def fa(s: str) -> str:
        return s

# ----------------------------------------------------------------- parameters
ALPHA, BETA = 0.95, 0.65
BASE = dict(usd=75_000, m2=102_000_000, gdp=1.00, brent=70, bpd=1_700_000)      # 1403
Y1404 = dict(usd=158_132.0664, m2=142_800_000, gdp=1.02, brent=50, bpd=1_200_000)
M2_GROWTH_1405 = float(os.getenv("M2_GROWTH_1405", 0.60))
GDP_GROWTH_1405 = float(os.getenv("GDP_GROWTH_1405", -0.076))   # IMF projection (assumption)
SCENARIOS_BPD = [300_000, 600_000, 900_000, 1_200_000, 1_700_000]
BRENT_WINDOW_DAYS = int(os.getenv("BRENT_WINDOW_DAYS", 30))
HISTORY_CSV = os.path.join(HERE, "history_inputs.csv")
FIRST_YEAR = 1396
NAVY, GOLD, GREY, RED = "#0B1F3A", "#C9A227", "#6B7280", "#B42318"


def jbounds(y: int) -> tuple[date, date]:
    return date(y + 621, 3, 21), date(y + 622, 3, 20)


def jfloat(d: pd.Series) -> np.ndarray:
    """Date -> fractional Jalali year (integer part = Jalali year, starting ~21 March)."""
    return d.dt.year.values + (d.dt.dayofyear.values - 80) / 365.25 - 621


# ----------------------------------------------------------------- model
def ppp_oil(m_t, y_t, xo_t, m0=BASE["m2"], y0=BASE["gdp"], xo0=BASE["brent"] * BASE["bpd"], e0=BASE["usd"]):
    return e0 * ((m_t / y_t) / (m0 / y0)) ** ALPHA * (xo0 / xo_t) ** BETA


def model_scenarios(brent: float) -> pd.DataFrame:
    m_t = Y1404["m2"] * (1 + M2_GROWTH_1405)
    y_t = Y1404["gdp"] * (1 + GDP_GROWTH_1405)
    return pd.DataFrame({"bpd": SCENARIOS_BPD, "usd": [ppp_oil(m_t, y_t, brent * b) for b in SCENARIOS_BPD]})


# ----------------------------------------------------------------- data
def fetch_usd() -> pd.DataFrame:
    import oxtapus as ox

    pl_df = ox.tgju.daily_prices("دلار", start=f"{FIRST_YEAR - 1}/01/01")
    d = pl_df.select("trading_date", "close_price").to_dict(as_series=False)   # no pyarrow needed
    out = pd.DataFrame({"date": pd.to_datetime(d["trading_date"]),
                        "toman": pd.Series(d["close_price"], dtype="float64") / 10})  # IRR -> toman
    return out.dropna().sort_values("date").reset_index(drop=True)


def fetch_brent() -> pd.DataFrame:
    try:
        s = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILBRENTEU", na_values=["."])
        s.columns = ["date", "brent"]
        s["date"] = pd.to_datetime(s["date"])
        s = s.dropna()
        if len(s):
            return s
    except Exception as exc:
        print("FRED failed:", exc, file=sys.stderr)
    import yfinance as yf

    h = yf.download("BZ=F", period="max", progress=False, auto_adjust=True)["Close"].squeeze()
    return pd.DataFrame({"date": h.index, "brent": h.values}).dropna()


def wb_series(code: str) -> dict[int, float]:
    """World Bank annual series for Iran: {Jalali year: value}. Assumes WB year = Jalali year + 621."""
    import requests

    try:
        url = f"https://api.worldbank.org/v2/country/IRN/indicator/{code}?format=json&per_page=100"
        rows = requests.get(url, timeout=30).json()[1]
        return {int(r["date"]) - 621: float(r["value"]) for r in rows if r["value"] is not None}
    except Exception as exc:
        print(f"World Bank {code} failed:", exc, file=sys.stderr)
        return {}


def anchored(wb: dict[int, float], csv: pd.Series) -> dict[int, float]:
    """Rescale a World Bank level series to the CSV units using the latest common year; CSV wins."""
    csv = csv.dropna()
    common = sorted(set(wb) & set(csv.index))
    out: dict[int, float] = {}
    if common:
        a = common[-1]
        k = csv[a] / wb[a]
        out.update({y: v * k for y, v in wb.items()})
    out.update({int(y): float(v) for y, v in csv.items()})
    return out


def build_inputs(brent_daily: pd.DataFrame, demo: bool) -> pd.DataFrame:
    csv = pd.read_csv(HISTORY_CSV).set_index("jalali_year")
    if demo:
        wb_m = {y: 1e6 * 1.28 ** (y - 1396) for y in range(1390, 1405)}
        wb_g = {y: 100 * (1 + 0.01 * np.sin(y)) for y in range(1390, 1405)}
    else:
        wb_m, wb_g = wb_series("FM.LBL.BMNY.CN"), wb_series("NY.GDP.MKTP.KN")
    m2, gdp = anchored(wb_m, csv["m2"]), anchored(wb_g, csv["gdp_index"])
    rows = []
    for y in range(FIRST_YEAR, 1405):
        a, b = jbounds(y)
        sl = brent_daily[(brent_daily.date >= pd.Timestamp(a)) & (brent_daily.date <= pd.Timestamp(b))]
        brent = csv["brent"].get(y)
        if pd.isna(brent):
            brent = float(sl.brent.mean()) if len(sl) else np.nan
        rows.append(dict(year=y, m2=m2.get(y, np.nan), gdp=gdp.get(y, np.nan), brent=brent,
                         bpd=csv["oil_bpd"].get(y, np.nan)))
    return pd.DataFrame(rows).set_index("year")


def year_avg(usd: pd.DataFrame, y: int) -> float | None:
    a, b = jbounds(y)
    sl = usd[(usd.date >= pd.Timestamp(a)) & (usd.date <= pd.Timestamp(b))]
    return float(sl.toman.mean()) if len(sl) else None


def backtest(inp: pd.DataFrame, usd: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for y, r in inp.iterrows():
        if r[["m2", "gdp", "brent", "bpd"]].isna().any():
            print(f"skip {y}: missing inputs {list(r[r.isna()].index)}", file=sys.stderr)
            continue
        rows.append(dict(year=y, model=ppp_oil(r.m2, r.gdp, r.brent * r.bpd), actual=year_avg(usd, y)))
    bt = pd.DataFrame(rows).dropna()
    bt["gap_pct"] = (bt.actual / bt.model - 1) * 100
    return bt


def demo_data():
    d = pd.date_range("2017-03-21", date.today())
    rng = np.random.default_rng(1)
    usd = pd.DataFrame({"date": d, "toman": np.geomspace(4_500, 125_000, len(d)) * (1 + rng.normal(0, .004, len(d)))})
    br = pd.DataFrame({"date": d, "brent": 70 + np.cumsum(rng.normal(0, .5, len(d))) * .3})
    return usd, br


# ----------------------------------------------------------------- charts
def money(v, _=None):
    return f"{v:,.0f}"


def draw_brand(fig):
    logo = os.path.join(HERE, "assets", "sa_invest_logo.png")
    if os.path.exists(logo):
        ax = fig.add_axes([0.035, 0.895, 0.11, 0.085])
        ax.imshow(plt.imread(logo))
        ax.axis("off")
        fig.text(0.155, 0.935, "SA Invest", color=NAVY, fontsize=17, fontweight="bold", va="center")
    else:
        fig.text(0.04, 0.935, "SA", color=GOLD, fontsize=21, fontweight="bold", va="center")
        fig.text(0.092, 0.935, "Invest", color=NAVY, fontsize=21, fontweight="bold", va="center")


def to_png(fig) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#E5E7EB", zorder=0)


def footer(fig):
    fig.text(0.96, 0.02, f"E = E0 · (M/Y ÷ M0/Y0)^{ALPHA} · (XO0/XO)^{BETA}   |   base 1403   |   {date.today():%Y-%m-%d}",
             ha="right", color=GREY, fontsize=7.5)


def chart_scenarios(sc, brent, spot, avg1405, avg1404) -> bytes:
    fig = plt.figure(figsize=(10, 6.4), dpi=170, facecolor="white")
    draw_brand(fig)
    fig.text(0.96, 0.945, fa("سناریوهای میانگین نرخ دلار 1405 بر اساس صادرات نفت"), ha="right",
             color=NAVY, fontsize=14, fontweight="bold")
    fig.text(0.96, 0.905, fa(f"مدل PPP اصلاح‌شده با نفت | برنت {brent:,.1f} دلار | رشد نقدینگی {M2_GROWTH_1405*100:.0f} درصد"),
             ha="right", color=GREY, fontsize=9.5)
    ax = fig.add_axes([0.09, 0.14, 0.87, 0.68])
    labels = [f"{b/1e6:.1f}M" if b >= 1e6 else f"{b/1e3:.0f}K" for b in sc.bpd]
    x = np.arange(len(sc))
    bars = ax.bar(x, sc.usd, color=NAVY, width=0.58, zorder=3)
    bars[-1].set_color(GOLD)
    for xi, v in zip(x, sc.usd):
        ax.text(xi, v * 1.012, money(v), ha="center", va="bottom", fontsize=10.5, fontweight="bold", color=NAVY)
    ax.set_xticks(x, labels, fontsize=10)
    ax.set_xlabel(fa("صادرات نفت (بشکه در روز)"), color=GREY, fontsize=10)
    ax.set_ylabel(fa("نرخ دلار (تومان)"), color=GREY, fontsize=10)
    top = float(sc.usd.max())
    for val, txt, col, ls in [(spot, "نرخ فعلی", RED, "--"), (avg1405, "میانگین 1405 تاکنون", GREY, ":"),
                              (avg1404, "میانگین 1404", "#9CA3AF", "-.")]:
        if val:
            ax.axhline(val, color=col, ls=ls, lw=1.4, zorder=2, label=f"{val:,.0f}  " + fa(txt))
    ax.set_ylim(0, top * 1.12)
    ax.legend(loc="upper right", frameon=False, fontsize=9.5)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(money))
    style(ax)
    footer(fig)
    return to_png(fig)


def chart_history(bt, usd, sc, avg1405) -> bytes:
    fig = plt.figure(figsize=(10, 7), dpi=170, facecolor="white")
    draw_brand(fig)
    fig.text(0.96, 0.945, fa("نرخ دلار: مدل PPP نفتی در برابر قیمت واقعی"), ha="right", color=NAVY,
             fontsize=14, fontweight="bold")
    fig.text(0.96, 0.905, fa("میانگین سالانه، سال پایه 1403 | مقیاس لگاریتمی"), ha="right", color=GREY, fontsize=9.5)
    ax = fig.add_axes([0.09, 0.36, 0.87, 0.51])
    axg = fig.add_axes([0.09, 0.09, 0.87, 0.18], sharex=ax)

    ax.plot(jfloat(usd.date), usd.toman, color="#CBD5E1", lw=0.9, zorder=2, label=fa("نرخ روزانه"))
    ax.plot(bt.year + 0.5, bt.actual, color=NAVY, lw=2.2, marker="o", ms=5, zorder=4, label=fa("میانگین سالانه واقعی"))
    ax.plot(bt.year + 0.5, bt.model, color=GOLD, lw=2.2, marker="s", ms=5, zorder=4, label=fa("مدل PPP نفتی"))
    lo, hi = sc.usd.min(), sc.usd.max()
    ax.vlines(1405.5, lo, hi, color=GOLD, lw=6, alpha=.5, zorder=3, label=fa("بازه سناریوهای 1405"))
    if avg1405:
        ax.plot([1405.5], [avg1405], marker="D", color=NAVY, mfc="white", ms=7, zorder=5,
                ls="none", label=fa("میانگین واقعی 1405 تاکنون"))
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(money))
    ax.yaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_ylabel(fa("نرخ دلار (تومان)"), color=GREY, fontsize=10)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    style(ax)
    plt.setp(ax.get_xticklabels(), visible=False)

    cols = [RED if g > 0 else "#067647" for g in bt.gap_pct]
    axg.bar(bt.year + 0.5, bt.gap_pct, color=cols, width=0.55, zorder=3)
    for yv, g in zip(bt.year, bt.gap_pct):
        axg.text(yv + 0.5, g + (3 if g >= 0 else -3), f"{g:+.0f}%", ha="center", va="bottom" if g >= 0 else "top",
                 fontsize=8.5, color=NAVY)
    axg.axhline(0, color=GREY, lw=0.8)
    axg.set_ylabel(fa("انحراف از مدل (درصد)"), color=GREY, fontsize=9)
    ticks = list(range(FIRST_YEAR, 1406))
    axg.set_xticks([t + 0.5 for t in ticks], [str(t) for t in ticks], fontsize=9)
    axg.set_xlim(FIRST_YEAR - 0.1, 1406.2)
    pad = max(10, bt.gap_pct.abs().max() * 0.25)
    axg.set_ylim(bt.gap_pct.min() - pad, bt.gap_pct.max() + pad)
    style(axg)
    fig.text(0.96, 0.285, fa("قرمز: دلار گران‌تر از مدل | سبز: ارزان‌تر از مدل"), ha="right", color=GREY, fontsize=8.5)
    footer(fig)
    return to_png(fig)


# ----------------------------------------------------------------- telegram
def _secret(name: str) -> str | None:
    return os.getenv(name) or os.getenv(f"TELEGRAM_{name}")


def send_album(pngs: list[bytes]) -> None:
    import requests

    tok, chat = _secret("BOT_TOKEN"), _secret("CHAT_ID")
    media = [{"type": "photo", "media": f"attach://p{i}"} for i in range(len(pngs))]
    files = {f"p{i}": (f"ppp_{i}.png", b) for i, b in enumerate(pngs)}
    r = requests.post(f"https://api.telegram.org/bot{tok}/sendMediaGroup",
                      data={"chat_id": chat, "media": json.dumps(media)}, files=files, timeout=90)
    r.raise_for_status()


def main() -> None:
    setup_font()
    demo = "--demo" in sys.argv
    usd, br = demo_data() if demo else (fetch_usd(), fetch_brent())
    brent = float(br[br.date > br.date.max() - timedelta(days=BRENT_WINDOW_DAYS)].brent.mean())
    spot = float(usd.toman.iloc[-1])
    avg1405, avg1404 = year_avg(usd, 1405), year_avg(usd, 1404)

    sc = model_scenarios(brent)
    inp = build_inputs(br, demo)
    bt = backtest(inp, usd)
    print(sc.to_string(index=False), f"\nBrent={brent:.1f} spot={spot:,.0f}\n", bt.round(1).to_string(index=False))

    pngs = [chart_scenarios(sc, brent, spot, avg1405, avg1404)]
    if len(bt) >= 2:
        pngs.append(chart_history(bt, usd, sc, avg1405))
    else:
        print("history chart skipped: fill m2/gdp_index/oil_bpd in history_inputs.csv", file=sys.stderr)

    if demo or not _secret("BOT_TOKEN"):
        for i, b in enumerate(pngs):
            open(f"ppp_out_{i}.png", "wb").write(b)
        print("saved", len(pngs), "png")
    else:
        send_album(pngs)


if __name__ == "__main__":
    main()
