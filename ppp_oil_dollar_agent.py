#!/usr/bin/env python3
"""
SA Invest | PPP-Oil Dollar Scenario Agent
-----------------------------------------
Majlis Research Center monetary/PPP model corrected for oil exports (eq. 16/17):

    E_t = E_0 * [ (M_t/Y_t) / (M_0/Y_0) ]^0.95 * (XO_0 / XO_t)^0.65

E  : free-market USD price (toman)         M : liquidity (M2)
Y  : real GDP index                        XO: oil export value = Brent x barrels/day
Base year (0) = 1403. The 1404 point of the supplied table is reproduced as a check.

Data
  - USD history (annual averages, spot)   : oxtapus -> TGJU  (github.com/yghaderi/oxtapus)
  - Brent                                 : FRED DCOILBRENTEU (fallback: Yahoo BZ=F)
  - M2 growth 1405/1404 (60%), GDP growth : assumptions below (override with env vars)

Output: ONE image sent to Telegram (no caption). Env: BOT_TOKEN, CHAT_ID (TELEGRAM_ prefix also accepted).
Run `python ppp_oil_dollar_agent.py --demo` to test offline with synthetic data.
"""
from __future__ import annotations

import io
import os
import sys
from datetime import date, timedelta

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

try:
    import arabic_reshaper
    from bidi.algorithm import get_display

    def fa(s: str) -> str:
        return get_display(arabic_reshaper.reshape(s))
except Exception:  # Persian shaping libs missing -> English labels
    def fa(s: str) -> str:
        return s

# ----------------------------------------------------------------- parameters
ALPHA, BETA = 0.95, 0.65                      # |coefficients| from the paper
BASE = dict(usd=75_000, m2=102_000_000, gdp=1.00, brent=70, bpd=1_700_000)   # 1403
Y1404 = dict(usd=158_132.0664, m2=142_800_000, gdp=1.02, brent=50, bpd=1_200_000)

M2_GROWTH_1405 = float(os.getenv("M2_GROWTH_1405", 0.60))     # user estimate ~60%
GDP_GROWTH_1405 = float(os.getenv("GDP_GROWTH_1405", -0.076))  # IMF 2026 projection (assumption)
SCENARIOS_BPD = [300_000, 600_000, 900_000, 1_200_000, 1_700_000]
BRENT_WINDOW_DAYS = int(os.getenv("BRENT_WINDOW_DAYS", 30))   # Brent = mean of last N days

YEAR_RANGES = {  # Gregorian bounds of Jalali years
    1403: (date(2024, 3, 20), date(2025, 3, 20)),
    1404: (date(2025, 3, 21), date(2026, 3, 20)),
    1405: (date(2026, 3, 21), date(2027, 3, 20)),
}

NAVY, GOLD, GREY = "#0B1F3A", "#C9A227", "#6B7280"


# ----------------------------------------------------------------- model
def ppp_oil(e0, m_t, y_t, m0, y0, xo_t, xo0):
    return e0 * ((m_t / y_t) / (m0 / y0)) ** ALPHA * (xo0 / xo_t) ** BETA


def xo(brent, bpd):
    return brent * bpd


def model_scenarios(brent: float) -> pd.DataFrame:
    m_t = Y1404["m2"] * (1 + M2_GROWTH_1405)
    y_t = Y1404["gdp"] * (1 + GDP_GROWTH_1405)
    xo0 = xo(BASE["brent"], BASE["bpd"])
    rows = []
    for bpd in SCENARIOS_BPD:
        e = ppp_oil(BASE["usd"], m_t, y_t, BASE["m2"], BASE["gdp"], xo(brent, bpd), xo0)
        rows.append({"bpd": bpd, "usd": e})
    return pd.DataFrame(rows)


def sanity_check_1404() -> float:
    e = ppp_oil(BASE["usd"], Y1404["m2"], Y1404["gdp"], BASE["m2"], BASE["gdp"],
                xo(Y1404["brent"], Y1404["bpd"]), xo(BASE["brent"], BASE["bpd"]))
    return e  # table says 158,132 -> small rounding difference expected


# ----------------------------------------------------------------- data
def fetch_usd() -> pd.DataFrame:
    """Daily free-market USD (toman) from oxtapus/TGJU. Returns columns: date, toman."""
    import oxtapus as ox

    pl_df = ox.tgju.daily_prices("دلار", start="1403/01/01")
    d = pl_df.select("trading_date", "close_price").to_dict(as_series=False)  # no pyarrow needed
    out = pd.DataFrame({"date": pd.to_datetime(d["trading_date"]),
                        "toman": pd.Series(d["close_price"], dtype="float64") / 10})  # IRR -> toman
    return out.dropna().sort_values("date").reset_index(drop=True)


def fetch_brent() -> pd.DataFrame:
    """Daily Brent (USD/bbl). FRED first, Yahoo fallback."""
    try:
        s = pd.read_csv("https://fred.stlouisfed.org/graph/fredgraph.csv?id=DCOILBRENTEU",
                        na_values=["."])
        s.columns = ["date", "brent"]
        s["date"] = pd.to_datetime(s["date"])
        s = s.dropna()
        if len(s):
            return s
    except Exception as exc:
        print("FRED failed:", exc, file=sys.stderr)
    import yfinance as yf

    h = yf.download("BZ=F", period="2y", progress=False, auto_adjust=True)["Close"].squeeze()
    return pd.DataFrame({"date": h.index, "brent": h.values}).dropna()


def demo_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.date_range("2024-03-20", date.today())
    rng = np.random.default_rng(1)
    usd = pd.DataFrame({"date": d, "toman": np.linspace(60_000, 125_000, len(d)) * (1 + rng.normal(0, .004, len(d)))})
    br = pd.DataFrame({"date": d, "brent": 70 + np.cumsum(rng.normal(0, .5, len(d))) * .3})
    return usd, br


def year_avg(usd: pd.DataFrame, y: int) -> float | None:
    a, b = YEAR_RANGES[y]
    sl = usd[(usd.date >= pd.Timestamp(a)) & (usd.date <= pd.Timestamp(b))]
    return float(sl.toman.mean()) if len(sl) else None


# ----------------------------------------------------------------- chart
def money(v, _=None):
    return f"{v:,.0f}"


def draw_brand(fig):
    logo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "sa_invest_logo.png")
    if os.path.exists(logo):
        ax = fig.add_axes([0.035, 0.895, 0.11, 0.085])
        ax.imshow(plt.imread(logo))
        ax.axis("off")
        fig.text(0.155, 0.935, "SA Invest", color=NAVY, fontsize=17, fontweight="bold", va="center")
    else:  # wordmark fallback
        fig.text(0.04, 0.935, "SA", color=GOLD, fontsize=21, fontweight="bold", va="center")
        fig.text(0.088, 0.935, "Invest", color=NAVY, fontsize=21, fontweight="bold", va="center")


def make_chart(sc: pd.DataFrame, brent: float, spot: float, avg1405: float | None,
               avg1404: float | None) -> bytes:
    fig = plt.figure(figsize=(10, 6.4), dpi=170, facecolor="white")
    draw_brand(fig)
    fig.text(0.96, 0.945, fa("سناریوهای میانگین نرخ دلار ۱۴۰۵ بر اساس فروش نفت"), ha="right",
             color=NAVY, fontsize=14, fontweight="bold")
    fig.text(0.96, 0.905, fa(f"مدل PPP اصلاح‌شده با نفت | برنت {brent:,.1f} دلار | رشد نقدینگی {M2_GROWTH_1405*100:.0f} درصد"),
             ha="right", color=GREY, fontsize=9.5)

    ax = fig.add_axes([0.09, 0.14, 0.87, 0.68])
    labels = [f"{b/1e6:.1f}M" if b >= 1e6 else f"{b/1e3:.0f}K" for b in sc.bpd]
    x = np.arange(len(sc))
    bars = ax.bar(x, sc.usd, color=NAVY, width=0.58, zorder=3)
    bars[-1].set_color(GOLD)
    for xi, v in zip(x, sc.usd):
        ax.text(xi, v * 1.012, money(v), ha="center", va="bottom", fontsize=10.5,
                fontweight="bold", color=NAVY)
    ax.set_xticks(x, labels, fontsize=10)
    ax.set_xlabel(fa("صادرات نفت (بشکه در روز)"), color=GREY, fontsize=10)
    ax.set_ylabel(fa("نرخ دلار (تومان)"), color=GREY, fontsize=10)

    top = float(sc.usd.max())
    for val, txt, col, ls in [(spot, "نرخ فعلی", "#B42318", "--"),
                              (avg1405, "میانگین ۱۴۰۵ تاکنون", GREY, ":"),
                              (avg1404, "میانگین ۱۴۰۴", "#9CA3AF", "-.")]:
        if val:
            ax.axhline(val, color=col, ls=ls, lw=1.4, zorder=2, label=fa(f"{txt}: ") + f"{val:,.0f}")
    ax.set_ylim(0, top * 1.12)
    ax.legend(loc="upper right", frameon=False, fontsize=9.5)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(money))
    ax.grid(axis="y", color="#E5E7EB", zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    fig.text(0.96, 0.03, f"E = E0 · (M/Y ÷ M0/Y0)^{ALPHA} · (XO0/XO)^{BETA}   |   base 1403   |   "
             f"{date.today():%Y-%m-%d}", ha="right", color=GREY, fontsize=7.5)
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    return buf.getvalue()


# ----------------------------------------------------------------- telegram
def _secret(name: str) -> str | None:
    return os.getenv(name) or os.getenv(f"TELEGRAM_{name}")


def send_photo(png: bytes) -> None:
    import requests

    tok, chat = _secret("BOT_TOKEN"), _secret("CHAT_ID")
    r = requests.post(f"https://api.telegram.org/bot{tok}/sendPhoto",
                      data={"chat_id": chat}, files={"photo": ("ppp_oil_dollar.png", png)}, timeout=60)
    r.raise_for_status()


def main() -> None:
    demo = "--demo" in sys.argv
    usd, br = demo_data() if demo else (fetch_usd(), fetch_brent())
    cutoff = br.date.max() - timedelta(days=BRENT_WINDOW_DAYS)
    brent = float(br[br.date > cutoff].brent.mean())
    spot = float(usd.toman.iloc[-1])
    avg1405, avg1404 = year_avg(usd, 1405), year_avg(usd, 1404)

    print(f"check 1404 model={sanity_check_1404():,.0f} (table 158,132)")
    sc = model_scenarios(brent)
    print(sc.to_string(index=False), f"\nBrent={brent:.1f} spot={spot:,.0f} avg1405={avg1405}")

    png = make_chart(sc, brent, spot, avg1405, avg1404)
    if demo or not _secret("BOT_TOKEN"):
        with open("ppp_oil_dollar.png", "wb") as f:
            f.write(png)
        print("saved ppp_oil_dollar.png")
    else:
        send_photo(png)


if __name__ == "__main__":
    main()
