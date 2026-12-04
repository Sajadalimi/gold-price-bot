"""Ayar gold fund: weekly candlestick + log-linear trend/sigma bands + deviation scenarios -> Telegram."""
import os, io
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager
import requests

SYMBOL = "عیار"
START = "2019-10-01"
BRAND = "SA Invest"
LOGO = "assets/sa_invest_logo.png"      # put the logo here (optional; text brand is always drawn)
HORIZON = 13                            # weeks ahead for scenarios
UP, DOWN = "#2a9d8f", "#d62828"

for f in ("Vazirmatn", "IRANSans", "Tahoma"):
    if any(f.lower() in x.name.lower() for x in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = f
        break

try:
    import arabic_reshaper
    from bidi.algorithm import get_display
    fa = lambda s: get_display(arabic_reshaper.reshape(s))
except Exception:
    fa = lambda s: s


# ---------- data ----------
COLS = {
    "date":  ["trading_date", "date", "jdate"],
    "open":  ["open_price", "first_price", "open"],
    "high":  ["high_price", "max_price", "high"],
    "low":   ["low_price", "min_price", "low"],
    "close": ["close_price", "last_price", "close"],
}


def fetch_ayar_daily() -> pd.DataFrame:
    """Daily OHLC of Ayar via oxtapus (TSETMC). Returns columns: date, open, high, low, close."""
    if os.getenv("AYAR_CSV"):                       # local testing only
        return pd.read_csv(os.environ["AYAR_CSV"], parse_dates=["date"])
    import oxtapus as ox
    # oxtapus >= 1.2 groups shortcuts by source (ox.tsetmc.daily_prices); 1.0/1.1 export ox.daily_prices
    fn = getattr(getattr(ox, "tsetmc", None), "daily_prices", None) or getattr(ox, "daily_prices", None)
    if fn is None:
        raise RuntimeError(f"oxtapus {getattr(ox, '__version__', '?')}: daily_prices not found; "
                           f"public names: {[n for n in dir(ox) if not n.startswith('_')]}")
    end = pd.Timestamp.today().strftime("%Y-%m-%d")
    last_err = None
    for _ in range(3):
        try:
            raw = fn(symbols=[SYMBOL], start=START, end=end, progress=False)
            break
        except TypeError:                           # signature differs (e.g. no progress / symbols kw)
            try:
                raw = fn([SYMBOL], start=START, end=end)
                break
            except Exception as e:
                last_err = e
        except Exception as e:                      # transient network errors
            last_err = e
    else:
        raise last_err
    pdf = pd.DataFrame(raw.to_dict(as_series=False))
    out = {}
    for k, cands in COLS.items():
        col = next((c for c in cands if c in pdf.columns), None)
        if col is None:
            raise KeyError(f"column for '{k}' not found; available: {list(pdf.columns)}")
        out[k] = pdf[col]
    df = pd.DataFrame(out)
    df["date"] = pd.to_datetime(df["date"])
    for c in ("open", "high", "low", "close"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.dropna().query("close > 0")


def weekly(df):
    d = df.set_index("date").sort_index().loc[START:]
    w = d.resample("W-FRI").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    return w


# ---------- model ----------
def fit(w):
    t = (w.index - w.index[0]).days.values / 365.25
    y = np.log(w["close"].values)
    b, a = np.polyfit(t, y, 1)
    resid = y - (a + b * t)
    sig = resid.std(ddof=1)
    return a, b, sig, t, pd.Series(resid / sig, index=w.index)


def trend_at(a, b, years):
    return np.exp(a + b * years)


# ---------- branding ----------
def brand(fig):
    fig.text(0.985, 0.975, BRAND, ha="right", va="top", fontsize=15, fontweight="bold", color="#0b2545")
    if os.path.exists(LOGO):
        ax = fig.add_axes([0.905, 0.93, 0.05, 0.06]); ax.imshow(plt.imread(LOGO)); ax.axis("off")


# ---------- chart 1 ----------
def make_chart(w, a, b, sig, t):
    last = w["close"].iloc[-1]
    fig, ax = plt.subplots(figsize=(16, 8.5), dpi=160)
    x = mdates.date2num(w.index.to_pydatetime())
    for xi, (o, h, l, c) in zip(x, w[["open", "high", "low", "close"]].values):
        col = UP if c >= o else DOWN
        ax.vlines(xi, l, h, color=col, lw=0.8)
        ax.bar(xi, abs(c - o) or c * 0.001, bottom=min(o, c), width=4.5, color=col)
    ext = pd.date_range(w.index[0], w.index[-1] + pd.Timedelta(weeks=10), freq="W-FRI")
    te = (ext - w.index[0]).days.values / 365.25
    xe = mdates.date2num(ext.to_pydatetime())
    ax.plot(xe, trend_at(a, b, te), "--", color="#b22222", lw=2, label="Log-Linear Trend")
    sty = {1: "#2e7d32", 2: "#e08e0b", 3: "#5c5cb5"}
    for k in (1, 2, 3):
        for s in (1, -1):
            ax.plot(xe, trend_at(a, b, te) * np.exp(s * k * sig), ":", color=sty[k], lw=1)
    ax.set_yscale("log"); ax.xaxis_date(); ax.grid(alpha=.25, ls="--", which="both")
    ax.set_ylabel("Price (Rials) - Log Scale"); ax.set_xlabel("Date")
    ax.set_title(f"Ayar Weekly Candlestick - Log-Linear Trend & Bands (From {START})", fontweight="bold")
    tr = trend_at(a, b, t[-1])
    lines = [f"Ayar Last: {last:,.0f}", "-" * 24]
    for k in (3, 2, 1):
        v = tr * np.exp(k * sig); lines.append(f"+{k}σ: {v:>10,.0f}  (×{v/tr:.2f})")
    lines.append(f"Trend: {tr:,.0f}")
    for k in (1, 2, 3):
        v = tr * np.exp(-k * sig); lines.append(f"-{k}σ: {v:>10,.0f}  (×{v/tr:.2f})")
    ax.text(0.012, 0.985, "\n".join(lines), transform=ax.transAxes, va="top", family="monospace", fontsize=9,
            bbox=dict(boxstyle="round", fc="white", ec="#888"))
    ax.legend(loc="upper right", bbox_to_anchor=(1, 0.93))
    brand(fig)
    return fig


# ---------- scenarios ----------
def scenarios(w, a, b, sig, t, z):
    z0 = z.iloc[-1]
    fwd = z.shift(-HORIZON)
    for width in (0.4, 0.6, 0.9):
        m = ((z - z0).abs() <= width) & fwd.notna()
        if m.sum() >= 20: break
    f = fwd[m]; n = int(m.sum())
    ret = (w["close"].shift(-HORIZON) / w["close"] - 1)[m]
    t_fut = t[-1] + HORIZON * 7 / 365.25
    tf = trend_at(a, b, t_fut)
    defs = [("بازگشت به روند (زیر 0σ)", f < 0, 0),
            ("تثبیت بین 0 تا +1σ", (f >= 0) & (f < 1), 0.5),
            ("ادامه روند بین +1σ تا +2σ", (f >= 1) & (f < 2), 1.5),
            ("شکست رو به بالا (بالای +2σ)", f >= 2, 2.2)]
    rows = []
    for name, mask, k in defs:
        p = mask.mean() * 100
        lvl = tf * np.exp(k * sig)
        mr = ret[mask].median() * 100 if mask.sum() >= 3 else np.nan
        rows.append((name, p, lvl, mr))
    return z0, n, rows, tf


def make_card(z0, n, rows, tf, last):
    fig, ax = plt.subplots(figsize=(10, 6.2), dpi=160); ax.axis("off")
    ax.text(0.5, 0.95, fa(f"صندوق عیار | سناریوهای انحراف از روند ({HORIZON} هفته آینده)"), ha="center",
            fontsize=15, fontweight="bold", transform=ax.transAxes)
    ax.text(0.5, 0.86, fa(f"قیمت: {last:,.0f}   |   z-score فعلی: {z0:+.2f}σ   |   روند: {tf:,.0f}   |   نمونه مشابه: {n} هفته"),
            ha="center", fontsize=10.5, color="#444", transform=ax.transAxes)
    cell = [[fa(r[0]), f"{r[1]:.0f}%", f"{r[2]:,.0f}", "-" if np.isnan(r[3]) else f"{r[3]:+.0f}%"] for r in rows]
    tb = ax.table(cellText=cell, colLabels=[fa("سناریو"), fa("احتمال تاریخی"), fa("سطح مرجع"), fa("میانه بازده")],
                  loc="center", cellLoc="center", bbox=[0.03, 0.12, 0.94, 0.65])
    tb.auto_set_font_size(False); tb.set_fontsize(11)
    for (r, c), cl in tb.get_celld().items():
        cl.set_edgecolor("#ddd")
        if r == 0: cl.set_facecolor("#0b2545"); cl.get_text().set_color("white")
    ax.text(0.5, 0.04, fa("مبنا: رفتار تاریخی هفته‌هایی با z-score مشابه؛ توصیه سرمایه‌گذاری نیست"),
            ha="center", fontsize=8.5, color="#777", transform=ax.transAxes)
    brand(fig)
    return fig


# ---------- telegram ----------
def send(fig, name):
    buf = io.BytesIO(); fig.savefig(buf, format="png", bbox_inches="tight"); buf.seek(0)
    r = requests.post(f"https://api.telegram.org/bot{os.environ['TELEGRAM_BOT_TOKEN']}/sendPhoto",
                      data={"chat_id": os.environ["TELEGRAM_CHAT_ID"]}, files={"photo": (name, buf)}, timeout=60)
    r.raise_for_status()


def main():
    w = weekly(fetch_ayar_daily())
    a, b, sig, t, z = fit(w)
    f1 = make_chart(w, a, b, sig, t)
    z0, n, rows, tf = scenarios(w, a, b, sig, t, z)
    f2 = make_card(z0, n, rows, tf, w["close"].iloc[-1])
    if os.getenv("TELEGRAM_BOT_TOKEN"):
        send(f1, "ayar_trend.png"); send(f2, "ayar_scenarios.png")
    else:
        f1.savefig("out_chart.png", bbox_inches="tight"); f2.savefig("out_card.png", bbox_inches="tight")


if __name__ == "__main__":
    main()
