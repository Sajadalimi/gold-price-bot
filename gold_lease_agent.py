"""SA Invest | Gold 1M implied lease rate -> weekly Telegram chart.
Lease rate = SOFR(1M) - gold 1M forward financing rate, where the forward rate
is implied by COMEX gold futures vs spot, interpolated to a constant 30 days.
"""
import os, datetime as dt
import numpy as np, pandas as pd, requests, yfinance as yf
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.dates import MonthLocator, DateFormatter

MONTHS_BACK = 24
TENOR_DAYS = 30
SMOOTH = 5                      # میانگین متحرک کوتاه برای کاهش نویز سینک زمانی spot/futures
LOGO = "assets/sa_invest_logo.png"
BRAND = "SA Invest"
GOLD, BG, GRID = "#F5A93B", "#000000", "#4a4a4a"
CODES = "FGHJKMNQUVXZ"

def hist(t, start):
    s = yf.Ticker(t).history(start=start, auto_adjust=False)["Close"]
    s.index = pd.to_datetime(s.index).tz_localize(None).normalize()
    return s[~s.index.duplicated()].dropna()

def sofr(start):
    url = "https://fred.stlouisfed.org/graph/fredgraph.csv?id=SOFR"
    d = pd.read_csv(url, na_values=".")
    d.iloc[:, 0] = pd.to_datetime(d.iloc[:, 0])
    s = d.set_index(d.columns[0])["SOFR"].dropna() / 100
    return s[s.index >= start]

def expiry(y, m):
    last = pd.Timestamp(y, m, 1) + pd.offsets.MonthEnd(0)
    last = last if last.weekday() < 5 else last - pd.offsets.BDay(1)
    return last - pd.offsets.BDay(2)          # سومین روز کاری آخر ماه

def build():
    today = pd.Timestamp(dt.date.today())
    start = today - pd.DateOffset(months=MONTHS_BACK + 2)
    spot = hist("XAUUSD=X", start)
    rf = sofr(start).reindex(spot.index).ffill()
    fut = {}
    for y in range(start.year, today.year + 1):
        for m in range(1, 13):
            e = expiry(y, m)
            if e < start or e > today + pd.Timedelta(days=120): continue
            try:
                s = hist(f"GC{CODES[m-1]}{str(y)[2:]}.CMX", start - pd.Timedelta(days=200))
                if len(s) > 20: fut[e] = s
            except Exception:
                pass
    out = {}
    for d in spot.index:
        pts = []
        for e, s in fut.items():
            T = (e - d).days
            if T >= 7 and d in s.index:
                pts.append((T, (s[d] / spot[d] - 1) * 365 / T))
        lo = [p for p in pts if p[0] <= TENOR_DAYS]; hi = [p for p in pts if p[0] >= TENOR_DAYS]
        if not lo or not hi or pd.isna(rf.get(d)): continue
        a, b = max(lo), min(hi)
        r = a[1] if a[0] == b[0] else a[1] + (b[1] - a[1]) * (TENOR_DAYS - a[0]) / (b[0] - a[0])
        out[d] = (rf[d] - r) * 100
    s = pd.Series(out).sort_index().rolling(SMOOTH, min_periods=1).mean()
    return s[s.index >= today - pd.DateOffset(months=MONTHS_BACK)]

def chart(s, path="gold_lease.png"):
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(7.4, 5.8), facecolor=BG)
    ax = fig.add_axes([0.05, 0.22, 0.86, 0.50], facecolor=BG)
    ax.plot(s.index, s.values, color=GOLD, lw=1.6)
    ax.scatter([s.index[-1]], [s.values[-1]], color=GOLD, s=18, zorder=5)
    ax.annotate(f"{s.values[-1]:.2f}%", (s.index[-1], s.values[-1]), xytext=(-6, 9),
                textcoords="offset points", color="white", fontsize=9, fontweight="bold", ha="right")
    ax.yaxis.tick_right(); ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}%"))
    ax.grid(axis="y", color=GRID, lw=0.8); ax.set_axisbelow(True)
    ax.xaxis.set_major_locator(MonthLocator(bymonth=(1, 4, 7, 10)))
    ax.xaxis.set_major_formatter(DateFormatter("%b\n%Y"))
    ax.axhline(0, color="#888", lw=0.8)
    for sp in ("top", "left", "right"): ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#888")
    ax.tick_params(colors="white", labelsize=9, length=0)
    fig.text(0.05, 0.93, "Gold Borrowing Costs (1-Month Lease Rate)", color="white",
             fontsize=16, fontweight="bold", va="top")
    fig.text(0.05, 0.855, f"■ 1-month gold lease rate   |   Latest: {s.index[-1]:%d %b %Y}",
             color=GOLD, fontsize=10, va="top")
    fig.text(0.05, 0.115, "Note: Implied annualized 1-month lease rate = SOFR 1-month rate net of gold 1-month\n"
             "forward rate (implied by COMEX futures vs spot, interpolated to 30 days; 5-day smoothed)",
             color="#cfcfcf", fontsize=7.5, va="top")
    fig.text(0.05, 0.06, "Source: CME COMEX, NY Fed SOFR (FRED), SA Invest calculations", color="#cfcfcf", fontsize=7.5)
    if os.path.exists(LOGO):
        lax = fig.add_axes([0.70, 0.02, 0.26, 0.08]); lax.axis("off")
        lax.imshow(plt.imread(LOGO)); 
    else:
        fig.text(0.95, 0.04, BRAND, color="white", fontsize=14, fontweight="bold", ha="right")
    fig.savefig(path, dpi=200, facecolor=BG); plt.close(fig)
    return path

def send(path):
    tok, chat = os.environ["TELEGRAM_BOT_TOKEN"], os.environ["TELEGRAM_CHAT_ID"]
    with open(path, "rb") as f:
        r = requests.post(f"https://api.telegram.org/bot{tok}/sendPhoto",
                          data={"chat_id": chat}, files={"photo": f}, timeout=60)
    r.raise_for_status()

if __name__ == "__main__":
    series = build()
    send(chart(series))
