#!/usr/bin/env python3
"""
SA Invest | Volatility Agent  (logic from E. Sinclair, "Volatility Trading", 2nd ed.)
Assets: Gold (XAU/oz, GC=F + GVZ), Brent (BZ=F + OVX), 18k gold = Ayar fund via oxtapus (realized vol only)

Book -> code mapping
  Ch.2  Yang-Zhang estimator (OHLC, drift-robust)          -> yang_zhang()
  Ch.4  EWMA / mean-reverting forecast + volatility cone   -> forecast_vol(), cone()
  Ch.5/11 Variance premium (implied - realized)            -> premium_stats()
  Ch.8  Conservative (fractional-Kelly) vol-target sizing               -> position_size()
  Ch.10/14 Rule-based, pre-defined plan (no discretion)    -> regime()
Env: BOT_TOKEN, CHAT_ID. Optional: logo at assets/logo.png
Usage: python vol_agent.py [--demo] [--no-send]
"""
import os, sys, argparse, warnings, traceback
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
warnings.filterwarnings("ignore")

BRAND = "SA Invest"
LOGO = os.path.join(os.path.dirname(__file__), "assets", "logo.png")
OUT = os.environ.get("OUT_DIR", "out")
TD = 252                    # trading days / year
WINDOWS = [10, 20, 40, 60, 120]
HORIZON = 21                # forecast horizon (days)
TARGET_VOL = 0.12           # portfolio vol target per asset (annual)
MAX_LEV = 1.5

ASSETS = {
    "XAU": dict(name="Gold (XAU/oz)", px="GC=F", iv="^GVZ", unit="USD/oz"),
    "BRENT": dict(name="Brent Crude", px="BZ=F", iv="^OVX", unit="USD/bbl"),
    "GOLD18": dict(name="Gold 18k (Ayar Fund)", oxtapus="عیار", csv="data/gold18_daily.csv", unit="IRR/unit", td=250),
}

# ------------------------------------------------------------------ data
def load_yf(px, iv):
    import yfinance as yf
    d = yf.download(px, period="5y", auto_adjust=False, progress=False)
    d.columns = [c[0] if isinstance(c, tuple) else c for c in d.columns]
    d = d[["Open", "High", "Low", "Close"]].dropna()
    if iv:
        v = yf.download(iv, period="5y", progress=False)
        v.columns = [c[0] if isinstance(c, tuple) else c for c in v.columns]
        d["IV"] = (v["Close"] / 100.0).reindex(d.index).ffill()     # align dates, no trailing NaN
        if d["IV"].notna().sum() < 300: d = d.drop(columns="IV")
    return d.dropna(subset=["Close"])

def load_oxtapus(symbol, start="2023-01-01"):
    """Daily OHLC of the Ayar gold fund (18k gold proxy) from TSETMC via oxtapus (github.com/yghaderi/oxtapus)."""
    from oxtapus import tsetmc
    f = pd.DataFrame(tsetmc.daily_prices([symbol], start).to_dict(as_series=False))   # no pyarrow needed
    f = f[(f["close_price"] > 0) & (f["open_price"] > 0)]
    f = f.rename(columns={"open_price": "Open", "high_price": "High", "low_price": "Low", "close_price": "Close"})
    f.index = pd.to_datetime(f["trading_date"])
    f = f[["Open", "High", "Low", "Close"]].astype(float).sort_index()
    f["High"] = f[["Open", "High", "Close"]].max(axis=1); f["Low"] = f[["Open", "Low", "Close"]].min(axis=1)
    return f[~f.index.duplicated(keep="last")]

def load_csv(path):
    d = pd.read_csv(path, parse_dates=["date"], index_col="date").sort_index()
    d.columns = [c.capitalize() for c in d.columns]
    return d[["Open", "High", "Low", "Close"]].dropna()

def demo_data(seed, iv=True, s0=2000.0):
    rng = np.random.default_rng(seed); n = 1000
    v = np.empty(n); v[0] = 0.16
    for i in range(1, n):                      # mean-reverting log-vol
        v[i] = np.exp(np.log(v[i-1]) + 0.04*(np.log(0.16)-np.log(v[i-1])) + 0.08*rng.standard_normal())
    r = v/np.sqrt(TD)*rng.standard_normal(n) + 0.0002
    c = s0*np.exp(np.cumsum(r)); o = np.r_[s0, c[:-1]]*np.exp(0.002*rng.standard_normal(n))
    h = np.maximum(o, c)*(1+np.abs(0.004*rng.standard_normal(n))); l = np.minimum(o, c)*(1-np.abs(0.004*rng.standard_normal(n)))
    d = pd.DataFrame(dict(Open=o, High=h, Low=l, Close=c), index=pd.bdate_range(end=pd.Timestamp.today(), periods=n))
    if iv:
        rv = pd.Series(r, index=d.index).rolling(21).std()*np.sqrt(TD)
        d["IV"] = (rv.shift(-21).fillna(rv)*1.12 + 0.01*rng.standard_normal(n)).clip(0.05)
    return d

# ------------------------------------------------------------------ Ch.2 estimator
def yang_zhang(d, n=20, td=TD):
    o, h, l, c = (np.log(d[x]) for x in ("Open", "High", "Low", "Close"))
    co = o - c.shift(1); oc = c - o
    rs = (h-c)*(h-o) + (l-c)*(l-o)
    k = 0.34/(1.34 + (n+1)/(n-1))
    s2 = co.rolling(n).var() + k*oc.rolling(n).var() + (1-k)*rs.rolling(n).mean()
    return np.sqrt(s2.clip(lower=0)*td)

# ------------------------------------------------------------------ Ch.4 forecast + cone
def forecast_vol(d, td=TD, lam=0.94, h=HORIZON):
    """EWMA of close-to-close variance with mean reversion to the 1y long-run level
    (GARCH(1,1)-style term structure: v_h = v_lr + (v_now - v_lr) * persistence^h)."""
    r = np.log(d["Close"]).diff().dropna()
    ew = (r**2).ewm(alpha=1-lam).mean()
    v_now = float(ew.iloc[-1])
    v_lr = float((r.iloc[-td:]**2).mean())
    pers = 0.98
    avg = np.mean([v_lr + (v_now - v_lr)*pers**k for k in range(1, h+1)])
    return float(np.sqrt(avg*td)), float(np.sqrt(v_now*td)), float(np.sqrt(v_lr*td))

def cone(d, td=TD, lookback=2*TD):
    rows = []
    for n in WINDOWS:
        s = yang_zhang(d, n, td).dropna().iloc[-lookback:]
        rows.append(dict(n=n, mn=s.min(), q25=s.quantile(.25), med=s.median(), q75=s.quantile(.75),
                         mx=s.max(), cur=s.iloc[-1], pct=(s < s.iloc[-1]).mean()*100))
    return pd.DataFrame(rows)

# ------------------------------------------------------------------ Ch.5/11 variance premium
def premium_stats(d, td=TD):
    if "IV" not in d or d["IV"].dropna().empty: return None
    d = d.assign(IV=d["IV"].ffill())
    rv_fwd = yang_zhang(d, HORIZON, td).shift(-HORIZON)           # realized over the NEXT 21d
    prem = (d["IV"] - rv_fwd).dropna()
    ivp = (d["IV"].iloc[-2*TD:] < d["IV"].iloc[-1]).mean()*100
    return dict(iv=float(d["IV"].iloc[-1]), ivp=float(ivp), hist=prem, avg=float(prem.mean()),
                win=float((prem > 0).mean()*100))

# ------------------------------------------------------------------ Ch.8 sizing
def position_size(vol_fc, regime_scale):
    # Ch.8: size so risk is constant and conservative (fractional-Kelly spirit); regime scale cuts size when vol is rich/high
    return float(np.clip(TARGET_VOL/vol_fc*regime_scale, 0, MAX_LEV))

# ------------------------------------------------------------------ rules (Ch.4 + Ch.14: plan before the trade)
def regime(vol_fc, rv_pct, prem):
    if prem:
        edge = prem["iv"] - vol_fc
        if prem["ivp"] >= 75 and edge > 0.02:
            return "VOL RICH", "SELL-VOL bias: short straddle/strangle (delta-hedged), small size, defined risk", 0.7, "#e4572e"
        if prem["ivp"] <= 25 and edge < 0.0:
            return "VOL CHEAP", "BUY-VOL bias: long straddle/gamma; expect range expansion", 1.0, "#2ec4b6"
        return "NEUTRAL", "No vol edge: do not trade vol; size spot risk by vol target", 1.0, "#9aa5b1"
    if rv_pct >= 80:  return "HIGH-VOL REGIME", "Cut size, widen stops; vol mean-reverts, avoid adding", 0.6, "#e4572e"
    if rv_pct <= 20:  return "LOW-VOL REGIME", "Compression: expect expansion, keep size modest, prefer breakout setups", 0.9, "#2ec4b6"
    return "NORMAL", "Vol-targeted sizing, no regime edge", 1.0, "#9aa5b1"

# ------------------------------------------------------------------ chart
BG, FG, GR = "#0b1220", "#e6edf3", "#1f2a3d"
def style(ax):
    ax.set_facecolor(BG); ax.grid(color=GR, lw=.6)
    for s in ax.spines.values(): s.set_color(GR)
    ax.tick_params(colors=FG, labelsize=8)
    ax.title.set_color(FG)

def brand(fig):
    fig.text(0.975, 0.965, BRAND, color=FG, fontsize=15, fontweight="bold", ha="right", va="top")
    if os.path.exists(LOGO):
        from matplotlib.image import imread
        ax = fig.add_axes([0.02, 0.925, 0.07, 0.06]); ax.imshow(imread(LOGO)); ax.axis("off")
    else:
        fig.text(0.02, 0.965, "SA", color="#0b1220", fontsize=13, fontweight="bold", ha="left", va="top",
                 bbox=dict(boxstyle="round,pad=.35", fc="#d4af37", ec="none"))

def fa(t):
    """Persian text: matplotlib >= 3.11 lays out RTL/joining itself; older versions need reshaper + bidi."""
    try:
        if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 11): return t
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(t))
    except Exception:
        return t

REG_FA = {"VOL RICH": "نوسان گران", "VOL CHEAP": "نوسان ارزان", "NEUTRAL": "خنثی (بدون لبه)",
          "HIGH-VOL REGIME": "رژیم نوسان بالا", "LOW-VOL REGIME": "رژیم نوسان پایین", "NORMAL": "عادی"}

def outlook(d, px, vfc, rv_pct, tag, size, sd5, unit):
    """3 short lines: status / suggested position / likely direction. Direction = trend context + 68% 5d range, NOT a forecast."""
    c = d["Close"]; ma50 = c.rolling(50).mean().iloc[-1]; r20 = c.iloc[-1]/c.iloc[-21]-1
    if px > ma50 and r20 > 0: tr = "صعودی"
    elif px < ma50 and r20 < 0: tr = "نزولی"
    else: tr = "خنثی / رنج"
    lo, hi = px - sd5, px + sd5
    st = f"وضعیت: {REG_FA.get(tag, tag)} | نوسان پیش‌بینی ۲۱ روزه {vfc*100:.0f}٪ | RV20 در صدک {rv_pct:.0f}"
    ps = f"پوزیشن: حجم {size:.2f} برابر هدف‌نوسان | حد ضرر ۲σ ({2*sd5:,.0f} {unit})"
    dr = f"جهت: روند {tr} (قیمت نسبت به MA50، ۲۰ روز {r20*100:+.1f}٪) | بازه ۵ روزه ۶۸٪: {lo:,.0f} تا {hi:,.0f}"
    return [st, ps, dr]

def render(key, a, d, td):
    vy = yang_zhang(d, 20, td); vfc, vnow, vlr = forecast_vol(d, td); cn = cone(d, td)
    prem = premium_stats(d, td); rv_pct = cn.loc[cn.n == 20, "pct"].iloc[0]
    tag, plan, scale, col = regime(vfc, rv_pct, prem)
    size = position_size(vfc, scale)
    px = float(d["Close"].iloc[-1]); sd1 = px*vfc*np.sqrt(1/td); sd5 = px*vfc*np.sqrt(5/td); sd21 = px*vfc*np.sqrt(21/td)

    fig = plt.figure(figsize=(10, 13.6), facecolor=BG)
    gs = GridSpec(5, 2, figure=fig, height_ratios=[.55, 2.2, 2, 2, .62], hspace=.42, wspace=.22, left=.07, right=.97, top=.91, bottom=.04)
    brand(fig)
    fig.text(0.5, 0.965, f"{a['name']}  |  Volatility Dashboard", color=FG, fontsize=15, ha="center", va="top")
    fig.text(0.5, 0.935, f"{d.index[-1]:%Y-%m-%d}   Last {px:,.2f} {a['unit']}", color="#9aa5b1", fontsize=9, ha="center", va="top")

    # header cards
    ax = fig.add_subplot(gs[0, :]); ax.axis("off")
    cards = [("REGIME", tag, col), ("FORECAST VOL 21d", f"{vfc*100:.1f}%", FG), ("RV 20d (YZ)", f"{vy.iloc[-1]*100:.1f}%  (p{rv_pct:.0f})", FG)]
    cards.append(("IMPLIED (p-rank)", f"{prem['iv']*100:.1f}%  (p{prem['ivp']:.0f})", FG) if prem else ("IMPLIED", "n/a", "#9aa5b1"))
    cards.append(("SIZE (x vol-target)", f"{size:.2f}x", "#d4af37"))
    for i, (t, v, c) in enumerate(cards):
        x = i/len(cards)+.01
        ax.text(x, .85, t, color="#9aa5b1", fontsize=7.5, transform=ax.transAxes, va="top")
        ax.text(x, .45, v, color=c, fontsize=11.5, fontweight="bold", transform=ax.transAxes, va="top")

    # price + forward bands
    ax = fig.add_subplot(gs[1, :]); style(ax)
    p = d["Close"].iloc[-160:]; ax.plot(p.index, p.values, color="#d4af37", lw=1.6)
    fx = pd.bdate_range(p.index[-1], periods=22)[1:]; k = np.arange(1, 22)
    for m, al in ((1, .28), (2, .13)):
        ax.fill_between(fx, px*np.exp(-m*vfc*np.sqrt(k/td)), px*np.exp(m*vfc*np.sqrt(k/td)), color=col, alpha=al, lw=0)
    ax.set_title(f"Price & forecast 1σ/2σ cone (21d)   1d ±{sd1:,.1f} | 5d ±{sd5:,.1f} | 21d ±{sd21:,.1f}", fontsize=9.5, loc="left", color=FG)

    # vol cone
    ax = fig.add_subplot(gs[2, 0]); style(ax); x = np.arange(len(cn))
    ax.fill_between(x, cn.mn*100, cn.mx*100, color="#1f2a3d", label="min-max")
    ax.fill_between(x, cn.q25*100, cn.q75*100, color="#33476b", label="25-75%")
    ax.plot(x, cn.med*100, color="#9aa5b1", ls="--", lw=1)
    ax.plot(x, cn.cur*100, color="#d4af37", marker="o", lw=2, label="current")
    ax.set_xticks(x); ax.set_xticklabels([f"{n}d" for n in cn.n]); ax.set_title("Volatility cone (2y, Yang-Zhang, %)", fontsize=9.5, loc="left", color=FG)
    ax.legend(facecolor=BG, edgecolor=GR, labelcolor=FG, fontsize=7)

    # RV history vs implied
    ax = fig.add_subplot(gs[2, 1]); style(ax); h = vy.iloc[-TD:]
    ax.plot(h.index, h*100, color="#d4af37", lw=1.4, label="RV 20d")
    if prem: ax.plot(d["IV"].iloc[-TD:].index, d["IV"].iloc[-TD:]*100, color="#2ec4b6", lw=1.2, label="Implied")
    ax.axhline(vlr*100, color="#9aa5b1", ls=":", lw=1, label="1y mean RV")
    ax.set_title("Realized vs implied (%)", fontsize=9.5, loc="left", color=FG); ax.legend(facecolor=BG, edgecolor=GR, labelcolor=FG, fontsize=7)

    # premium / plan
    ax = fig.add_subplot(gs[3, 0]); style(ax)
    if prem:
        hs = prem["hist"].iloc[-TD:]*100
        ax.bar(hs.index, hs.values, color=np.where(hs.values > 0, "#2ec4b6", "#e4572e"), width=1.5)
        ax.set_title(f"Variance premium IV - fwd RV (avg {prem['avg']*100:+.1f} pts, positive {prem['win']:.0f}%)", fontsize=9.5, loc="left", color=FG)
    else:
        ax.hist(vy.dropna().iloc[-2*TD:]*100, bins=30, color="#33476b"); ax.axvline(vy.iloc[-1]*100, color="#d4af37", lw=2)
        ax.set_title("Distribution of RV 20d (2y) vs current", fontsize=9.5, loc="left", color=FG)
    ax = fig.add_subplot(gs[3, 1]); ax.axis("off"); ax.set_facecolor(BG)
    lines = [("TRADE PLAN", "#9aa5b1", 8), (plan, col, 10), ("", FG, 6),
             (f"Risk per 1σ day: {sd1/px*100:.2f}% of price", FG, 9),
             (f"Stop distance (2σ, 5d): {2*sd5:,.1f} {a['unit']}", FG, 9),
             (f"Suggested size: {size:.2f}x of {TARGET_VOL*100:.0f}% vol-target", FG, 9)]
    y = .95
    import textwrap
    for t, c, s in lines:
        for w in (textwrap.wrap(t, 38) or [""]):
            ax.text(0, y, w, color=c, fontsize=s, transform=ax.transAxes, va="top"); y -= .09
    ax = fig.add_subplot(gs[4, :]); ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, fc="#111b2e", ec="#d4af37", lw=.8))
    for i, ln in enumerate(outlook(d, px, vfc, rv_pct, tag, size, sd5, a["unit"])):
        ax.text(.985, .80 - i*.30, fa(ln), color=FG, fontsize=10, ha="right", va="center", transform=ax.transAxes)
    fig.text(0.5, 0.012, f"{BRAND}  |  Method: Sinclair, Volatility Trading  |  Not investment advice", color="#5b6b82", fontsize=7, ha="center")
    os.makedirs(OUT, exist_ok=True); path = os.path.join(OUT, f"{key}_{d.index[-1]:%Y%m%d}.png")
    fig.savefig(path, dpi=170, facecolor=BG); plt.close(fig); return path, dict(tag=tag, vfc=vfc, size=size)

# ------------------------------------------------------------------ telegram (image only, no caption)
def send(path, tries=4):
    import requests, time
    tok, chat = os.environ["BOT_TOKEN"], os.environ["CHAT_ID"]
    for k in range(tries):
        try:
            with open(path, "rb") as f:
                r = requests.post(f"https://api.telegram.org/bot{tok}/sendPhoto", data={"chat_id": chat}, files={"photo": f}, timeout=90)
            r.raise_for_status(); return
        except Exception as e:                      # transient resets happen on shared runners
            if k == tries-1: raise
            print(f"[retry] telegram send {k+1}/{tries}: {e}", file=sys.stderr); time.sleep(5*(k+1))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--demo", action="store_true"); ap.add_argument("--no-send", action="store_true")
    ap.add_argument("--only", nargs="*"); args = ap.parse_args(); failed = []
    for i, (key, a) in enumerate(ASSETS.items()):
        if args.only and key not in args.only: continue
        try:
            if args.demo: d = demo_data(i+1, iv="iv" in a)
            elif "oxtapus" in a:
                try: d = load_oxtapus(a["oxtapus"])
                except Exception as e:
                    print(f"[warn] {key}: oxtapus failed ({e}); trying CSV", file=sys.stderr)
                    if not os.path.exists(a["csv"]): raise RuntimeError(f"oxtapus failed and {a['csv']} missing") from e
                    d = load_csv(a["csv"])
            else: d = load_yf(a["px"], a.get("iv"))
            if len(d) < 300: failed.append(key); print(f"[error] {key}: not enough data ({len(d)} rows)", file=sys.stderr); continue
            path, info = render(key, a, d, a.get("td", TD)); print(key, info, path)
            if not args.no_send and not args.demo: send(path)
        except Exception as e:
            failed.append(key); print(f"[error] {key}: {e}", file=sys.stderr); traceback.print_exc()
    if failed: sys.exit(f"FAILED assets: {failed}")

if __name__ == "__main__":
    main()
