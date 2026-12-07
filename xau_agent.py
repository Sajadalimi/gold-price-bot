"""
SA Invest - XAUUSD Risk Agent  (only the models that carry information)
  1) GARCH(1,1)        : conditional volatility, persistence, next-day vol
  2) Rolling 63d       : annualized volatility vs return
  3) Tail risk         : historical VaR/ES 95% + today's GARCH-based VaR
  4) Options view      : implied vol (GVZ) vs our 30-day GARCH forecast
(ARIMA dropped: no edge vs zero-return baseline.)
Output: one dashboard image + short caption -> Telegram.
Env: BOT_TOKEN, CHAT_ID | optional logo.png next to the script
Run: python xau_agent.py  |  python xau_agent.py --demo (no Telegram)
"""
import os, sys, warnings
import numpy as np, pandas as pd, requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.offsetbox import OffsetImage, AnnotationBbox
from scipy import stats
warnings.filterwarnings("ignore")

TICKER, YEARS, WIN, OUT = "GC=F", 10, 63, "xau_dashboard.png"
NAVY, GOLD, GREY, RED, GREEN = "#0B1F3A", "#C9A227", "#8A94A6", "#D64550", "#2E9E6B"
BG, PANEL, GRID = "#0F2542", "#13294B", "#25406B"


def load_prices(demo=False):
    if demo:
        rng = np.random.default_rng(7); n = 2600
        r = np.zeros(n); v = 1e-4
        for i in range(1, n):
            v = 2e-6 + 0.06 * r[i - 1] ** 2 + 0.93 * v
            r[i] = rng.standard_t(6) * np.sqrt(v) * 0.8
        idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
        return pd.Series(1800 * np.exp(np.cumsum(r)), index=idx)
    import yfinance as yf
    s = yf.download(TICKER, period=f"{YEARS}y", interval="1d", auto_adjust=True, progress=False)["Close"]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return s.dropna()


def model_garch(ret):
    from arch import arch_model
    res = arch_model(ret, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    p = res.params
    cv = res.conditional_volatility * np.sqrt(252)
    fv = res.forecast(horizon=21).variance.iloc[-1].values       # next 21 trading days
    nxt_d = float(np.sqrt(fv[0]))
    vol30 = float(np.sqrt(fv.mean()) * np.sqrt(252))
    z = res.std_resid.dropna()
    q = np.percentile(z, 5)
    nxt_a = nxt_d * np.sqrt(252)
    return dict(pers=float(p["alpha[1]"] + p["beta[1]"]), cv=cv, next_vol=nxt_a, vol30=vol30,
                var_garch=float(-nxt_d * q), es_garch=float(-nxt_d * z[z <= q].mean()),
                med_vol=float(cv.median()), pct=float((cv.iloc[-1] >= cv).mean() * 100),
                scale=float(np.clip(cv.median() / nxt_a, 0.4, 1.0)))


def load_gvz(demo, cv):
    """CBOE Gold Volatility Index = 30-day implied vol of GLD options (annualized %)."""
    if demo:
        rng = np.random.default_rng(3)
        return (cv.shift(1) * np.exp(rng.normal(0.08, 0.08, len(cv)))).dropna()
    try:
        import yfinance as yf
        g = yf.download("^GVZ", period=f"{YEARS}y", interval="1d", progress=False)["Close"]
        if isinstance(g, pd.DataFrame):
            g = g.iloc[:, 0]
        return g.dropna()
    except Exception:
        return None


def model_options(G, gvz):
    """IV/RV ratio. Implied vol normally trades above forecast (variance risk premium),
    so the bands are asymmetric: >1.20 rich, <0.90 cheap."""
    if gvz is None or len(gvz) < 100:
        return None
    iv = float(gvz.iloc[-1]); ratio = iv / G["vol30"]
    state = "sell" if ratio > 1.20 else "buy" if ratio < 0.90 else "fair"
    return dict(gvz=gvz, iv=iv, ratio=ratio, state=state, pct=float((iv >= gvz).mean() * 100))


def model_rolling(ret):
    vol = ret.rolling(WIN).std() * np.sqrt(252)
    rr = ret.rolling(WIN).sum() * (252 / WIN)
    q = (np.exp(ret.iloc[-WIN:].sum() / 100) - 1) * 100
    return dict(vol=vol, ret=rr, lv=float(vol.iloc[-1]), lr=float(rr.iloc[-1]), q=float(q))


def model_tail(ret):
    var = float(-np.percentile(ret, 5))
    return dict(var=var, es=float(-ret[ret <= -var].mean()), kurt=float(stats.kurtosis(ret)))


def style(ax, title):
    ax.set_facecolor(PANEL)
    ax.set_title(title, color="white", fontsize=12, fontweight="bold", loc="left", pad=10)
    ax.tick_params(colors=GREY, labelsize=9)
    for s in ax.spines.values(): s.set_color(GRID)
    ax.grid(color=GRID, alpha=.5, lw=.5)


def brand(fig):
    fig.text(0.035, 0.965, "SA Invest", color=GOLD, fontsize=22, fontweight="bold", va="top")
    fig.text(0.035, 0.925, "XAUUSD  |  Volatility & Risk Dashboard", color="white", fontsize=12, va="top")
    logo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logo.png")
    if os.path.exists(logo):
        fig.add_artist(AnnotationBbox(OffsetImage(plt.imread(logo), zoom=0.12), (0.955, 0.945),
                                      xycoords="figure fraction", frameon=False))
    else:
        fig.text(0.965, 0.955, "SA", color=NAVY, fontsize=15, fontweight="bold", ha="right", va="center",
                 bbox=dict(boxstyle="round,pad=0.45", fc=GOLD, ec="none"))
    fig.text(0.5, 0.012, f"SA Invest  |  Source: Yahoo Finance ({TICKER}), daily log returns",
             color=GREY, fontsize=9, ha="center")


def draw(ret, G, R, T, O):
    fig = plt.figure(figsize=(14, 10), facecolor=BG); brand(fig)
    gs = fig.add_gridspec(2, 2, left=.06, right=.97, top=.86, bottom=.07, hspace=.35, wspace=.18)

    ax = fig.add_subplot(gs[0, :]); style(ax, f"1 | GARCH(1,1) Conditional Volatility   -   Persistence {G['pers']:.4f}")
    ax.plot(G["cv"].index, G["cv"], color=GOLD, lw=1.2)
    ax.fill_between(G["cv"].index, G["cv"], color=GOLD, alpha=.15)
    ax.axhline(G["cv"].median(), color=GREY, ls=":", lw=1)
    if O:
        ax.plot(O["gvz"].index, O["gvz"], color="white", lw=1, alpha=.8, ls="--", label="GVZ (implied)")
        ax.plot([], [], color=GOLD, lw=1.2, label="GARCH (model)")
        ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor="white", fontsize=9, loc="upper right")
    ax.set_ylabel("Annualized vol (%)", color=GREY)
    iv_txt = f"   |   GVZ {O['iv']:.1f}% vs GARCH-30d {G['vol30']:.1f}%  (x{O['ratio']:.2f})" if O else ""
    ax.text(.01, .9, f"Next-day forecast {G['next_vol']:.1f}%   |   Now above {G['pct']:.0f}% of history{iv_txt}",
            transform=ax.transAxes, color="white", fontsize=10.5)

    ax = fig.add_subplot(gs[1, 0]); style(ax, f"2 | Risk vs Return  -  {WIN}d Rolling (annualized)")
    ax.plot(R["ret"].index, R["ret"], color=GREEN, lw=1.1, label="Return %")
    ax.plot(R["vol"].index, R["vol"], color=RED, lw=1.1, label="Volatility %")
    ax.axhline(0, color=GREY, lw=.8)
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor="white", fontsize=9, loc="lower left")
    ax.text(.98, .93, f"Vol {R['lv']:.1f}% | Ret {R['lr']:+.1f}% | Quarter {R['q']:+.1f}%",
            transform=ax.transAxes, ha="right", color="white", fontsize=9.5)

    ax = fig.add_subplot(gs[1, 1]); style(ax, "3 | Tail Risk  -  95% VaR & Expected Shortfall")
    lim = np.percentile(ret, [0.3, 99.7])
    ax.hist(ret, bins=80, range=tuple(lim), density=True, color="#3C5C94", alpha=.9, label="Empirical")
    xs = np.linspace(*lim, 300)
    ax.plot(xs, stats.norm.pdf(xs, ret.mean(), ret.std()), color=GOLD, lw=1.6, label="Normal")
    ax.axvline(-T["var"], color=RED, lw=1.8, ls="--", label=f"Hist. VaR  {T['var']:.2f}%")
    ax.axvline(-T["es"], color="#FF8A5B", lw=1.8, ls="--", label=f"Hist. ES  {T['es']:.2f}%")
    ax.axvline(-G["var_garch"], color="white", lw=1.4, ls=":", label=f"GARCH VaR today  {G['var_garch']:.2f}%")
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor="white", fontsize=9, loc="center left")
    ax.set_xlabel("Daily return (%)", color=GREY)
    ax.text(.98, .93, f"Excess kurtosis {T['kurt']:.2f} - Fat tails", transform=ax.transAxes,
            ha="right", color=GOLD, fontsize=10)
    fig.savefig(OUT, dpi=170, facecolor=BG); plt.close(fig)


def caption(G, R, T, O):
    p = G["pct"]
    level = "بالا" if p > 80 else "کمی بالا" if p > 60 else "پایین" if p < 30 else "متوسط"
    opt = ""
    if O:
        msg = {"sell": "آپشن گران است: فروش نوسان با ساختار ریسک‌محدود (مثل آیرون کاندور)",
               "buy": "آپشن ارزان است: خرید نوسان (استرادل یا استرنگل)",
               "fair": "آپشن منصفانه قیمت‌گذاری شده؛ معامله‌ی نوسانی ندارد"}[O["state"]]
        opt = (f"نوسان ضمنی (GVZ): {O['iv']:.0f}٪ در برابر پیش‌بینی ۳۰ روزه‌ی مدل {G['vol30']:.0f}٪ (نسبت {O['ratio']:.2f})\n"
               f"{msg}\n")
    return (
        f"سطح نوسان امروز: {level} ({G['next_vol']:.0f}٪ سالانه؛ میانه ۱۰ ساله {G['med_vol']:.0f}٪)\n"
        f"زیان روزانه: در ۹۵٪ روزها زیان از {G['var_garch']:.2f}٪ بیشتر نمی‌شود؛ "
        f"اگر بشود، میانگین زیان حدود {G['es_garch']:.2f}٪ است.\n"
        f"اندازه پوزیشن پیشنهادی: {G['scale'] * 100:.0f}٪ حالت عادی (هدف‌گذاری نوسان)\n"
        f"بازده ۳ ماهه: {R['q']:+.1f}٪\n"
        f"{opt}"
        f"#XAUUSD #SA_Invest"
    )


def send(path, cap):
    tok, chat = os.getenv("BOT_TOKEN"), os.getenv("CHAT_ID")
    if not tok or not chat:
        print("no Telegram creds; saved", path); return
    with open(path, "rb") as f:
        requests.post(f"https://api.telegram.org/bot{tok}/sendPhoto", data={"chat_id": chat, "caption": cap},
                      files={"photo": f}, timeout=60).raise_for_status()


def main():
    demo = "--demo" in sys.argv
    ret = np.log(load_prices(demo)).diff().dropna() * 100
    G, R, T = model_garch(ret), model_rolling(ret), model_tail(ret)
    O = model_options(G, load_gvz(demo, G["cv"]))
    draw(ret, G, R, T, O); cap = caption(G, R, T, O); print(cap)
    if not demo: send(OUT, cap)


if __name__ == "__main__":
    main()