"""SA Invest - Quant Depth agent: XAU (GC=F) and Brent (BZ=F).
Run: python quant_depth_agent.py          (--demo = synthetic data, no send)"""
import io, os, sys, warnings
import numpy as np, pandas as pd, requests
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from arch import arch_model
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
warnings.filterwarnings("ignore")

DEMO = "--demo" in sys.argv
ASSETS = {"XAU": ("GC=F", "انس طلا", False), "BRENT": ("BZ=F", "نفت برنت", True)}
FACTORS = {"DXY": "DX-Y.NYB", "US10Y": "^TNX", "S&P500": "^GSPC", "VIX": "^VIX"}
QS, H1, H3, N = [5, 25, 50, 75, 95], 21, 63, 20000
fa = lambda s: s   # matplotlib >= 3.11 shapes Persian itself

def load():
    tk = [v[0] for v in ASSETS.values()] + list(FACTORS.values())
    if DEMO:
        r = np.random.default_rng(1)
        idx = pd.bdate_range(end=pd.Timestamp.today(), periods=2000)
        x = 100 * np.exp(np.cumsum(r.standard_t(5, (2000, len(tk))) * .008, axis=0))
        return pd.DataFrame(x, idx, tk)
    import yfinance as yf
    d = yf.download(tk, period="8y", auto_adjust=True, progress=False)["Close"]
    return d.dropna(how="all")

def simulate(price, mean_revert, h, n=N, seed=7):
    """GARCH(1,1)-t variance + bootstrap of standardized residuals (keeps fat tails/jumps)."""
    lp = np.log(price)
    r = 100 * lp.diff().dropna().tail(1250)
    f = arch_model(r, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    p = f.params
    w, a, b = p["omega"], p["alpha[1]"], p["beta[1]"]
    z = (f.resid / f.conditional_volatility).dropna().values
    z = z - z.mean()
    var = np.full(n, w + a * f.resid.iloc[-1]**2 + b * f.conditional_volatility.iloc[-1]**2)
    x = np.full(n, lp.iloc[-1]); paths = np.empty((h, n))
    kappa, theta = 0.0, 0.0
    if mean_revert:                      # OU pull to 2-year mean log price
        y = lp.tail(504); theta = y.mean()
        phi = np.polyfit(y[:-1], y[1:], 1)[0]
        kappa = np.clip(1 - phi, 0, .02)
    rng = np.random.default_rng(seed)
    for t in range(h):
        e = rng.choice(z, n) * np.sqrt(var)
        x = x + kappa * (theta - x) + e / 100    # zero drift unless mean reverting
        var = w + a * e**2 + b * var
        paths[t] = x
    return np.exp(paths)

def pinball(y, q):
    return np.mean([max(p/100*(y-v), (p/100-1)*(y-v)) for p, v in zip(QS, q)])

def backtest(price, mr):
    """Walk-forward, non-overlapping 1-month forecasts vs naive random walk."""
    m, rw, hit = [], [], []
    for i in range(len(price) - H1 - 1, 750, -H1)[:48]:
        past = price.iloc[:i+1]; y = np.log(price.iloc[i+H1])
        q = np.percentile(np.log(simulate(past, mr, H1, 3000)[-1]), QS)
        s = np.log(past).diff().tail(250).std() * np.sqrt(H1)
        q0 = np.log(past.iloc[-1]) + s * np.array([-1.645, -.674, 0, .674, 1.645])
        m.append(pinball(y, q)); rw.append(pinball(y, q0)); hit.append(q[0] <= y <= q[-1])
    if not m: return None
    return 1 - np.mean(m)/np.mean(rw), np.mean(hit), len(m)

def regime(price):
    r = (100*np.log(price).diff().dropna()).tail(1250)
    res = MarkovRegression(r.values, k_regimes=2, switching_variance=True).fit(disp=False)
    par = dict(zip(res.model.param_names, res.params))
    hi = int(par["sigma2[1]"] > par["sigma2[0]"])
    return float(np.asarray(res.filtered_marginal_probabilities)[-1, hi])

def betas(data, tk):
    """Same-day sensitivities (explanatory only, not a forecast)."""
    d = data[[tk] + list(FACTORS.values())].ffill().dropna().tail(250)
    x = np.log(d).diff().dropna()
    X = x[list(FACTORS.values())]; X = (X - X.mean()) / X.std()
    A = np.column_stack([np.ones(len(X)), X])
    y = x[tk].values
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    return c[1:]*100, 1 - np.var(y - A @ c)/np.var(y)

def chart(data, key):
    tk, name, mr = ASSETS[key]
    price = data[tk].dropna()
    paths = simulate(price, mr, H3); last = price.iloc[-1]
    q = np.percentile(paths, QS, axis=1)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": "#e8e6df",
        "axes.labelcolor": "#e8e6df", "xtick.color": "#9aa4b2", "ytick.color": "#9aa4b2",
        "axes.edgecolor": "#2a3446", "axes.facecolor": "#111a2b", "figure.facecolor": "#0b1220"})
    fig = plt.figure(figsize=(9, 12), dpi=150)
    g = fig.add_gridspec(3, 2, height_ratios=[3, 1.5, 1.3], hspace=.35, wspace=.3, top=.89, bottom=.05)
    if os.path.exists("logo.png"):
        ax = fig.add_axes([.04, .915, .08, .065]); ax.imshow(plt.imread("logo.png")); ax.axis("off")
    fig.text(.14, .945, "SA Invest", fontsize=22, weight="bold", color="#d4af37")
    fig.text(.96, .945, fa(f"مدل عمق کوانت | {name}"), fontsize=17, ha="right")
    fig.text(.96, .917, f"{price.index[-1]:%Y-%m-%d}   {last:,.1f}" + ("   DEMO DATA" if DEMO else ""),
             ha="right", color="#9aa4b2")
    ax = fig.add_subplot(g[0, :]); hist = price.tail(252)
    fut = pd.bdate_range(hist.index[-1], periods=H3+1)[1:]
    ax.plot(hist.index, hist, color="#e8e6df", lw=1.3)
    ax.fill_between(fut, q[0], q[4], color="#d4af37", alpha=.18, label="90%")
    ax.fill_between(fut, q[1], q[3], color="#d4af37", alpha=.4, label="50%")
    ax.plot(fut, q[2], color="#d4af37", ls="--")
    ax.legend(loc="upper left", frameon=False); ax.set_title(fa("محدوده احتمالی سه ماه آینده"))
    ax.tick_params(axis="x", rotation=30)
    def table(pos, title, rows):
        a = fig.add_subplot(pos); a.axis("off"); a.set_title(fa(title), color="#d4af37")
        for i, (l, v) in enumerate(rows):
            yy = .88 - i*.18
            a.text(.98, yy, fa(l), ha="right", transform=a.transAxes)
            a.text(.02, yy, v, transform=a.transAxes, weight="bold")
    rows = []
    for h, lab in ((H1, "۱ ماه"), (H3, "۳ ماه")):
        lo, _, md, _, hi = q[:, h-1]
        rows += [(f"کف و سقف {lab}", f"{lo:,.0f} – {hi:,.0f}"), (f"میانه {lab}", f"{md:,.0f}")]
    table(g[1, 0], "محدوده قیمت", rows)
    # touch probability (daily closes) within 3 months
    rows = [(f"لمس {m:+d}٪", f"{np.mean(paths.max(0) >= last*(1+m/100)) if m>0 else np.mean(paths.min(0) <= last*(1+m/100)):.0%}")
            for m in (10, 5, -5, -10)]
    table(g[1, 1], "احتمال در سه ماه", rows)
    ret = paths[H1-1]/last - 1; var = np.percentile(ret, 5); es = ret[ret <= var].mean()
    bt = backtest(price, mr)
    rows = [("احتمال رژیم پرتنش", f"{regime(price):.0%}"), ("VaR 95% یک‌ماهه", f"{var:.1%}"), ("ES 95% یک‌ماهه", f"{es:.1%}")]
    if bt:
        rows += [("برتری بر گام تصادفی", f"{bt[0]:+.1%}"), ("پوشش واقعی بازه ۹۰٪", f"{bt[1]:.0%} (n={bt[2]})")]
    table(g[2, 0], "ریسک و اعتبار", rows)
    c, r2 = betas(data, tk)
    a = fig.add_subplot(g[2, 1])
    a.barh(list(FACTORS), c, color=["#3fb68b" if v > 0 else "#e0605a" for v in c])
    a.set_title(fa("حساسیت هم‌زمان به عوامل") + f"  R²={r2:.0%}", color="#d4af37", fontsize=11)
    a.set_xlabel("% / 1σ")
    buf = io.BytesIO(); fig.savefig(buf, format="png"); plt.close(fig)
    return buf.getvalue()

if __name__ == "__main__":
    data = load()
    for key in ASSETS:
        img = chart(data, key)
        if DEMO:
            open(f"demo_{key}.png", "wb").write(img); continue
        res = requests.post(f"https://api.telegram.org/bot{os.environ['BOT_TOKEN']}/sendPhoto",
            data={"chat_id": os.environ["CHAT_ID"]}, files={"photo": (f"{key}.png", img)}, timeout=60)
        if not res.ok: sys.exit(f"Telegram error {res.status_code}: {res.text}")
