"""SA Invest - Intraday Candle Quant: 2/4/8 hour probabilistic forecasts for Gold, WTI, Brent,
with a persistent prediction log and live scoring."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ASSETS = {"GOLD": ("GC=F", "انس طلا"), "WTI": ("CL=F", "نفت WTI"), "BRENT": ("BZ=F", "نفت برنت")}
EXTERNAL = {"DXY": "DX-Y.NYB", "SPX": "ES=F", "UST10": "ZN=F", "SILVER": "SI=F"}
HORIZONS = [2, 4, 8]                       # trading hours ahead
LOG = Path("data/predictions.csv")
OUT, LOGO = Path("out"), Path("assets/logo.png")
BG, PANEL, FG, MUTED = "#0b1220", "#111a2e", "#e6edf3", "#8b98b0"
GREEN, RED, AMBER, BLUE = "#2ee59d", "#ff5d73", "#ffb454", "#4cc9f0"


def fa(text):
    """matplotlib >= 3.11 shapes Persian itself; older versions need reshaping."""
    if tuple(int(x) for x in matplotlib.__version__.split(".")[:2]) >= (3, 11):
        return text
    import arabic_reshaper
    from bidi.algorithm import get_display
    return get_display(arabic_reshaper.reshape(text))


def hourly(ticker):
    import yfinance as yf
    d = yf.download(ticker, period="729d", interval="1h", progress=False, auto_adjust=False)
    if d.empty:
        raise RuntimeError(f"no data: {ticker}")
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = d.columns.get_level_values(0)
    d = d.dropna(subset=["Close"])
    d.index = d.index.tz_convert("UTC") if d.index.tz else d.index.tz_localize("UTC")
    return d[d.index + pd.Timedelta(hours=1) <= pd.Timestamp.now(tz="UTC")]   # closed bars only


def features(d, ext):
    r = np.log(d.Close).diff()
    sig = r.ewm(halflife=48).std()
    rng = (d.High - d.Low).replace(0, np.nan)
    f = pd.DataFrame(index=d.index)
    f["body"] = ((d.Close - d.Open) / rng).fillna(0)
    f["upper"] = ((d.High - d[["Open", "Close"]].max(axis=1)) / rng).fillna(0)
    f["lower"] = ((d[["Open", "Close"]].min(axis=1) - d.Low) / rng).fillna(0)
    clv = ((2 * d.Close - d.High - d.Low) / rng).fillna(0)
    vol = d.Volume.astype(float)
    f["delta24"] = (clv * vol).rolling(24).sum() / vol.rolling(24).sum()
    vwap = (d.Close * vol).rolling(24).sum() / vol.rolling(24).sum()
    f["vwap_gap"] = np.log(d.Close / vwap) / sig
    for n in (1, 3, 8, 24):
        f[f"mom{n}"] = np.log(d.Close).diff(n) / (sig * np.sqrt(n))
    usual = vol.groupby(d.index.hour).transform(lambda s: s.shift(1).rolling(20, min_periods=5).median())
    f["rvol"] = np.log1p(vol) - np.log1p(usual)
    f["regime"] = r.rolling(8).std() / r.rolling(120).std()
    f["hour_sin"] = np.sin(2 * np.pi * d.index.hour / 24)
    f["hour_cos"] = np.cos(2 * np.pi * d.index.hour / 24)
    for name, s in ext.items():           # one-bar lag avoids timestamp look-ahead
        x = np.log(s.reindex(s.index.union(d.index)).ffill().shift(1).reindex(d.index))
        f[name] = x.diff() / x.diff().rolling(120, min_periods=40).std()
    return f.replace([np.inf, -np.inf], np.nan).clip(-6, 6), sig


def ensemble(Xtr, ytr, Xte):
    lin = make_pipeline(StandardScaler(), PCA(0.9, svd_solver="full"), Ridge(alpha=50)).fit(Xtr, ytr)
    gbm = HistGradientBoostingRegressor(loss="absolute_error", max_depth=3, max_iter=120,
                                        learning_rate=0.02, min_samples_leaf=150, random_state=1).fit(Xtr, ytr)
    return (lin.predict(Xte) + gbm.predict(Xte)) / 2


def forecast(d, f, sig, h):
    y = (np.log(d.Close).shift(-h) - np.log(d.Close)) / (sig * np.sqrt(h))
    data = f.assign(y=y).dropna()
    X, t = data[f.columns].values, data.y.values
    n = len(t)
    if n < 3000:
        raise RuntimeError(f"only {n} samples")
    preds, start = [], int(n * 0.5)
    for s in range(start, n, 500):        # expanding walk-forward, purged by h
        preds.append(ensemble(X[:s - h], t[:s - h], X[s:s + 500]))
    p, yt = np.concatenate(preds), t[start:]
    cut = len(yt) // 2                    # calibrate on first half, judge on second
    test_y, test_p = yt[cut:], p[cut:]
    hit = np.mean(np.sign(test_p) == np.sign(test_y))
    skill = 1 - np.mean(np.abs(test_y - test_p)) / np.mean(np.abs(test_y))
    eff = len(test_y) / h                 # overlapping targets carry less information
    edge = skill > 0 and hit > 0.5 + 1.65 * 0.5 / np.sqrt(eff)
    now = f.iloc[[-1]]
    if now.isna().any(axis=None):
        raise RuntimeError("missing features on the last bar")
    mid = ensemble(X, t, now.values)[0] if edge else 0.0
    res = yt - p if edge else t
    z = mid + np.quantile(res, [0.1, 0.5, 0.9])
    price = d.Close.iloc[-1] * np.exp(z * sig.iloc[-1] * np.sqrt(h))
    direction = int(np.sign(price[1] - d.Close.iloc[-1])) if edge else 0
    return dict(q10=price[0], q50=price[1], q90=price[2], direction=direction, bt_hit=hit)


# ---------------- prediction log ----------------
COLS = ["asset", "base_time", "h", "base", "q10", "q50", "q90", "direction", "actual", "hit", "inside"]


def load_log():
    return pd.read_csv(LOG) if LOG.exists() else pd.DataFrame(columns=COLS)


def score(log, asset, d):
    for i, row in log[(log.asset == asset) & log.actual.isna()].iterrows():
        later = d.Close[d.index > pd.Timestamp(row.base_time)]
        if len(later) < row.h:
            continue
        actual = later.iloc[int(row.h) - 1]
        log.loc[i, "actual"] = actual
        log.loc[i, "inside"] = int(row.q10 <= actual <= row.q90)
        if row.direction != 0:
            log.loc[i, "hit"] = int(np.sign(actual - row.base) == row.direction)


def caption(log, asset, label):
    done = log[(log.asset == asset) & log.actual.notna()].sort_values("base_time")
    if done.empty:
        return f"{label} | دقت زنده: هنوز پیش‌بینی سررسیدشده‌ای نیست"
    lines = [f"{label} | دقت زنده"]
    for h in HORIZONS:
        g = done[done.h == h].tail(100)
        if g.empty:
            continue
        called = g.hit.dropna()
        acc = f"جهت {called.mean():.0%} از {len(called)}" if len(called) else "بدون سیگنال جهت"
        last = g.iloc[-1]
        ok = last.hit if pd.notna(last.hit) else last.inside
        kind = "جهت" if pd.notna(last.hit) else "دامنه"
        lines.append(f"{h}h: {acc} | داخل دامنه {g.inside.mean():.0%} | آخرین {kind} {'✅' if ok else '❌'}")
    return "\n".join(lines)


# ---------------- image ----------------
def brand(fig):
    if LOGO.exists():
        ax = fig.add_axes([0.90, 0.875, 0.08, 0.10])
        ax.imshow(plt.imread(str(LOGO)))
        ax.axis("off")
    else:
        fig.text(0.94, 0.925, "SA", ha="center", va="center", fontsize=20, fontweight="bold", color=BG,
                 bbox=dict(boxstyle="round,pad=0.4", fc=BLUE, ec="none"))
    fig.text(0.89, 0.925, "SA INVEST", ha="right", va="center", fontsize=17, fontweight="bold", color=FG)


def chart(key, label, d, res):
    fig = plt.figure(figsize=(14, 9), facecolor=BG)
    brand(fig)
    fig.text(0.04, 0.945, fa(f"پیش‌بینی ساعتی — {label}"), fontsize=21, fontweight="bold", color=FG)
    tehran = (d.index[-1] + pd.Timedelta(hours=1)).tz_convert("Asia/Tehran")
    fig.text(0.04, 0.905, fa(f"مبنا: {tehran:%m-%d %H:%M} تهران | قیمت {d.Close.iloc[-1]:,.2f}"),
             fontsize=12, color=MUTED)

    a = fig.add_axes([0.0, 0.30, 0.40, 0.56], projection="3d", facecolor=BG)
    last = d.tail(12)
    for i, r in enumerate(last.itertuples()):     # 3D candle: hour x volume x price
        color = GREEN if r.Close >= r.Open else RED
        a.bar3d(i, 0, min(r.Open, r.Close), 0.7, r.Volume, max(abs(r.Close - r.Open), 1e-3),
                color=color, alpha=0.85)
        a.plot([i + 0.35] * 2, [0, 0], [r.Low, r.High], color=color, lw=1.4)
    a.set_zlim(last.Low.min(), last.High.max())
    a.set_title(fa("۱۲ ساعت اخیر: زمان × حجم × قیمت"), color=FG, fontsize=11)
    a.tick_params(colors=MUTED, labelsize=8)
    for axis in (a.xaxis, a.yaxis, a.zaxis):
        axis.set_pane_color((0.067, 0.102, 0.18, 1))

    b = fig.add_axes([0.46, 0.34, 0.51, 0.51], facecolor=PANEL)
    hist = d.Close.tail(48).values
    x0 = len(hist) - 1
    b.plot(hist, color=FG, lw=1.8)
    xs = [x0] + [x0 + h for h in HORIZONS]
    q = np.array([[hist[-1]] * 3] + [[res[h][k] for k in ("q10", "q50", "q90")] for h in HORIZONS])
    b.fill_between(xs, q[:, 0], q[:, 2], color=BLUE, alpha=0.3)
    b.plot(xs, q[:, 1], "o--", color=AMBER)
    b.tick_params(colors=MUTED)
    b.grid(alpha=0.15)
    for s in b.spines.values():
        s.set_visible(False)

    heads = ["افق", "کف دامنه", "میانه", "سقف دامنه", "جهت", "دقت آزمون"]
    xpos = np.linspace(0.09, 0.91, 6)
    for x, t in zip(xpos, heads):
        fig.text(x, 0.24, fa(t), ha="center", color=MUTED, fontsize=12)
    for k, h in enumerate(HORIZONS):
        r, y = res[h], 0.18 - 0.055 * k
        name, color = {1: ("صعودی ▲", GREEN), -1: ("نزولی ▼", RED), 0: ("بدون مزیت", MUTED)}[r["direction"]]
        cells = [fa(f"{h} ساعت"), f"{r['q10']:,.2f}", f"{r['q50']:,.2f}", f"{r['q90']:,.2f}",
                 fa(name), f"{r['bt_hit']:.1%}"]
        for j, (x, t) in enumerate(zip(xpos, cells)):
            fig.text(x, y, t, ha="center", fontsize=13, color=color if j == 4 else FG)
    fig.text(0.97, 0.02, "Yahoo Finance futures (delayed) | 80% band | Not investment advice",
             ha="right", fontsize=8, color=MUTED)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{key}.png"
    fig.savefig(path, dpi=150, facecolor=BG)
    plt.close(fig)
    return path


def send(path, text):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip().strip("\"'").removeprefix("bot")
    chat = os.getenv("TELEGRAM_CHAT_ID", "").strip().strip("\"'")
    if not token or not chat:
        raise RuntimeError("Telegram secrets are empty: check names in repo Settings > Secrets")
    with open(path, "rb") as fh:
        r = requests.post(f"https://api.telegram.org/bot{token}/sendPhoto",
                          data={"chat_id": chat, "caption": text[:1024]}, files={"photo": fh}, timeout=90)
    if not r.ok:
        raise RuntimeError(f"telegram {r.status_code}: {r.text[:200]}")


def main():
    ext, failed = {}, []
    for name, ticker in EXTERNAL.items():
        ext[name] = hourly(ticker).Close
    log = load_log()
    for key, (ticker, label) in ASSETS.items():
        try:
            d = hourly(ticker)
            score(log, key, d)
            age = pd.Timestamp.now(tz="UTC") - (d.index[-1] + pd.Timedelta(hours=1))
            if age > pd.Timedelta(hours=2):
                print(f"{key}: market closed or stale data, no new forecast")
                continue
            f, sig = features(d, ext)
            res = {h: forecast(d, f, sig, h) for h in HORIZONS}
            base_time = d.index[-1].isoformat()
            if ((log.asset == key) & (log.base_time == base_time)).any():
                continue
            send(chart(key, label, d, res), caption(log, key, label))
            new = [dict(asset=key, base_time=base_time, h=h, base=d.Close.iloc[-1],
                        **{k: res[h][k] for k in ("q10", "q50", "q90", "direction")}) for h in HORIZONS]
            rows = pd.DataFrame(new, columns=COLS)
            log = rows if log.empty else pd.concat([log, rows], ignore_index=True)
        except Exception as e:
            print(f"{key} failed: {e}")
            failed.append(key)
    LOG.parent.mkdir(exist_ok=True)
    log.to_csv(LOG, index=False)
    if failed:
        raise SystemExit(f"failed: {failed}")


if __name__ == "__main__":
    main()
