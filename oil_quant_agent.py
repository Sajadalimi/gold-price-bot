"""
SAINVEST_ | Oil Quant Agent (Virtual Barrels framework)
=======================================================
Daily systematic crude-oil analysis built from the three pillars + blending
+ reaction function discussed in "Virtual Barrels" (Ilia Bouchouev):

  1. MOMENTUM   - vol-normalised time-series momentum (1/3/6/12 month look-backs)
  2. CARRY      - futures-curve slope (backwardation/contango) and
                  "momentum on carry" (is the slope steepening or flattening?)
  3. VALUE      - outright (log-price & oil/gold z-score vs 5y) and relative
                  value (Brent-WTI spread, 3-2-1 crack spread) - info + overlay
  4. BLENDING   - NON-linear, conditional rules (no naive summation, so one
                  event is not double counted by momentum and carry)
  5. REACTION   - volatility targeting, dead-band, high-vol haircut -> position
  6. BACKTEST   - the same engine run on 10+ years of WTI (momentum+value;
                  carry has no free history, so it is excluded from backtest)

Data: 100% yfinance (no API key). Delivery: Telegram (HTML).
ENV: BOT_TOKEN, CHAT_ID
"""

import os
import sys
import math
import warnings
import datetime as dt

import numpy as np
import pandas as pd
import requests
import yfinance as yf

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")

TZ_TEHRAN = dt.timezone(dt.timedelta(hours=3, minutes=30))

HISTORY_PERIOD = "12y"
TARGET_VOL = 0.15          # annualised portfolio vol target
MAX_LEVERAGE = 1.5         # cap on |position| as multiple of notional
DEADBAND = 0.15            # |signal| below this -> flat
HIGH_VOL_PCT = 0.90        # vol percentile above which exposure is haircut
HIGH_VOL_HAIRCUT = 0.75
COST_BPS = 3.0             # round-trip cost per unit turnover (backtest)
MOM_LOOKBACKS = (21, 63, 126, 252)

TICKERS = {
    "wti": "CL=F",
    "brent": "BZ=F",
    "gold": "GC=F",
    "gasoline": "RB=F",
    "heating": "HO=F",
    "ovx": "^OVX",
    "dxy": "DX-Y.NYB",
}
MONTH_CODES = "FGHJKMNQUVXZ"
MONTH_FA = ["ژانویه", "فوریه", "مارس", "آوریل", "مه", "ژوئن",
            "ژوئیه", "اوت", "سپتامبر", "اکتبر", "نوامبر", "دسامبر"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def _close_series(df):
    if df is None or len(df) == 0:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    if "Close" not in df.columns:
        return None
    s = df["Close"].dropna()
    if s.empty:
        return None
    idx = pd.DatetimeIndex(s.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    s.index = idx.normalize()
    return s[~s.index.duplicated(keep="last")]


def dl(ticker, period=HISTORY_PERIOD):
    try:
        df = yf.download(ticker, period=period, interval="1d",
                         auto_adjust=True, progress=False)
        return _close_series(df)
    except Exception as e:
        print(f"[WARN] download failed for {ticker}: {e}")
        return None


def load_market():
    series = {}
    for name, tk in TICKERS.items():
        s = dl(tk)
        if s is not None:
            series[name] = s
            print(f"  {name}: {tk} ({len(s)} rows)")
        else:
            print(f"  {name}: {tk} MISSING")
    if "wti" not in series:
        raise RuntimeError("WTI data (CL=F) unavailable")
    df = pd.DataFrame(series).sort_index().ffill(limit=5)
    df = df.loc[df["wti"].notna()]
    # April-2020 negative price breaks logs -> treat sub-$5 prints as missing
    df["wti"] = df["wti"].where(df["wti"] > 5).ffill()
    return df


def fetch_curve(last_date, n=7):
    """Walk forward through monthly NYMEX contracts; the first contract that
    still trades (fresh last bar) is M1. Returns list of dicts + price series."""
    contracts = []
    y, m = last_date.year, last_date.month
    for i in range(0, n + 4):
        mm = m + i
        yy = y + (mm - 1) // 12
        mm = (mm - 1) % 12 + 1
        sym = f"CL{MONTH_CODES[mm - 1]}{str(yy)[-2:]}.NYM"
        s = dl(sym, period="2y")
        if s is None:
            continue
        if (last_date - s.index[-1]).days > 4:      # expired contract
            continue
        contracts.append({"sym": sym, "year": yy, "month": mm, "px": s,
                          "last": float(s.iloc[-1])})
        if len(contracts) == n:
            break
    return contracts


# ---------------------------------------------------------------------------
# Pillar 1 - Momentum
# ---------------------------------------------------------------------------
def realized_vol(px):
    r = np.log(px).diff()
    v20 = r.ewm(span=20, min_periods=15).std() * math.sqrt(252)
    v60 = r.ewm(span=60, min_periods=40).std() * math.sqrt(252)
    return np.maximum(v20, v60), v20, v60       # conservative: take the larger


def momentum_series(px):
    """Average of tanh(vol-normalised return t-stat) across look-backs."""
    r = np.log(px).diff()
    vol_d = r.ewm(span=60, min_periods=40).std()
    parts = []
    for h in MOM_LOOKBACKS:
        ret = np.log(px / px.shift(h))
        t = ret / (vol_d * math.sqrt(h))
        parts.append(np.tanh(t / 2.0))
    return pd.concat(parts, axis=1).mean(axis=1)


# ---------------------------------------------------------------------------
# Pillar 3 - Value
# ---------------------------------------------------------------------------
def _z(series, win=1260, minp=500):
    mu = series.rolling(win, min_periods=minp).mean()
    sd = series.rolling(win, min_periods=minp).std()
    return (series - mu) / sd


def value_series(df):
    lp = np.log(df["wti"])
    z_price = _z(lp)
    comps = [-np.tanh(z_price / 2.0)]
    z_gold = None
    if "gold" in df.columns and df["gold"].notna().sum() > 800:
        ratio = np.log(df["wti"] / df["gold"])
        z_gold = _z(ratio)
        comps.append(-np.tanh(z_gold / 2.0))
    sig = pd.concat(comps, axis=1).mean(axis=1)
    return sig, z_price, z_gold


# ---------------------------------------------------------------------------
# Pillar 4 - Conditional blending (NOT a linear sum)
# ---------------------------------------------------------------------------
def _nan(x):
    return x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x)


def blend(mom, carry, cmom, value):
    """Return (signal in [-1,1], list of fired rules)."""
    notes = []
    v = 0.0 if _nan(value) else float(value)
    mom = 0.0 if _nan(mom) else float(mom)

    if _nan(carry):
        block = mom
    else:
        carry = float(carry)
        if mom * carry > 0:
            # same story told twice (e.g. supply shock) -> average, don't add
            block = 0.5 * (mom + carry)
            notes.append("مومنتوم و کری هم‌جهت‌اند؛ برای جلوگیری از شمارش دوباره‌ی یک رویداد، میانگین‌گیری شد (نه جمع)")
        else:
            block = 0.25 * (mom + carry)
            notes.append("تضاد مومنتوم و کری؛ اطمینان سیگنال نصف شد")
        if not _nan(cmom) and cmom * np.sign(block) > 0:
            block += 0.2 * float(cmom)
            notes.append("مومنتوم روی کری (تندتر شدن شیب منحنی) سیگنال را تقویت کرد")

    if abs(v) > 0.6 and v * np.sign(block) < 0 and block != 0:
        block = 0.5 * block + 0.3 * v
        notes.append("ارزش در حالت افراطی و خلاف روند است؛ سیگنال مومنتوم/کری نصف شد (ریسک بازگشت به میانگین)")
    else:
        block += 0.15 * v

    return float(np.clip(block, -1, 1)), notes


# ---------------------------------------------------------------------------
# Pillar 5 - Reaction function (vol targeting)
# ---------------------------------------------------------------------------
def vol_percentile(vol):
    return vol.rolling(756, min_periods=252).apply(
        lambda x: (x <= x[-1]).mean(), raw=True)


def reaction(sig, vol, vol_pct):
    """sig, vol, vol_pct may be scalars or Series. Returns position (x notional)."""
    sig = np.asarray(sig, dtype=float)
    vol = np.asarray(vol, dtype=float)
    vp = np.asarray(vol_pct, dtype=float)
    pos = sig * TARGET_VOL / vol
    pos = np.where(np.abs(sig) < DEADBAND, 0.0, pos)
    pos = np.where(vp >= HIGH_VOL_PCT, pos * HIGH_VOL_HAIRCUT, pos)
    pos = np.clip(pos, -MAX_LEVERAGE, MAX_LEVERAGE)
    return np.nan_to_num(pos)


# ---------------------------------------------------------------------------
# Backtest (momentum + value + reaction; carry has no free history)
# ---------------------------------------------------------------------------
def perf(r):
    r = r.dropna()
    if len(r) < 50:
        return None
    eq = (1 + r).cumprod()
    cagr = eq.iloc[-1] ** (252 / len(r)) - 1
    vol = r.std() * math.sqrt(252)
    sharpe = r.mean() / r.std() * math.sqrt(252) if r.std() > 0 else float("nan")
    mdd = (eq / eq.cummax() - 1).min()
    return {"cagr": cagr, "vol": vol, "sharpe": sharpe, "mdd": mdd,
            "total": eq.iloc[-1] - 1}


def run_backtest(df):
    px = df["wti"]
    ret = px.pct_change()
    mom = momentum_series(px)
    val, _, _ = value_series(df)
    vol, _, _ = realized_vol(px)
    vp = vol_percentile(vol)

    sig = pd.Series([blend(m, np.nan, np.nan, v)[0] for m, v in zip(mom.values, val.values)],
                    index=px.index)
    pos = pd.Series(reaction(sig.values, vol.values, vp.fillna(0).values), index=px.index)
    cost = COST_BPS / 1e4 * pos.diff().abs().fillna(0)
    strat = pos.shift(1) * ret - cost
    valid = mom.notna() & vol.notna()
    strat = strat[valid]
    bh = ret[valid]

    last252 = strat.tail(252)
    flips = int((np.sign(pos.tail(252)).diff().abs() > 0).sum())
    return {
        "strategy": perf(strat),
        "buyhold": perf(bh),
        "last12m": perf(last252),
        "flips_12m": flips,
        "start": strat.index[0].date() if len(strat) else None,
        "end": strat.index[-1].date() if len(strat) else None,
    }


# ---------------------------------------------------------------------------
# Today's state
# ---------------------------------------------------------------------------
def rsi(px, n=14):
    d = px.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def curve_state(contracts):
    if len(contracts) < 2:
        return None
    c = contracts
    f1, f2 = c[0]["last"], c[1]["last"]
    slope_1m = f1 / f2 - 1                        # >0 backwardation
    slope_ann = slope_1m * 12
    k = min(6, len(c))
    slope_long_ann = (c[0]["last"] / c[k - 1]["last"] - 1) * (12 / (k - 1))

    # slope history using fixed M1/M2 contracts -> momentum-on-carry
    hist = pd.concat([c[0]["px"], c[1]["px"]], axis=1, join="inner").dropna()
    cmom = None
    delta = None
    if len(hist) > 25:
        sh = hist.iloc[:, 0] / hist.iloc[:, 1] - 1
        delta = float(sh.iloc[-1] - sh.iloc[-21])
        cmom = float(np.clip(delta / 0.015, -1, 1))
    carry_sig = float(np.clip(slope_ann / 0.15, -1, 1))
    return {"slope_1m": slope_1m, "slope_ann": slope_ann,
            "slope_long_ann": slope_long_ann, "carry_sig": carry_sig,
            "cmom": cmom, "delta20": delta, "k": k}


def compute_today(df, contracts):
    px = df["wti"]
    mom_s = momentum_series(px)
    val_s, z_price, z_gold = value_series(df)
    vol, v20, v60 = realized_vol(px)
    vp = vol_percentile(vol)

    mom = float(mom_s.iloc[-1])
    value = float(val_s.iloc[-1]) if not pd.isna(val_s.iloc[-1]) else 0.0
    cs = curve_state(contracts) if contracts else None
    carry = cs["carry_sig"] if cs else float("nan")
    cmom = cs["cmom"] if cs and cs["cmom"] is not None else float("nan")

    signal, notes = blend(mom, carry, cmom, value)
    vol_now = float(vol.iloc[-1])
    vp_now = float(vp.iloc[-1]) if not pd.isna(vp.iloc[-1]) else 0.5
    position = float(reaction(signal, vol_now, vp_now))

    # momentum detail
    r = np.log(px)
    mom_detail = {f"{h}": float(px.iloc[-1] / px.iloc[-1 - h] - 1) for h in MOM_LOOKBACKS
                  if len(px) > h + 1}
    sign_flips_63 = int((np.sign(mom_s.tail(63)).diff().abs() > 0).sum())

    out = {
        "price": float(px.iloc[-1]),
        "date": px.index[-1].date(),
        "mom": mom, "mom_detail": mom_detail, "mom_flips_63": sign_flips_63,
        "value": value,
        "z_price": float(z_price.iloc[-1]) if not pd.isna(z_price.iloc[-1]) else None,
        "z_gold": float(z_gold.iloc[-1]) if z_gold is not None and not pd.isna(z_gold.iloc[-1]) else None,
        "carry": cs, "signal": signal, "notes": notes,
        "vol": vol_now, "v20": float(v20.iloc[-1]), "v60": float(v60.iloc[-1]),
        "vol_pct": vp_now, "position": position,
        "raw_position": float(signal * TARGET_VOL / vol_now),
        "rsi": float(rsi(px).iloc[-1]),
        "ma50": float(px.rolling(50).mean().iloc[-1]),
        "ma200": float(px.rolling(200).mean().iloc[-1]),
        "hi52": float(px.tail(252).max()), "lo52": float(px.tail(252).min()),
    }
    for k, n in (("d1", 1), ("w1", 5), ("m1", 21), ("m3", 63)):
        out[k] = float(px.iloc[-1] / px.iloc[-1 - n] - 1)

    # relative value & macro
    if "brent" in df.columns:
        sp = (df["brent"] - df["wti"]).dropna()
        if len(sp) > 300:
            out["bw"] = float(sp.iloc[-1])
            sp5 = sp.tail(1260)
            out["bw_z"] = float((sp.iloc[-1] - sp5.mean()) / sp5.std())
            out["brent"] = float(df["brent"].iloc[-1])
    if {"gasoline", "heating"} <= set(df.columns):
        crack = ((2 * df["gasoline"] * 42 + df["heating"] * 42 - 3 * df["wti"]) / 3).dropna()
        if len(crack) > 300:
            c3 = crack.tail(756)
            out["crack"] = float(crack.iloc[-1])
            out["crack_z"] = float((crack.iloc[-1] - c3.mean()) / c3.std())
    if "ovx" in df.columns and df["ovx"].notna().sum() > 100:
        out["ovx"] = float(df["ovx"].dropna().iloc[-1])
        out["ovx_pct"] = float((df["ovx"].dropna().tail(756) <= out["ovx"]).mean())
    if "dxy" in df.columns and df["dxy"].notna().sum() > 30:
        out["dxy"] = float(df["dxy"].dropna().iloc[-1])
        out["dxy_m1"] = float(df["dxy"].dropna().iloc[-1] / df["dxy"].dropna().iloc[-22] - 1)
    if "gold" in df.columns and df["gold"].notna().sum() > 30:
        out["oil_gold"] = float(df["gold"].iloc[-1] / df["wti"].iloc[-1])
    return out


# ---------------------------------------------------------------------------
# Report (Persian, Telegram HTML)
# ---------------------------------------------------------------------------
def pc(x, d=1, sign=True):
    return f"{x * 100:+.{d}f}٪" if sign else f"{x * 100:.{d}f}٪"


def direction_label(s):
    if s >= 0.5:
        return "🟢🟢 صعودی قوی"
    if s >= DEADBAND:
        return "🟢 صعودی"
    if s <= -0.5:
        return "🔴🔴 نزولی قوی"
    if s <= -DEADBAND:
        return "🔴 نزولی"
    return "⚪️ خنثی / بدون سیگنال"


def pos_text(p):
    if abs(p) < 0.02:
        return "بدون پوزیشن (۰٪)"
    side = "خرید (Long)" if p > 0 else "فروش (Short)"
    return f"{side} معادل {abs(p) * 100:.0f}٪ از سرمایه"


def z_label(z):
    if z is None:
        return "نامشخص"
    if z >= 2:
        return "خیلی گران"
    if z >= 1:
        return "گران"
    if z > -1:
        return "نرمال"
    if z > -2:
        return "ارزان"
    return "خیلی ارزان"


def build_report(t, bt):
    now = dt.datetime.now(TZ_TEHRAN).strftime("%Y-%m-%d %H:%M")
    cs = t["carry"]
    L = []
    L.append("🛢 <b>SAINVEST_ | گزارش کوانت نفت (WTI)</b>")
    L.append(f"🕒 {now} تهران | آخرین داده: {t['date']}")
    L.append("")

    # ---------------- Executive summary
    L.append("━━━━━━━━━━━━━━━━━━━━")
    L.append("<b>📌 خلاصه اجرایی</b>")
    L.append(f"قیمت WTI: <b>${t['price']:.2f}</b> ({pc(t['d1'], 2)} روزانه | {pc(t['w1'])} هفتگی | {pc(t['m1'])} ماهانه)")
    L.append(f"جهت‌گیری سیستم: <b>{direction_label(t['signal'])}</b>")
    L.append(f"قدرت سیگنال ترکیبی: <b>{t['signal']:+.2f}</b> (از ۱- تا ۱+)")
    L.append(f"پوزیشن پیشنهادی (پس از تابع واکنش): <b>{pos_text(t['position'])}</b>")
    L.append("")

    # ---------------- Three pillars
    L.append("━━━━━━━━━━━━━━━━━━━━")
    L.append("<b>1️⃣ مومنتوم (روند)</b>")
    labs = {"21": "۱ ماه", "63": "۳ ماه", "126": "۶ ماه", "252": "۱۲ ماه"}
    L.append(" | ".join(f"{labs[k]}: {pc(v)}" for k, v in t["mom_detail"].items()))
    L.append(f"سیگنال مومنتوم (نرمال‌شده با نوسان): <b>{t['mom']:+.2f}</b>")
    L.append(f"قیمت نسبت به MA50: {pc(t['price'] / t['ma50'] - 1)} | MA200: {pc(t['price'] / t['ma200'] - 1)} | RSI: {t['rsi']:.0f}")
    if t["mom_flips_63"] >= 3:
        L.append("⚠️ سیگنال مومنتوم در ۳ ماه اخیر چند بار جهت عوض کرده؛ بازار رنج/ریسک whipsaw")
    L.append("")

    L.append("<b>2️⃣ کری (پیام منحنی قراردادها)</b>")
    if cs:
        state = ("بک‌واردیشن 🔥 (کمیابی فیزیکی)" if cs["slope_ann"] > 0.03 else
                 "کانتانگو 🧊 (مازاد/هزینه ذخیره)" if cs["slope_ann"] < -0.03 else "تقریباً تخت")
        L.append(f"ساختار منحنی: <b>{state}</b>")
        L.append(f"شیب ماه۱ به ماه۲: {pc(cs['slope_1m'], 2)} (سالانه‌شده {pc(cs['slope_ann'])})")
        L.append(f"شیب ماه۱ تا ماه{cs['k']}: {pc(cs['slope_long_ann'])} سالانه")
        if cs["cmom"] is not None:
            tr = "تندتر شدن (اخبار فیزیکی تنگ‌تر می‌شود)" if cs["delta20"] > 0.002 else \
                 "مسطح‌تر شدن (فشار فیزیکی کم می‌شود)" if cs["delta20"] < -0.002 else "ثابت"
            L.append(f"مومنتوم روی کری (۲۰ روز): {tr} | تغییر شیب: {cs['delta20'] * 100:+.2f} واحد درصد")
        L.append(f"سیگنال کری: <b>{cs['carry_sig']:+.2f}</b>")
    else:
        L.append("داده‌ی منحنی قراردادها از Yahoo در دسترس نبود؛ این ستون از ترکیب حذف شد.")
    L.append("")

    L.append("<b>3️⃣ ارزش (Value / بازگشت به میانگین)</b>")
    if t["z_price"] is not None:
        L.append(f"قیمت نسبت به ۵ سال گذشته: Z={t['z_price']:+.2f} ({z_label(t['z_price'])})")
    if t["z_gold"] is not None:
        L.append(f"نسبت نفت به طلا (ارزش نسبی): Z={t['z_gold']:+.2f} ({z_label(t['z_gold'])})")
    if "bw" in t:
        L.append(f"اسپرد برنت–WTI: ${t['bw']:.2f} (Z={t['bw_z']:+.2f})")
    if "crack" in t:
        L.append(f"اسپرد کرک ۳-۲-۱: ${t['crack']:.1f}/bbl (Z={t['crack_z']:+.2f}) — "
                 + ("حاشیه پالایشی بالا، حمایت از تقاضای نفت خام" if t["crack_z"] > 1 else
                    "حاشیه پالایشی ضعیف، فشار بر تقاضای نفت خام" if t["crack_z"] < -1 else "حاشیه پالایشی نرمال"))
    L.append(f"سیگنال ارزش: <b>{t['value']:+.2f}</b> (منفی = گران)")
    L.append("")

    # ---------------- Blending
    L.append("━━━━━━━━━━━━━━━━━━━━")
    L.append("<b>🧩 ترکیب شرطی سیگنال‌ها</b>")
    if t["notes"]:
        for n in t["notes"]:
            L.append(f"• {n}")
    else:
        L.append("• هیچ قانون شرطی خاصی فعال نشد؛ سیگنال نهایی از ترکیب عادی وزن‌ها به دست آمد")
    L.append("")

    # ---------------- Reaction function
    L.append("<b>🎛 تابع واکنش (مدیریت ریسک)</b>")
    L.append(f"نوسان محقق‌شده: {t['vol'] * 100:.1f}٪ (۲۰ روزه {t['v20'] * 100:.1f}٪ | ۶۰ روزه {t['v60'] * 100:.1f}٪) | صدک تاریخی: {t['vol_pct'] * 100:.0f}٪")
    L.append(f"هدف نوسان پرتفوی: {TARGET_VOL * 100:.0f}٪ → اندازه‌ی خام پوزیشن: {t['raw_position'] * 100:+.0f}٪")
    adj = []
    if abs(t["signal"]) < DEADBAND:
        adj.append("سیگنال زیر آستانه (Dead-band) → فلت")
    if t["vol_pct"] >= HIGH_VOL_PCT:
        adj.append(f"نوسان در محدوده بحرانی → کاهش ×{HIGH_VOL_HAIRCUT}")
    if abs(t["raw_position"]) > MAX_LEVERAGE:
        adj.append(f"سقف اهرم {MAX_LEVERAGE}x اعمال شد")
    L.append(f"پوزیشن نهایی: <b>{pos_text(t['position'])}</b>" + (f" ({'؛ '.join(adj)})" if adj else ""))
    L.append("")

    # ---------------- Full analysis
    L.append("━━━━━━━━━━━━━━━━━━━━")
    L.append("<b>🔬 تحلیل کامل بازار نفت</b>")
    rng = (t["price"] - t["lo52"]) / (t["hi52"] - t["lo52"]) if t["hi52"] > t["lo52"] else 0.5
    L.append(f"محدوده ۵۲ هفته: ${t['lo52']:.1f} – ${t['hi52']:.1f} (قیمت در {rng * 100:.0f}٪ بازه)")
    if "brent" in t:
        L.append(f"برنت: ${t['brent']:.2f}")
    if "ovx" in t:
        L.append(f"شاخص نوسان نفت (OVX): {t['ovx']:.1f} (صدک ۳ ساله {t['ovx_pct'] * 100:.0f}٪)")
    if "dxy" in t:
        L.append(f"شاخص دلار: {t['dxy']:.2f} ({pc(t['dxy_m1'])} ماهانه) — "
                 + ("دلار قوی‌تر فشار نزولی بر نفت" if t["dxy_m1"] > 0.01 else
                    "دلار ضعیف‌تر حمایت‌کننده" if t["dxy_m1"] < -0.01 else "اثر خنثی"))

    story = []
    if cs and cs["slope_ann"] > 0.03 and t["mom"] > 0.2:
        story.append("روند صعودی با منحنی بک‌واردیشن هم‌جهت است: بازار فیزیکی تنگ است و قیمت مالی آن را تأیید می‌کند.")
    elif cs and cs["slope_ann"] < -0.03 and t["mom"] < -0.2:
        story.append("روند نزولی با کانتانگو هم‌جهت است: مازاد عرضه و فشار ذخیره‌سازی در قیمت‌ها دیده می‌شود.")
    elif cs and cs["slope_ann"] * t["mom"] < 0 and abs(cs["slope_ann"]) > 0.03 and abs(t["mom"]) > 0.2:
        story.append("تضاد بین روند قیمت و ساختار منحنی؛ تغییر رژیم یا بازگشت ناگهانی (Reversal) محتمل‌تر از حالت عادی است.")
    if abs(t["value"]) > 0.6:
        story.append("قیمت از لنگر ارزشی خود فاصله‌ی افراطی گرفته؛ ریسک بازگشت به میانگین جدی است (مگر تغییر ساختاری).")
    if t["vol_pct"] >= HIGH_VOL_PCT:
        story.append("نوسان در رژیم بالا است؛ سیستم به‌طور خودکار اندازه‌ی پوزیشن را کوچک کرده تا ریسک نقدشوندگی کنترل شود.")
    if not story:
        story.append("سیگنال‌ها اجماع قوی ندارند؛ تمرکز روی مدیریت ریسک و انتظار برای تأیید بهتر است.")
    L.append("")
    L.append("<b>🧠 برداشت سیستم:</b>")
    for s in story:
        L.append(f"• {s}")
    L.append("")

    # ---------------- Backtest
    L.append("━━━━━━━━━━━━━━━━━━━━")
    L.append("<b>🧪 بک‌تست همین مدل روی WTI</b>")
    s, b, l12 = bt["strategy"], bt["buyhold"], bt["last12m"]
    if s and b:
        L.append(f"دوره: {bt['start']} تا {bt['end']} (مومنتوم + ارزش + تابع واکنش، هزینه {COST_BPS:.0f}bps)")
        L.append(f"استراتژی: CAGR {pc(s['cagr'])} | نوسان {pc(s['vol'], 1, False)} | شارپ {s['sharpe']:.2f} | حداکثر افت {pc(s['mdd'])}")
        L.append(f"خرید و نگهداری: CAGR {pc(b['cagr'])} | نوسان {pc(b['vol'], 1, False)} | شارپ {b['sharpe']:.2f} | حداکثر افت {pc(b['mdd'])}")
        if l12:
            L.append(f"۱۲ ماه اخیر استراتژی: بازده {pc(l12['total'])} | شارپ {l12['sharpe']:.2f} | تغییر جهت پوزیشن: {bt['flips_12m']} بار")
    else:
        L.append("داده کافی برای بک‌تست نبود.")
    L.append("")
    L.append("ℹ️ بک‌تست بدون سیگنال کری است (تاریخچه‌ی رایگان منحنی موجود نیست) و روی قرارداد پیوسته‌ی CL=F انجام شده؛ "
             "جهش‌های رول (Roll) در آن لحاظ نشده است. نتایج گذشته تضمین آینده نیست.")
    L.append("⚠️ این گزارش تحلیل کمی/آماری است و توصیه سرمایه‌گذاری محسوب نمی‌شود.")
    L.append("📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>")
    return "\n".join(L)


# ---------------------------------------------------------------------------
# Telegram
# ---------------------------------------------------------------------------
def send_telegram(text):
    if not BOT_TOKEN or not CHAT_ID:
        print("[INFO] BOT_TOKEN/CHAT_ID not set - printing only")
        return
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    chunks, max_len = [], 3900
    while text:
        if len(text) <= max_len:
            chunks.append(text)
            break
        cut = text.rfind("\n", 0, max_len)
        cut = max_len if cut == -1 else cut
        chunks.append(text[:cut])
        text = text[cut:]
    for ch in chunks:
        r = requests.post(url, data={"chat_id": CHAT_ID, "text": ch, "parse_mode": "HTML",
                                     "disable_web_page_preview": True}, timeout=30)
        if r.status_code != 200:
            print("Telegram error:", r.text)
        r.raise_for_status()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    print("Loading market data...")
    df = load_market()
    print("Fetching futures curve...")
    contracts = []
    try:
        contracts = fetch_curve(df.index[-1])
        print("  contracts:", [c["sym"] for c in contracts])
    except Exception as e:
        print(f"[WARN] curve fetch failed: {e}")

    today = compute_today(df, contracts)
    bt = run_backtest(df)
    report = build_report(today, bt)
    print(report)
    send_telegram(report)
    print("Done.")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"ERROR: {e}", file=sys.stderr)
        try:
            send_telegram(f"⚠️ ایجنت نفت با خطا مواجه شد:\n{e}")
        except Exception:
            pass
        sys.exit(1)
