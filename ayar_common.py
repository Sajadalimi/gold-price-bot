"""
ayar_common.py — shared helpers for the SAINVEST_ Ayar agents
(ayar_usd_daily_agent.py, ayar_kara_daily_agent.py)

  * data: عیار / کارا from TSETMC via oxtapus (fallbacks: TGJU slugs, algotik TSETMC), USD from TGJU
  * 19-day-average distance + risk zones (percentile cut-offs use ONLY past data: no lookahead)
  * non-overlapping forward-return statistics (honest sample size)
  * chart helpers + Telegram sender
"""
import tse_cache  # noqa
import os
import math
import logging
import datetime as dt
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

TEHRAN = ZoneInfo("Asia/Tehran")
BOT_TOKEN = os.environ.get("BOT_TOKEN")
CHAT_ID = os.environ.get("CHAT_ID")
DRY_RUN = os.environ.get("DRY_RUN") == "1"
LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "2500"))
MIN_OBS = 120
SMA_WINDOW = 19

GOLD_PREFER = ("fund", "etf", "صندوق", "ime", "mofid", "مفید")
GOLD_EXCLUDE = ("18", "24k", "gram", "گرم", "سکه", "coin", "sekeh", "seke", "geram", "ons", "انس", "mesghal", "مثقال")
GOLD_SLUGS = os.getenv("GOLD_SLUGS", "ime_fund_ayar").split(",")
USD_SLUGS = os.getenv("USD_SLUGS", "dollar").split(",")
FIXED_SLUGS = os.getenv("FIXED_SLUGS", "kara,fund_kara,ime_fund_kara,bourse_kara").split(",")

log = logging.getLogger("ayar")


# ----------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------
def _flatten_assets(obj):
    """Turn whatever list_tgju_assets() returns into [(row_text, [candidate_slugs])]."""
    rows = []
    try:
        if isinstance(obj, pd.DataFrame):
            for idx, r in obj.iterrows():
                cells = [str(idx)] + [str(v) for v in r.values]
                rows.append(cells)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                cells = [str(k)]
                if isinstance(v, dict):
                    cells += [str(x) for x in v.values()]
                elif isinstance(v, (list, tuple)):
                    cells += [str(x) for x in v]
                else:
                    cells.append(str(v))
                rows.append(cells)
        elif isinstance(obj, (list, tuple, set)):
            for it in obj:
                if isinstance(it, dict):
                    rows.append([str(x) for x in it.values()])
                elif isinstance(it, (list, tuple)):
                    rows.append([str(x) for x in it])
                else:
                    rows.append([str(it)])
    except Exception:  # noqa: BLE001
        pass
    out = []
    for cells in rows:
        text = " ".join(cells).lower()
        slugs = [c.strip() for c in cells if c.strip() and " " not in c.strip() and c.strip().isascii()]
        out.append((text, slugs))
    return out


def _try_slug(att, slug):
    df = att.get_currency(name=slug, limit=LOOKBACK_DAYS, date_format="gregorian",
                          ascending=True, progress=False).copy()
    if df is None or df.empty or "Close" not in df.columns:
        raise ValueError("empty")
    s = pd.to_numeric(df["Close"], errors="coerce")
    s.index = pd.to_datetime(df.index).normalize()
    s = s[~s.index.duplicated(keep="last")].dropna()
    s = s[s > 0].sort_index()
    if len(s) < 20:
        raise ValueError(f"only {len(s)} rows")
    return s


def _try_tsetmc(att, symbol, ins_code, asset_type):
    """Fallback (NOT TGJU): TSETMC history through algotik_tse using a known InsCode."""
    df = att.get_history(symbol=symbol, ins_code=ins_code, asset_type=asset_type)
    if df is None or len(df) == 0:
        raise ValueError("empty")
    df = df.copy()
    cols = {str(c).lower(): c for c in df.columns}
    ccol = next((cols[k] for k in ("close", "final", "adj close", "adj_close", "last") if k in cols), None)
    if ccol is None:
        raise ValueError(f"no close column in {list(df.columns)}")
    if "date" in cols:
        idx = pd.to_datetime(df[cols["date"]], errors="coerce")
    else:
        idx = pd.to_datetime(df.index, errors="coerce")
    s = pd.Series(pd.to_numeric(df[ccol], errors="coerce").values, index=idx).dropna()
    s = s[~s.index.isna()]
    s.index = pd.DatetimeIndex(s.index).normalize()
    s = s[~s.index.duplicated(keep="last")]
    s = s[s > 0].sort_index()
    if len(s) < 20:
        raise ValueError(f"only {len(s)} rows")
    return s


def fetch_tgju(slugs, keywords=(), prefer=(), exclude=(), fallback=None):
    """Try the configured slugs; if TGJU rejects them, auto-discover via list_tgju_assets()."""
    import algotik_tse as att

    tried = []
    for slug in [s.strip() for s in slugs if s.strip()]:
        try:
            s = _try_slug(att, slug)
            log.info("TGJU %s -> %d rows (%s .. %s)", slug, len(s), s.index[0].date(), s.index[-1].date())
            return s, slug
        except Exception as e:  # noqa: BLE001
            tried.append(f"{slug}: {type(e).__name__} {str(e)[:80]}")

    # auto-discovery
    matches = []
    all_rows = []
    try:
        rows = _flatten_assets(att.list_tgju_assets())
        all_rows = rows
        kws = [k.lower() for k in keywords]
        pref = [k.lower() for k in prefer]
        excl = [k.lower() for k in exclude]
        scored = []
        for text, cand in rows:
            if any(k in text for k in kws) and not any(x in text for x in excl):
                scored.append((sum(p in text for p in pref), text, cand))
        scored.sort(key=lambda x: -x[0])
        matches = [(t_, c_) for _, t_, c_ in scored]
    except Exception as e:  # noqa: BLE001
        tried.append(f"list_tgju_assets: {type(e).__name__} {str(e)[:80]}")

    seen = set(s.strip() for s in slugs)
    for text, cand in matches:
        for slug in cand:
            if slug in seen:
                continue
            seen.add(slug)
            try:
                s = _try_slug(att, slug)
                log.info("TGJU auto-discovered %s -> %d rows", slug, len(s))
                return s, slug
            except Exception as e:  # noqa: BLE001
                tried.append(f"{slug}: {type(e).__name__} {str(e)[:60]}")

    if fallback:
        try:
            s = _try_tsetmc(att, *fallback)
            log.warning("TGJU has no matching asset; using TSETMC fallback %s", fallback[0])
            return s, f"{fallback[0]} (TSETMC)"
        except Exception as e:  # noqa: BLE001
            tried.append(f"TSETMC fallback: {type(e).__name__} {str(e)[:80]}")

    if not matches and all_rows:
        listing = "; ".join(" ".join(c[:2]) if c else t_[:30] for t_, c in all_rows[:60])
        raise RuntimeError("TGJU fetch failed -> " + " | ".join(tried[:6])
                           + f" || TGJU assets ({len(all_rows)}): " + listing[:2200])

    hint = " || assets matching keywords: " + "; ".join(t[:70] for t, _ in matches[:8]) if matches else \
        " || no asset in list_tgju_assets() matched " + str(list(keywords))
    raise RuntimeError("TGJU fetch failed -> " + " | ".join(tried[:6]) + hint)


def _parse_dates(values):
    """Gregorian or Jalali (str 'YYYY/MM/DD', 'YYYY-MM-DD', int YYYYMMDD, date) -> DatetimeIndex."""
    import jdatetime

    out = []
    for v in values:
        try:
            if hasattr(v, "year") and hasattr(v, "month"):
                y, m, d = v.year, v.month, v.day
            else:
                txt = str(v).strip().replace("/", "-")[:10]
                if txt.isdigit() and len(txt) == 8:
                    y, m, d = int(txt[:4]), int(txt[4:6]), int(txt[6:8])
                else:
                    y, m, d = (int(p) for p in txt.split("-")[:3])
            if y < 1700:
                g = jdatetime.date(y, m, d).togregorian()
                out.append(pd.Timestamp(g.year, g.month, g.day))
            else:
                out.append(pd.Timestamp(y, m, d))
        except Exception:  # noqa: BLE001
            out.append(pd.NaT)
    return pd.DatetimeIndex(out)


def fetch_oxtapus(symbol):
    """Daily closing prices of a TSETMC symbol (fund/stock) via the oxtapus library (>=1.2: ox.tsetmc.*)."""
    import oxtapus as ox
    import jdatetime
    from datetime import timedelta

    fn = None
    ns = getattr(ox, "tsetmc", None)
    if ns is not None and hasattr(ns, "daily_prices"):
        fn = ns.daily_prices
    elif hasattr(ox, "daily_prices"):          # oxtapus 1.0 / 1.1
        fn = ox.daily_prices
    if fn is None:
        raise AttributeError(f"oxtapus {getattr(ox, '__version__', '?')} has no tsetmc.daily_prices")

    end = datetime.now(TEHRAN).date()
    start = end - timedelta(days=LOOKBACK_DAYS)
    j = lambda d: jdatetime.date.fromgregorian(date=d).strftime("%Y/%m/%d")  # noqa: E731
    res, err = None, None
    for s_, e_ in ((j(start), j(end)), (start.isoformat(), end.isoformat())):
        try:
            res = fn([symbol], start=s_, end=e_, progress=False)
            break
        except Exception as e:  # noqa: BLE001
            err = e
    if res is None:
        raise err
    if hasattr(res, "data") and not hasattr(res, "to_dict"):   # FetchResult-like
        res = res.data
    df = pd.DataFrame(res.to_dict(as_series=False))
    if df.empty:
        raise ValueError("oxtapus returned no rows")
    cols = {str(c).lower(): c for c in df.columns}
    ccol = next((cols[k] for k in ("close_price", "final_price", "last_price", "close") if k in cols), None)
    dcol = next((cols[k] for k in ("trading_date", "date", "j_date", "jalali_date") if k in cols), None)
    if ccol is None or dcol is None:
        raise ValueError(f"unexpected oxtapus columns: {list(df.columns)}")
    if "symbol" in cols:
        norm = df[cols["symbol"]].astype(str).str.replace("ي", "ی").str.replace("ك", "ک")
        if (norm == symbol).any():
            df = df[norm == symbol]
    s = pd.Series(pd.to_numeric(df[ccol], errors="coerce").values, index=_parse_dates(df[dcol])).dropna()
    s = s[~s.index.isna()]
    s.index = pd.DatetimeIndex(s.index).normalize()
    s = s[~s.index.duplicated(keep="last")]
    s = s[s > 0].sort_index()
    if len(s) < 20:
        raise ValueError(f"only {len(s)} rows")
    log.info("oxtapus %s -> %d rows (%s .. %s)", symbol, len(s), s.index[0].date(), s.index[-1].date())
    return s


def fetch_fund(symbol, *args, **kwargs):
    """TSETMC symbol via oxtapus first; if that fails, TGJU slugs / TSETMC fallback."""
    try:
        return fetch_oxtapus(symbol), f"{symbol} (oxtapus)"
    except Exception as e:  # noqa: BLE001
        log.warning("oxtapus failed for %s: %s: %s", symbol, type(e).__name__, str(e)[:150])
        try:
            return fetch_tgju(*args, **kwargs)
        except Exception as e2:  # noqa: BLE001
            raise RuntimeError(f"oxtapus: {type(e).__name__} {str(e)[:150]} || {e2}") from e2




def get_ayar():
    return fetch_fund("عیار", GOLD_SLUGS, ("ayar", "عیار"), prefer=GOLD_PREFER, exclude=GOLD_EXCLUDE,
                      fallback=("عیار", "34144395039913458", "fund"))


def get_kara():
    return fetch_fund("کارا", FIXED_SLUGS, ("kara", "کارا"),
                      fallback=("کارا", "71843282162462661", "fund"))


def get_usd():
    return fetch_tgju(USD_SLUGS, ("dollar", "usd", "دلار"))


def jalali(d):
    try:
        import jdatetime
        return jdatetime.date.fromgregorian(date=d).strftime("%Y/%m/%d")
    except Exception:  # noqa: BLE001
        return str(d)


def stale_days(last_ts):
    return (datetime.now(TEHRAN).date() - pd.Timestamp(last_ts).date()).days


def valuation_label(z):
    """Persian label, emoji, English label, colour for a valuation Z-score."""
    if z is None or (isinstance(z, float) and math.isnan(z)):
        return "نامشخص", "⚪", "N/A", "#7f8c8d"
    if z >= 2:
        return "بسیار گران", "🔴", "VERY EXPENSIVE", "#c0392b"
    if z >= 1:
        return "گران", "🟠", "EXPENSIVE", "#e67e22"
    if z <= -2:
        return "بسیار ارزان", "🟢", "VERY CHEAP", "#1e8449"
    if z <= -1:
        return "ارزان", "🟢", "CHEAP", "#27ae60"
    return "منصفانه", "⚪", "FAIR", "#7f8c8d"


# ----------------------------------------------------------------------------
# STATISTICS
# ----------------------------------------------------------------------------
def _summ(v):
    if len(v) < 8:
        return {"n": int(len(v))}
    return {"n": int(len(v)), "mean": float(v.mean()), "median": float(v.median()),
            "p_up": float((v > 0).mean() * 100), "p05": float(v.quantile(0.05))}


def _nonoverlap(positions, gap):
    picked, last = [], -10 ** 9
    for p in positions:
        if p - last >= gap:
            picked.append(p)
            last = p
    return picked


def analog_stats(z, price, z0, hs=(10, 20), tol=0.5):
    """Forward returns of `price` on days whose Z is within `tol` of today's Z.
    Samples are non-overlapping (>= h days apart), so n is an honest sample size."""
    out = {}
    if z0 is None or (isinstance(z0, float) and math.isnan(z0)):
        return {h: {"n": 0} for h in hs}
    for h in hs:
        fwd = ((price.shift(-h) / price - 1) * 100).reindex(z.index)
        pos = np.where(((z - z0).abs() <= tol).values & fwd.notna().values)[0]
        out[h] = _summ(fwd.iloc[_nonoverlap(pos, h)])
    return out


ZONES_FA = ["کم‌ریسک", "خنثی", "پرریسک", "بسیار پرریسک"]
ZONES_EN = ["LOW RISK", "NEUTRAL", "HIGH RISK", "EXTREME"]
ZONES_EMOJI = ["🟢", "⚪", "🟠", "🔴"]
ZONES_COLOR = ["#27ae60", "#95a5a6", "#e67e22", "#c0392b"]
ZONE_HS = (10, 20)


def risk_zones(price, window=SMA_WINDOW, min_hist=250):
    """Distance from the `window`-day SMA (%) and 4 risk zones.
    Zone cut-offs = expanding percentiles (25/75/90) of past distances only."""
    price = price.dropna()
    sma = price.rolling(window).mean()
    dist = (price / sma - 1) * 100
    d = dist.dropna()
    mh = min_hist if len(d) >= min_hist + 120 else max(60, len(d) // 3)
    cut = pd.DataFrame({k: d.expanding(mh).quantile(q).shift(1)
                        for k, q in (("p25", .25), ("p75", .75), ("p90", .90))})
    ok = cut.notna().all(axis=1)
    code = pd.Series(np.nan, index=d.index)
    code[ok] = ((d[ok] > cut.p25[ok]).astype(int) + (d[ok] > cut.p75[ok]).astype(int)
                + (d[ok] > cut.p90[ok]).astype(int))

    stats = {}
    for z in range(4):
        row = {"days_pct": float((code == z).sum() / max(code.notna().sum(), 1) * 100)}
        for h in ZONE_HS:
            fwd = ((price.shift(-h) / price - 1) * 100).reindex(d.index)
            pos = np.where((code == z).values & fwd.notna().values)[0]
            row[h] = _summ(fwd.iloc[_nonoverlap(pos, h)])
        stats[z] = row

    last_cut = cut.iloc[-1]
    cur_code = int(code.iloc[-1]) if not np.isnan(code.iloc[-1]) else 1
    s_now = float(sma.iloc[-1])
    cur = {
        "date": price.index[-1], "price": float(price.iloc[-1]), "sma": s_now,
        "dist": float(d.iloc[-1]), "zone": cur_code,
        "pct_rank": float((d <= d.iloc[-1]).mean() * 100),
        "low_max": s_now * (1 + last_cut.p25 / 100),
        "high_min": s_now * (1 + last_cut.p75 / 100),
        "extreme_min": s_now * (1 + last_cut.p90 / 100),
        "cut": {k: float(last_cut[k]) for k in ("p25", "p75", "p90")},
    }
    return {"price": price, "sma": sma, "dist": d, "cut": cut, "code": code, "stats": stats, "cur": cur}


# ----------------------------------------------------------------------------
# CHART HELPERS
# ----------------------------------------------------------------------------
def plot_price_zones(ax, rz, name, last_n=260):
    p = rz["price"].iloc[-last_n:]
    sma = rz["sma"].reindex(p.index)
    cut = rz["cut"].reindex(p.index)
    lo, mid, hi = (sma * (1 + cut[k] / 100) for k in ("p25", "p75", "p90"))
    top = float(max(p.max(), hi.max(skipna=True))) * 1.02
    bot = float(min(p.min(), lo.min(skipna=True))) * 0.98
    ax.fill_between(p.index, bot, lo, color=ZONES_COLOR[0], alpha=.16, label="Low-risk zone")
    ax.fill_between(p.index, lo, mid, color=ZONES_COLOR[1], alpha=.10, label="Neutral")
    ax.fill_between(p.index, mid, hi, color=ZONES_COLOR[2], alpha=.20, label="High-risk zone")
    ax.fill_between(p.index, hi, top, color=ZONES_COLOR[3], alpha=.11, label="Extreme-risk zone")
    ax.plot(p.index, p, color="#1f3b73", lw=2.2, label=name)
    ax.plot(sma.index, sma, color="black", lw=1.2, ls="--", label=f"SMA{SMA_WINDOW}")
    c = rz["cur"]
    col = ZONES_COLOR[c["zone"]]
    ax.scatter([p.index[-1]], [c["price"]], s=120, color=col, edgecolor="black", zorder=6)
    lab = f"{c['price']:,.0f}" if c["price"] >= 1000 else f"{c['price']:.2f}"
    ax.annotate(lab, (p.index[-1], c["price"]), textcoords="offset points", xytext=(-10, 14), ha="right",
                fontsize=11, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=.85, edgecolor="none"))
    ax.set_ylim(bot, top)
    ax.set_title(f"{name} — price, SMA{SMA_WINDOW} and risk zones   |   now: {ZONES_EN[c['zone']]}",
                 fontsize=14, fontweight="bold", color=col)
    ax.legend(loc="upper left", ncol=3, fontsize=8.5, framealpha=.95)
    ax.grid(alpha=.3)


def plot_dist(ax, rz, last_n=260):
    d = rz["dist"].iloc[-last_n:]
    cut = rz["cut"].reindex(d.index)
    c = rz["cur"]
    ax.plot(d.index, d, color="#1f3b73", lw=1.8)
    ax.fill_between(d.index, 0, d, where=d >= 0, color="#e67e22", alpha=.18)
    ax.fill_between(d.index, 0, d, where=d < 0, color="#27ae60", alpha=.18)
    for k, colr, lab in (("p25", ZONES_COLOR[0], "P25"), ("p75", ZONES_COLOR[2], "P75"), ("p90", ZONES_COLOR[3], "P90")):
        ax.plot(cut.index, cut[k], color=colr, ls="--", lw=1.3, label=f"{lab} ({c['cut'][k]:+.1f}%)")
    ax.axhline(0, color="black", lw=1)
    ax.scatter([d.index[-1]], [c["dist"]], s=110, color=ZONES_COLOR[c["zone"]], edgecolor="black", zorder=6)
    ax.set_title(f"Distance from SMA{SMA_WINDOW} (%)   |   now {c['dist']:+.2f}%  (percentile {c['pct_rank']:.0f})",
                 fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.5, ncol=3)
    ax.grid(alpha=.3)


def zone_table(ax, rz):
    ax.axis("off")
    h1, h2 = ZONE_HS
    rows, colors = [], []
    for z in range(4):
        s = rz["stats"][z]

        def f(h, key, fmt):
            r = s[h]
            return fmt.format(r[key]) if key in r else "n/a"

        rows.append([ZONES_EN[z], f"{s['days_pct']:.0f}%",
                     f(h1, "mean", "{:+.2f}%"), f(h1, "p_up", "{:.0f}%"), f(h1, "p05", "{:+.1f}%"),
                     f(h2, "mean", "{:+.2f}%"), f(h2, "p05", "{:+.1f}%"), str(s[h1]["n"])])
        colors.append(ZONES_COLOR[z])
    tbl = ax.table(cellText=rows,
                   colLabels=["Zone", "Days", f"{h1}d avg", f"{h1}d up%", f"{h1}d tail",
                              f"{h2}d avg", f"{h2}d tail", "n"],
                   colWidths=[.20, .09, .12, .11, .12, .12, .12, .08],
                   loc="upper center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9.5)
    tbl.scale(1, 2.0)
    cz = rz["cur"]["zone"]
    for (r, cidx), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_facecolor("#2f5597")
            cell.set_text_props(color="white", weight="bold")
        else:
            cell.set_facecolor(colors[r - 1] + ("55" if r - 1 == cz else "20"))
            if r - 1 == cz:
                cell.set_text_props(weight="bold")
    ax.set_title("What happened next, by risk zone  (avg = mean forward return, up% = P(gain), tail = worst 5% outcome)",
                 fontsize=10.5, fontweight="bold")


def zone_outlook(rz, h=10):
    s = rz["stats"][rz["cur"]["zone"]][h]
    return s if "mean" in s else None


# ----------------------------------------------------------------------------
# TELEGRAM
# ----------------------------------------------------------------------------
def tg_photo(path, caption):
    with open(path, "rb") as f:
        r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
                          data={"chat_id": CHAT_ID, "caption": caption[:1024], "parse_mode": "HTML"},
                          files={"photo": f}, timeout=60)
    if r.status_code != 200:
        log.error("Telegram photo error: %s", r.text)
    r.raise_for_status()


def tg_text(text):
    r = requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                      data={"chat_id": CHAT_ID, "text": text[:4000], "parse_mode": "HTML",
                            "disable_web_page_preview": True}, timeout=30)
    if r.status_code != 200:
        log.error("Telegram text error: %s", r.text)
    r.raise_for_status()


# ----------------------------------------------------------------------------
# OHLCV (shared by the Robust/Swing and Weekly-VWAP agents)
# ----------------------------------------------------------------------------
def _pick(cols, *names):
    for nm in names:
        for low, orig in cols.items():
            if low == nm:
                return orig
    return None


def fetch_ohlc(symbol):
    """Daily candles of one TSETMC symbol via oxtapus. Returns (df, meta)."""
    import oxtapus as ox
    import jdatetime

    ns = getattr(ox, "tsetmc", None)
    fn = ns.daily_prices if ns is not None and hasattr(ns, "daily_prices") else getattr(ox, "daily_prices", None)
    if fn is None:
        raise AttributeError(f"oxtapus {getattr(ox, '__version__', '?')} has no tsetmc.daily_prices")

    end = dt.datetime.now(TEHRAN).date()
    start = end - dt.timedelta(days=LOOKBACK_DAYS)
    jl = lambda d: jdatetime.date.fromgregorian(date=d).strftime("%Y/%m/%d")  # noqa: E731
    res, err, adj_used = None, None, False
    for adjusted in (True, False):
        for s_, e_ in ((jl(start), jl(end)), (start.isoformat(), end.isoformat())):
            kw = dict(start=s_, end=e_, progress=False)
            if adjusted:
                kw["adjusted"] = True
            try:
                res = fn([symbol], **kw)
                adj_used = adjusted
                break
            except Exception as e:  # noqa: BLE001
                err = e
        if res is not None:
            break
    if res is None:
        raise err
    if hasattr(res, "data") and not hasattr(res, "to_dict"):
        res = res.data
    raw = pd.DataFrame(res.to_dict(as_series=False))
    if raw.empty:
        raise ValueError("oxtapus returned no rows")
    cols = {str(c).lower(): c for c in raw.columns}

    dcol = _pick(cols, "trading_date", "date", "j_date", "jalali_date")
    ccol = _pick(cols, "adj_close_price", "adjusted_close_price", "final_price", "closing_price", "close_price", "close")
    hcol = _pick(cols, "adj_high_price", "high_price", "max_price", "high")
    lcol = _pick(cols, "adj_low_price", "low_price", "min_price", "low")
    ocol = _pick(cols, "adj_open_price", "open_price", "first_price", "open")
    vcol = _pick(cols, "trade_volume", "volume")
    vlcol = _pick(cols, "trade_value", "value", "total_value", "transaction_value")
    scol = _pick(cols, "symbol")
    if dcol is None or ccol is None:
        raise ValueError(f"unexpected oxtapus columns: {list(raw.columns)}")

    if scol is not None:
        norm = raw[scol].astype(str).str.replace("ي", "ی").str.replace("ك", "ک")
        if (norm == symbol).any():
            raw = raw[norm == symbol]
    num = lambda c: pd.to_numeric(raw[c], errors="coerce").to_numpy(float)  # noqa: E731
    close = num(ccol)
    df = pd.DataFrame({
        "date": _parse_dates(raw[dcol]),
        "close": close,
        "high": num(hcol) if hcol else close,
        "low": num(lcol) if lcol else close,
        "open": num(ocol) if ocol else np.nan,
        "volume": num(vcol) if vcol else np.nan,
        "value": num(vlcol) if vlcol else np.nan,
    })
    df = df.dropna(subset=["date", "close"])
    if vcol:
        df = df[~(df["volume"] <= 0)]
    df = df[df["close"] > 0].sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)
    df["open"] = df["open"].fillna(df["close"].shift(1)).fillna(df["close"])
    df["high"] = np.maximum.reduce([df["high"], df["open"], df["close"]])
    df["low"] = np.minimum.reduce([df["low"], df["open"], df["close"]])
    if len(df) < 60:
        raise ValueError(f"only {len(df)} bars for '{symbol}' (check the symbol spelling)")
    df["jdate"] = [jalali(d.date()) for d in df["date"]]
    meta = {"adjusted": adj_used, "has_hl": bool(hcol and lcol), "close_col": ccol,
            "has_volume": bool(vcol), "has_value": bool(vlcol)}
    return df, meta
