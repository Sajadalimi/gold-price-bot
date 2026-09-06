#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Back To Breakeven (BTB) — XAUUSD NY Session Agent
====================================================
پیاده‌سازی استراتژی "بازگشت به سربه‌سر / شکست" (Back To Breakeven) روی انس
جهانی طلا (GC=F) در سشن نیویورک، با ۶ حالت استاندارد ورود که کاربر تعریف
کرده. هر روز صبح، نتایج معاملات (فرضی/بک‌تست‌شده) روز قبل را به همراه آمار
تجمعی (all-time) هر ۶ حالت به تلگرام می‌فرستد تا مشخص شود کدام حالت (اگر
اصلاً هیچ‌کدام) روی این نماد و این تایم‌فریم واقعاً "کار می‌کند".

⚠️ هشدار مهم (لطفاً قبل از استفاده واقعی بخوانید):
    ریسک ۱۰٪ در هر معامله بسیار بالا و از نظر مدیریت سرمایه به‌شدت خطرناک
    است. مثلاً ۵ باخت متوالی ≈ ۴۱٪ افت حساب، و ۱۰ باخت متوالی ≈ ۶۵٪ افت
    حساب (فارغ از این‌که استراتژی به‌طور میانگین سودده باشد یا نه). این
    اسکریپت دقیقاً طبق پارامترهای درخواستی نوشته شده، اما بخش "بیشترین افت"
    (Max Drawdown) در گزارش را حتماً هر روز نگاه کنید.

⚠️ این یک شبیه‌سازی/بک‌تست آماری روی داده تاریخی ۵ دقیقه‌ای GC=F است، نه
    اجرای واقعی معامله و نه توصیه سرمایه‌گذاری.

ENV VARS مورد نیاز:
    BOT_TOKEN   -> توکن ربات تلگرام
    CHAT_ID     -> چت/کانال مقصد
"""

import os
import sys
import json
import warnings
from pathlib import Path
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import yfinance as yf
import requests

warnings.filterwarnings("ignore")

# ============================================================
# CONFIG
# ============================================================

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

TICKER = "GC=F"
INTERVAL = "5m"
FETCH_PERIOD = "7d"          # yfinance limit for 5m data

NY_TZ = "America/New_York"
SESSION_START = "08:00"      # سشن نیویورک (شامل قبل از بازگشایی رسمی)
SESSION_END = "17:00"

ACCOUNT_BALANCE = 10_000.0
MAX_RISK_PER_TRADE_PCT = 0.10   # طبق درخواست کاربر: ۱۰٪ ریسک هر معامله

# --- پارامترهای تشخیص ساختار ---
PIVOT_LEFT = 4
PIVOT_RIGHT = 4
MIN_BODY_RATIO = 0.45        # حداقل نسبت بدنه به رنج کندل شکست
MIN_BREAK_ATR_MULT = 0.25    # حداقل میزان عبور از سطح، به نسبت ATR
PULLBACK_MAX_BARS = 10       # حداکثر تعداد کندل انتظار برای پولبک
FILL_SEARCH_MAX_BARS = 8     # حداکثر کندل جستجو برای پر شدن سفارش هر مود
MAX_HOLD_BARS = 60           # حداکثر کندل نگه‌داشتن معامله باز (≈۵ ساعت)
RR_TARGET = 2.0              # نسبت ریسک به ریوارد هدف (۱:۲)
SL_BUFFER_ATR_MULT = 0.15    # بافر اضافه برای حد ضرر پشت سوینگ

DATA_DIR = Path(__file__).resolve().parent / "data"
DATA_DIR.mkdir(exist_ok=True)
TRADE_LOG_PATH = DATA_DIR / "btb_trade_log.csv"

ENTRY_MODES = {
    1: "Limit @ Breakeven (کلوز کندل شکست)",
    2: "Stop بالای/پایین کندل برگشتی",
    3: "Market بعد از بسته‌شدن کندل برگشتی",
    4: "Limit @ سطح کلیدی شکسته‌شده",
    5: "Stop روی سقف/کف کندل شکست",
    6: "Market با تأییدیه پرایس‌اکشن",
}


# ============================================================
# 1. DATA
# ============================================================

def fetch_session_data():
    """۵ دقیقه‌ای GC=F می‌گیرد و به تایم‌زون نیویورک تبدیل می‌کند."""
    df = yf.download(TICKER, period=FETCH_PERIOD, interval=INTERVAL, progress=False)
    if df.empty:
        raise RuntimeError("داده‌ای از yfinance دریافت نشد")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()

    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df.index = df.index.tz_convert(NY_TZ)
    return df


def get_previous_session(df):
    """آخرین روز معاملاتی کامل قبل از امروز را استخراج می‌کند (سشن نیویورک)."""
    unique_dates = sorted(pd.Series(df.index.date).unique())
    today = datetime.now().astimezone(df.index.tz).date()
    past_dates = [d for d in unique_dates if d < today]
    if not past_dates:
        raise RuntimeError("هیچ روز معاملاتی کاملی قبل از امروز پیدا نشد")
    target_date = past_dates[-1]

    day_df = df[pd.Series(df.index.date, index=df.index) == target_date]
    day_df = day_df.between_time(SESSION_START, SESSION_END)

    # کمی داده قبل از سشن هم نگه می‌داریم تا سوینگ‌های اولیه قابل شناسایی باشند
    context_start = day_df.index.min() - timedelta(hours=6) if not day_df.empty else None
    context_df = df[(df.index >= context_start) & (df.index <= day_df.index.max())] if context_start is not None else day_df

    return target_date, day_df, context_df


# ============================================================
# 2. STRUCTURE: PIVOTS, ATR
# ============================================================

def compute_atr(df, period=14):
    high, low, close = df["High"], df["Low"], df["Close"]
    tr = pd.concat([
        high - low,
        (high - close.shift()).abs(),
        (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=1).mean()


def find_swing_pivots(df, left=PIVOT_LEFT, right=PIVOT_RIGHT):
    highs, lows = df["High"].values, df["Low"].values
    n = len(df)
    pivots = []
    for i in range(left, n - right):
        window_h = highs[i - left:i + right + 1]
        window_l = lows[i - left:i + right + 1]
        if highs[i] == window_h.max():
            pivots.append({"idx": i, "date": df.index[i], "price": float(highs[i]), "type": "HIGH"})
        if lows[i] == window_l.min():
            pivots.append({"idx": i, "date": df.index[i], "price": float(lows[i]), "type": "LOW"})
    return sorted(pivots, key=lambda p: p["idx"])


# ============================================================
# 3. BREAKOUT + PULLBACK DETECTION
# ============================================================

def detect_setups(df, pivots, atr):
    """هر شکست معتبر + پولبک بعدش را به‌عنوان یک ستاپ برمی‌گرداند."""
    setups = []
    o, h, l, c = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values
    n = len(df)

    recent_high_pivots = [p for p in pivots if p["type"] == "HIGH"]
    recent_low_pivots = [p for p in pivots if p["type"] == "LOW"]

    used_levels = set()

    for i in range(1, n):
        atr_i = atr.iloc[i] if not pd.isna(atr.iloc[i]) else atr.mean()
        body = abs(c[i] - o[i])
        rng = h[i] - l[i]
        body_ratio = body / rng if rng > 0 else 0
        if body_ratio < MIN_BODY_RATIO:
            continue

        # ---- شکست صعودی: بالاتر از آخرین سوینگ‌های سقف ----
        candidate_highs = [p for p in recent_high_pivots if p["idx"] < i]
        if candidate_highs:
            level = candidate_highs[-1]
            key = ("UP", level["idx"])
            if key not in used_levels and c[i] > level["price"] + MIN_BREAK_ATR_MULT * atr_i and c[i] > o[i]:
                # origin = آخرین سوینگ کف قبل از شکست (برای اعتبارسنجی/SL)
                origin_candidates = [p for p in recent_low_pivots if level["idx"] > p["idx"]] or \
                                     [p for p in recent_low_pivots if p["idx"] < i]
                if origin_candidates:
                    origin = origin_candidates[-1]["price"]
                else:
                    origin = float(l[max(0, i - 20):i].min())

                setup = find_pullback(df, i, "UP", level["price"], origin, atr_i)
                if setup:
                    used_levels.add(key)
                    setups.append(setup)

        # ---- شکست نزولی: پایین‌تر از آخرین سوینگ‌های کف ----
        candidate_lows = [p for p in recent_low_pivots if p["idx"] < i]
        if candidate_lows:
            level = candidate_lows[-1]
            key = ("DOWN", level["idx"])
            if key not in used_levels and c[i] < level["price"] - MIN_BREAK_ATR_MULT * atr_i and c[i] < o[i]:
                origin_candidates = [p for p in recent_high_pivots if level["idx"] > p["idx"]] or \
                                     [p for p in recent_high_pivots if p["idx"] < i]
                if origin_candidates:
                    origin = origin_candidates[-1]["price"]
                else:
                    origin = float(h[max(0, i - 20):i].max())

                setup = find_pullback(df, i, "DOWN", level["price"], origin, atr_i)
                if setup:
                    used_levels.add(key)
                    setups.append(setup)

    return setups


def find_pullback(df, breakout_idx, direction, key_level, origin, atr_i):
    """بعد از شکست، دنبال اولین کندل پولبک معتبر (بدون ابطال ساختار) می‌گردد."""
    o, h, l, c = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values
    n = len(df)
    breakout_close = c[breakout_idx]
    breakout_high = h[breakout_idx]
    breakout_low = l[breakout_idx]

    end = min(breakout_idx + 1 + PULLBACK_MAX_BARS, n)
    for j in range(breakout_idx + 1, end):
        if direction == "UP":
            invalidated = l[j] <= origin
            is_pullback = l[j] < h[breakout_idx] and c[j] < c[breakout_idx]
        else:
            invalidated = h[j] >= origin
            is_pullback = h[j] > l[breakout_idx] and c[j] > c[breakout_idx]

        if invalidated:
            return None  # ساختار ابطال شد، ستاپ بی‌اعتبار

        if is_pullback:
            return {
                "breakout_idx": breakout_idx,
                "breakout_date": df.index[breakout_idx],
                "direction": direction,
                "key_level": key_level,
                "breakeven_level": breakout_close,
                "breakout_high": breakout_high,
                "breakout_low": breakout_low,
                "origin": origin,
                "pullback_idx": j,
                "pullback_date": df.index[j],
                "pullback_high": h[j],
                "pullback_low": l[j],
                "pullback_close": c[j],
                "atr": atr_i,
            }
    return None


# ============================================================
# 4. ENTRY MODES + SIMULATION
# ============================================================

def mode_entry_price(mode, setup):
    d = setup["direction"]
    if mode == 1:
        return setup["breakeven_level"]
    if mode == 2:
        return setup["pullback_high"] if d == "UP" else setup["pullback_low"]
    if mode == 3:
        return setup["pullback_close"]
    if mode == 4:
        return setup["key_level"]
    if mode == 5:
        return setup["breakout_high"] if d == "UP" else setup["breakout_low"]
    if mode == 6:
        return setup["pullback_close"]
    raise ValueError(mode)


def mode_order_type(mode):
    # limit / stop / market — تعیین می‌کند فیل‌شدن سفارش چطور چک شود
    return {1: "limit", 2: "stop", 3: "market", 4: "limit", 5: "stop", 6: "market"}[mode]


def price_action_confirmation(df, idx):
    """تشخیص ساده کندل تأییدیه (انگالفینگ) روی کندل پولبک برای مود ۶."""
    o, h, l, c = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values
    if idx < 1:
        return False
    prev_body = abs(c[idx - 1] - o[idx - 1])
    cur_body = abs(c[idx] - o[idx])
    engulfing = cur_body > prev_body * 1.1
    return engulfing


def simulate_mode(df, setup, mode, risk_dollar):
    d = setup["direction"]
    dirn = 1 if d == "UP" else -1
    o, h, l, c = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values
    n = len(df)
    atr_i = setup["atr"]
    pb_idx = setup["pullback_idx"]

    if mode == 6 and not price_action_confirmation(df, pb_idx):
        return {"mode": mode, "status": "NO_CONFIRMATION"}

    order_type = mode_order_type(mode)
    entry_price = mode_entry_price(mode, setup)

    fill_idx = None
    search_end = min(pb_idx + 1 + FILL_SEARCH_MAX_BARS, n)
    search_start = pb_idx if order_type == "market" else pb_idx + 1

    if order_type == "market":
        fill_idx = pb_idx
        entry_price = c[pb_idx]
    else:
        for k in range(search_start, search_end):
            if order_type == "limit":
                touched = (l[k] <= entry_price <= h[k])
            else:  # stop
                touched = (h[k] >= entry_price) if dirn == 1 else (l[k] <= entry_price)
            if touched:
                fill_idx = k
                break

    if fill_idx is None:
        return {"mode": mode, "status": "NOT_FILLED"}

    # --- SL / TP ---
    sl_buffer = SL_BUFFER_ATR_MULT * atr_i
    if dirn == 1:
        sl = setup["origin"] - sl_buffer
    else:
        sl = setup["origin"] + sl_buffer

    risk_dist = abs(entry_price - sl)
    if risk_dist <= 0:
        return {"mode": mode, "status": "INVALID_RISK"}

    tp = entry_price + dirn * risk_dist * RR_TARGET
    units = risk_dollar / risk_dist  # اندازه پوزیشن ($ به‌ازای هر واحد قیمت)

    moved_to_be = False
    end_bar = min(fill_idx + 1 + MAX_HOLD_BARS, n)

    for k in range(fill_idx + 1, end_bar):
        # انتقال به سربه‌سر بعد از رسیدن به ۱R
        if not moved_to_be:
            if dirn == 1 and h[k] >= entry_price + risk_dist:
                sl = entry_price
                moved_to_be = True
            elif dirn == -1 and l[k] <= entry_price - risk_dist:
                sl = entry_price
                moved_to_be = True

        if dirn == 1:
            if l[k] <= sl:
                exit_price, result = sl, ("BE" if moved_to_be and sl == entry_price else "SL")
                pnl = (exit_price - entry_price) * units
                return _trade_result(mode, entry_price, sl, tp, exit_price, result, pnl, setup, k)
            if h[k] >= tp:
                exit_price, result = tp, "TP"
                pnl = (exit_price - entry_price) * units
                return _trade_result(mode, entry_price, sl, tp, exit_price, result, pnl, setup, k)
        else:
            if h[k] >= sl:
                exit_price, result = sl, ("BE" if moved_to_be and sl == entry_price else "SL")
                pnl = (entry_price - exit_price) * units
                return _trade_result(mode, entry_price, sl, tp, exit_price, result, pnl, setup, k)
            if l[k] <= tp:
                exit_price, result = tp, "TP"
                pnl = (entry_price - exit_price) * units
                return _trade_result(mode, entry_price, sl, tp, exit_price, result, pnl, setup, k)

    # اگر تا انتهای بازه بسته نشد -> بستن در آخرین قیمت موجود (EOD)
    last_k = end_bar - 1
    exit_price = c[last_k]
    pnl = (exit_price - entry_price) * units * dirn
    return _trade_result(mode, entry_price, sl, tp, exit_price, "EOD", pnl, setup, last_k)


def _trade_result(mode, entry, sl, tp, exit_price, result, pnl, setup, exit_idx):
    return {
        "mode": mode,
        "status": "TRADED",
        "direction": setup["direction"],
        "entry": round(entry, 2),
        "sl": round(sl, 2),
        "tp": round(tp, 2),
        "exit": round(exit_price, 2),
        "result": result,
        "pnl": round(pnl, 2),
        "breakout_time": setup["breakout_date"],
        "exit_idx": exit_idx,
    }


def run_all_setups(df, setups, risk_dollar):
    all_trades = []
    for setup in setups:
        for mode in ENTRY_MODES:
            res = simulate_mode(df, setup, mode, risk_dollar)
            res["setup_key_level"] = setup["key_level"]
            all_trades.append(res)
    return all_trades


# ============================================================
# 5. LOGGING (persisted CSV for cumulative all-time stats)
# ============================================================

def load_trade_log():
    if TRADE_LOG_PATH.exists():
        return pd.read_csv(TRADE_LOG_PATH, parse_dates=["breakout_time"])
    return pd.DataFrame(columns=[
        "session_date", "breakout_time", "mode", "direction", "status",
        "entry", "sl", "tp", "exit", "result", "pnl"
    ])


def append_trades_to_log(session_date, trades):
    rows = []
    for t in trades:
        if t.get("status") != "TRADED":
            rows.append({
                "session_date": session_date, "breakout_time": t.get("breakout_time", pd.NaT),
                "mode": t["mode"], "direction": t.get("direction"), "status": t["status"],
                "entry": None, "sl": None, "tp": None, "exit": None, "result": None, "pnl": 0.0,
            })
            continue
        rows.append({
            "session_date": session_date, "breakout_time": t["breakout_time"], "mode": t["mode"],
            "direction": t["direction"], "status": t["status"], "entry": t["entry"], "sl": t["sl"],
            "tp": t["tp"], "exit": t["exit"], "result": t["result"], "pnl": t["pnl"],
        })
    log = load_trade_log()
    log = pd.concat([log, pd.DataFrame(rows)], ignore_index=True)
    log.to_csv(TRADE_LOG_PATH, index=False)
    return log


def compute_mode_stats(log, mode):
    sub = log[(log["mode"] == mode) & (log["status"] == "TRADED")]
    if sub.empty:
        return None
    wins = sub[sub["pnl"] > 0]
    losses = sub[sub["pnl"] <= 0]
    total_pnl = sub["pnl"].sum()
    win_rate = len(wins) / len(sub) * 100
    avg_win = wins["pnl"].mean() if len(wins) else 0
    avg_loss = losses["pnl"].mean() if len(losses) else 0
    expectancy = (win_rate / 100 * avg_win) + ((1 - win_rate / 100) * avg_loss)

    equity = ACCOUNT_BALANCE + sub["pnl"].cumsum()
    running_max = equity.cummax()
    max_dd_dollar = (equity - running_max).min()
    max_dd_pct = (max_dd_dollar / running_max.loc[running_max.idxmax()]) * 100 if len(running_max) else 0

    return {
        "n": len(sub), "win_rate": win_rate, "total_pnl": total_pnl,
        "avg_win": avg_win, "avg_loss": avg_loss, "expectancy": expectancy,
        "max_dd_dollar": max_dd_dollar, "max_dd_pct": max_dd_pct,
        "final_equity": ACCOUNT_BALANCE + total_pnl,
    }


# ============================================================
# 6. REPORT + TELEGRAM
# ============================================================

def fmt_dollar(x):
    return f"${x:,.2f}"


def build_report(session_date, trades, log):
    lines = []
    lines.append("🥇 <b>گزارش روزانه استراتژی Back To Breakeven | XAUUSD | سشن نیویورک</b>")
    lines.append(f"📅 روز معاملاتی: {session_date}")
    lines.append(f"💰 موجودی فرضی حساب: {fmt_dollar(ACCOUNT_BALANCE)} | ریسک هر معامله: {MAX_RISK_PER_TRADE_PCT*100:.0f}٪")
    lines.append("")

    traded = [t for t in trades if t.get("status") == "TRADED"]
    if not traded:
        lines.append("ℹ️ دیروز هیچ ستاپ معتبر Breakout+Pullback شناسایی نشد (یا هیچ سفارشی پر نشد).")
    else:
        lines.append(f"📌 تعداد ستاپ‌های شناسایی‌شده دیروز: {len(traded) // len(ENTRY_MODES) if len(traded) else 0}")
        lines.append("")
        lines.append("<b>📋 نتایج دیروز به تفکیک حالت ورود:</b>")
        for mode, label in ENTRY_MODES.items():
            mode_trades = [t for t in trades if t["mode"] == mode]
            done = [t for t in mode_trades if t["status"] == "TRADED"]
            not_filled = sum(1 for t in mode_trades if t["status"] in ("NOT_FILLED", "NO_CONFIRMATION"))
            if not done:
                lines.append(f"\n<b>حالت {mode}</b> — {label}\nپر نشد / بدون تریگر: {not_filled}")
                continue
            day_pnl = sum(t["pnl"] for t in done)
            wins = sum(1 for t in done if t["pnl"] > 0)
            arrow = "🟢" if day_pnl > 0 else ("🔴" if day_pnl < 0 else "⚪")
            lines.append(
                f"\n<b>حالت {mode}</b> — {label}\n"
                f"معاملات: {len(done)} (برد {wins}) | سود/ضرر روز: {arrow} {fmt_dollar(day_pnl)}"
            )
            for t in done:
                lines.append(
                    f"   • {t['direction']} | ورود {t['entry']} → خروج {t['exit']} "
                    f"({t['result']}) | {fmt_dollar(t['pnl'])}"
                )

    lines.append("")
    lines.append("━━━━━━━━━━━━━━━━━━━━")
    lines.append("<b>📊 آمار تجمعی (All-Time) هر حالت — این بخش نشان می‌دهد استراتژی واقعاً کار می‌کند یا نه:</b>")

    any_stats = False
    for mode, label in ENTRY_MODES.items():
        stats = compute_mode_stats(log, mode)
        if stats is None:
            continue
        any_stats = True
        verdict = "🟢 مثبت" if stats["expectancy"] > 0 else "🔴 منفی"
        lines.append(
            f"\n<b>حالت {mode}</b> — {label}\n"
            f"تعداد کل معاملات: {stats['n']} | Win Rate: {stats['win_rate']:.1f}٪\n"
            f"سود/زیان تجمعی: {fmt_dollar(stats['total_pnl'])} | Expectancy هر معامله: {fmt_dollar(stats['expectancy'])} ({verdict})\n"
            f"بیشترین افت حساب (Max Drawdown): {fmt_dollar(stats['max_dd_dollar'])} ({stats['max_dd_pct']:.1f}٪)\n"
            f"موجودی فرضی فعلی: {fmt_dollar(stats['final_equity'])}"
        )

    if not any_stats:
        lines.append("\nهنوز داده تجمعی کافی جمع نشده — چند روز دیگر دوباره بررسی کنید.")

    lines.append("")
    lines.append(
        "⚠️ ریسک ۱۰٪ در هر معامله بسیار بالاست. به بخش Max Drawdown بالا دقت کنید — "
        "چند باخت متوالی می‌تواند بخش بزرگی از حساب را از بین ببرد."
    )
    lines.append(
        "⚠️ این گزارش یک شبیه‌سازی آماری روی داده تاریخی ۵ دقیقه‌ای است، نه اجرای واقعی معامله "
        "و توصیه سرمایه‌گذاری محسوب نمی‌شود."
    )

    return "\n".join(lines)


def send_telegram_message(text):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    max_len = 3800
    chunks = []
    while text:
        if len(text) <= max_len:
            chunks.append(text)
            break
        split_at = text.rfind("\n", 0, max_len)
        if split_at == -1:
            split_at = max_len
        chunks.append(text[:split_at])
        text = text[split_at:]

    for chunk in chunks:
        r = requests.post(url, data={
            "chat_id": CHAT_ID, "text": chunk, "parse_mode": "HTML",
            "disable_web_page_preview": True,
        }, timeout=30)
        if r.status_code != 200:
            print("Telegram API error response:", r.text)
        r.raise_for_status()


# ============================================================
# MAIN
# ============================================================

def main():
    print("🚀 Fetching GC=F 5m data...")
    full_df = fetch_session_data()

    print("Extracting previous NY session...")
    session_date, session_df, context_df = get_previous_session(full_df)
    print(f"Session date: {session_date} | session bars: {len(session_df)} | context bars: {len(context_df)}")

    if len(context_df) < 30:
        print("داده کافی برای تحلیل وجود ندارد؛ خروج.")
        sys.exit(0)

    atr = compute_atr(context_df)
    pivots = find_swing_pivots(context_df)

    # فقط شکست‌هایی را بررسی می‌کنیم که کندل شکست‌شان داخل بازه سشن دیروز باشد
    session_start_idx = context_df.index.get_indexer([session_df.index.min()], method="nearest")[0] \
        if len(session_df) else 0

    all_setups = detect_setups(context_df, pivots, atr)
    setups = [s for s in all_setups if s["breakout_idx"] >= session_start_idx]
    print(f"Setups found in session: {len(setups)}")

    risk_dollar = ACCOUNT_BALANCE * MAX_RISK_PER_TRADE_PCT
    trades = run_all_setups(context_df, setups, risk_dollar)

    log = append_trades_to_log(str(session_date), trades)

    report = build_report(session_date, trades, log)
    print("\n" + report.replace("<b>", "").replace("</b>", ""))

    send_telegram_message(report)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
