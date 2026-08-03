import os
import numpy as np
import pandas as pd
import yfinance as yf
import requests
from scipy import stats as scistats
import ta
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

TICKER = "GC=F"


def fetch_4h_data():
    """
    داده ساعتی می‌گیریم و به تایم‌فریم ۴ ساعته resample می‌کنیم
    (یاهو فایننس مستقیماً اینتروال ۴ ساعته نمی‌ده)
    """
    print("Fetching hourly data and resampling to 4H...")
    df = yf.download(TICKER, period="90d", interval="60m", progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df.dropna(inplace=True)

    df_4h = df.resample("4h").agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum"
    }).dropna()

    if len(df_4h) < 60:
        raise RuntimeError("داده کافی برای محاسبه اندیکاتورها روی تایم‌فریم ۴ ساعته وجود ندارد")

    return df_4h


def compute_indicators(df):
    df = df.copy()

    # میانگین‌های متحرک
    df["SMA20"] = df["Close"].rolling(20).mean()
    df["SMA50"] = df["Close"].rolling(50).mean()
    df["SMA200"] = df["Close"].rolling(200).mean()
    df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
    df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()

    # RSI
    df["RSI14"] = ta.momentum.RSIIndicator(df["Close"], window=14).rsi()

    # MACD
    macd = ta.trend.MACD(df["Close"], window_slow=26, window_fast=12, window_sign=9)
    df["MACD"] = macd.macd()
    df["MACD_signal"] = macd.macd_signal()
    df["MACD_hist"] = macd.macd_diff()

    # استوکاستیک
    stoch = ta.momentum.StochasticOscillator(df["High"], df["Low"], df["Close"], window=14, smooth_window=3)
    df["Stoch_K"] = stoch.stoch()
    df["Stoch_D"] = stoch.stoch_signal()

    # ADX
    adx = ta.trend.ADXIndicator(df["High"], df["Low"], df["Close"], window=14)
    df["ADX"] = adx.adx()
    df["DI_plus"] = adx.adx_pos()
    df["DI_minus"] = adx.adx_neg()

    # بولینگر باند
    bb = ta.volatility.BollingerBands(df["Close"], window=20, window_dev=2)
    df["BB_upper"] = bb.bollinger_hband()
    df["BB_lower"] = bb.bollinger_lband()
    df["BB_percent"] = bb.bollinger_pband()

    # ATR
    df["ATR14"] = ta.volatility.AverageTrueRange(df["High"], df["Low"], df["Close"], window=14).average_true_range()

    # ایچیموکو
    ichimoku = ta.trend.IchimokuIndicator(df["High"], df["Low"], window1=9, window2=26, window3=52)
    df["Tenkan"] = ichimoku.ichimoku_conversion_line()
    df["Kijun"] = ichimoku.ichimoku_base_line()
    df["SenkouA"] = ichimoku.ichimoku_a()
    df["SenkouB"] = ichimoku.ichimoku_b()
    df["Chikou"] = df["Close"].shift(-26)

    return df


def statistical_analysis(df):
    returns = df["Close"].pct_change().dropna()
    recent_returns = returns.tail(100)

    price = df["Close"].iloc[-1]
    ma_window = df["Close"].tail(50)
    z_score = (price - ma_window.mean()) / ma_window.std()

    stats_summary = {
        "mean_return_pct": recent_returns.mean() * 100,
        "std_return_pct": recent_returns.std() * 100,
        "skewness": scistats.skew(recent_returns),
        "kurtosis": scistats.kurtosis(recent_returns),
        "z_score": z_score,
    }
    return stats_summary


def evaluate_signals(df):
    latest = df.iloc[-1]
    signals = {}
    score = 0

    # قیمت نسبت به SMA200 و SMA50
    if latest["Close"] > latest["SMA200"]:
        signals["روند بلندمدت (SMA200)"] = "🟢 صعودی"
        score += 1
    else:
        signals["روند بلندمدت (SMA200)"] = "🔴 نزولی"
        score -= 1

    if latest["Close"] > latest["SMA50"]:
        signals["روند میان‌مدت (SMA50)"] = "🟢 صعودی"
        score += 1
    else:
        signals["روند میان‌مدت (SMA50)"] = "🔴 نزولی"
        score -= 1

    # کراس EMA کوتاه‌مدت
    if latest["EMA9"] > latest["EMA21"]:
        signals["کراس EMA9/EMA21"] = "🟢 صعودی"
        score += 1
    else:
        signals["کراس EMA9/EMA21"] = "🔴 نزولی"
        score -= 1

    # RSI
    rsi = latest["RSI14"]
    if rsi > 70:
        signals["RSI"] = f"🔴 اشباع خرید ({rsi:.1f})"
        score -= 1
    elif rsi < 30:
        signals["RSI"] = f"🟢 اشباع فروش ({rsi:.1f})"
        score += 1
    elif rsi > 50:
        signals["RSI"] = f"🟢 مثبت ({rsi:.1f})"
        score += 0.5
    else:
        signals["RSI"] = f"🔴 منفی ({rsi:.1f})"
        score -= 0.5

    # MACD
    if latest["MACD_hist"] > 0:
        signals["MACD"] = "🟢 مومنتوم صعودی"
        score += 1
    else:
        signals["MACD"] = "🔴 مومنتوم نزولی"
        score -= 1

    # استوکاستیک
    stoch_k = latest["Stoch_K"]
    if stoch_k > 80:
        signals["استوکاستیک"] = f"🔴 اشباع خرید ({stoch_k:.1f})"
        score -= 0.5
    elif stoch_k < 20:
        signals["استوکاستیک"] = f"🟢 اشباع فروش ({stoch_k:.1f})"
        score += 0.5
    else:
        signals["استوکاستیک"] = f"⚪ خنثی ({stoch_k:.1f})"

    # ADX (قدرت روند)
    adx_val = latest["ADX"]
    if adx_val > 25:
        trend_dir = "صعودی" if latest["DI_plus"] > latest["DI_minus"] else "نزولی"
        signals["ADX (قدرت روند)"] = f"💪 روند قوی {trend_dir} (ADX={adx_val:.1f})"
        score += 1 if trend_dir == "صعودی" else -1
    else:
        signals["ADX (قدرت روند)"] = f"⚪ روند ضعیف/رنج (ADX={adx_val:.1f})"

    # بولینگر باند
    bb_pct = latest["BB_percent"]
    if bb_pct > 1:
        signals["بولینگر باند"] = "🔴 بالای باند بالایی (اشباع خرید)"
        score -= 0.5
    elif bb_pct < 0:
        signals["بولینگر باند"] = "🟢 پایین باند پایینی (اشباع فروش)"
        score += 0.5
    else:
        signals["بولینگر باند"] = f"⚪ داخل باند ({bb_pct*100:.0f}%)"

    # ایچیموکو - موقعیت قیمت نسبت به ابر
    cloud_top = max(latest["SenkouA"], latest["SenkouB"])
    cloud_bottom = min(latest["SenkouA"], latest["SenkouB"])
    if latest["Close"] > cloud_top:
        signals["ایچیموکو (موقعیت نسبت به ابر)"] = "🟢 بالای ابر (صعودی)"
        score += 1
    elif latest["Close"] < cloud_bottom:
        signals["ایچیموکو (موقعیت نسبت به ابر)"] = "🔴 پایین ابر (نزولی)"
        score -= 1
    else:
        signals["ایچیموکو (موقعیت نسبت به ابر)"] = "⚪ داخل ابر (بلاتکلیف)"

    # ایچیموکو - کراس تنکان/کیجون
    if latest["Tenkan"] > latest["Kijun"]:
        signals["ایچیموکو (تنکان/کیجون)"] = "🟢 تنکان بالای کیجون"
        score += 0.5
    else:
        signals["ایچیموکو (تنکان/کیجون)"] = "🔴 تنکان پایین کیجون"
        score -= 0.5

    return signals, score


def overall_trend_label(score, max_score=9.5):
    normalized = score / max_score * 100
    if normalized >= 40:
        label = "🟢 صعودی قوی"
    elif normalized >= 15:
        label = "🟢 صعودی"
    elif normalized <= -40:
        label = "🔴 نزولی قوی"
    elif normalized <= -15:
        label = "🔴 نزولی"
    else:
        label = "🟡 خنثی / بدون سیگنال قوی"
    return label, normalized


def build_message(df, stats_summary, signals, score):
    latest = df.iloc[-1]
    price = latest["Close"]
    trend_label, strength = overall_trend_label(score)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")

    lines = [
        "🥇 <b>تحلیل تکنیکال کامل طلا (XAUUSD)</b>",
        "تایم‌فریم: ۴ ساعته",
        f"زمان گزارش: {now_str}\n",
        f"💰 قیمت فعلی: ${price:,.2f}\n",
        "<b>📊 میانگین‌های متحرک:</b>",
        f"SMA20: ${latest['SMA20']:,.2f} | SMA50: ${latest['SMA50']:,.2f} | SMA200: ${latest['SMA200']:,.2f}",
        f"EMA9: ${latest['EMA9']:,.2f} | EMA21: ${latest['EMA21']:,.2f}\n",
        "<b>📈 سیگنال‌های اندیکاتورها:</b>",
    ]

    for name, val in signals.items():
        lines.append(f"• {name}: {val}")

    lines.append("\n<b>☁️ سطوح ایچیموکو:</b>")
    lines.append(f"Tenkan: ${latest['Tenkan']:,.2f} | Kijun: ${latest['Kijun']:,.2f}")
    lines.append(f"Senkou A: ${latest['SenkouA']:,.2f} | Senkou B: ${latest['SenkouB']:,.2f}")

    lines.append("\n<b>📐 تحلیل آماری بازده (۱۰۰ کندل اخیر):</b>")
    lines.append(f"میانگین بازده: {stats_summary['mean_return_pct']:+.3f}%")
    lines.append(f"انحراف معیار: {stats_summary['std_return_pct']:.3f}%")
    lines.append(f"چولگی: {stats_summary['skewness']:.2f} | کشیدگی: {stats_summary['kurtosis']:.2f}")
    lines.append(f"z-score قیمت نسبت به ۵۰ کندل اخیر: {stats_summary['z_score']:+.2f}")

    lines.append(f"\n<b>🧭 جمع‌بندی روند کلی:</b> {trend_label}")
    lines.append(f"قدرت سیگنال ترکیبی: {strength:+.0f}%")

    lines.append("\n⚠️ این تحلیل صرفاً بر پایه اندیکاتورهای تکنیکال است و توصیه سرمایه‌گذاری محسوب نمی‌شود.")
    lines.append("\n📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>")

    return "\n".join(lines)


def send_message_to_telegram(text):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True
    }
    r = requests.post(url, data=payload)
    if r.status_code != 200:
        print("Telegram API error response:", r.text)
    r.raise_for_status()


def main():
    print("🚀 Starting 4H gold technical analysis...")
    df = fetch_4h_data()
    df = compute_indicators(df)
    df = df.dropna()

    stats_summary = statistical_analysis(df)
    signals, score = evaluate_signals(df)

    message = build_message(df, stats_summary, signals, score)
    send_message_to_telegram(message)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
