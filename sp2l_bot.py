import yfinance as yf
import pandas as pd
import numpy as np
import mplfinance as mpf
import requests
import os
from numba import njit   # اگر نصب نبود، می‌تونی حذفش کنی

# ==================== تنظیمات ====================
BOT_TOKEN = os.getenv('BOT_TOKEN')
CHAT_ID = os.getenv('CHAT_ID')

ACCOUNT_BALANCE = 1000.0
MAX_RISK_PER_TRADE = 100.0

MIN_SPIKE_SIZE = 4.5
SL_BUFFER = 0.7
MAX_BARS_TO_HOLD = 50
MIN_RISK = 1.8
MAX_RISK = 7.5

def fetch_data():
    print("Fetching data...")
    df = yf.download("GC=F", period="5d", interval="1m", progress=False)
    
    if df.empty:
        return df

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.loc[:, ~df.columns.duplicated()]

    if df.index.tz is None:
        df.index = df.index.tz_localize('UTC')
    df.index = df.index.tz_convert('America/New_York')
    
    unique_dates = pd.Series(df.index.date).unique()
    target_date = unique_dates[-2] if len(unique_dates) >= 2 else unique_dates[-1]
        
    df = df[df.index.date == target_date].between_time('08:00', '17:00')
    
    if not all(c in df.columns for c in ['Open', 'High', 'Low', 'Close']):
        return pd.DataFrame()
        
    return df.copy()

def calculate_position_size(entry, sl):
    risk = abs(entry - sl)
    if risk <= 0:
        return 0.0
    return round(MAX_RISK_PER_TRADE / risk, 4)

def simulate_trade_fast(highs, lows, closes, entry_idx, entry, sl, tp, direction, max_bars=50):
    end = min(entry_idx + 1 + max_bars, len(closes))
    
    for j in range(entry_idx + 1, end):
        if direction == 1:  # Buy
            if lows[j] <= sl:
                return sl, j, 'SL', sl - entry
            if highs[j] >= tp:
                return tp, j, 'TP', tp - entry
        else:  # Sell
            if highs[j] >= sl:
                return sl, j, 'SL', entry - sl
            if lows[j] <= tp:
                return tp, j, 'TP', entry - tp
    
    last = end - 1
    pnl = (closes[last] - entry) if direction == 1 else (entry - closes[last])
    return closes[last], last, 'EOD', pnl

def run_sp2l_strategy(df):
    if len(df) < 30:
        return df, [np.nan]*len(df), [np.nan]*len(df), []

    o = df['Open'].values
    h = df['High'].values
    l = df['Low'].values
    c = df['Close'].values
    n = len(df)

    buy_signals = np.full(n, np.nan)
    sell_signals = np.full(n, np.nan)
    trades = []

    i = 8
    last_exit = -20

    while i < n - 15:
        if i - last_exit < 6:
            i += 1
            continue

        # ---------- تشخیص اسپایک صعودی سریع ----------
        # ۳ تا ۵ کندل آخر
        found_bull = False
        for length in (3, 4, 5):
            start = i - length + 1
            if start < 0:
                continue

            # همه صعودی؟
            if not np.all(c[start:i+1] > o[start:i+1]):
                continue

            # Higher Lows تقریباً
            lows_seg = l[start:i+1]
            if not np.all(lows_seg[1:] >= lows_seg[:-1] - 0.15):
                continue

            spike_size = h[start:i+1].max() - l[start:i+1].min()
            if spike_size < MIN_SPIKE_SIZE:
                continue

            # بدنه آخرین کندل نسبتاً قوی
            body = c[i] - o[i]
            rng = h[i] - l[i]
            if rng > 0 and body / rng < 0.45:
                continue

            origin = l[start:i+1].min()
            found_bull = True
            spike_end = i
            break

        if found_bull:
            # دنبال پولبک بگرد (حداکثر ۶ کندل جلوتر)
            for j in range(spike_end + 2, min(spike_end + 8, n - 5)):
                # پولبک: Low پایین‌تر ولی بالاتر از origin + ترجیحاً کندل قرمز
                if l[j] < l[spike_end] and l[j] > origin:
                    entry = c[j]
                    sl = origin - SL_BUFFER
                    risk = entry - sl

                    if MIN_RISK <= risk <= MAX_RISK:
                        tp = entry + spike_size * 0.85
                        if tp - entry > risk * 2.2:
                            tp = entry + risk * 1.7

                        exit_p, exit_idx, result, pnl_pts = simulate_trade_fast(
                            h, l, c, j, entry, sl, tp, direction=1
                        )

                        size = calculate_position_size(entry, sl)
                        pnl = round(pnl_pts * size, 2)

                        buy_signals[j] = entry
                        trades.append({
                            'Type': '🟢 Buy',
                            'EntryTime': df.index[j].strftime('%H:%M'),
                            'ExitTime': df.index[exit_idx].strftime('%H:%M'),
                            'Entry': round(entry, 2),
                            'SL': round(sl, 2),
                            'TP': round(tp, 2),
                            'Exit': round(exit_p, 2),
                            'Result': result,
                            'SpikeSize': round(spike_size, 2),
                            'PnL_$': pnl
                        })
                        last_exit = exit_idx
                        i = exit_idx + 1
                        break
            else:
                i += 1
            continue

        # ---------- تشخیص اسپایک نزولی سریع ----------
        found_bear = False
        for length in (3, 4, 5):
            start = i - length + 1
            if start < 0:
                continue

            if not np.all(c[start:i+1] < o[start:i+1]):
                continue

            highs_seg = h[start:i+1]
            if not np.all(highs_seg[1:] <= highs_seg[:-1] + 0.15):
                continue

            spike_size = h[start:i+1].max() - l[start:i+1].min()
            if spike_size < MIN_SPIKE_SIZE:
                continue

            body = o[i] - c[i]
            rng = h[i] - l[i]
            if rng > 0 and body / rng < 0.45:
                continue

            origin = h[start:i+1].max()
            found_bear = True
            spike_end = i
            break

        if found_bear:
            for j in range(spike_end + 2, min(spike_end + 8, n - 5)):
                if h[j] > h[spike_end] and h[j] < origin:
                    entry = c[j]
                    sl = origin + SL_BUFFER
                    risk = sl - entry

                    if MIN_RISK <= risk <= MAX_RISK:
                        tp = entry - spike_size * 0.85
                        if entry - tp > risk * 2.2:
                            tp = entry - risk * 1.7

                        exit_p, exit_idx, result, pnl_pts = simulate_trade_fast(
                            h, l, c, j, entry, sl, tp, direction=-1
                        )

                        size = calculate_position_size(entry, sl)
                        pnl = round(pnl_pts * size, 2)

                        sell_signals[j] = entry
                        trades.append({
                            'Type': '🔴 Sell',
                            'EntryTime': df.index[j].strftime('%H:%M'),
                            'ExitTime': df.index[exit_idx].strftime('%H:%M'),
                            'Entry': round(entry, 2),
                            'SL': round(sl, 2),
                            'TP': round(tp, 2),
                            'Exit': round(exit_p, 2),
                            'Result': result,
                            'SpikeSize': round(spike_size, 2),
                            'PnL_$': pnl
                        })
                        last_exit = exit_idx
                        i = exit_idx + 1
                        break
            else:
                i += 1
            continue

        i += 1

    return df, buy_signals.tolist(), sell_signals.tolist(), trades

def calculate_metrics(trades):
    if not trades:
        return dict(total_trades=0, wins=0, losses=0, win_rate=0, total_pnl=0,
                    profit_factor=0, avg_win=0, avg_loss=0, max_dd=0,
                    expectancy=0, final_balance=ACCOUNT_BALANCE, return_pct=0)

    pnls = [t['PnL_$'] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]

    total_pnl = sum(pnls)
    win_rate = len(wins) / len(trades) * 100

    gross_profit = sum(wins) if wins else 0
    gross_loss = abs(sum(losses)) if losses else 1
    pf = gross_profit / gross_loss if gross_loss else float('inf')

    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0

    equity = np.cumsum([ACCOUNT_BALANCE] + pnls)
    peak = np.maximum.accumulate(equity)
    max_dd = np.max(peak - equity)

    expectancy = (win_rate/100 * avg_win) + ((1 - win_rate/100) * avg_loss)

    return {
        'total_trades': len(trades),
        'wins': len(wins),
        'losses': len(losses),
        'win_rate': round(win_rate, 1),
        'total_pnl': round(total_pnl, 2),
        'profit_factor': round(pf, 2) if pf != float('inf') else "∞",
        'avg_win': round(avg_win, 2),
        'avg_loss': round(avg_loss, 2),
        'max_dd': round(max_dd, 2),
        'expectancy': round(expectancy, 2),
        'final_balance': round(ACCOUNT_BALANCE + total_pnl, 2),
        'return_pct': round(total_pnl / ACCOUNT_BALANCE * 100, 2)
    }

def generate_chart_and_report(df, buy_signals, sell_signals, trades):
    chart_filename = "sp2l_report.png"
    
    apds = []
    if np.any(~np.isnan(sell_signals)):
        apds.append(mpf.make_addplot(sell_signals, type='scatter', markersize=100, marker='v', color='red'))
    if np.any(~np.isnan(buy_signals)):
        apds.append(mpf.make_addplot(buy_signals, type='scatter', markersize=100, marker='^', color='green'))

    date_str = df.index[0].strftime('%Y-%m-%d')

    mpf.plot(df, type='candle', style='yahoo', addplot=apds,
             title=f"XAUUSD SP2L Fast - {date_str}",
             savefig=chart_filename, figsize=(13, 6), tight_layout=True)

    m = calculate_metrics(trades)

    report = f"""📊 **SP2L نسخه سریع و بهینه**
📅 {date_str} | سشن نیویورک

💰 بالانس: {ACCOUNT_BALANCE}$ | ریسک: {MAX_RISK_PER_TRADE}$
📏 حداقل اسپایک: {MIN_SPIKE_SIZE}$

📈 نتایج
• معاملات: {m['total_trades']} (برد {m['wins']} | باخت {m['losses']})
• Win Rate: {m['win_rate']}%
• سود/ضرر: {m['total_pnl']}$ ({m['return_pct']}%)
• بالانس نهایی: {m['final_balance']}$

⚠️ ریسک
• Profit Factor: {m['profit_factor']}
• متوسط سود: {m['avg_win']}$ | متوسط ضرر: {m['avg_loss']}$
• Max DD: {m['max_dd']}$
• Expectancy: {m['expectancy']}$
"""

    if trades:
        report += "\n📋 جزئیات\n"
        for i, t in enumerate(trades, 1):
            emoji = "✅" if t['PnL_$'] > 0 else "❌"
            report += f"{i}. {t['Type']} {t['EntryTime']}→{t['ExitTime']} {t['Result']} | Spike {t['SpikeSize']} → {emoji} {t['PnL_$']}$\n"

    return chart_filename, report

def send_to_telegram(image_path, text):
    if not BOT_TOKEN or not CHAT_ID:
        print(text)
        return
    try:
        with open(image_path, 'rb') as f:
            requests.post(f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
                          data={'chat_id': CHAT_ID, 'caption': text[:1000], 'parse_mode': 'Markdown'},
                          files={'photo': f})
        print("✅ ارسال شد")
    except Exception as e:
        print("Telegram error:", e)

if __name__ == "__main__":
    df = fetch_data()
    if not df.empty:
        print(f"داده آماده: {len(df)} کندل")
        df, buys, sells, trades = run_sp2l_strategy(df)
        chart, report = generate_chart_and_report(df, buys, sells, trades)
        print(report)
        send_to_telegram(chart, report)
    else:
        print("داده‌ای دریافت نشد")
