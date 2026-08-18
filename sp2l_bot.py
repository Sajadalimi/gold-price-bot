import yfinance as yf
import pandas as pd
import numpy as np
import mplfinance as mpf
import requests
import os

# ==================== تنظیمات ====================
BOT_TOKEN = os.getenv('BOT_TOKEN')
CHAT_ID = os.getenv('CHAT_ID')

ACCOUNT_BALANCE = 1000.0
MAX_RISK_PER_TRADE = 100.0
LEVERAGE = 500

# --- پارامترهای استخراج‌شده از ویدیوی SP2L پورصمدی ---
MIN_SPIKE_CANDLES = 3          # حداقل تعداد کندل اسپایک
MAX_SPIKE_CANDLES = 6          # حداکثر عرض اسپایک
MIN_SPIKE_SIZE = 2.5           # حداقل ارتفاع اسپایک (دلار)
SL_BUFFER = 0.6                # بافر پشت مبدأ اسپایک
MAX_BARS_TO_HOLD = 90          # حداکثر نگهداری معامله (دقیقه)
RISK_REWARD_FALLBACK = 1.5     # اگر measured move غیرعادی بود

def fetch_data():
    try:
        print("Fetching data from Yahoo Finance...")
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
            
        df = df[df.index.date == target_date]
        df = df.between_time('08:00', '17:00')
        
        required = ['Open', 'High', 'Low', 'Close']
        if not all(c in df.columns for c in required):
            print("Missing OHLC columns")
            return pd.DataFrame()
            
        return df
    except Exception as e:
        print(f"Error fetching data: {e}")
        return pd.DataFrame()

def calculate_position_size(entry, sl, risk_amount=MAX_RISK_PER_TRADE):
    risk_per_unit = abs(entry - sl)
    if risk_per_unit <= 0:
        return 0.0
    return round(risk_amount / risk_per_unit, 4)

def simulate_trade(df, entry_idx, entry_price, sl_price, tp_price, direction):
    for j in range(entry_idx + 1, min(entry_idx + 1 + MAX_BARS_TO_HOLD, len(df))):
        high = float(df['High'].iloc[j])
        low = float(df['Low'].iloc[j])
        
        if direction == 'Buy':
            if low <= sl_price:
                return sl_price, j, 'SL', sl_price - entry_price
            if high >= tp_price:
                return tp_price, j, 'TP', tp_price - entry_price
        else:
            if high >= sl_price:
                return sl_price, j, 'SL', entry_price - sl_price
            if low <= tp_price:
                return tp_price, j, 'TP', entry_price - tp_price
    
    last_idx = min(entry_idx + MAX_BARS_TO_HOLD, len(df) - 1)
    last_close = float(df['Close'].iloc[last_idx])
    pnl = (last_close - entry_price) if direction == 'Buy' else (entry_price - last_close)
    return last_close, last_idx, 'EOD', pnl

def is_strong_bullish_spike(df, end_idx):
    """
    تشخیص اسپایک صعودی قوی:
    - حداقل ۳ کندل صعودی
    - Higher Lows متوالی
    - ارتفاع مناسب
    - عرض کنترل‌شده
    """
    for length in range(MIN_SPIKE_CANDLES, MAX_SPIKE_CANDLES + 1):
        start = end_idx - length + 1
        if start < 0:
            continue
            
        window = df.iloc[start:end_idx + 1]
        
        # همه کندل‌ها صعودی
        if not all(window['Close'] > window['Open']):
            continue
            
        # Higher Lows
        lows = window['Low'].values
        if not all(lows[i] > lows[i-1] for i in range(1, len(lows))):
            continue
            
        spike_high = window['High'].max()
        spike_low = window['Low'].min()
        spike_size = spike_high - spike_low
        
        if spike_size < MIN_SPIKE_SIZE:
            continue
            
        return True, start, end_idx, float(spike_low), float(spike_size)
    
    return False, None, None, None, None

def is_strong_bearish_spike(df, end_idx):
    """اسپایک نزولی قوی با Lower Highs"""
    for length in range(MIN_SPIKE_CANDLES, MAX_SPIKE_CANDLES + 1):
        start = end_idx - length + 1
        if start < 0:
            continue
            
        window = df.iloc[start:end_idx + 1]
        
        if not all(window['Close'] < window['Open']):
            continue
            
        highs = window['High'].values
        if not all(highs[i] < highs[i-1] for i in range(1, len(highs))):
            continue
            
        spike_high = window['High'].max()
        spike_low = window['Low'].min()
        spike_size = spike_high - spike_low
        
        if spike_size < MIN_SPIKE_SIZE:
            continue
            
        return True, start, end_idx, float(spike_high), float(spike_size)
    
    return False, None, None, None, None

def run_sp2l_strategy(df):
    trades = []
    buy_signals = [np.nan] * len(df)
    sell_signals = [np.nan] * len(df)
    
    if len(df) < 15:
        return df, buy_signals, sell_signals, trades

    i = 5
    while i < len(df) - 10:
        
        # ========== اسپایک صعودی ==========
        is_spike, start_idx, end_idx, origin, spike_size = is_strong_bullish_spike(df, i)
        
        if is_spike:
            found_entry = False
            for j in range(end_idx + 1, min(end_idx + 8, len(df) - 5)):
                # پولبک معتبر: Low پایین‌تر از آخرین کندل اسپایک ولی بالاتر از مبدأ
                if (df['Low'].iloc[j] < df['Low'].iloc[end_idx] and 
                    df['Low'].iloc[j] > origin):
                    
                    entry_price = float(df['Close'].iloc[j])
                    sl_price = origin - SL_BUFFER
                    
                    risk = entry_price - sl_price
                    if risk < 1.0:
                        break
                        
                    # Target = Measured Move (لگ ۲ ≈ لگ ۱)
                    tp_price = entry_price + spike_size
                    
                    # محدودیت اگر measured move خیلی بزرگ شد
                    if (tp_price - entry_price) > risk * 3:
                        tp_price = entry_price + risk * RISK_REWARD_FALLBACK
                    
                    exit_price, exit_idx, result, pnl_points = simulate_trade(
                        df, j, entry_price, sl_price, tp_price, 'Buy'
                    )
                    
                    size = calculate_position_size(entry_price, sl_price)
                    pnl_dollar = pnl_points * size
                    
                    buy_signals[j] = entry_price
                    
                    trades.append({
                        'Type': '🟢 Buy',
                        'EntryTime': df.index[j].strftime('%H:%M'),
                        'ExitTime': df.index[exit_idx].strftime('%H:%M'),
                        'Entry': round(entry_price, 2),
                        'SL': round(sl_price, 2),
                        'TP': round(tp_price, 2),
                        'Exit': round(exit_price, 2),
                        'Result': result,
                        'SpikeSize': round(spike_size, 2),
                        'PnL_Points': round(pnl_points, 2),
                        'Size': size,
                        'PnL_$': round(pnl_dollar, 2),
                        'Risk_$': MAX_RISK_PER_TRADE
                    })
                    
                    i = exit_idx + 1
                    found_entry = True
                    break
            
            if not found_entry:
                i += 1
            continue

        # ========== اسپایک نزولی ==========
        is_spike, start_idx, end_idx, origin, spike_size = is_strong_bearish_spike(df, i)
        
        if is_spike:
            found_entry = False
            for j in range(end_idx + 1, min(end_idx + 8, len(df) - 5)):
                if (df['High'].iloc[j] > df['High'].iloc[end_idx] and 
                    df['High'].iloc[j] < origin):
                    
                    entry_price = float(df['Close'].iloc[j])
                    sl_price = origin + SL_BUFFER
                    
                    risk = sl_price - entry_price
                    if risk < 1.0:
                        break
                        
                    tp_price = entry_price - spike_size
                    
                    if (entry_price - tp_price) > risk * 3:
                        tp_price = entry_price - risk * RISK_REWARD_FALLBACK
                    
                    exit_price, exit_idx, result, pnl_points = simulate_trade(
                        df, j, entry_price, sl_price, tp_price, 'Sell'
                    )
                    
                    size = calculate_position_size(entry_price, sl_price)
                    pnl_dollar = pnl_points * size
                    
                    sell_signals[j] = entry_price
                    
                    trades.append({
                        'Type': '🔴 Sell',
                        'EntryTime': df.index[j].strftime('%H:%M'),
                        'ExitTime': df.index[exit_idx].strftime('%H:%M'),
                        'Entry': round(entry_price, 2),
                        'SL': round(sl_price, 2),
                        'TP': round(tp_price, 2),
                        'Exit': round(exit_price, 2),
                        'Result': result,
                        'SpikeSize': round(spike_size, 2),
                        'PnL_Points': round(pnl_points, 2),
                        'Size': size,
                        'PnL_$': round(pnl_dollar, 2),
                        'Risk_$': MAX_RISK_PER_TRADE
                    })
                    
                    i = exit_idx + 1
                    found_entry = True
                    break
            
            if not found_entry:
                i += 1
            continue
            
        i += 1

    return df, buy_signals, sell_signals, trades

def calculate_metrics(trades, initial_balance=ACCOUNT_BALANCE):
    if not trades:
        return {
            'total_trades': 0, 'wins': 0, 'losses': 0, 'win_rate': 0,
            'total_pnl': 0, 'profit_factor': 0, 'avg_win': 0, 'avg_loss': 0,
            'max_dd': 0, 'expectancy': 0, 'final_balance': initial_balance, 'return_pct': 0
        }
    
    pnls = [t['PnL_$'] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    
    total_pnl = sum(pnls)
    win_rate = len(wins) / len(trades) * 100 if trades else 0
    
    gross_profit = sum(wins) if wins else 0
    gross_loss = abs(sum(losses)) if losses else 1
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    
    equity = [initial_balance]
    for p in pnls:
        equity.append(equity[-1] + p)
    
    peak = equity[0]
    max_dd = 0
    for e in equity:
        if e > peak:
            peak = e
        dd = peak - e
        if dd > max_dd:
            max_dd = dd
    
    expectancy = (win_rate/100 * avg_win) + ((1 - win_rate/100) * avg_loss)
    
    return {
        'total_trades': len(trades),
        'wins': len(wins),
        'losses': len(losses),
        'win_rate': round(win_rate, 1),
        'total_pnl': round(total_pnl, 2),
        'profit_factor': round(profit_factor, 2) if profit_factor != float('inf') else "∞",
        'avg_win': round(avg_win, 2),
        'avg_loss': round(avg_loss, 2),
        'max_dd': round(max_dd, 2),
        'expectancy': round(expectancy, 2),
        'final_balance': round(initial_balance + total_pnl, 2),
        'return_pct': round((total_pnl / initial_balance) * 100, 2)
    }

def generate_chart_and_report(df, buy_signals, sell_signals, trades):
    chart_filename = "sp2l_report.png"
    
    apds = []
    if any(pd.notna(sell_signals)):
        apds.append(mpf.make_addplot(sell_signals, type='scatter', markersize=110, marker='v', color='red'))
    if any(pd.notna(buy_signals)):
        apds.append(mpf.make_addplot(buy_signals, type='scatter', markersize=110, marker='^', color='green'))

    target_date_str = df.index[0].strftime('%Y-%m-%d') if not df.empty else "Unknown"

    if not df.empty:
        mpf.plot(df, type='candle', style='yahoo', addplot=apds, 
                 title=f"XAUUSD SP2L (Improved) - NY Session ({target_date_str})", 
                 savefig=chart_filename, figsize=(14, 7), tight_layout=True)
    
    metrics = calculate_metrics(trades)
    
    report = f"📊 **بک‌تست SP2L بهبودیافته (بر اساس ویدیوی پورصمدی)**\n"
    report += f"📅 تاریخ: `{target_date_str}` | سشن نیویورک\n\n"
    
    report += f"💰 **مدیریت سرمایه**\n"
    report += f"• بالانس: `{ACCOUNT_BALANCE}$` | ریسک هر معامله: `{MAX_RISK_PER_TRADE}$`\n"
    report += f"• روش تارگت: Measured Move (لگ ۲ ≈ لگ ۱)\n\n"
    
    report += f"📈 **نتایج**\n"
    report += f"• معاملات: `{metrics['total_trades']}` (برد: {metrics['wins']} | باخت: {metrics['losses']})\n"
    report += f"• Win Rate: `{metrics['win_rate']}%`\n"
    report += f"• سود/ضرر کل: `{metrics['total_pnl']}$` | بازدهی: `{metrics['return_pct']}%`\n"
    report += f"• بالانس نهایی: `{metrics['final_balance']}$`\n\n"
    
    report += f"⚠️ **ریسک**\n"
    report += f"• Profit Factor: `{metrics['profit_factor']}`\n"
    report += f"• متوسط سود: `{metrics['avg_win']}$` | متوسط ضرر: `{metrics['avg_loss']}$`\n"
    report += f"• Max Drawdown: `{metrics['max_dd']}$`\n"
    report += f"• Expectancy: `{metrics['expectancy']}$`\n\n"
    
    if trades:
        report += f"📋 **جزئیات معاملات**\n"
        for idx, t in enumerate(trades, 1):
            emoji = "✅" if t['PnL_$'] > 0 else "❌"
            report += f"{idx}. {t['Type']} | {t['EntryTime']}→{t['ExitTime']} | {t['Result']} | Spike:{t['SpikeSize']}\n"
            report += f"   ورود:{t['Entry']} SL:{t['SL']} TP:{t['TP']} → {emoji} **{t['PnL_$']}$**\n"
    else:
        report += "هیچ موقعیت با کیفیت طبق فیلترهای جدید یافت نشد.\n"

    return chart_filename, report

def send_to_telegram(image_path, text):
    if not BOT_TOKEN or not CHAT_ID:
        print("Telegram credentials missing. Printing report:\n")
        print(text)
        return
        
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    try:
        with open(image_path, 'rb') as photo:
            caption = text[:1000] + ("..." if len(text) > 1000 else "")
            payload = {'chat_id': CHAT_ID, 'caption': caption, 'parse_mode': 'Markdown'}
            files = {'photo': photo}
            r = requests.post(url, data=payload, files=files)
            if r.status_code == 200:
                print("✅ گزارش با موفقیت ارسال شد.")
            else:
                print("خطا در ارسال عکس:", r.text)
                # ارسال متن کامل جداگانه
                requests.post(
                    f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                    data={'chat_id': CHAT_ID, 'text': text, 'parse_mode': 'Markdown'}
                )
    except Exception as e:
        print(f"Error sending to Telegram: {e}")

if __name__ == "__main__":
    df = fetch_data()
    if not df.empty:
        print(f"داده دریافت شد: {len(df)} کندل")
        df, buys, sells, trades = run_sp2l_strategy(df)
        chart_file, report = generate_chart_and_report(df, buys, sells, trades)
        
        print("\n" + "="*60)
        print(report)
        print("="*60)
        
        send_to_telegram(chart_file, report)
    else:
        print("No valid market data found.")
