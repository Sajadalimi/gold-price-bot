import yfinance as yf
import pandas as pd
import numpy as np
import mplfinance as mpf
import requests
import os
from datetime import datetime

# ==================== تنظیمات ====================
BOT_TOKEN = os.getenv('BOT_TOKEN')
CHAT_ID = os.getenv('CHAT_ID')

ACCOUNT_BALANCE = 1000.0          # بالانس حساب
MAX_RISK_PER_TRADE = 100.0        # حداکثر ریسک هر معامله (دلار)
LEVERAGE = 500                    # اهرم (فقط برای نمایش)
RISK_REWARD_RATIO = 1.5           # نسبت ریسک به ریوارد (۱.۵ یعنی TP = 1.5 × ریسک)
SL_BUFFER = 0.8                   # بافر اضافی برای حد ضرر (دلار) - برای جلوگیری از استاپ هانتینگ
MAX_BARS_TO_HOLD = 120            # حداکثر تعداد کندل برای نگهداری معامله (در تایم‌فریم ۱ دقیقه ≈ ۲ ساعت)

def fetch_data():
    try:
        print("Fetching data from Yahoo Finance...")
        df = yf.download("GC=F", period="5d", interval="1m", progress=False)
        
        if df.empty:
            return df

        # صاف کردن MultiIndex
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.loc[:, ~df.columns.duplicated()]

        # تایم‌زون نیویورک
        if df.index.tz is None:
            df.index = df.index.tz_localize('UTC')
        df.index = df.index.tz_convert('America/New_York')
        
        unique_dates = pd.Series(df.index.date).unique()
        target_date = unique_dates[-2] if len(unique_dates) >= 2 else unique_dates[-1]
            
        df = df[df.index.date == target_date]
        df = df.between_time('08:00', '17:00')
        
        required_cols = ['Open', 'High', 'Low', 'Close']
        if not all(col in df.columns for col in required_cols):
            print(f"Missing columns. Available: {df.columns.tolist()}")
            return pd.DataFrame()
            
        return df
    except Exception as e:
        print(f"Error fetching data: {e}")
        return pd.DataFrame()

def calculate_position_size(entry, sl, risk_amount=MAX_RISK_PER_TRADE):
    """محاسبه حجم معامله طوری که ریسک دقیقاً برابر risk_amount باشد"""
    risk_per_unit = abs(entry - sl)
    if risk_per_unit <= 0:
        return 0.0
    # فرض: هر ۱ واحد = ۱ دلار حرکت قیمت (مناسب برای طلای اسپات/CFD)
    position_size = risk_amount / risk_per_unit
    return round(position_size, 4)

def simulate_trade(df, entry_idx, entry_price, sl_price, tp_price, direction):
    """
    شبیه‌سازی معامله از لحظه ورود به بعد.
    برمی‌گرداند: (exit_price, exit_idx, result, pnl_points)
    result: 'TP' | 'SL' | 'EOD' (پایان روز)
    """
    for j in range(entry_idx + 1, min(entry_idx + 1 + MAX_BARS_TO_HOLD, len(df))):
        high = df['High'].iloc[j]
        low = df['Low'].iloc[j]
        
        if direction == 'Buy':
            # اول چک می‌کنیم آیا SL خورده (اولویت با ضرر)
            if low <= sl_price:
                return sl_price, j, 'SL', sl_price - entry_price
            if high >= tp_price:
                return tp_price, j, 'TP', tp_price - entry_price
        else:  # Sell
            if high >= sl_price:
                return sl_price, j, 'SL', entry_price - sl_price
            if low <= tp_price:
                return tp_price, j, 'TP', entry_price - tp_price
    
    # اگر تا آخر داده نه SL و نه TP خورد → بستن در قیمت آخرین کندل
    last_idx = min(entry_idx + MAX_BARS_TO_HOLD, len(df) - 1)
    last_close = df['Close'].iloc[last_idx]
    pnl = (last_close - entry_price) if direction == 'Buy' else (entry_price - last_close)
    return last_close, last_idx, 'EOD', pnl

def run_sp2l_strategy(df):
    trades = []
    buy_signals = [np.nan] * len(df)
    sell_signals = [np.nan] * len(df)
    
    if len(df) < 10:
        return df, buy_signals, sell_signals, trades

    for i in range(3, len(df) - 8):
        
        # ==================== خرید (اسپایک صعودی) ====================
        if (df['Close'].iloc[i-2] > df['Open'].iloc[i-2] and 
            df['Close'].iloc[i-1] > df['Open'].iloc[i-1] and 
            df['Close'].iloc[i]   > df['Open'].iloc[i]):
            
            # نقطه اسپایک = پایین‌ترین Low سه کندل اسپایک
            spike_low = min(df['Low'].iloc[i-2], df['Low'].iloc[i-1], df['Low'].iloc[i])
            
            # شرط لگ دوم (اصلاح)
            if (df['Low'].iloc[i+1] < df['Low'].iloc[i] and 
                df['Low'].iloc[i+1] > spike_low):
                
                entry_price = float(df['Close'].iloc[i+1])
                
                # SL با بافر (دقیق‌تر)
                sl_price = spike_low - SL_BUFFER
                
                risk = entry_price - sl_price
                if risk <= 0.3:          # ریسک خیلی کوچک را رد می‌کنیم
                    continue
                    
                tp_price = entry_price + (risk * RISK_REWARD_RATIO)
                
                # شبیه‌سازی نتیجه معامله
                exit_price, exit_idx, result, pnl_points = simulate_trade(
                    df, i+1, entry_price, sl_price, tp_price, 'Buy'
                )
                
                position_size = calculate_position_size(entry_price, sl_price)
                pnl_dollar = pnl_points * position_size
                
                buy_signals[i+1] = entry_price
                
                trades.append({
                    'Type': '🟢 Buy',
                    'EntryTime': df.index[i+1].strftime('%H:%M'),
                    'ExitTime': df.index[exit_idx].strftime('%H:%M'),
                    'Entry': round(entry_price, 2),
                    'SL': round(sl_price, 2),
                    'TP': round(tp_price, 2),
                    'Exit': round(exit_price, 2),
                    'Result': result,
                    'PnL_Points': round(pnl_points, 2),
                    'Size': position_size,
                    'PnL_$': round(pnl_dollar, 2),
                    'Risk_$': MAX_RISK_PER_TRADE
                })

        # ==================== فروش (اسپایک نزولی) ====================
        elif (df['Close'].iloc[i-2] < df['Open'].iloc[i-2] and 
              df['Close'].iloc[i-1] < df['Open'].iloc[i-1] and 
              df['Close'].iloc[i]   < df['Open'].iloc[i]):
            
            spike_high = max(df['High'].iloc[i-2], df['High'].iloc[i-1], df['High'].iloc[i])
            
            if (df['High'].iloc[i+1] > df['High'].iloc[i] and 
                df['High'].iloc[i+1] < spike_high):
                
                entry_price = float(df['Close'].iloc[i+1])
                sl_price = spike_high + SL_BUFFER
                
                risk = sl_price - entry_price
                if risk <= 0.3:
                    continue
                    
                tp_price = entry_price - (risk * RISK_REWARD_RATIO)
                
                exit_price, exit_idx, result, pnl_points = simulate_trade(
                    df, i+1, entry_price, sl_price, tp_price, 'Sell'
                )
                
                position_size = calculate_position_size(entry_price, sl_price)
                pnl_dollar = pnl_points * position_size
                
                sell_signals[i+1] = entry_price
                
                trades.append({
                    'Type': '🔴 Sell',
                    'EntryTime': df.index[i+1].strftime('%H:%M'),
                    'ExitTime': df.index[exit_idx].strftime('%H:%M'),
                    'Entry': round(entry_price, 2),
                    'SL': round(sl_price, 2),
                    'TP': round(tp_price, 2),
                    'Exit': round(exit_price, 2),
                    'Result': result,
                    'PnL_Points': round(pnl_points, 2),
                    'Size': position_size,
                    'PnL_$': round(pnl_dollar, 2),
                    'Risk_$': MAX_RISK_PER_TRADE
                })

    return df, buy_signals, sell_signals, trades

def calculate_metrics(trades, initial_balance=ACCOUNT_BALANCE):
    """محاسبه معیارهای کامل ریسک و عملکرد"""
    if not trades:
        return {
            'total_trades': 0,
            'win_rate': 0,
            'total_pnl': 0,
            'profit_factor': 0,
            'avg_win': 0,
            'avg_loss': 0,
            'max_dd': 0,
            'expectancy': 0,
            'final_balance': initial_balance
        }
    
    pnls = [t['PnL_$'] for t in trades]
    wins = [p for p in pnls if p > 0]
    losses = [p for p in pnls if p <= 0]
    
    total_pnl = sum(pnls)
    win_rate = len(wins) / len(trades) * 100 if trades else 0
    
    gross_profit = sum(wins) if wins else 0
    gross_loss = abs(sum(losses)) if losses else 0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else float('inf')
    
    avg_win = np.mean(wins) if wins else 0
    avg_loss = np.mean(losses) if losses else 0
    
    # Max Drawdown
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
        apds.append(mpf.make_addplot(sell_signals, type='scatter', markersize=120, marker='v', color='red'))
    if any(pd.notna(buy_signals)):
        apds.append(mpf.make_addplot(buy_signals, type='scatter', markersize=120, marker='^', color='green'))

    target_date_str = df.index[0].strftime('%Y-%m-%d') if not df.empty else "Unknown"

    if not df.empty:
        mpf.plot(df, type='candle', style='yahoo', addplot=apds, 
                 title=f"XAUUSD SP2L Backtest - NY Session ({target_date_str})", 
                 savefig=chart_filename, figsize=(14, 7), tight_layout=True)
    
    metrics = calculate_metrics(trades)
    
    # ========== ساخت گزارش ==========
    report = f"📊 **بک‌تست استراتژی SP2L - طلا (XAUUSD)**\n"
    report += f"📅 تاریخ سشن: `{target_date_str}`\n"
    report += f"⏰ سشن نیویورک (08:00 - 17:00)\n\n"
    
    report += f"💰 **مدیریت سرمایه**\n"
    report += f"• بالانس اولیه: `{ACCOUNT_BALANCE}$`\n"
    report += f"• ریسک هر معامله: `{MAX_RISK_PER_TRADE}$`\n"
    report += f"• نسبت R:R: `1 : {RISK_REWARD_RATIO}`\n"
    report += f"• اهرم: `{LEVERAGE}`\n\n"
    
    report += f"📈 **نتایج عملکرد**\n"
    report += f"• تعداد معاملات: `{metrics['total_trades']}`\n"
    report += f"• معاملات برنده: `{metrics.get('wins', 0)}` | بازنده: `{metrics.get('losses', 0)}`\n"
    report += f"• نرخ برد (Win Rate): `{metrics['win_rate']}%`\n"
    report += f"• سود/ضرر کل: `{metrics['total_pnl']}$`\n"
    report += f"• بازدهی: `{metrics['return_pct']}%`\n"
    report += f"• بالانس نهایی: `{metrics['final_balance']}$`\n\n"
    
    report += f"⚠️ **معیارهای ریسک**\n"
    report += f"• Profit Factor: `{metrics['profit_factor']}`\n"
    report += f"• متوسط سود: `{metrics['avg_win']}$`\n"
    report += f"• متوسط ضرر: `{metrics['avg_loss']}$`\n"
    report += f"• حداکثر افت سرمایه (Max DD): `{metrics['max_dd']}$`\n"
    report += f"• انتظار ریاضی (Expectancy): `{metrics['expectancy']}$`\n\n"
    
    if trades:
        report += f"📋 **جزئیات معاملات**\n"
        for i, t in enumerate(trades, 1):
            emoji = "✅" if t['PnL_$'] > 0 else "❌"
            report += f"{i}. {t['Type']} | {t['EntryTime']} → {t['ExitTime']} | {t['Result']}\n"
            report += f"   ورود: {t['Entry']} | SL: {t['SL']} | TP: {t['TP']}\n"
            report += f"   خروج: {t['Exit']} | {emoji} **{t['PnL_$']}$**\n"
            report += "   ──────────────\n"
    else:
        report += "هیچ موقعیت معتبری طبق قوانین استراتژی یافت نشد.\n"

    return chart_filename, report

def send_to_telegram(image_path, text):
    if not BOT_TOKEN or not CHAT_ID:
        print("Error: Telegram credentials are missing.")
        print("\n" + "="*50)
        print(text)
        print("="*50)
        return
        
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    try:
        with open(image_path, 'rb') as photo:
            # تلگرام کپشن را تا ۱۰۲۴ کاراکتر قبول می‌کند
            caption = text[:1020] + "..." if len(text) > 1020 else text
            payload = {'chat_id': CHAT_ID, 'caption': caption, 'parse_mode': 'Markdown'}
            files = {'photo': photo}
            response = requests.post(url, data=payload, files=files)
            
            if response.status_code == 200:
                print("✅ گزارش با موفقیت به تلگرام ارسال شد.")
            else:
                print(f"خطا در ارسال: {response.text}")
                # اگر کپشن خیلی بلند بود، متن کامل را جداگانه بفرست
                if len(text) > 1020:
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
