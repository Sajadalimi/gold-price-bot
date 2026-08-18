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

# --- پارامترهای سخت‌گیرانه بر اساس ویدیو ---
MIN_SPIKE_CANDLES = 3
MAX_SPIKE_CANDLES = 5
MIN_SPIKE_SIZE = 5.0              # افزایش قابل توجه
MIN_BODY_RATIO = 0.55             # بدنه آخرین کندل اسپایک باید قوی باشد
SL_BUFFER = 0.8
MAX_BARS_TO_HOLD = 60
MIN_RISK_DISTANCE = 2.0
MAX_RISK_DISTANCE = 8.0
PULLBACK_MAX_BARS = 6             # حداکثر انتظار برای پولبک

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
    for length in range(MIN_SPIKE_CANDLES, MAX_SPIKE_CANDLES + 1):
        start = end_idx - length + 1
        if start < 1:
            continue
            
        window = df.iloc[start:end_idx + 1]
        
        # همه کندل‌ها صعودی
        if not all(window['Close'] > window['Open']):
            continue
            
        # Higher Lows
        lows = window['Low'].values
        if not all(lows[i] >= lows[i-1] * 0.999 for i in range(1, len(lows))):  # کمی نرم
            continue
            
        # آخرین کندل باید بدنه قوی داشته باشد
        last = window.iloc[-1]
        body = last['Close'] - last['Open']
        full_range = last['High'] - last['Low']
        if full_range == 0 or (body / full_range) < MIN_BODY_RATIO:
            continue
            
        spike_high = window['High'].max()
        spike_low = window['Low'].min()
        spike_size = spike_high - spike_low
        
        if spike_size < MIN_SPIKE_SIZE:
            continue
            
        return True, start, end_idx, float(spike_low), float(spike_size)
    
    return False, None, None, None, None

def is_strong_bearish_spike(df, end_idx):
    for length in range(MIN_SPIKE_CANDLES, MAX_SPIKE_CANDLES + 1):
        start = end_idx - length + 1
        if start < 1:
            continue
            
        window = df.iloc[start:end_idx + 1]
        
        if not all(window['Close'] < window['Open']):
            continue
            
        highs = window['High'].values
        if not all(highs[i] <= highs[i-1] * 1.001 for i in range(1, len(highs))):
            continue
            
        last = window.iloc[-1]
        body = last['Open'] - last['Close']
        full_range = last['High'] - last['Low']
        if full_range == 0 or (body / full_range) < MIN_BODY_RATIO:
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
    
    if len(df) < 20:
        return df, buy_signals, sell_signals, trades

    i = 6
    last_trade_idx = -10

    while i < len(df) - 12:
        
        # جلوگیری از معاملات خیلی نزدیک به هم
        if i - last_trade_idx < 8:
            i += 1
            continue

        # ========== اسپایک صعودی ==========
        is_spike, start_idx, end_idx, origin, spike_size = is_strong_bullish_spike(df, i)
        
        if is_spike:
            # بعد از اسپایک حداقل یک کندل صبر می‌کنیم
            for j in range(end_idx + 2, min(end_idx + 2 + PULLBACK_MAX_BARS, len(df) - 5)):
                
                # پولبک واقعی: کندل اصلاحی بسته‌شده
                pullback_candle = df.iloc[j]
                prev_low = df['Low'].iloc[end_idx]
                
                if (pullback_candle['Low'] < prev_low and 
                    pullback_candle['Low'] > origin and
                    pullback_candle['Close'] < pullback_candle['Open']):   # کندل نزولی برای پولبک
                    
                    entry_price = float(pullback_candle['Close'])
                    sl_price = origin - SL_BUFFER
                    risk = entry_price - sl_price
                    
                    if not (MIN_RISK_DISTANCE <= risk <= MAX_RISK_DISTANCE):
                        break
                    
                    # Measured Move
                    tp_price = entry_price + spike_size * 0.9   # کمی محافظه‌کارانه
                    
                    # محدودیت اضافی
                    if (tp_price - entry_price) > risk * 2.5:
                        tp_price = entry_price + risk * 1.8
                    
                    exit_price, exit_idx, result, pnl_points = simulate_trade(
                        df, j, entry_price, sl_price, tp_price, 'Buy'
                    )
                    
                    size = calculate_position_size(entry_price, sl_price)
                    pnl_dollar = round(pnl_points * size, 2)
                    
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
                        'RiskDist': round(risk, 2),
                        'PnL_$': pnl_dollar
                    })
                    
                    last_trade_idx = exit_idx
                    i = exit_idx + 1
                    break
            else:
                i += 1
            continue

        # ========== اسپایک نزولی ==========
        is_spike, start_idx, end_idx, origin, spike_size = is_strong_bearish_spike(df, i)
        
        if is_spike:
            for j in range(end_idx + 2, min(end_idx + 2 + PULLBACK_MAX_BARS, len(df) - 5)):
                
                pullback_candle = df.iloc[j]
                prev_high = df['High'].iloc[end_idx]
                
                if (pullback_candle['High'] > prev_high and 
                    pullback_candle['High'] < origin and
                    pullback_candle['Close'] > pullback_candle['Open']):   # کندل صعودی برای پولبک
                    
                    entry_price = float(pullback_candle['Close'])
                    sl_price = origin + SL_BUFFER
                    risk = sl_price - entry_price
                    
                    if not (MIN_RISK_DISTANCE <= risk <= MAX_RISK_DISTANCE):
                        break
                    
                    tp_price = entry_price - spike_size * 0.9
                    
                    if (entry_price - tp_price) > risk * 2.5:
                        tp_price = entry_price - risk * 1.8
                    
                    exit_price, exit_idx, result, pnl_points = simulate_trade(
                        df, j, entry_price, sl_price, tp_price, 'Sell'
                    )
                    
                    size = calculate_position_size(entry_price, sl_price)
                    pnl_dollar = round(pnl_points * size, 2)
                    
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
                        'RiskDist': round(risk, 2),
                        'PnL_$': pnl_dollar
                    })
                    
                    last_trade_idx = exit_idx
                    i = exit_idx + 1
                    break
            else:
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
        apds.append(mpf.make_addplot(sell_signals, type='scatter', markersize=120, marker='v', color='red'))
    if any(pd.notna(buy_signals)):
        apds.append(mpf.make_addplot(buy_signals, type='scatter', markersize=120, marker='^', color='green'))

    target_date_str = df.index[0].strftime('%Y-%m-%d') if not df.empty else "Unknown"

    if not df.empty:
        mpf.plot(df, type='candle', style='yahoo', addplot=apds, 
                 title=f"XAUUSD SP2L Strict - NY ({target_date_str})", 
                 savefig=chart_filename, figsize=(14, 7), tight_layout=True)
    
    metrics = calculate_metrics(trades)
    
    report = f"📊 **بک‌تست SP2L نسخه سخت‌گیرانه**\n"
    report += f"📅 تاریخ: `{target_date_str}` | سشن نیویورک\n\n"
    
    report += f"💰 بالانس: `{ACCOUNT_BALANCE}$` | ریسک: `{MAX_RISK_PER_TRADE}$`\n"
    report += f"📏 حداقل اسپایک: `{MIN_SPIKE_SIZE}$` | ریسک مجاز: {MIN_RISK_DISTANCE}–{MAX_RISK_DISTANCE}$\n\n"
    
    report += f"📈 **نتایج**\n"
    report += f"• معاملات: `{metrics['total_trades']}` (برد {metrics['wins']} | باخت {metrics['losses']})\n"
    report += f"• Win Rate: `{metrics['win_rate']}%`\n"
    report += f"• سود/ضرر کل: `{metrics['total_pnl']}$` ({metrics['return_pct']}%)\n"
    report += f"• بالانس نهایی: `{metrics['final_balance']}$`\n\n"
    
    report += f"⚠️ **ریسک**\n"
    report += f"• Profit Factor: `{metrics['profit_factor']}`\n"
    report += f"• متوسط سود: `{metrics['avg_win']}$` | متوسط ضرر: `{metrics['avg_loss']}$`\n"
    report += f"• Max DD: `{metrics['max_dd']}$`\n"
    report += f"• Expectancy: `{metrics['expectancy']}$`\n\n"
    
    if trades:
        report += f"📋 **جزئیات**\n"
        for idx, t in enumerate(trades, 1):
            emoji = "✅" if t['PnL_$'] > 0 else "❌"
            report += f"{idx}. {t['Type']} {t['EntryTime']}→{t['ExitTime']} {t['Result']} | Spike {t['SpikeSize']} | Risk {t.get('RiskDist', '-')}\n"
            report += f"   {t['Entry']} → SL {t['SL']} TP {t['TP']} | {emoji} **{t['PnL_$']}$**\n"
    else:
        report += "هیچ موقعیت با کیفیت یافت نشد (فیلترها سخت‌گیرانه‌اند).\n"

    return chart_filename, report

def send_to_telegram(image_path, text):
    if not BOT_TOKEN or not CHAT_ID:
        print(text)
        return
        
    try:
        with open(image_path, 'rb') as photo:
            caption = text[:1000] + ("..." if len(text) > 1000 else "")
            requests.post(
                f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto",
                data={'chat_id': CHAT_ID, 'caption': caption, 'parse_mode': 'Markdown'},
                files={'photo': photo}
            )
            if len(text) > 1000:
                requests.post(
                    f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage",
                    data={'chat_id': CHAT_ID, 'text': text, 'parse_mode': 'Markdown'}
                )
        print("✅ ارسال شد")
    except Exception as e:
        print("Error:", e)

if __name__ == "__main__":
    df = fetch_data()
    if not df.empty:
        print(f"داده: {len(df)} کندل")
        df, buys, sells, trades = run_sp2l_strategy(df)
        chart_file, report = generate_chart_and_report(df, buys, sells, trades)
        print("\n" + report)
        send_to_telegram(chart_file, report)
    else:
        print("No data")
