import yfinance as yf
import pandas as pd
import mplfinance as mpf
import requests
import os
import datetime

# --- تنظیمات امنیتی تلگرام ---
BOT_TOKEN = os.getenv('BOT_TOKEN')
CHAT_ID = os.getenv('CHAT_ID')

# --- پارامترهای مدیریت سرمایه حساب شما ---
ACCOUNT_BALANCE = 1000.0
MAX_RISK_PER_TRADE = 100.0
LEVERAGE = 500

def fetch_data():
    try:
        print("Fetching data from Yahoo Finance...")
        df = yf.download("GC=F", period="5d", interval="1m", progress=False)
        
        if df.empty:
            return df

        # ★★★ مهم‌ترین اصلاح: صاف کردن ستون‌های MultiIndex ★★★
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        # حذف ستون‌های تکراری احتمالی (گاهی پیش می‌آید)
        df = df.loc[:, ~df.columns.duplicated()]

        # تنظیم تایم‌زون به ساعت نیویورک
        if df.index.tz is None:
            df.index = df.index.tz_localize('UTC')
        df.index = df.index.tz_convert('America/New_York')
        
        # پیدا کردن آخرین روز معاملاتی کامل (روز قبل)
        unique_dates = pd.Series(df.index.date).unique()
        if len(unique_dates) >= 2:
            target_date = unique_dates[-2] 
        else:
            target_date = unique_dates[-1]
            
        # فیلتر کردن دیتا فقط برای آخرین روز معاملاتی
        df = df[df.index.date == target_date]
        
        # فیلتر کردن سشن نیویورک (08:00 صبح تا 17:00 عصر به وقت نیویورک)
        df = df.between_time('08:00', '17:00')
        
        # اطمینان از اینکه ستون‌های مورد نیاز وجود دارند
        required_cols = ['Open', 'High', 'Low', 'Close']
        if not all(col in df.columns for col in required_cols):
            print(f"Missing columns. Available: {df.columns.tolist()}")
            return pd.DataFrame()
            
        return df
    except Exception as e:
        print(f"Error fetching data: {e}")
        return pd.DataFrame()

def run_sp2l_strategy(df):
    trades = []
    buy_signals = [float('nan')] * len(df)
    sell_signals = [float('nan')] * len(df)
    
    if len(df) < 5:
        return df, buy_signals, sell_signals, trades

    for i in range(3, len(df) - 5):
        
        # ==========================================
        # ۱. موقعیت صعودی (Buy) - تشخیص اسپایک صعودی
        # ==========================================
        if (df['Close'].iloc[i-2] > df['Open'].iloc[i-2] and 
            df['Close'].iloc[i-1] > df['Open'].iloc[i-1] and 
            df['Close'].iloc[i]   > df['Open'].iloc[i]):
            
            spike_origin = df['Low'].iloc[i-2] 
            
            if (df['Low'].iloc[i+1] < df['Low'].iloc[i] and 
                df['Low'].iloc[i+1] > spike_origin):
                
                entry_price = float(df['Close'].iloc[i+1])
                sl_price = float(spike_origin)
                
                risk_distance = abs(entry_price - sl_price)
                if risk_distance > 0:
                    tp_price = entry_price + risk_distance 
                    buy_signals[i+1] = entry_price
                    trades.append({
                        'Type': '🟢 Buy', 
                        'Time': df.index[i+1].strftime('%H:%M'),
                        'Entry': entry_price, 
                        'SL': sl_price, 
                        'TP': tp_price
                    })

        # ==========================================
        # ۲. موقعیت نزولی (Sell) - تشخیص اسپایک نزولی
        # ==========================================
        elif (df['Close'].iloc[i-2] < df['Open'].iloc[i-2] and 
              df['Close'].iloc[i-1] < df['Open'].iloc[i-1] and 
              df['Close'].iloc[i]   < df['Open'].iloc[i]):
            
            spike_origin = df['High'].iloc[i-2] 
            
            if (df['High'].iloc[i+1] > df['High'].iloc[i] and 
                df['High'].iloc[i+1] < spike_origin):
                
                entry_price = float(df['Close'].iloc[i+1])
                sl_price = float(spike_origin)
                
                risk_distance = abs(entry_price - sl_price)
                if risk_distance > 0:
                    tp_price = entry_price - risk_distance 
                    sell_signals[i+1] = entry_price
                    trades.append({
                        'Type': '🔴 Sell', 
                        'Time': df.index[i+1].strftime('%H:%M'),
                        'Entry': entry_price, 
                        'SL': sl_price, 
                        'TP': tp_price
                    })

    return df, buy_signals, sell_signals, trades

def generate_chart_and_report(df, buy_signals, sell_signals, trades):
    chart_filename = "sp2l_report.png"
    
    apds = []
    if any(pd.notna(sell_signals)):
        apds.append(mpf.make_addplot(sell_signals, type='scatter', markersize=150, marker='v', color='red'))
    if any(pd.notna(buy_signals)):
        apds.append(mpf.make_addplot(buy_signals, type='scatter', markersize=150, marker='^', color='green'))

    target_date_str = df.index[0].strftime('%Y-%m-%d') if not df.empty else "Unknown"

    if not df.empty:
        mpf.plot(df, type='candle', style='yahoo', addplot=apds, 
                 title=f"XAUUSD - NY Session ({target_date_str})", 
                 savefig=chart_filename, figsize=(14, 7), tight_layout=True)
    
    report_text = f"📊 **گزارش استراتژی SP2L - طلا**\n"
    report_text += f"📅 تاریخ سشن: {target_date_str}\n\n"
    report_text += f"💰 بالانس حساب: {ACCOUNT_BALANCE}$\n"
    report_text += f"⚠️ ماکزیمم ریسک هر معامله: {MAX_RISK_PER_TRADE}$\n"
    report_text += f"⚡ اهرم: {LEVERAGE}\n\n"
    report_text += f"📌 تعداد موقعیت‌های یافت شده: {len(trades)}\n\n"
    
    if len(trades) > 0:
        for t in trades:
            report_text += f"{t['Type']} | ساعت (نیویورک): {t['Time']}\n"
            report_text += f"ورود: {t['Entry']:.2f} | حد ضرر: {t['SL']:.2f} | حد سود: {t['TP']:.2f}\n"
            report_text += "-------------------\n"
    else:
        report_text += "هیچ موقعیت معاملاتی معتبری طبق این استراتژی یافت نشد.\n"

    return chart_filename, report_text

def send_to_telegram(image_path, text):
    if not BOT_TOKEN or not CHAT_ID:
        print("Error: Telegram credentials are missing.")
        return
        
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    try:
        with open(image_path, 'rb') as photo:
            caption = text[:1020]
            payload = {'chat_id': CHAT_ID, 'caption': caption, 'parse_mode': 'Markdown'}
            files = {'photo': photo}
            response = requests.post(url, data=payload, files=files)
            if response.status_code == 200:
                print("Report successfully sent to Telegram.")
            else:
                print(f"Failed to send. Telegram response: {response.text}")
    except Exception as e:
        print(f"Error sending to Telegram: {e}")

if __name__ == "__main__":
    df = fetch_data()
    if not df.empty:
        df, buys, sells, trades = run_sp2l_strategy(df)
        chart_file, report = generate_chart_and_report(df, buys, sells, trades)
        send_to_telegram(chart_file, report)
    else:
        print("No valid market data found.")
