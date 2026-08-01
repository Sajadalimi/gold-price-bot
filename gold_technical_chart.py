import os
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

# 1. Fetch 10 Years of XAUUSD Data
ticker = "GC=F"
print(f"Downloading 10 years of data for {ticker}...")

try:
    df = yf.download(ticker, period="10y", interval="1d", multi_level_index=False)
except TypeError:
    df = yf.download(ticker, period="10y", interval="1d")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

df.dropna(inplace=True)

# 2. Moving Averages
df['SMA_20'] = df['Close'].rolling(window=20).mean()
df['SMA_50'] = df['Close'].rolling(window=50).mean()
df['EMA_20'] = df['Close'].ewm(span=20, adjust=False).mean()
df['EMA_50'] = df['Close'].ewm(span=50, adjust=False).mean()

df['PV'] = df['Close'] * df['Volume']
df['WVMA_20'] = df['PV'].rolling(window=20).sum() / df['Volume'].rolling(window=20).sum()

# 3. % Diff
def calc_diff(price, ma):
    return ((price - ma) / ma) * 100

df['Diff_SMA_20'] = calc_diff(df['Close'], df['SMA_20'])
df['Diff_SMA_50'] = calc_diff(df['Close'], df['SMA_50'])
df['Diff_EMA_20'] = calc_diff(df['Close'], df['EMA_20'])
df['Diff_EMA_50'] = calc_diff(df['Close'], df['EMA_50'])
df['Diff_WVMA_20'] = calc_diff(df['Close'], df['WVMA_20'])

# 4. Subplots
fig = make_subplots(
    rows=6, cols=1, shared_xaxes=True,
    vertical_spacing=0.03,
    subplot_titles=(
        'XAUUSD Price & Moving Averages (10 Years)',
        '% Diff: Price vs SMA 20',
        '% Diff: Price vs SMA 50',
        '% Diff: Price vs EMA 20',
        '% Diff: Price vs EMA 50',
        '% Diff: Price vs WVMA 20'
    ),
    row_heights=[0.5, 0.1, 0.1, 0.1, 0.1, 0.1]
)

fig.add_trace(go.Scatter(x=df.index, y=df['Close'], name='Price', line=dict(color='black', width=1.5)), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df['SMA_50'], name='SMA 50', line=dict(dash='dot', width=1)), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df['EMA_50'], name='EMA 50', line=dict(dash='dash', width=1)), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df['WVMA_20'], name='WVMA 20', line=dict(color='orange', width=1)), row=1, col=1)

def add_diff_subplot(fig, df, col_name, row_num, color):
    fig.add_trace(go.Scatter(x=df.index, y=df[col_name], name=col_name, line=dict(color=color, width=1)), row=row_num, col=1)
    fig.add_hrect(y0=2, y1=100, fillcolor="red", opacity=0.1, line_width=0, row=row_num, col=1)
    fig.add_hrect(y0=-100, y1=-2, fillcolor="green", opacity=0.1, line_width=0, row=row_num, col=1)
    fig.add_hline(y=0, line_dash="solid", line_color="black", line_width=1, row=row_num, col=1)
    fig.add_hline(y=2, line_dash="dash", line_color="red", line_width=1, row=row_num, col=1)
    fig.add_hline(y=-2, line_dash="dash", line_color="green", line_width=1, row=row_num, col=1)
    fig.update_yaxes(range=[-10, 10], row=row_num, col=1)

add_diff_subplot(fig, df, 'Diff_SMA_20', 2, 'blue')
add_diff_subplot(fig, df, 'Diff_SMA_50', 3, 'purple')
add_diff_subplot(fig, df, 'Diff_EMA_20', 4, 'teal')
add_diff_subplot(fig, df, 'Diff_EMA_50', 5, 'magenta')
add_diff_subplot(fig, df, 'Diff_WVMA_20', 6, 'darkorange')

fig.update_layout(
    height=1400,
    width=1000,
    template='plotly_white',
    title_text='Advanced XAUUSD Technical Analysis (10-Year History)',
    showlegend=True,
    hovermode='x unified'
)

# 5. Export as PNG (kaleido)
image_path = "xauusd_analysis.png"
fig.write_image(image_path, scale=2)
print(f"Chart saved as {image_path}")

# 6. Send to Telegram as photo
def send_photo_to_telegram(image_path, caption):
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendPhoto"
    with open(image_path, "rb") as photo:
        files = {"photo": photo}
        data = {
            "chat_id": CHAT_ID,
            "caption": caption,
            "parse_mode": "HTML"
        }
        r = requests.post(url, data=data, files=files)
        r.raise_for_status()

caption = (
    "🥇 <b>تحلیل تکنیکال طلا (XAUUSD)</b>\n"
    "بازه ۱۰ ساله | میانگین‌های متحرک SMA/EMA/WVMA\n\n"
    "📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>"
)
send_photo_to_telegram(image_path, caption)
print("Sent to Telegram successfully.")
