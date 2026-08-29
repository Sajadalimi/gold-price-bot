import matplotlib
matplotlib.use('Agg')  # اجرا روی سرور بدون نمایشگر (headless)

import os
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from scipy.stats import norm
import seaborn as sns
from sklearn.metrics import mean_squared_error
import requests
import warnings
warnings.filterwarnings('ignore')

# Set the style for all plots
plt.style.use('default')
plt.rcParams.update({
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'axes.grid': True,
    'grid.color': '#E0E0E0',
    'grid.linestyle': '--',
    'axes.labelsize': 10,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans']
})

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]


class GoldPricePredictor:
    def __init__(self, symbol="GC=F", start_date=None, end_date=None):
        """
        Initialize the Gold Price Predictor
        :param symbol: Yahoo Finance symbol for Gold (default: GC=F)
        :param start_date: Start date for historical data
        :param end_date: End date for historical data
        """
        self.symbol = symbol
        if start_date is None:
            start_date = (datetime.now() - timedelta(days=90)).strftime('%Y-%m-%d')  # 3 months of data
        if end_date is None:
            end_date = datetime.now().strftime('%Y-%m-%d')

        self.data = self._fetch_data(start_date, end_date)
        self.scaler = StandardScaler()

    def _fetch_data(self, start_date, end_date):
        """Fetch gold price data from Yahoo Finance"""
        gold = yf.download(self.symbol, start=start_date, end=end_date, progress=False)
        # Always flatten columns if they came back as MultiIndex,
        # regardless of yfinance version behavior
        if isinstance(gold.columns, pd.MultiIndex):
            gold.columns = gold.columns.get_level_values(0)
        gold.dropna(inplace=True)
        return gold

    def calculate_garman_klass_volatility(self, window=20):
        """
        Calculate Garman-Klass volatility estimator
        """
        log_hl = (self.data['High'] / self.data['Low']).apply(np.log)
        log_co = (self.data['Close'] / self.data['Open']).apply(np.log)

        gk = 0.5 * log_hl**2 - (2*np.log(2)-1) * log_co**2
        gk_vol = np.sqrt(gk.rolling(window=window).mean())
        return gk_vol

    def calculate_technical_indicators(self):
        """
        Calculate various technical indicators
        """
        df = pd.DataFrame(index=self.data.index)
        df['Close'] = self.data['Close']
        df['High'] = self.data['High']
        df['Low'] = self.data['Low']
        df['Open'] = self.data['Open']

        # Bollinger Bands with adjusted parameters
        df['BB_middle'] = df['Close'].rolling(window=20).mean()
        bb_std = df['Close'].rolling(window=20).std()
        df['BB_upper'] = df['BB_middle'] + 2.5 * bb_std  # Increased to 2.5 std
        df['BB_lower'] = df['BB_middle'] - 2.5 * bb_std

        # RSI
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
        rs = gain / loss
        df['RSI'] = 100 - (100 / (1 + rs))

        # MACD
        exp1 = df['Close'].ewm(span=12, adjust=False).mean()
        exp2 = df['Close'].ewm(span=26, adjust=False).mean()
        df['MACD'] = exp1 - exp2
        df['Signal_Line'] = df['MACD'].ewm(span=9, adjust=False).mean()

        # Garman-Klass Volatility
        df['GK_Volatility'] = self.calculate_garman_klass_volatility()

        # Average True Range (ATR)
        high_low = df['High'] - df['Low']
        high_close = np.abs(df['High'] - df['Close'].shift())
        low_close = np.abs(df['Low'] - df['Close'].shift())
        true_range = pd.concat([high_low, high_close, low_close], axis=1).max(axis=1)
        df['ATR'] = true_range.rolling(14).mean()

        # Stochastic Oscillator
        low_min = df['Low'].rolling(14).min()
        high_max = df['High'].rolling(14).max()
        df['Stoch_K'] = 100 * (df['Close'] - low_min)/(high_max - low_min)
        df['Stoch_D'] = df['Stoch_K'].rolling(3).mean()

        return df

    def calculate_bollinger_bands(self, window=20, num_std=2):
        """Calculate Bollinger Bands"""
        rolling_mean = self.data['Close'].rolling(window=window).mean()
        rolling_std = self.data['Close'].rolling(window=window).std()
        upper_band = rolling_mean + (rolling_std * num_std)
        lower_band = rolling_mean - (rolling_std * num_std)
        return rolling_mean, upper_band, lower_band

    def monte_carlo_simulation(self, n_simulations=1000, n_days=7):
        """
        Perform Monte Carlo simulation for gold price prediction
        :param n_simulations: Number of simulation paths
        :param n_days: Number of days to predict
        :return: DataFrame with prediction results
        """
        # Calculate daily returns and volatility
        returns = np.log(self.data['Close'] / self.data['Close'].shift(1)).dropna()
        daily_volatility = float(returns.std())
        daily_drift = float(returns.mean())

        # Generate price paths
        drift = daily_drift - (0.5 * daily_volatility ** 2)
        last_price = float(self.data['Close'].iloc[-1])

        # Initialize price array
        prices = np.zeros((n_days, n_simulations))
        prices[0] = last_price

        # Generate paths
        for t in range(1, n_days):
            brownian = np.random.standard_normal(n_simulations)
            prices[t] = prices[t-1] * np.exp(drift + daily_volatility * brownian)

        # Calculate statistics with 95% confidence intervals
        mean_price = np.mean(prices, axis=1)
        ci_lower = np.percentile(prices, 2.5, axis=1)
        ci_upper = np.percentile(prices, 97.5, axis=1)

        return pd.DataFrame({
            'Date': [(datetime.now() + timedelta(days=i+1)).strftime('%Y-%m-%d') for i in range(n_days)],
            'Mean_Price': mean_price,
            'CI_Lower': ci_lower,
            'CI_Upper': ci_upper
        })

    def markov_chain_prediction(self, n_states=5, n_days=7):
        """
        Perform Markov Chain prediction for gold price movement
        :param n_states: Number of states for price movements
        :param n_days: Number of days to predict
        :return: DataFrame with prediction results
        """
        # Calculate daily returns
        returns = self.data['Close'].pct_change().dropna().values.flatten()

        # Define states based on percentiles
        percentiles = np.linspace(0, 100, n_states + 1)
        bins = np.percentile(returns, percentiles)
        state_indices = np.digitize(returns, bins[:-1]) - 1

        # Calculate transition matrix
        transition_matrix = np.zeros((n_states, n_states))
        for i in range(len(state_indices) - 1):
            current_state = state_indices[i]
            next_state = state_indices[i + 1]
            transition_matrix[current_state, next_state] += 1

        # Normalize transition matrix
        row_sums = transition_matrix.sum(axis=1)
        transition_matrix = np.divide(transition_matrix, row_sums[:, np.newaxis],
                                   where=row_sums[:, np.newaxis] != 0)

        # Calculate average returns for each state
        state_returns = np.zeros(n_states)
        for state in range(n_states):
            mask = state_indices == state
            if mask.any():
                state_returns[state] = returns[mask].mean()

        # Generate predictions
        current_state = state_indices[-1]
        predicted_prices = [float(self.data['Close'].iloc[-1])]
        state_predictions = []

        for _ in range(n_days):
            if transition_matrix[current_state].sum() > 0:
                next_state = np.random.choice(n_states, p=transition_matrix[current_state])
            else:
                next_state = np.random.randint(0, n_states)

            state_predictions.append(next_state)
            predicted_prices.append(predicted_prices[-1] * (1 + state_returns[next_state]))
            current_state = next_state

        return pd.DataFrame({
            'Date': [(datetime.now() + timedelta(days=i+1)).strftime('%Y-%m-%d') for i in range(n_days)],
            'Predicted_Price': predicted_prices[1:],
            'State': state_predictions
        })
    def sarima_prediction(self, n_days=7):
        """
        Perform SARIMA prediction for gold price
        :param n_days: Number of days to predict
        :return: DataFrame with prediction results
        """
        # از .values استفاده می‌کنیم تا ایندکس تاریخ (که فرکانس مشخصی نداره)
        # باعث خطای "No supported index is available" نشه.
        close_values = self.data['Close'].values

        model = SARIMAX(close_values, order=(1, 1, 1), seasonal_order=(1, 1, 1, 5))
        results = model.fit(disp=False)

        forecast_res = results.get_forecast(steps=n_days)
        forecast = forecast_res.predicted_mean
        conf_int = forecast_res.conf_int()

        return pd.DataFrame({
            'Date': [(datetime.now() + timedelta(days=i+1)).strftime('%Y-%m-%d') for i in range(n_days)],
            'Predicted_Price': forecast,
            'CI_Lower': conf_int[:, 0],
            'CI_Upper': conf_int[:, 1]
        })



    def ensemble_prediction(self, n_days=7):
        """
        Combine predictions from all methods
        :param n_days: Number of days to predict
        :return: DataFrame with combined predictions
        """
        mc_pred = self.monte_carlo_simulation(n_days=n_days)
        markov_pred = self.markov_chain_prediction(n_days=n_days)
        sarima_pred = self.sarima_prediction(n_days=n_days)

        ensemble = pd.DataFrame({
            'Date': mc_pred['Date'],
            'Monte_Carlo': mc_pred['Mean_Price'],
            'Markov_Chain': markov_pred['Predicted_Price'],
            'SARIMA': sarima_pred['Predicted_Price']
        })

        ensemble['Ensemble_Mean'] = ensemble[['Monte_Carlo', 'Markov_Chain', 'SARIMA']].mean(axis=1)
        return ensemble

    def plot_comprehensive_analysis(self, predictions, mc_pred, sarima_pred):
        """
        Create a comprehensive analysis plot with multiple subplots
        """
        # Calculate technical indicators
        tech_data = self.calculate_technical_indicators()

        # Create figure and grid
        fig = plt.figure(figsize=(20, 28))

        # Create grid for subplots with better spacing
        gs = fig.add_gridspec(7, 2, height_ratios=[2, 1, 1, 1, 1, 1.5, 1],
                            hspace=0.4, wspace=0.2)

        # Add title with company branding
        fig.suptitle('SA INVEST\nGold Price Analysis & Predictions',
                    fontsize=24, y=0.95, fontweight='bold')

        # Add company info and timestamp
        plt.figtext(0.02, 0.02, 'SA INVEST Analysis Report',
                   fontsize=12, fontweight='bold')
        plt.figtext(0.02, 0.01,
                   f'Generated on {datetime.now().strftime("%Y-%m-%d %H:%M")}',
                   fontsize=10)

        # 1. Main Price Chart with Predictions
        ax1 = fig.add_subplot(gs[0, :])

        # Plot historical data with better formatting
        ax1.plot(tech_data.index, tech_data['Close'],
                label='Historical', color='black', linewidth=2)

        # Plot Bollinger Bands with better transparency
        ax1.fill_between(tech_data.index,
                        tech_data['BB_upper'],
                        tech_data['BB_lower'],
                        color='gray', alpha=0.1,
                        label='Bollinger Bands (2.5σ)')
        ax1.plot(tech_data.index, tech_data['BB_middle'],
                '--', color='blue', alpha=0.5,
                label='20-day MA', linewidth=1)

        # Plot predictions with distinct colors
        dates = pd.to_datetime(predictions['Date'])
        colors = ['#1f77b4', '#2ca02c', '#d62728', '#9467bd']  # Professional color scheme
        methods = ['Monte_Carlo', 'Markov_Chain', 'SARIMA', 'Ensemble_Mean']

        for method, color in zip(methods, colors):
            if method in predictions.columns:
                ax1.plot(dates, predictions[method],
                        label=method, color=color, linewidth=2)

        ax1.set_title('Gold Price History (3 Months) and Predictions',
                     fontsize=14, pad=20, fontweight='bold')
        ax1.set_xlabel('Date', fontsize=12)
        ax1.set_ylabel('Price (USD)', fontsize=12)
        ax1.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        ax1.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # 2. Garman-Klass Volatility
        ax2 = fig.add_subplot(gs[1, 0])
        ax2.plot(tech_data.index, tech_data['GK_Volatility'],
                color='#7f7f7f', linewidth=2)
        ax2.set_title('Garman-Klass Volatility (20-day)',
                     fontsize=12, fontweight='bold')
        ax2.set_xlabel('Date', fontsize=10)
        ax2.set_ylabel('Volatility', fontsize=10)
        ax2.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # 3. RSI and Stochastic
        ax3 = fig.add_subplot(gs[1, 1])
        ax3.plot(tech_data.index, tech_data['RSI'],
                label='RSI', color='#1f77b4', linewidth=2)
        ax3.plot(tech_data.index, tech_data['Stoch_K'],
                label='Stoch %K', color='#2ca02c', alpha=0.7)
        ax3.plot(tech_data.index, tech_data['Stoch_D'],
                label='Stoch %D', color='#d62728', alpha=0.7)

        # Add overbought/oversold lines
        ax3.axhline(y=70, color='r', linestyle='--', alpha=0.3)
        ax3.axhline(y=30, color='g', linestyle='--', alpha=0.3)
        ax3.fill_between(tech_data.index, 70, 100,
                        color='red', alpha=0.1)
        ax3.fill_between(tech_data.index, 0, 30,
                        color='green', alpha=0.1)

        ax3.set_title('RSI and Stochastic Oscillator',
                     fontsize=12, fontweight='bold')
        ax3.set_xlabel('Date', fontsize=10)
        ax3.set_ylabel('Value', fontsize=10)
        ax3.legend(loc='upper right')
        ax3.set_ylim(0, 100)
        ax3.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax3.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # 4. MACD
        ax4 = fig.add_subplot(gs[2, 0])
        ax4.plot(tech_data.index, tech_data['MACD'],
                label='MACD', color='#1f77b4', linewidth=2)
        ax4.plot(tech_data.index, tech_data['Signal_Line'],
                label='Signal Line', color='#d62728', linewidth=1)
        ax4.bar(tech_data.index,
               tech_data['MACD'] - tech_data['Signal_Line'],
               color=['g' if x >= 0 else 'r' for x in
                     tech_data['MACD'] - tech_data['Signal_Line']],
               alpha=0.3, label='MACD Histogram')
        ax4.set_title('MACD', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Date', fontsize=10)
        ax4.set_ylabel('Value', fontsize=10)
        ax4.legend(loc='upper right')
        ax4.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax4.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax4.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # 5. ATR
        ax5 = fig.add_subplot(gs[2, 1])
        ax5.plot(tech_data.index, tech_data['ATR'],
                color='#ff7f0e', linewidth=2)
        ax5.fill_between(tech_data.index, tech_data['ATR'],
                        color='#ff7f0e', alpha=0.1)
        ax5.set_title('Average True Range (14-day)',
                     fontsize=12, fontweight='bold')
        ax5.set_xlabel('Date', fontsize=10)
        ax5.set_ylabel('Value', fontsize=10)
        ax5.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax5.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # 6. Monte Carlo and SARIMA Predictions
        ax6 = fig.add_subplot(gs[3, :])

        # Plot Monte Carlo with confidence intervals
        mc_dates = pd.to_datetime(mc_pred['Date'])
        ax6.plot(mc_dates, mc_pred['Mean_Price'],
                label='Monte Carlo Mean', color='#1f77b4', linewidth=2)
        ax6.fill_between(mc_dates,
                        mc_pred['CI_Lower'],
                        mc_pred['CI_Upper'],
                        color='#1f77b4', alpha=0.2,
                        label='MC 95% CI')

        # Plot SARIMA with confidence intervals
        sarima_dates = pd.to_datetime(sarima_pred['Date'])
        ax6.plot(sarima_dates, sarima_pred['Predicted_Price'],
                label='SARIMA', color='#d62728', linewidth=2)
        ax6.fill_between(sarima_dates,
                        sarima_pred['CI_Lower'],
                        sarima_pred['CI_Upper'],
                        color='#d62728', alpha=0.2,
                        label='SARIMA 95% CI')

        ax6.set_title('Prediction Comparison with Confidence Intervals',
                     fontsize=12, fontweight='bold')
        ax6.set_xlabel('Date', fontsize=10)
        ax6.set_ylabel('Price (USD)', fontsize=10)
        ax6.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        ax6.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax6.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
        plt.setp(ax6.xaxis.get_majorticklabels(), rotation=45, ha='right')

        # 7. Summary Table
        ax7 = fig.add_subplot(gs[4:, :])
        ax7.axis('tight')
        ax7.axis('off')

        # Get the last available price
        current_price = float(self.data['Close'].iloc[-1])

        # Create enhanced summary table data with ranges
        table_data = [
            ['Method', 'Current Price', '7-Day Forecast', 'Range (95% CI)', 'GK Volatility'],
            ['Monte Carlo', f'${current_price:.2f}',
             f'${predictions["Monte_Carlo"].iloc[6]:.2f}',
             f'${mc_pred["CI_Lower"].iloc[6]:.2f} - ${mc_pred["CI_Upper"].iloc[6]:.2f}',
             f'{tech_data["GK_Volatility"].iloc[-1]:.4f}'],
            ['Markov Chain', f'${current_price:.2f}',
             f'${predictions["Markov_Chain"].iloc[6]:.2f}',
             'N/A', 'N/A'],
            ['SARIMA', f'${current_price:.2f}',
             f'${predictions["SARIMA"].iloc[6]:.2f}',
             f'${sarima_pred["CI_Lower"].iloc[6]:.2f} - ${sarima_pred["CI_Upper"].iloc[6]:.2f}',
             'N/A'],
            ['Ensemble', f'${current_price:.2f}',
             f'${predictions["Ensemble_Mean"].iloc[6]:.2f}',
             f'${min(mc_pred["CI_Lower"].iloc[6], sarima_pred["CI_Lower"].iloc[6]):.2f} - ' +
             f'${max(mc_pred["CI_Upper"].iloc[6], sarima_pred["CI_Upper"].iloc[6]):.2f}',
             'N/A']
        ]

        # Create table with better formatting
        table = ax7.table(cellText=table_data,
                         loc='center',
                         cellLoc='center',
                         colWidths=[0.2, 0.2, 0.2, 0.25, 0.15])
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        table.scale(1.2, 2)

        # Style the table
        for (row, col), cell in table.get_celld().items():
            if row == 0:
                cell.set_text_props(weight='bold', color='white')
                cell.set_facecolor('#2f5597')
            elif col == 0:
                cell.set_text_props(weight='bold')
                cell.set_facecolor('#f2f2f2')
            else:
                cell.set_facecolor('#ffffff')

            # Add cell borders
            cell.set_edgecolor('black')
            cell.set_linewidth(0.5)

        ax7.set_title('7-Day Forecast Summary with Technical Indicators',
                     fontsize=14, pad=20, fontweight='bold')

        # Adjust layout and save (no plt.show() — headless server)
        plt.tight_layout(rect=[0, 0.03, 1, 0.95])
        plt.savefig('SA_INVEST_Gold_Analysis.png',
                   dpi=100, bbox_inches='tight',
                   facecolor='white', edgecolor='none')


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


def main():
    # Initialize predictor
    predictor = GoldPricePredictor()

    # Get predictions
    predictions = predictor.ensemble_prediction()
    mc_pred = predictor.monte_carlo_simulation()
    sarima_pred = predictor.sarima_prediction()

    # Display predictions
    print("\nPredicted Gold Prices for Next 7 Days:")
    print(predictions.round(2))

    # Create comprehensive plot (saved as PNG)
    predictor.plot_comprehensive_analysis(predictions, mc_pred, sarima_pred)

    # Print confidence metrics
    print("\nConfidence Metrics:")
    print("\nMonte Carlo 95% Confidence Intervals:")
    for _, row in mc_pred.iterrows():
        print(f"{row['Date']}: ${row['CI_Lower']:.2f} - ${row['CI_Upper']:.2f}")

    print("\nSARIMA 95% Confidence Intervals:")
    for _, row in sarima_pred.iterrows():
        print(f"{row['Date']}: ${row['CI_Lower']:.2f} - ${row['CI_Upper']:.2f}")

    # Send result image to Telegram
    caption = (
        "🥇 <b>تحلیل و پیش‌بینی قیمت طلا</b>\n"
        "Monte Carlo | Markov Chain | SARIMA\n\n"
        "📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>"
    )
    send_photo_to_telegram("SA_INVEST_Gold_Analysis.png", caption)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
