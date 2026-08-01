import matplotlib
matplotlib.use('Agg')  # اجرا روی سرور بدون نمایشگر (headless)

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import finpy_tse as fpy
import jdatetime
import requests
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]

# ============================================================
# لایه پروکسی خودکار: چون سرورهای GitHub Actions به TSETMC
# دسترسی مستقیم ندارن، این بخش لیست پروکسی‌های ایرانی رایگان
# رو می‌گیره و امتحان می‌کنه تا یکی جواب بده.
# ============================================================
_PROXY_LIST_URLS = [
    "https://www.proxy-list.download/api/v1/get?type=http&country=IR",
    "https://api.proxyscrape.com/v2/?request=getproxies&protocol=http&country=IR",
]
_working_proxy = {"url": None}
_original_get = requests.get


def _fetch_proxy_candidates():
    candidates = []
    for source in _PROXY_LIST_URLS:
        try:
            resp = _original_get(source, timeout=10)
            lines = [line.strip() for line in resp.text.splitlines() if line.strip()]
            candidates.extend(lines)
        except Exception:
            continue
    return candidates


def _resilient_get(*args, **kwargs):
    kwargs.setdefault("timeout", 15)

    if _working_proxy["url"]:
        try:
            proxies = {"http": f"http://{_working_proxy['url']}", "https": f"http://{_working_proxy['url']}"}
            return _original_get(*args, proxies=proxies, **kwargs)
        except Exception:
            _working_proxy["url"] = None

    try:
        return _original_get(*args, **kwargs)
    except Exception:
        pass

    print("Direct connection failed, trying Iran proxy list...")
    for candidate in _fetch_proxy_candidates():
        try:
            proxies = {"http": f"http://{candidate}", "https": f"http://{candidate}"}
            response = _original_get(*args, proxies=proxies, **kwargs)
            _working_proxy["url"] = candidate
            print(f"Connected via proxy: {candidate}")
            return response
        except Exception:
            continue

    raise ConnectionError("هیچ پروکسی کارآمدی برای دسترسی به TSETMC پیدا نشد")


requests.get = _resilient_get
# ============================================================

START_DATE = '1398-01-01'  # شروع ثابت، پایان همیشه خودکار = امروز شمسی


def get_today_jalali():
    """تاریخ امروز را به فرمت شمسی YYYY-MM-DD برمی‌گرداند"""
    return jdatetime.date.today().strftime('%Y-%m-%d')


def fetch_data():
    """
    Fetch FEZAR and USD/RIAL data with automatic end date (today, Jalali)
    """
    end_date = get_today_jalali()
    print(f"Fetching data from {START_DATE} to {end_date} (today, Jalali)...")

    fezar_data = fpy.Get_Price_History(
        stock="عیار",
        start_date=START_DATE,
        end_date=end_date,
        ignore_date=False,
        adjust_price=True,
        show_weekday=False,
        double_date=False
    )

    usd_data = fpy.Get_USD_RIAL(
        start_date=START_DATE,
        end_date=end_date,
        ignore_date=False,
        show_weekday=False,
        double_date=False
    )

    return fezar_data, usd_data


def jalali_to_gregorian(date_str):
    """
    Convert Jalali date to Gregorian with error handling
    """
    try:
        j_date = jdatetime.datetime.strptime(date_str, '%Y-%m-%d')
        g_date = j_date.togregorian()
        return g_date
    except (ValueError, TypeError):
        return None


def preprocess_data(fezar_df, usd_df):
    """
    Preprocess and merge data with improved date handling
    """
    print("Preprocessing data...")

    if fezar_df.empty or usd_df.empty:
        raise ValueError("Empty DataFrame received")

    fezar_df = fezar_df.reset_index()
    usd_df = usd_df.reset_index()

    fezar_df['date'] = fezar_df['J-Date'].apply(jalali_to_gregorian)
    usd_df['date'] = usd_df['J-Date'].apply(jalali_to_gregorian)

    fezar_df = fezar_df.dropna(subset=['date'])
    usd_df = usd_df.dropna(subset=['date'])

    fezar_df = fezar_df.sort_values('date')
    usd_df = usd_df.sort_values('date')

    merged_df = pd.merge(fezar_df, usd_df, on='date', how='inner',
                        suffixes=('_fezar', '_usd'))

    print(f"Merged data shape: {merged_df.shape}")

    return merged_df


def analyze_polynomial_models(df):
    """
    Analyze multiple polynomial regression models and pick the best by R²
    """
    print("\nAnalyzing FEZAR-USD polynomial regression models...")

    X = df['Close_usd'].values.reshape(-1, 1)
    y = df['Adj Close'].values

    degrees = [2, 3, 4, 5]
    models = {}
    predictions = {}
    residuals = {}
    metrics = {}

    for degree in degrees:
        print(f"Fitting polynomial model of degree {degree}...")
        poly_model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
        poly_model.fit(X, y)
        y_pred = poly_model.predict(X)
        residuals_model = y - y_pred

        r2 = r2_score(y, y_pred)
        mse = mean_squared_error(y, y_pred)
        mae = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mse)

        models[degree] = poly_model
        predictions[degree] = y_pred
        residuals[degree] = residuals_model
        metrics[degree] = {
            'r2': r2,
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'std_residuals': residuals_model.std(),
            'mean_residuals': residuals_model.mean()
        }

    best_degree = max(degrees, key=lambda d: metrics[d]['r2'])
    best_model = models[best_degree]
    best_predictions = predictions[best_degree]
    best_residuals = residuals[best_degree]

    print(f"Best polynomial model: Degree {best_degree} (R² = {metrics[best_degree]['r2']:.4f})")

    current_usd = df['Close_usd'].iloc[-1]
    current_fezar = df['Adj Close'].iloc[-1]

    current_usd_reshaped = np.array([[current_usd]])
    predicted_best = best_model.predict(current_usd_reshaped)[0]
    diff_best = current_fezar - predicted_best

    print(f"\n=== POLYNOMIAL REGRESSION ANALYSIS SUMMARY ===")
    print(f"Current USD Price: {current_usd:.2f}")
    print(f"Current FEZAR Price: {current_fezar:.2f}")
    print(f"Best Model: Polynomial Degree {best_degree}")
    print(f"  R² Score: {metrics[best_degree]['r2']:.4f}")
    print(f"  RMSE: {metrics[best_degree]['rmse']:.2f}")
    print(f"  MAE: {metrics[best_degree]['mae']:.2f}")
    print(f"  Predicted FEZAR: {predicted_best:.2f}")
    print(f"  Difference: {diff_best:.2f} ({'Overvalued' if diff_best > 0 else 'Undervalued'})")

    return {
        'models': models,
        'predictions': predictions,
        'residuals': residuals,
        'metrics': metrics,
        'best_degree': best_degree,
        'best_model': best_model,
        'best_predictions': best_predictions,
        'best_residuals': best_residuals,
        'current_usd': current_usd,
        'current_fezar': current_fezar,
        'predicted_best': predicted_best,
        'diff_best': diff_best
    }


def plot_simplified_analysis(df, best_degree, best_predictions, best_residuals, metrics):
    """
    Create a single, Telegram-friendly image: FEZAR vs USD, accuracy metrics,
    residual % over time, and current valuation status.
    """
    print("Creating simplified analysis plot...")

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 15))

    X = df['Close_usd'].values.reshape(-1, 1)
    y = df['Adj Close'].values
    dates = df['date']

    sort_idx = np.argsort(X.flatten())

    # Plot 1: FEZAR vs USD with regression
    ax1.scatter(X, y, alpha=0.3, color='blue', s=10, label='Actual FEZAR Data')
    ax1.plot(X[sort_idx], best_predictions[sort_idx], color='red', linewidth=2,
             label=f'Best Regression (Degree {best_degree})')

    current_usd = df['Close_usd'].iloc[-1]
    current_fezar = df['Adj Close'].iloc[-1]
    current_predicted = best_predictions[-1]

    ax1.scatter([current_usd], [current_fezar], color='green', s=100,
                label='Current FEZAR', zorder=5, marker='o')
    ax1.scatter([current_usd], [current_predicted], color='orange', s=100,
                label='Current Prediction', zorder=5, marker='s')

    ax1.set_title(f'FEZAR vs USD with Best Regression (Degree {best_degree})')
    ax1.set_xlabel('USD Price')
    ax1.set_ylabel('FEZAR Price')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot 2: Accuracy metrics
    r2 = metrics[best_degree]['r2']
    rmse = metrics[best_degree]['rmse']
    mae = metrics[best_degree]['mae']

    metrics_names = ['R² Score', 'RMSE', 'MAE']
    metrics_values = [r2, rmse, mae]
    colors = ['green' if r2 > 0.8 else 'orange' if r2 > 0.6 else 'red', 'blue', 'blue']

    bars = ax2.bar(metrics_names, metrics_values, color=colors, alpha=0.7)
    ax2.set_title('Model Accuracy Metrics')
    ax2.set_ylabel('Value')
    ax2.grid(True, alpha=0.3)

    for bar, value, name in zip(bars, metrics_values, metrics_names):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + height*0.01,
                f'{value:.4f}' if 'R²' in name else f'{value:.2f}',
                ha='center', va='bottom')

    # Plot 3: Residual % over time
    actual_prices = df['Adj Close'].values
    residual_percentages = (best_residuals / actual_prices) * 100

    mean_residual_pct = np.mean(residual_percentages)
    std_residual_pct = np.std(residual_percentages)

    ax3.plot(dates, residual_percentages, color='blue', linewidth=1.5, alpha=0.8,
             label='Residual %')
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.7, label='Fair Value (0%)')
    ax3.axhline(y=mean_residual_pct, color='red', linestyle='--', alpha=0.7,
                label=f'Mean ({mean_residual_pct:.2f}%)')

    ax3.fill_between(dates, mean_residual_pct + std_residual_pct, mean_residual_pct + 2*std_residual_pct,
                     alpha=0.1, color='orange', label='Overvalued Zone')
    ax3.fill_between(dates, mean_residual_pct - std_residual_pct, mean_residual_pct - 2*std_residual_pct,
                     alpha=0.1, color='orange', label='Undervalued Zone')
    ax3.fill_between(dates, mean_residual_pct + 2*std_residual_pct, residual_percentages.max(),
                     alpha=0.2, color='red', label='Significantly Overvalued')
    ax3.fill_between(dates, mean_residual_pct - 2*std_residual_pct, residual_percentages.min(),
                     alpha=0.2, color='red', label='Significantly Undervalued')

    ax3.set_title('Difference from Regression Over Time (%)')
    ax3.set_xlabel('Date')
    ax3.set_ylabel('Residual Percentage (%)')
    ax3.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)

    # Plot 4: Current status
    current_residual_pct = residual_percentages[-1]

    if abs(current_residual_pct) > mean_residual_pct + 2*std_residual_pct:
        status = "SIGNIFICANTLY OVER/UNDER VALUED"
        status_color = 'red'
    elif abs(current_residual_pct) > mean_residual_pct + std_residual_pct:
        status = "OVER/UNDER VALUED"
        status_color = 'orange'
    else:
        status = "FAIRLY VALUED"
        status_color = 'green'

    categories = ['Current\nResidual %', 'Mean\nResidual %', 'Std\nResidual %']
    values = [current_residual_pct, mean_residual_pct, std_residual_pct]
    colors = [status_color, 'blue', 'gray']

    bars = ax4.bar(categories, values, color=colors, alpha=0.7)
    ax4.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax4.axhline(y=mean_residual_pct + std_residual_pct, color='orange', linestyle='--', alpha=0.7,
                label=f'+1σ ({mean_residual_pct + std_residual_pct:.2f}%)')
    ax4.axhline(y=mean_residual_pct - std_residual_pct, color='orange', linestyle='--', alpha=0.7,
                label=f'-1σ ({mean_residual_pct - std_residual_pct:.2f}%)')

    for bar, value in zip(bars, values):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + (0.1 if height >= 0 else -0.1),
                f'{value:.2f}%', ha='center', va='bottom' if height >= 0 else 'top')

    ax4.set_title(f'Current Valuation Status: {status}')
    ax4.set_ylabel('Residual Percentage (%)')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    ax4.text(0.02, 0.98,
             f'Status: {status}\n'
             f'Current Residual: {current_residual_pct:.2f}%\n'
             f'Current FEZAR: {current_fezar:.0f}\n'
             f'Predicted FEZAR: {current_predicted:.0f}\n'
             f'Difference: {current_fezar - current_predicted:.0f}',
             transform=ax4.transAxes, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor=status_color, alpha=0.3))

    plt.tight_layout()
    # dpi=150 برای حفظ کیفیت بدون خارج شدن از محدودیت ابعادی تلگرام
    plt.savefig('fezar_simplified_analysis.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()

    return status, current_residual_pct


def build_caption(results, status, current_residual_pct):
    r2 = results['metrics'][results['best_degree']]['r2']
    caption = (
        "🟡 <b>تحلیل رگرسیون عیار / دلار</b>\n\n"
        f"📊 مدل: چندجمله‌ای درجه {results['best_degree']} (R²={r2:.3f})\n"
        f"💰 دلار: {results['current_usd']:,.0f}\n"
        f"🪙 عیار: {results['current_fezar']:,.0f}\n"
        f"📍 وضعیت: {status} ({current_residual_pct:+.2f}%)\n\n"
        f"📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>"
    )
    return caption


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
        if r.status_code != 200:
            print("Telegram API error response:", r.text)
        r.raise_for_status()


def main():
    print("Starting FEZAR-USD Polynomial Regression Analysis...")

    fezar_data, usd_data = fetch_data()
    processed_data = preprocess_data(fezar_data, usd_data)

    results = analyze_polynomial_models(processed_data)

    status, current_residual_pct = plot_simplified_analysis(
        processed_data,
        results['best_degree'],
        results['best_predictions'],
        results['best_residuals'],
        results['metrics']
    )

    caption = build_caption(results, status, current_residual_pct)
    send_photo_to_telegram('fezar_simplified_analysis.png', caption)
    print("Sent to Telegram successfully.")

    return results, processed_data


if __name__ == "__main__":
    results, processed_data = main()
