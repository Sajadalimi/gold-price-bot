import matplotlib
matplotlib.use('Agg')  # اجرا روی سرور بدون نمایشگر (headless)

import os
import finpy_tse as fpy
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import jdatetime
import requests
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

# Set up beautiful plotting style
try:
    plt.style.use('seaborn-v0_8-darkgrid')
except:
    try:
        plt.style.use('seaborn-darkgrid')
    except:
        plt.style.use('default')
        print("Using default matplotlib style")

plt.rcParams['figure.figsize'] = (20, 16)
plt.rcParams['font.size'] = 12
plt.rcParams['axes.titlesize'] = 16
plt.rcParams['axes.labelsize'] = 14
plt.rcParams['xtick.labelsize'] = 12
plt.rcParams['ytick.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 12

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
_bad_proxies = set()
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
    # حذف پروکسی‌هایی که قبلاً امتحان شده و بی‌فایده بودن
    return [c for c in candidates if c not in _bad_proxies]


def _resilient_get(*args, **kwargs):
    kwargs.setdefault("timeout", 15)

    # اول با آخرین پروکسی سالم امتحان کن
    if _working_proxy["url"]:
        try:
            proxies = {"http": f"http://{_working_proxy['url']}", "https": f"http://{_working_proxy['url']}"}
            return _original_get(*args, proxies=proxies, **kwargs)
        except Exception:
            _working_proxy["url"] = None

    # بدون پروکسی امتحان کن (اگه شبکه مستقیم باز بود)
    try:
        return _original_get(*args, **kwargs)
    except Exception:
        pass

    # پروکسی‌های تازه بگیر و یکی‌یکی تست کن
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

# تاریخ ثابت شروع، تاریخ پایان همیشه خودکار = امروز شمسی
START_DATE = '1400-01-01'


def get_today_jalali():
    """تاریخ امروز را به فرمت شمسی YYYY-MM-DD برمی‌گرداند"""
    today = jdatetime.date.today()
    return today.strftime('%Y-%m-%d')


def fetch_and_process_data():
    """
    Fetch and process USD/RIAL and Kara stock data
    (with retry across different proxies if data comes back empty)
    """
    end_date = get_today_jalali()
    print(f"Fetching data from {START_DATE} to {end_date} (today, Jalali)...")

    max_attempts = 4
    usd_df = None
    kara_df = None

    for attempt in range(1, max_attempts + 1):
        print(f"--- Attempt {attempt}/{max_attempts} ---")

        print("Fetching USD/RIAL data...")
        usd_rial_data = fpy.Get_USD_RIAL(
            start_date=START_DATE,
            end_date=end_date,
            ignore_date=False,
            show_weekday=False,
            double_date=False
        )

        print("Fetching Kara stock price data...")
        kara_data = fpy.Get_Price_History(
            stock="کارا",
            start_date=START_DATE,
            end_date=end_date,
            ignore_date=False,
            adjust_price=True,
            show_weekday=False,
            double_date=False
        )

        usd_df = pd.DataFrame(usd_rial_data) if not isinstance(usd_rial_data, pd.DataFrame) else usd_rial_data.copy()
        kara_df = pd.DataFrame(kara_data) if not isinstance(kara_data, pd.DataFrame) else kara_data.copy()

        if not kara_df.empty and not usd_df.empty:
            break

        print(f"Empty data on attempt {attempt} (likely a bad proxy response for this request).")
        if _working_proxy["url"]:
            print(f"Blacklisting proxy: {_working_proxy['url']}")
            _bad_proxies.add(_working_proxy["url"])
        _working_proxy["url"] = None

    if kara_df is None or kara_df.empty or usd_df is None or usd_df.empty:
        raise RuntimeError("داده معتبر بعد از چند بار تلاش با پروکسی‌های مختلف دریافت نشد")

    print(f"USD data shape: {usd_df.shape}")
    print(f"Kara data shape: {kara_df.shape}")
    print(f"USD columns: {usd_df.columns.tolist()}")
    print(f"Kara columns: {kara_df.columns.tolist()}")

    # Reset index to get the date column back
    usd_df.reset_index(inplace=True)
    kara_df.reset_index(inplace=True)

    # Use first column as date
    usd_date_col = usd_df.columns[0]
    kara_date_col = kara_df.columns[0]

    print(f"Using USD date column: {usd_date_col}")
    print(f"Using Kara date column: {kara_date_col}")

    # Set date as index for easier merging
    usd_df.set_index(usd_date_col, inplace=True)
    kara_df.set_index(kara_date_col, inplace=True)

    # Merge datasets on date
    merged_data = pd.merge(usd_df, kara_df, left_index=True, right_index=True, how='inner')

    print(f"Merged data shape: {merged_data.shape}")
    print(f"Merged columns: {merged_data.columns.tolist()}")

    # Calculate USD/Kara ratio using the Close columns
    merged_data['usd_kara_ratio'] = merged_data['Close_x'] / merged_data['Close_y']

    print(f"Data processed: {len(merged_data)} data points")
    print(f"Ratio range: {merged_data['usd_kara_ratio'].min():.2f} to {merged_data['usd_kara_ratio'].max():.2f}")

    return merged_data


def fit_best_regression_line(data):
    """
    Fit the best regression line using multiple methods and choose the best one
    """
    print("Fitting regression lines...")

    X = np.arange(len(data)).reshape(-1, 1)
    y = data['usd_kara_ratio'].values

    mask = ~np.isnan(y)
    X_clean = X[mask]
    y_clean = y[mask]

    regression_results = {}

    # 1. Linear Regression
    linear_model = LinearRegression()
    linear_model.fit(X_clean, y_clean)
    linear_pred = linear_model.predict(X_clean)
    linear_r2 = r2_score(y_clean, linear_pred)
    regression_results['Linear'] = {
        'model': linear_model,
        'predictions': linear_model.predict(X),
        'r2': linear_r2,
        'type': 'linear'
    }

    # 2. Polynomial Regression (degree 2)
    poly_features = PolynomialFeatures(degree=2)
    X_poly = poly_features.fit_transform(X_clean)
    poly_model = LinearRegression()
    poly_model.fit(X_poly, y_clean)
    poly_pred = poly_model.predict(poly_features.transform(X))
    poly_r2 = r2_score(y_clean, poly_model.predict(X_poly))
    regression_results['Polynomial (deg 2)'] = {
        'model': poly_model,
        'poly_features': poly_features,
        'predictions': poly_pred,
        'r2': poly_r2,
        'type': 'polynomial'
    }

    # 3. Polynomial Regression (degree 3)
    poly_features_3 = PolynomialFeatures(degree=3)
    X_poly_3 = poly_features_3.fit_transform(X_clean)
    poly_model_3 = LinearRegression()
    poly_model_3.fit(X_poly_3, y_clean)
    poly_pred_3 = poly_model_3.predict(poly_features_3.transform(X))
    poly_r2_3 = r2_score(y_clean, poly_model_3.predict(X_poly_3))
    regression_results['Polynomial (deg 3)'] = {
        'model': poly_model_3,
        'poly_features': poly_features_3,
        'predictions': poly_pred_3,
        'r2': poly_r2_3,
        'type': 'polynomial'
    }

    # 4. Moving Average Trend
    window = min(50, len(data) // 10)
    ma_trend = data['usd_kara_ratio'].rolling(window=window, center=True).mean()
    ma_values = ma_trend.values[mask]
    ma_mask = ~np.isnan(ma_values)
    if np.sum(ma_mask) > 0:
        ma_r2 = r2_score(y_clean[ma_mask], ma_values[ma_mask])
    else:
        ma_r2 = 0.0
    regression_results['Moving Average'] = {
        'predictions': ma_trend.values,
        'r2': ma_r2,
        'type': 'moving_average'
    }

    best_model_name = max(regression_results.keys(), key=lambda k: regression_results[k]['r2'])
    best_model = regression_results[best_model_name]

    print(f"Best regression model: {best_model_name} (R² = {best_model['r2']:.4f})")

    return regression_results, best_model_name, best_model


def create_beautiful_plots(data, regression_results, best_model_name, best_model):
    """
    Create simplified plots: USD/Kara ratio with regression line and percentage differences over time
    """
    print("Creating simplified plots...")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))

    ratio_values = data['usd_kara_ratio'].values
    regression_line = best_model['predictions']

    valid_mask = ~np.isnan(regression_line)
    if not np.all(valid_mask):
        print(f"Warning: {np.sum(~valid_mask)} NaN values found in regression line")
        regression_line = pd.Series(regression_line).fillna(method='ffill').fillna(method='bfill').values

    differences = ratio_values - regression_line
    percentage_differences = (differences / regression_line) * 100

    valid_diff_mask = ~np.isnan(percentage_differences)
    if not np.all(valid_diff_mask):
        print(f"Warning: {np.sum(~valid_diff_mask)} NaN values in percentage differences")
        percentage_differences = np.nan_to_num(percentage_differences, nan=0.0)

    # Plot 1: USD/Kara ratio with regression line
    ax1.plot(data.index, ratio_values,
             color='#1f77b4', linewidth=2.5, alpha=0.9,
             label='USD/Kara Ratio', zorder=3)

    ax1.plot(data.index, regression_line,
             color='#ff7f0e', linewidth=3.5, alpha=0.95,
             label=f'{best_model_name} Trend (R² = {best_model["r2"]:.4f})',
             zorder=4, linestyle='--')

    ax1.fill_between(data.index, ratio_values, regression_line,
                     alpha=0.3, color='#2ca02c',
                     label='Deviation from Trend', zorder=2)

    mean_ratio = ratio_values.mean()
    ax1.axhline(y=mean_ratio, color='red', linestyle=':', alpha=0.7,
                label=f'Mean Ratio ({mean_ratio:.2f})', zorder=1)

    ax1.set_title('USD/Kara Ratio with Best Fit Regression Line',
                  fontsize=18, fontweight='bold', pad=20, color='#2c3e50')
    ax1.set_xlabel('Date', fontsize=14, fontweight='bold')
    ax1.set_ylabel('USD/Kara Ratio', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
    ax1.legend(loc='upper left', framealpha=0.95, shadow=True)

    stats_text = f"""USD/Kara Statistics:
Mean: {ratio_values.mean():.2f}
Std Dev: {ratio_values.std():.2f}
Min: {ratio_values.min():.2f}
Max: {ratio_values.max():.2f}
Range: {ratio_values.max() - ratio_values.min():.2f}
Trend R²: {best_model['r2']:.4f}"""

    ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes,
             fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="white",
                      alpha=0.9, edgecolor='gray', linewidth=1))

    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

    # Plot 2: Percentage differences over time with valuation zones
    ax2.plot(data.index, percentage_differences,
             color='#8B4513', linewidth=2, alpha=0.8, label='% Deviation from Trend')

    threshold_high = 5
    threshold_low = -5

    ax2.fill_between(data.index, percentage_differences, threshold_high,
                     where=(percentage_differences >= threshold_high),
                     color='red', alpha=0.3, label='Overvalued Zone (>+5%)')
    ax2.fill_between(data.index, percentage_differences, threshold_low,
                     where=(percentage_differences <= threshold_low),
                     color='green', alpha=0.3, label='Undervalued Zone (<-5%)')

    ax2.axhline(y=threshold_high, color='red', linestyle='--', alpha=0.7, linewidth=2,
                label=f'Overvalued Threshold (+{threshold_high}%)')
    ax2.axhline(y=threshold_low, color='green', linestyle='--', alpha=0.7, linewidth=2,
                label=f'Undervalued Threshold ({threshold_low}%)')
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.8, linewidth=1, label='Fair Value')

    ax2.set_title('Percentage Deviation from Regression Line Over Time',
                  fontsize=16, fontweight='bold')
    ax2.set_xlabel('Date', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Deviation (%)', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right', fontsize=10)

    diff_stats = f"""Deviation Statistics:
Mean: {np.nanmean(percentage_differences):.2f}%
Std: {np.nanstd(percentage_differences):.2f}%
Max: {np.nanmax(percentage_differences):.2f}%
Min: {np.nanmin(percentage_differences):.2f}%"""

    ax2.text(0.02, 0.98, diff_stats, transform=ax2.transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)

    plt.tight_layout()
    fig.suptitle('USD/Kara Ratio Analysis: Regression & Valuation Zones',
                 fontsize=20, fontweight='bold', y=0.98, color='#2c3e50')

    # ذخیره به‌عنوان تصویر به‌جای نمایش (سرور بدون نمایشگر)
    plt.savefig('USD_KARA_Analysis.png', dpi=120, bbox_inches='tight',
                facecolor='white', edgecolor='none')

    overvalued = percentage_differences > threshold_high
    undervalued = percentage_differences < threshold_low
    fair_value = (percentage_differences >= threshold_low) & (percentage_differences <= threshold_high)

    return differences, percentage_differences, overvalued, undervalued, fair_value


def build_summary_caption(data, percentage_differences, overvalued, undervalued, fair_value, best_model_name, best_model):
    """
    خلاصه‌ای کوتاه از تحلیل برای کپشن تلگرام می‌سازد
    """
    current_deviation = percentage_differences[-1]
    if np.isnan(current_deviation):
        current_deviation = np.nanmean(percentage_differences)
        status = "🟡 ارزش منصفانه (میانگین)"
    elif current_deviation > 5:
        status = f"🔴 بیش‌ارزش‌گذاری ({current_deviation:.2f}%+)"
    elif current_deviation < -5:
        status = f"🟢 کم‌ارزش‌گذاری ({current_deviation:.2f}%)"
    else:
        status = f"🟡 ارزش منصفانه ({current_deviation:.2f}%)"

    overvalued_pct = np.sum(overvalued) / len(data) * 100
    undervalued_pct = np.sum(undervalued) / len(data) * 100

    caption = (
        "💵 <b>تحلیل نسبت دلار به سهام کارا</b>\n\n"
        f"📊 مدل برازش: {best_model_name} (R²={best_model['r2']:.3f})\n"
        f"📍 وضعیت فعلی: {status}\n"
        f"🔴 دوره‌های بیش‌ارزش: {overvalued_pct:.1f}%\n"
        f"🟢 دوره‌های کم‌ارزش: {undervalued_pct:.1f}%\n\n"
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
    """
    Main function to run the focused USD/Kara analysis
    """
    print("🚀 Starting Focused USD/Kara Ratio Analysis")
    print("="*60)

    try:
        data = fetch_and_process_data()

        regression_results, best_model_name, best_model = fit_best_regression_line(data)

        differences, percentage_differences, overvalued, undervalued, fair_value = create_beautiful_plots(
            data, regression_results, best_model_name, best_model
        )

        print(f"\n✅ Analysis completed successfully!")
        print(f"📊 The best regression model is: {best_model_name}")
        print(f"📈 R² Score: {best_model['r2']:.4f}")

        caption = build_summary_caption(
            data, percentage_differences, overvalued, undervalued, fair_value, best_model_name, best_model
        )
        send_photo_to_telegram("USD_KARA_Analysis.png", caption)
        print("Sent to Telegram successfully.")

        return data, differences, best_model

    except Exception as e:
        print(f"❌ Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


if __name__ == "__main__":
    data, differences, best_model = main()
