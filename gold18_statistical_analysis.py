import os
import numpy as np
import pandas as pd
import requests
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]
NAVASAN_API_KEY = os.environ["NAVASAN_API_KEY"]

ITEM = "18ayar"  # طلای 18 عیار (هر گرم)
YEARS_OF_HISTORY = 2


def fetch_usd_history():
    """
    دریافت تاریخچه OHLC طلای 18 عیار از وب سرویس نوسان
    """
    end_ts = int(datetime.utcnow().timestamp())
    start_ts = int((datetime.utcnow() - timedelta(days=365 * YEARS_OF_HISTORY)).timestamp())

    print(f"Fetching Gold 18k OHLC history from Navasan API...")
    url = "http://api.navasan.tech/ohlcSearch/"
    params = {
        "api_key": NAVASAN_API_KEY,
        "item": ITEM,
        "start": start_ts,
        "end": end_ts,
    }
    r = requests.get(url, params=params, timeout=20)
    r.raise_for_status()
    data = r.json()

    # پاسخ ممکن است آرایه یا دیکشنری از رکوردها باشد؛ هر دو حالت را پوشش می‌دهیم
    if isinstance(data, dict):
        records = list(data.values())
    else:
        records = data

    if not records:
        raise RuntimeError("داده‌ای از نوسان دریافت نشد")

    df = pd.DataFrame(records)
    for col in ["open", "high", "low", "close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["close"]).sort_values("timestamp").reset_index(drop=True)

    print(f"Gold 18k history shape: {df.shape}")
    return df


def monte_carlo_simulation(prices, n_simulations=2000, n_days=7):
    returns = np.log(prices / prices.shift(1)).dropna()
    daily_vol = float(returns.std())
    daily_drift = float(returns.mean())
    drift = daily_drift - (0.5 * daily_vol ** 2)
    last_price = float(prices.iloc[-1])

    sim = np.zeros((n_days, n_simulations))
    sim[0] = last_price
    for t in range(1, n_days):
        shock = np.random.standard_normal(n_simulations)
        sim[t] = sim[t - 1] * np.exp(drift + daily_vol * shock)

    mean_path = np.mean(sim, axis=1)
    ci_lower = np.percentile(sim, 2.5, axis=1)
    ci_upper = np.percentile(sim, 97.5, axis=1)
    return mean_path, ci_lower, ci_upper


def markov_chain_prediction(prices, n_states=5, n_days=7):
    returns = prices.pct_change().dropna().values.flatten()
    percentiles = np.linspace(0, 100, n_states + 1)
    bins = np.percentile(returns, percentiles)
    state_idx = np.digitize(returns, bins[:-1]) - 1
    state_idx = np.clip(state_idx, 0, n_states - 1)

    trans = np.zeros((n_states, n_states))
    for i in range(len(state_idx) - 1):
        trans[state_idx[i], state_idx[i + 1]] += 1
    row_sums = trans.sum(axis=1)
    trans = np.divide(trans, row_sums[:, None], where=row_sums[:, None] != 0)

    state_returns = np.zeros(n_states)
    for s in range(n_states):
        mask = state_idx == s
        if mask.any():
            state_returns[s] = returns[mask].mean()

    current_state = state_idx[-1]
    predicted = [float(prices.iloc[-1])]
    for _ in range(n_days):
        if trans[current_state].sum() > 0:
            next_state = np.random.choice(n_states, p=trans[current_state])
        else:
            next_state = np.random.randint(0, n_states)
        predicted.append(predicted[-1] * (1 + state_returns[next_state]))
        current_state = next_state

    return predicted[1:]


def moving_average_zone_analysis(prices, window, traditional_ceiling_pct=None, traditional_floor_pct=None):
    """
    فاصله قیمت از میانگین متحرک (window روزه) به درصد را محاسبه می‌کند،
    و بر اساس کل تاریخچه موجود، صدک‌های واقعی (empirical) برای تشخیص
    مناطق «معمولاً گران» و «معمولاً ارزان» به دست می‌آورد.
    """
    ma_series = prices.rolling(window).mean()
    distance_pct_series = ((prices - ma_series) / ma_series * 100).dropna()

    if distance_pct_series.empty:
        return None

    current_distance_pct = distance_pct_series.iloc[-1]

    # صدک‌های تاریخی: ۹۰ام به‌عنوان مرز منطقه گران، ۱۰ام به‌عنوان مرز منطقه ارزان
    empirical_expensive = float(np.percentile(distance_pct_series, 90))
    empirical_cheap = float(np.percentile(distance_pct_series, 10))

    if current_distance_pct >= empirical_expensive:
        empirical_zone = "🔴 در منطقه گران تاریخی (صدک ۹۰ به بالا)"
    elif current_distance_pct <= empirical_cheap:
        empirical_zone = "🟢 در منطقه ارزان تاریخی (صدک ۱۰ به پایین)"
    else:
        empirical_zone = "⚪ خارج از مناطق افراطی تاریخی"

    result = {
        "window": window,
        "current_distance_pct": current_distance_pct,
        "empirical_expensive": empirical_expensive,
        "empirical_cheap": empirical_cheap,
        "empirical_zone": empirical_zone,
    }

    if traditional_ceiling_pct is not None and traditional_floor_pct is not None:
        if current_distance_pct >= traditional_ceiling_pct:
            traditional_zone = f"🔴 بالای سقف قاعده کلاسیک (+{traditional_ceiling_pct:.0f}%)"
        elif current_distance_pct <= traditional_floor_pct:
            traditional_zone = f"🟢 پایین کف قاعده کلاسیک ({traditional_floor_pct:.0f}%)"
        else:
            traditional_zone = "⚪ داخل بازه عادی (قاعده کلاسیک)"
        result["traditional_ceiling_pct"] = traditional_ceiling_pct
        result["traditional_floor_pct"] = traditional_floor_pct
        result["traditional_zone"] = traditional_zone

    return result


def format_ma_zone_section(ma_result, title):
    if ma_result is None:
        return f"{title}: داده کافی برای محاسبه وجود ندارد\n"

    lines = [
        f"<b>{title}</b>",
        f"فاصله فعلی از میانگین: {ma_result['current_distance_pct']:+.2f}%",
    ]

    if "traditional_zone" in ma_result:
        lines.append(
            f"طبق قاعده کلاسیک (سقف +{ma_result['traditional_ceiling_pct']:.0f}% / "
            f"کف {ma_result['traditional_floor_pct']:.0f}%): {ma_result['traditional_zone']}"
        )

    lines.append(
        f"طبق آمار تاریخی همین دارایی (صدک ۹۰: {ma_result['empirical_expensive']:+.1f}% / "
        f"صدک ۱۰: {ma_result['empirical_cheap']:+.1f}%): {ma_result['empirical_zone']}"
    )
    return "\n".join(lines) + "\n"


def statistical_diagnostics(prices):
    returns = prices.pct_change().dropna()
    diagnostics = {
        "mean_daily_return_pct": returns.mean() * 100,
        "std_daily_return_pct": returns.std() * 100,
        "skewness": stats.skew(returns),
        "kurtosis": stats.kurtosis(returns),
        "annualized_vol_pct": returns.std() * np.sqrt(252) * 100,
    }
    try:
        jb_stat, jb_pvalue = stats.jarque_bera(returns)
        diagnostics["jarque_bera_pvalue"] = jb_pvalue
    except Exception:
        diagnostics["jarque_bera_pvalue"] = None
    return diagnostics


def build_caption(prices, mc_mean, mc_lower, mc_upper, markov_pred, diagnostics, ma200_result, ma20_result):
    current_price = float(prices.iloc[-1])
    today_g = datetime.now().strftime("%Y-%m-%d")

    mc_7day = mc_mean[-1]
    mc_change_pct = (mc_7day - current_price) / current_price * 100
    markov_7day = markov_pred[-1]
    markov_change_pct = (markov_7day - current_price) / current_price * 100
    ensemble_7day = (mc_7day + markov_7day) / 2
    ensemble_change_pct = (ensemble_7day - current_price) / current_price * 100

    trend_arrow = "🔺" if ensemble_change_pct > 0 else ("🔻" if ensemble_change_pct < 0 else "➖")

    normality_note = ""
    if diagnostics["jarque_bera_pvalue"] is not None:
        if diagnostics["jarque_bera_pvalue"] < 0.05:
            normality_note = "توزیع بازده‌ها نرمال نیست (نوسانات ناگهانی محتمل‌تر از حد معمول)"
        else:
            normality_note = "توزیع بازده‌ها نسبتاً نرمال است"

    ma200_section = format_ma_zone_section(ma200_result, "📏 فاصله از میانگین ۲۰۰ روزه")
    ma20_section = format_ma_zone_section(ma20_result, "📏 فاصله از میانگین ۲۰ روزه")

    caption = (
        "🟡 <b>تحلیل آماری طلای ۱۸ عیار (هر گرم)</b>\n"
        f"منبع: Navasan API | تاریخ گزارش: {today_g}\n\n"
        f"💰 قیمت فعلی: {current_price:,.0f} تومان (هر گرم)\n\n"
        f"{ma200_section}\n"
        f"{ma20_section}\n"
        "📊 <b>پیش‌بینی ۷ روز آینده:</b>\n"
        f"• مونت‌کارلو: {mc_7day:,.0f} تومان (هر گرم) ({mc_change_pct:+.2f}%)\n"
        f"   بازه اطمینان ۹۵٪: {mc_lower[-1]:,.0f} تا {mc_upper[-1]:,.0f}\n"
        f"• زنجیره مارکوف: {markov_7day:,.0f} تومان (هر گرم) ({markov_change_pct:+.2f}%)\n"
        f"• میانگین ترکیبی: {ensemble_7day:,.0f} تومان (هر گرم) {trend_arrow} ({ensemble_change_pct:+.2f}%)\n\n"
        "📈 <b>آمار توصیفی بازده روزانه:</b>\n"
        f"• میانگین: {diagnostics['mean_daily_return_pct']:+.3f}%\n"
        f"• انحراف معیار: {diagnostics['std_daily_return_pct']:.3f}%\n"
        f"• نوسان سالانه‌شده: {diagnostics['annualized_vol_pct']:.1f}%\n"
        f"• چولگی: {diagnostics['skewness']:.2f} | کشیدگی: {diagnostics['kurtosis']:.2f}\n"
        f"• {normality_note}\n\n"
        "⚠️ این تحلیل صرفاً بر پایه مدل‌های آماری ساده (مونت‌کارلو و زنجیره مارکوف) روی داده تاریخی است و توصیه سرمایه‌گذاری محسوب نمی‌شود.\n\n"
        "📢 <a href='https://t.me/GoldSAinvest'>t.me/GoldSAinvest</a>"
    )
    return caption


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
    print("🚀 Starting daily Gold 18k statistical analysis (Navasan API)...")
    df = fetch_usd_history()
    prices = df["close"].astype(float)

    print("Running Monte Carlo simulation...")
    mc_mean, mc_lower, mc_upper = monte_carlo_simulation(prices)

    print("Running Markov Chain prediction...")
    markov_pred = markov_chain_prediction(prices)

    print("Computing statistical diagnostics...")
    diagnostics = statistical_diagnostics(prices)

    print("Computing moving average zone analysis (200d and 20d)...")
    ma200_result = moving_average_zone_analysis(
        prices, window=200, traditional_ceiling_pct=25, traditional_floor_pct=-10
    )
    ma20_result = moving_average_zone_analysis(prices, window=20)

    caption = build_caption(prices, mc_mean, mc_lower, mc_upper, markov_pred, diagnostics, ma200_result, ma20_result)
    send_message_to_telegram(caption)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
