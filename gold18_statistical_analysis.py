import os
import numpy as np
import pandas as pd
import requests
import algotik_tse as att
from datetime import datetime, timedelta
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

BOT_TOKEN = os.environ["BOT_TOKEN"]
CHAT_ID = os.environ["CHAT_ID"]
# فقط برای fallback (اختیاری)؛ منبع اصلی دیگر نوسان نیست
NAVASAN_API_KEY = os.environ.get("NAVASAN_API_KEY", "").strip()

# منبع اصلی: TGJU از طریق algotik_tse (مثل agent.py) — روی GitHub Actions کار می‌کند
# چند نام محتمل برای طلای ۱۸ عیار؛ اولین نامی که داده برگرداند استفاده می‌شود
ALGOTIK_NAME_CANDIDATES = ["geram18", "gold_18", "gold18", "18ayar"]
LOOKBACK_DAYS = int(os.getenv("LOOKBACK_DAYS", "730"))
NAVASAN_ITEM = "18ayar"
YEARS_OF_HISTORY = 2


def fetch_from_algotik():
    last_err = None
    for name in ALGOTIK_NAME_CANDIDATES:
        try:
            print(f"Trying algotik_tse.get_currency(name='{name}') ...")
            df = att.get_currency(
                name=name,
                limit=LOOKBACK_DAYS,
                date_format="gregorian",
                ascending=True,
                progress=False,
            ).copy()
            if df is None or df.empty:
                continue
            df["close"] = pd.to_numeric(df["Close"], errors="coerce")
            df = df[["close"]].dropna()
            df = df[df["close"] > 0]
            if len(df) < 60:
                continue
            df = df.reset_index(drop=True)
            print(f"Gold 18k from algotik_tse ('{name}'): {df.shape}")
            return df
        except Exception as e:
            last_err = e
            print(f"  '{name}' failed: {type(e).__name__}: {e}")
    raise RuntimeError(f"algotik_tse: داده طلای ۱۸ عیار دریافت نشد ({last_err})")


def fetch_from_navasan():
    end_ts = int(datetime.utcnow().timestamp())
    start_ts = int((datetime.utcnow() - timedelta(days=365 * YEARS_OF_HISTORY)).timestamp())
    print("Fallback: fetching Gold 18k OHLC history from Navasan API...")
    r = requests.get(
        "http://api.navasan.tech/ohlcSearch/",
        params={"api_key": NAVASAN_API_KEY, "item": NAVASAN_ITEM, "start": start_ts, "end": end_ts},
        timeout=20,
    )
    r.raise_for_status()
    data = r.json()
    records = list(data.values()) if isinstance(data, dict) else data
    if not records:
        raise RuntimeError("داده‌ای از نوسان دریافت نشد")
    df = pd.DataFrame(records)
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["close"]).sort_values("timestamp").reset_index(drop=True)
    return df[["close"]]


def fetch_gold18_history():
    try:
        return fetch_from_algotik(), "TGJU (algotik_tse)"
    except Exception as e:
        print(f"Primary source failed: {e}")
        if not NAVASAN_API_KEY:
            raise
        return fetch_from_navasan(), "Navasan API (fallback)"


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


def moving_average_19_zone_analysis(prices, window=19, very_expensive_pct=20, caution_pct=10, floor_pct=-10):
    """
    فاصله قیمت از میانگین متحرک ۱۹ روزه به درصد، با آستانه‌های اختصاصی طلای ۱۸ عیار:
    بالای ۲۰٪ خیلی گران، بین ۱۰٪ تا ۲۰٪ منطقه احتیاط، زیر ۱۰-٪ نزدیک کف قیمتی
    """
    ma_series = prices.rolling(window).mean()
    distance_pct_series = ((prices - ma_series) / ma_series * 100).dropna()

    if distance_pct_series.empty:
        return None

    current_distance_pct = distance_pct_series.iloc[-1]

    if current_distance_pct >= very_expensive_pct:
        zone_label = f"🔴 خیلی گران (بالای +{very_expensive_pct:.0f}٪)"
    elif current_distance_pct >= caution_pct:
        zone_label = f"🟠 منطقه احتیاط (بین +{caution_pct:.0f}٪ تا +{very_expensive_pct:.0f}٪)"
    elif current_distance_pct <= floor_pct:
        zone_label = f"🟢 نزدیک کف قیمتی (زیر {floor_pct:.0f}٪)"
    else:
        zone_label = "⚪ بازه عادی"

    return {
        "window": window,
        "current_distance_pct": current_distance_pct,
        "zone_label": zone_label,
        "very_expensive_pct": very_expensive_pct,
        "caution_pct": caution_pct,
        "floor_pct": floor_pct,
    }


def format_ma19_section(ma_result):
    if ma_result is None:
        return "📏 فاصله از میانگین ۱۹ روزه: داده کافی برای محاسبه وجود ندارد\n"

    return (
        "<b>📏 فاصله از میانگین ۱۹ روزه</b>\n"
        f"فاصله فعلی: {ma_result['current_distance_pct']:+.2f}%\n"
        f"وضعیت: {ma_result['zone_label']}\n"
        f"(آستانه‌ها: کف {ma_result['floor_pct']:.0f}٪ | احتیاط +{ma_result['caution_pct']:.0f}٪ | خیلی گران +{ma_result['very_expensive_pct']:.0f}٪)\n"
    )


def advanced_valuation_analysis(prices, window=19, forward_days=30, similarity_tolerance=3.0):
    ma_series = prices.rolling(window).mean()
    distance_pct_series = ((prices - ma_series) / ma_series * 100)

    valid_distance = distance_pct_series.dropna()
    if valid_distance.empty:
        return None

    current_distance = valid_distance.iloc[-1]
    current_price = float(prices.iloc[-1])

    z_score = (current_distance - valid_distance.mean()) / valid_distance.std()
    price_percentile = float((prices <= current_price).mean() * 100)

    df_bt = pd.DataFrame({"distance": distance_pct_series, "price": prices})
    df_bt["fwd_return_pct"] = (df_bt["price"].shift(-forward_days) - df_bt["price"]) / df_bt["price"] * 100
    df_bt = df_bt.dropna()

    similar_mask = (df_bt["distance"] >= current_distance - similarity_tolerance) & \
                   (df_bt["distance"] <= current_distance + similarity_tolerance)
    similar_days = df_bt[similar_mask]

    if len(similar_days) >= 10:
        avg_fwd_return = float(similar_days["fwd_return_pct"].mean())
        win_rate = float((similar_days["fwd_return_pct"] > 0).mean() * 100)
        sample_size = int(len(similar_days))
    else:
        avg_fwd_return = None
        win_rate = None
        sample_size = int(len(similar_days))

    return {
        "z_score": z_score,
        "price_percentile": price_percentile,
        "avg_fwd_return_pct": avg_fwd_return,
        "win_rate_pct": win_rate,
        "sample_size": sample_size,
        "forward_days": forward_days,
    }


def format_advanced_valuation_section(result):
    if result is None:
        return "📐 تحلیل آماری پیشرفته: داده کافی وجود ندارد\n"

    if abs(result["z_score"]) >= 2:
        z_note = "⚠️ انحراف شدید از میانگین تاریخی (خارج از بازه ۲ انحراف معیار)"
    elif abs(result["z_score"]) >= 1:
        z_note = "انحراف قابل‌توجه از میانگین تاریخی"
    else:
        z_note = "در بازه نوسان عادی نسبت به میانگین تاریخی"

    lines = [
        "<b>📐 تحلیل آماری پیشرفته (گران/ارزان بودن)</b>",
        f"z-score فاصله از MA19: {result['z_score']:+.2f} — {z_note}",
        f"رتبه صدکی قیمت فعلی در کل تاریخچه: {result['price_percentile']:.1f}٪ "
        f"(یعنی قیمت فعلی از {result['price_percentile']:.0f}٪ روزهای تاریخچه بالاتر بوده)",
    ]

    if result["avg_fwd_return_pct"] is not None:
        arrow = "🔺" if result["avg_fwd_return_pct"] > 0 else "🔻"
        lines.append(
            f"بک‌تست تاریخی: در {result['sample_size']} مورد مشابه (فاصله نزدیک به وضعیت فعلی از MA19)، "
            f"طی {result['forward_days']} روز بعد میانگین تغییر قیمت {arrow} {result['avg_fwd_return_pct']:+.2f}٪ "
            f"بوده (در {result['win_rate_pct']:.0f}٪ موارد، قیمت رشد کرده است)"
        )
    else:
        lines.append(f"بک‌تست تاریخی: نمونه کافی ({result['sample_size']} مورد) برای این وضعیت خاص در تاریخچه موجود نیست")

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


def build_caption(prices, mc_mean, mc_lower, mc_upper, markov_pred, diagnostics, ma19_result, advanced_result, source_label):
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

    ma19_section = format_ma19_section(ma19_result)
    advanced_section = format_advanced_valuation_section(advanced_result)

    caption = (
        "🟡 <b>تحلیل آماری طلای ۱۸ عیار (هر گرم)</b>\n"
        f"منبع: {source_label} | تاریخ گزارش: {today_g}\n\n"
        f"💰 قیمت فعلی: {current_price:,.0f} تومان (هر گرم)\n\n"
        f"{ma19_section}\n"
        f"{advanced_section}\n"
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
        "⚠️ این تحلیل صرفاً بر پایه مدل‌های آماری روی داده تاریخی است و توصیه سرمایه‌گذاری محسوب نمی‌شود.\n\n"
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
    print("🚀 Starting daily Gold 18k statistical analysis (TGJU via algotik_tse)...")
    df, source_label = fetch_gold18_history()
    prices = df["close"].astype(float)

    print("Running Monte Carlo simulation...")
    mc_mean, mc_lower, mc_upper = monte_carlo_simulation(prices)

    print("Running Markov Chain prediction...")
    markov_pred = markov_chain_prediction(prices)

    print("Computing statistical diagnostics...")
    diagnostics = statistical_diagnostics(prices)

    print("Computing MA19 zone analysis...")
    ma19_result = moving_average_19_zone_analysis(prices)

    print("Computing advanced valuation analysis (z-score, percentile, backtest)...")
    advanced_result = advanced_valuation_analysis(prices)

    caption = build_caption(prices, mc_mean, mc_lower, mc_upper, markov_pred, diagnostics,
                            ma19_result, advanced_result, source_label)
    send_message_to_telegram(caption)
    print("Sent to Telegram successfully.")


if __name__ == "__main__":
    main()
