"""
Stock Price Forecasting - Beginner Guide
========================================
Methods covered:
  1. Moving Average (MA) forecast
  2. Linear Regression trend forecast
  3. Simple Exponential Smoothing (SES)

Requirements:
  pip install yfinance pandas numpy matplotlib scikit-learn
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.linear_model import LinearRegression

# ── Try to import yfinance; fall back to simulated data ──────────────────────
try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False
    print("yfinance not installed → using simulated price data.")
    print("Install with:  pip install yfinance\n")


# ════════════════════════════════════════════════════════════════
# 1. DATA
# ════════════════════════════════════════════════════════════════

def load_stock_data(ticker: str = "AAPL",
                    period: str = "6mo") -> pd.DataFrame:
    """Download historical OHLCV data from Yahoo Finance."""
    df = yf.download(ticker, period=period, auto_adjust=True, progress=False)
    df = df[["Close"]].rename(columns={"Close": "price"})
    df.index = pd.to_datetime(df.index)
    print(f"Downloaded {len(df)} rows for {ticker}")
    return df


def simulate_stock_data(n_days: int = 120,
                        start_price: float = 150.0,
                        daily_vol: float = 0.015,
                        daily_drift: float = 0.0003) -> pd.DataFrame:
    """Generate realistic-looking synthetic price data."""
    np.random.seed(42)
    returns = np.random.normal(daily_drift, daily_vol, n_days)
    prices = start_price * np.cumprod(1 + returns)
    dates = pd.date_range(end=pd.Timestamp.today(), periods=n_days, freq="B")
    return pd.DataFrame({"price": prices}, index=dates)


# ════════════════════════════════════════════════════════════════
# 2. FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════════

def add_moving_averages(df: pd.DataFrame,
                        short: int = 10,
                        long: int = 30) -> pd.DataFrame:
    """Add short and long simple moving averages."""
    df = df.copy()
    df[f"MA_{short}"] = df["price"].rolling(short).mean()
    df[f"MA_{long}"]  = df["price"].rolling(long).mean()
    return df


# ════════════════════════════════════════════════════════════════
# 3. FORECASTING MODELS
# ════════════════════════════════════════════════════════════════

def forecast_moving_average(df: pd.DataFrame,
                             window: int = 10,
                             n_forecast: int = 15) -> pd.Series:
    """
    Moving Average Forecast
    -----------------------
    Projects forward by repeating the slope of the last MA window.
    Simple and intuitive — good starting point for beginners.
    """
    ma = df["price"].rolling(window).mean().dropna()
    slope = (ma.iloc[-1] - ma.iloc[-window]) / window   # avg daily change
    last_price = df["price"].iloc[-1]

    future_prices = [last_price + slope * i for i in range(1, n_forecast + 1)]
    future_dates  = pd.date_range(df.index[-1] + pd.Timedelta(days=1),
                                  periods=n_forecast, freq="B")
    return pd.Series(future_prices, index=future_dates, name="MA_forecast")


def forecast_linear_regression(df: pd.DataFrame,
                                lookback: int = 60,
                                n_forecast: int = 15) -> pd.Series:
    """
    Linear Regression Forecast
    --------------------------
    Fits a straight-line trend through the last `lookback` days and
    extrapolates it into the future.
    """
    recent = df["price"].iloc[-lookback:].copy()
    X = np.arange(len(recent)).reshape(-1, 1)
    y = recent.values

    model = LinearRegression()
    model.fit(X, y)

    future_X  = np.arange(len(recent), len(recent) + n_forecast).reshape(-1, 1)
    predicted = model.predict(future_X)

    future_dates = pd.date_range(df.index[-1] + pd.Timedelta(days=1),
                                 periods=n_forecast, freq="B")
    return pd.Series(predicted, index=future_dates, name="LinReg_forecast")


def forecast_exponential_smoothing(df: pd.DataFrame,
                                    alpha: float = 0.3,
                                    n_forecast: int = 15) -> pd.Series:
    """
    Simple Exponential Smoothing (SES)
    -----------------------------------
    Gives more weight to recent prices (controlled by alpha).
    alpha close to 1 → very reactive; alpha close to 0 → smooth/slow.
    The forecast is a flat line at the last smoothed value — best for
    prices with no clear trend.
    """
    prices = df["price"].values
    smoothed = prices[0]
    for p in prices[1:]:
        smoothed = alpha * p + (1 - alpha) * smoothed

    future_dates = pd.date_range(df.index[-1] + pd.Timedelta(days=1),
                                 periods=n_forecast, freq="B")
    flat_forecast = np.full(n_forecast, smoothed)
    return pd.Series(flat_forecast, index=future_dates, name="SES_forecast")


# ════════════════════════════════════════════════════════════════
# 4. EVALUATION
# ════════════════════════════════════════════════════════════════

def evaluate_on_holdout(df: pd.DataFrame,
                         holdout: int = 15) -> pd.DataFrame:
    """
    Split data into train / test, run all three models on the train set,
    and compute MAE & RMSE against the actual test prices.
    """
    train = df.iloc[:-holdout]
    test  = df.iloc[-holdout:]
    actual = test["price"].values

    results = {}
    for name, forecast_fn, kwargs in [
        ("Moving Average",       forecast_moving_average,       {"n_forecast": holdout}),
        ("Linear Regression",    forecast_linear_regression,    {"n_forecast": holdout}),
        ("Exp. Smoothing (SES)", forecast_exponential_smoothing,{"n_forecast": holdout}),
    ]:
        pred = forecast_fn(train, **kwargs).values
        mae  = np.mean(np.abs(pred - actual))
        rmse = np.sqrt(np.mean((pred - actual) ** 2))
        results[name] = {"MAE": round(mae, 4), "RMSE": round(rmse, 4)}

    return pd.DataFrame(results).T


# ════════════════════════════════════════════════════════════════
# 5. PLOTTING
# ════════════════════════════════════════════════════════════════

def plot_forecast(df: pd.DataFrame,
                  ma_fc: pd.Series,
                  lr_fc: pd.Series,
                  ses_fc: pd.Series,
                  ticker: str = "Stock") -> None:
    """
    Plot historical prices with all three forecasts side-by-side.
    The shaded band shows ±1 std dev of recent daily returns.
    """
    fig, ax = plt.subplots(figsize=(14, 6))

    # Historical
    ax.plot(df.index, df["price"], color="#555", linewidth=1.5, label="Historical price")
    if "MA_10" in df.columns:
        ax.plot(df.index, df["MA_10"], color="#378ADD", linewidth=1.2,
                linestyle="--", alpha=0.7, label="MA-10")
    if "MA_30" in df.columns:
        ax.plot(df.index, df["MA_30"], color="#B5D4F4", linewidth=1.2,
                linestyle="--", alpha=0.7, label="MA-30")

    # Forecasts
    ax.plot(ma_fc.index,  ma_fc.values,  color="#1D9E75", linewidth=2,
            linestyle="-",  marker="o", markersize=3, label="MA forecast")
    ax.plot(lr_fc.index,  lr_fc.values,  color="#D85A30", linewidth=2,
            linestyle="-",  marker="s", markersize=3, label="LinReg forecast")
    ax.plot(ses_fc.index, ses_fc.values, color="#7F77DD", linewidth=2,
            linestyle="-",  marker="^", markersize=3, label="SES forecast")

    # Uncertainty band (±1σ based on recent volatility)
    recent_vol = df["price"].pct_change().dropna().iloc[-30:].std()
    last_p = df["price"].iloc[-1]
    n = len(ma_fc)
    days = np.arange(1, n + 1)
    upper = last_p * (1 + recent_vol * np.sqrt(days))
    lower = last_p * (1 - recent_vol * np.sqrt(days))
    ax.fill_between(ma_fc.index, lower, upper,
                    color="gray", alpha=0.10, label="±1σ uncertainty")

    # Vertical divider
    ax.axvline(df.index[-1], color="gray", linewidth=0.8,
               linestyle=":", alpha=0.6)
    ax.text(df.index[-1], ax.get_ylim()[0],
            "  forecast →", fontsize=9, color="gray", va="bottom")

    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
    ax.xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
    plt.xticks(rotation=30, ha="right")
    ax.set_title(f"{ticker} — Price Forecast (3 methods)", fontsize=14, pad=12)
    ax.set_ylabel("Price ($)")
    ax.legend(loc="upper left", fontsize=9)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig("stock_forecast.png", dpi=150, bbox_inches="tight")
    print("\nChart saved → stock_forecast.png")
    plt.show()


# ════════════════════════════════════════════════════════════════
# 6. MAIN
# ════════════════════════════════════════════════════════════════

def main():
    # ── Config ──────────────────────────────────────────────────
    TICKER      = "AAPL"   # change to any Yahoo Finance ticker
    N_FORECAST  = 15       # trading days to forecast
    MA_SHORT    = 10
    MA_LONG     = 30
    SES_ALPHA   = 0.3      # 0 = very smooth, 1 = very reactive

    # ── Load data ───────────────────────────────────────────────
    if YFINANCE_AVAILABLE:
        df = load_stock_data(ticker=TICKER, period="6mo")
    else:
        df = simulate_stock_data()
        TICKER = "Simulated"

    df = add_moving_averages(df, short=MA_SHORT, long=MA_LONG)

    print(f"\nLatest price:  ${df['price'].iloc[-1]:.2f}")
    print(f"Date range:    {df.index[0].date()} → {df.index[-1].date()}")

    # ── Forecast ────────────────────────────────────────────────
    ma_fc  = forecast_moving_average(df, window=MA_SHORT, n_forecast=N_FORECAST)
    lr_fc  = forecast_linear_regression(df, lookback=60, n_forecast=N_FORECAST)
    ses_fc = forecast_exponential_smoothing(df, alpha=SES_ALPHA, n_forecast=N_FORECAST)

    print(f"\n{'Date':<14} {'MA Forecast':>14} {'LinReg':>14} {'SES':>14}")
    print("-" * 58)
    for d, ma, lr, ses in zip(ma_fc.index, ma_fc, lr_fc, ses_fc):
        print(f"{str(d.date()):<14} {ma:>13.2f}  {lr:>13.2f}  {ses:>13.2f}")

    # ── Evaluate ────────────────────────────────────────────────
    print("\n── Back-test on last 15 days ──")
    metrics = evaluate_on_holdout(df, holdout=15)
    print(metrics.to_string())
    print("\nMAE  = Mean Absolute Error  (lower is better)")
    print("RMSE = Root Mean Squared Error (penalises big misses more)")

    # ── Plot ────────────────────────────────────────────────────
    plot_forecast(df, ma_fc, lr_fc, ses_fc, ticker=TICKER)


if __name__ == "__main__":
    main()