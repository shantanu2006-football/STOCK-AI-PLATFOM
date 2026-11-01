import pandas as pd
import ta


def create_features(df):
    df['SMA_10'] = ta.trend.sma_indicator(df['Close'], window=10)
    df['SMA_50'] = ta.trend.sma_indicator(df['Close'], window=50)
    df['EMA_10'] = ta.trend.ema_indicator(df['Close'], window=10)
    df['RSI'] = ta.momentum.rsi(df['Close'], window=14)

    macd = ta.trend.MACD(df['Close'])
    df['MACD'] = macd.macd()

    bollinger = ta.volatility.BollingerBands(df['Close'])
    df['BB_High'] = bollinger.bollinger_hband()
    df['BB_Low'] = bollinger.bollinger_lband()

    df['Daily_Return'] = df['Close'].pct_change()
    df['Target'] = df['Close'].shift(-1)

    df.dropna(inplace=True)

    return df


if __name__ == "__main__":
    df = pd.read_csv("data/stock_data.csv")

    processed_df = create_features(df)

    processed_df.to_csv("data/processed_stock_data.csv", index=False)

    print(processed_df.head())
