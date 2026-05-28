import yfinance as yf
import pandas as pd


def fetch_stock_data(ticker, start_date, end_date):
    stock = yf.download(ticker, start=start_date, end=end_date)
    stock.reset_index(inplace=True)
    return stock


if __name__ == "__main__":
    data = fetch_stock_data(
        ticker="AAPL",
        start_date="2020-01-01",
        end_date="2025-01-01"
    )

    data.to_csv("data/stock_data.csv", index=False)

    print(data.head())
