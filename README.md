# Stock AI Platform

This predicts the next-day close of a stock with XGBoost, using technical indicators as features.

## Pipeline

| Step | File | Output |
|---|---|---|
| 1. Download daily prices with yfinance (default: AAPL, 2020–2025) | `fetch_data.py` | `data/stock_data.csv` |
| 2. Add indicators: SMA 10/50, EMA 10, RSI 14, MACD, Bollinger Bands, daily return; target = next-day close | `features.py` | `data/processed_stock_data.csv` |
| 3. Train an XGBoost regressor (300 trees, depth 6) and report test MSE | `train.py` | `models/stock_model.pkl` |

## Run

```bash
pip install -r requirements.txt
mkdir -p data models
python fetch_data.py && python features.py && python train.py
```

## Known limitations

- `train.py` uses a random train/test split. On a time series this lets future rows leak into training, so the reported MSE is optimistic. A chronological split or walk-forward backtest is the fix.
- The model predicts the price level rather than the return, so a naive "tomorrow = today" baseline is hard to beat. Compare against that baseline before trusting the MSE.
- `requirements.txt` lists Streamlit and VADER for a planned dashboard and sentiment step. Neither is built yet.
