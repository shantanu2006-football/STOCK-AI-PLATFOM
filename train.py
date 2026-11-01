import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from xgboost import XGBRegressor


def train_model():
    df = pd.read_csv("data/processed_stock_data.csv")

    features = [
        'Open',
        'High',
        'Low',
        'Volume',
        'SMA_10',
        'SMA_50',
        'EMA_10',
        'RSI',
        'MACD',
        'BB_High',
        'BB_Low',
        'Daily_Return'
    ]

    X = df[features]
    y = df['Target']

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mse = mean_squared_error(y_test, predictions)

    print(f"Mean Squared Error: {mse}")

    joblib.dump(model, "models/stock_model.pkl")

    print("Model saved successfully")


if __name__ == "__main__":
    train_model()
