import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
import warnings
warnings.filterwarnings("ignore")

def fetch_stock_data(ticker, period="2y"):
    """Fetch historical stock data using yfinance"""
    stock = yf.Ticker(ticker)
    df = stock.history(period=period)
    if df.empty:
        raise ValueError(f"No data found for ticker '{ticker}'. Please check the symbol.")
    info = stock.info
    company_name = info.get("longName", ticker)
    return df, company_name

def prepare_data(df, sequence_length=60):
    """Scale and create sequences for LSTM"""
    close_prices = df["Close"].values.reshape(-1, 1)
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(close_prices)

    X, y = [], []
    for i in range(sequence_length, len(scaled_data)):
        X.append(scaled_data[i - sequence_length:i, 0])
        y.append(scaled_data[i, 0])

    X, y = np.array(X), np.array(y)
    X = X.reshape((X.shape[0], X.shape[1], 1))
    return X, y, scaler, close_prices

def build_lstm_model(sequence_length=60):
    """Build LSTM neural network"""
    model = Sequential([
        LSTM(64, return_sequences=True, input_shape=(sequence_length, 1)),
        Dropout(0.2),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model

def predict_stock(ticker):
    """Full pipeline: fetch → train → predict"""
    df, company_name = fetch_stock_data(ticker)

    sequence_length = 60
    X, y, scaler, close_prices = prepare_data(df, sequence_length)

    # Train/test split (80/20)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Build and train model
    model = build_lstm_model(sequence_length)
    model.fit(X_train, y_train, epochs=15, batch_size=32, verbose=0)

    # Predict on test set
    predicted_scaled = model.predict(X_test, verbose=0)
    predicted_prices = scaler.inverse_transform(predicted_scaled)
    actual_prices = scaler.inverse_transform(y_test.reshape(-1, 1))

    # Predict NEXT day price
    last_sequence = close_prices[-sequence_length:]
    last_scaled = scaler.transform(last_sequence)
    last_input = last_scaled.reshape(1, sequence_length, 1)
    next_day_scaled = model.predict(last_input, verbose=0)
    next_day_price = scaler.inverse_transform(next_day_scaled)[0][0]

    # Dates for test period
    dates = df.index[split + sequence_length:]
    date_strings = [str(d.date()) for d in dates]

    # Calculate accuracy (MAPE)
    mape = np.mean(np.abs((actual_prices - predicted_prices) / actual_prices)) * 100
    accuracy = round(100 - mape, 2)

    current_price = float(close_prices[-1][0])
    change = next_day_price - current_price
    change_pct = (change / current_price) * 100

    return {
        "ticker": ticker.upper(),
        "company_name": company_name,
        "current_price": round(current_price, 2),
        "predicted_next_price": round(float(next_day_price), 2),
        "change": round(float(change), 2),
        "change_pct": round(float(change_pct), 2),
        "accuracy": accuracy,
        "dates": date_strings,
        "actual_prices": [round(float(p[0]), 2) for p in actual_prices],
        "predicted_prices": [round(float(p[0]), 2) for p in predicted_prices],
    }
