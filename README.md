# 📈 StockSense — AI Stock Price Predictor

A mobile-friendly web app that uses an **LSTM deep learning model** to predict stock prices.

## 🧠 Tech Stack
- **Backend:** Python, Flask
- **ML Model:** LSTM (Long Short-Term Memory) via TensorFlow/Keras
- **Data:** yfinance (real historical stock data)
- **Charts:** Plotly.js
- **Frontend:** HTML, CSS (mobile-first design)

## 🚀 How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Start the server
```bash
python app.py
```

### 3. Open in browser
```
http://localhost:5000
```

## 💡 How It Works
1. User enters a stock ticker (e.g., AAPL, TSLA, TCS.NS)
2. App fetches 2 years of historical data using yfinance
3. LSTM model is trained on 80% of the data
4. Predictions are made on the remaining 20%
5. Next day's price is predicted using the last 60 days
6. Results are displayed with an interactive chart

## 📊 Model Architecture
- Layer 1: LSTM (64 units) + Dropout (20%)
- Layer 2: LSTM (64 units) + Dropout (20%)
- Layer 3: Dense (32 units)
- Layer 4: Dense (1 unit) — output
- Optimizer: Adam | Loss: MSE

## ⚠️ Disclaimer
For educational/resume purposes only. Not financial advice.
