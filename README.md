# 📈 StockPricePredictor AI — Full-Stack Stock Price Predictor

> **Upgraded from a 35-line SVR script to a production-grade ML forecasting platform.**  
> Built to demonstrate MNC-level engineering skills on your résumé.

---

## 📁 Project Structure

```
stock-predictor/
├── backend/
│   ├── app.py               ← Flask REST API (the ML brain)
│   └── requirements.txt
├── data/
│   ├── stock1.csv           ← Your original dataset
│   ├── MSFT.csv             ← 252-row synthetic Microsoft data
│   ├── AAPL.csv             ← 252-row synthetic Apple data
│   ├── GOOGL.csv            ← 252-row synthetic Google data
│   └── TSLA.csv             ← 252-row synthetic Tesla data
├── models/                  ← Auto-created; joblib artifacts stored here
│   ├── stock1.pkl
│   ├── MSFT.pkl
│   └── ...
├── frontend/
│   └── index.html           ← Premium dashboard (zero dependencies)
└── README.md
```

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
cd backend
pip install -r requirements.txt

# 2. Start the backend API
python app.py
# → Running on http://localhost:5000

# 3. Open the frontend
Open frontend/index.html in any browser

# 4. In the dashboard:
#    - Select a symbol (MSFT, AAPL, GOOGL, TSLA, stock1)
#    - Click "⚙ Train" to train all 5 models
#    - Click "▶ Predict" to forecast the next 7 days
```

---

## 🔌 API Reference

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Server health check |
| `GET` | `/api/symbols` | List all CSVs + training status |
| `POST` | `/api/train` | Train 5 models on a symbol |
| `POST` | `/api/predict` | Forecast next N days |
| `GET` | `/api/history/<symbol>` | OHLCV + indicators for charting |

### `POST /api/train`
```json
{ "symbol": "MSFT" }
```

### `POST /api/predict`
```json
{
  "symbol":  "MSFT",
  "model":   "RandomForest",
  "n_days":  7
}
```

### Response example
```json
{
  "symbol": "MSFT",
  "model_used": "RandomForest",
  "last_close": 388.42,
  "forecast_dates": ["19-Dec-24", "20-Dec-24", "..."],
  "forecast_prices": [390.1, 391.5, "..."],
  "all_model_next": {
    "SVR_RBF": 389.8,
    "Ridge": 391.2,
    "RandomForest": 390.1,
    "...": "..."
  },
  "historical": [...],
  "indicators": [...]
}
```

---

## 🏆 10 MNC-Grade Upgrades (Original → Production)

---

### 🔼 Upgrade 1: REST API Architecture
**Before:** `predict_price(dates, prices, 29)` — a function call  
**After:** Flask REST API with typed routes, CORS headers, error handlers, HTTP status codes

**Why it matters:** Every ML product in production is a microservice. This shows you understand distributed systems and API design — essential at FAANG/MNC.

---

### 🔼 Upgrade 2: Advanced Feature Engineering (29 Features)
**Before:** Raw row numbers as dates — completely meaningless as a feature  
**After:** 29 technical indicators used by professional quant teams:

| Category | Features |
|----------|----------|
| Trend | SMA 5/10/20, EMA 12/26 |
| Momentum | MACD, MACD Signal, MACD Histogram |
| Oscillator | RSI (14-period) |
| Volatility | Bollinger Bands (Upper/Lower/Width/Position) |
| Returns | Daily Return, 5d/10d Volatility, 5d/10d Momentum |
| Volume | OBV, Volume Ratio |
| Lags | Lag 1/2/3/5 closing prices |

**Why it matters:** Feature engineering is 80% of an ML engineer's job. Quant desks at Goldman Sachs, Two Sigma, and Citadel use exactly these indicators.

---

### 🔼 Upgrade 3: 5-Model Ensemble Comparison
**Before:** 3 SVR kernels, results printed to console  
**After:** 5 models trained, evaluated, and compared — best selected automatically

```
SVR_RBF   | SVR_Linear | SVR_Poly | Ridge | RandomForest
```

**Why it matters:** Never submit a single model to production. Always benchmark. This demonstrates ML maturity and statistical rigor.

---

### 🔼 Upgrade 4: Walk-Forward (Time-Series) Validation
**Before:** `train_test_split()` — random shuffle leaks future data into training  
**After:** `TimeSeriesSplit` with expanding window — the industry-correct method

```python
# WRONG for time-series (data leakage):
X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)

# CORRECT for time-series (walk-forward):
tscv = TimeSeriesSplit(n_splits=5)
for train_idx, val_idx in tscv.split(X):
    model.fit(X[train_idx], y[train_idx])
```

**Why it matters:** Using random split on financial data gives artificially inflated accuracy — a critical error that senior interviewers will immediately spot.

---

### 🔼 Upgrade 5: Model Persistence (joblib)
**Before:** Model retrained every run — no state persistence  
**After:** `joblib.dump()` saves scaler + all models + metadata to disk

```python
joblib.dump({scaler, models, features, trained_at}, "MSFT.pkl")
```

**Why it matters:** Production ML systems never retrain on every request. Trained artifacts are versioned and served. This shows MLOps awareness.

---

### 🔼 Upgrade 6: Iterative Multi-Day Forecasting
**Before:** Predict for a single hardcoded day index (29)  
**After:** Iterative N-day forecast — each prediction becomes the next step's input

**Why it matters:** Single-step prediction is a research toy. Real applications (portfolio planning, risk management) need a forecast horizon of 5–30 days.

---

### 🔼 Upgrade 7: MinMaxScaler Feature Normalization
**Before:** Raw feature values passed directly to SVR  
**After:** `MinMaxScaler` normalizes all features to [0,1] before SVR training

**Why it matters:** SVR is distance-based — unscaled features with wildly different ranges (Close price = 380, Volume = 50,000,000) will completely distort the model.

---

### 🔼 Upgrade 8: Multi-Symbol / Multi-CSV Pipeline
**Before:** Hardcoded path `'C:/Users/vedan/.../stock1.csv'`  
**After:** Dynamic data directory scan — drop any CSV and it appears automatically

```
data/
  stock1.csv   ← your original
  MSFT.csv     ← 252 rows
  AAPL.csv     ← 252 rows
  GOOGL.csv    ← 252 rows
  TSLA.csv     ← 252 rows
  your_new.csv ← appears automatically
```

**Why it matters:** Production data pipelines are parameterized, not hardcoded. Shows software engineering discipline.

---

### 🔼 Upgrade 9: Structured Logging + Error Handling
**Before:** `print("The graph was saved as Stock.png")` — no error handling  
**After:** Python `logging` module with timestamps + structured HTTP error responses

```python
log.info(f"[{symbol}] Training {name}...")
log.error(traceback.format_exc())
return jsonify(error="Training failed — see server logs"), 500
```

**Why it matters:** Production software never crashes silently. Structured logging is non-negotiable in enterprise environments.

---

### 🔼 Upgrade 10: Professional Financial Dashboard
**Before:** `plt.savefig('Stock.png')` — a static PNG saved to disk  
**After:** Interactive web dashboard with:
- Live price chart (Close + SMA5 + SMA20 + Forecast)
- Volume, RSI, and MACD tab views
- Bollinger Bands chart
- 7-day forecast strip with % change per day
- All-5-model next-day comparison
- KPI cards (Last Close, Next Day Forecast, Forecast High/Low)
- Real-time technical signal indicators
- Train/Predict controls with model selection
- Backend health indicator

**Why it matters:** Full-stack means you own both the ML pipeline and the presentation layer. Interviewers from product companies expect this.


## 🚀 Further Improvements for Advanced Roles

1. **LSTM / GRU neural network** — sequential deep learning for time-series
2. **Transformer model** — attention-based architecture (state-of-the-art)
3. **yfinance live data** — real-time price fetching from Yahoo Finance
4. **Backtesting framework** — simulate trading strategy with P&L
5. **Docker containerization** — `docker-compose up` to start everything
6. **WebSocket streaming** — live price updates without polling
7. **Sentiment analysis** — combine technical + news sentiment features
8. **Portfolio optimization** — multi-asset allocation using Modern Portfolio Theory
9. **MLflow experiment tracking** — version models, log parameters/metrics
10. **Kubernetes deployment** — horizontal scaling for high traffic

---

## 🛠 Tech Stack

| Layer | Technology |
|-------|------------|
| Backend | Python 3.10+, Flask |
| ML | scikit-learn (SVR, Ridge, RandomForest), NumPy, Pandas |
| Persistence | joblib |
| Validation | TimeSeriesSplit (walk-forward) |
| Frontend | HTML5 / CSS3 / Vanilla JS |
| Charts | Chart.js 4.4 (CDN) |
| Fonts | DM Serif Display + IBM Plex Mono + Syne |

---
