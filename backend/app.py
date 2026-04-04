"""
StockSense AI - Production Backend
MNC-Level Upgrades: REST API, Feature Engineering (RSI/MACD/Bollinger),
5 ML Models, Walk-Forward Validation, Persistence, Multi-CSV support.
"""
import os, copy, logging, traceback
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, request, jsonify
import joblib

from sklearn.svm import SVR
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

BASE_DIR   = Path(__file__).parent
DATA_DIR   = BASE_DIR.parent / "data"
MODELS_DIR = BASE_DIR.parent / "models"
MODELS_DIR.mkdir(exist_ok=True)

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)-8s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

app = Flask(__name__)

@app.after_request
def _cors(r):
    r.headers["Access-Control-Allow-Origin"]  = "*"
    r.headers["Access-Control-Allow-Headers"] = "Content-Type"
    r.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return r

@app.route("/", defaults={"path": ""}, methods=["OPTIONS"])
@app.route("/<path:path>", methods=["OPTIONS"])
def _pre(path=""):
    return jsonify({}), 200


def load_csv(path):
    df = pd.read_csv(path)
    for fmt in ("%d-%b-%y", "%Y-%m-%d", "%m/%d/%Y", "%d/%m/%Y"):
        try:
            df["Date"] = pd.to_datetime(df["Date"], format=fmt); break
        except: continue
    else:
        df["Date"] = pd.to_datetime(df["Date"], dayfirst=True)
    df.sort_values("Date", inplace=True)
    df.reset_index(drop=True, inplace=True)
    for c in ["Open","High","Low","Close","Volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.dropna(subset=["Close"], inplace=True)
    return df


def engineer_features(df):
    d = df.copy()
    for w in (5,10,20):
        d[f"SMA_{w}"] = d["Close"].rolling(w, min_periods=1).mean()
    d["EMA_12"] = d["Close"].ewm(span=12, adjust=False).mean()
    d["EMA_26"] = d["Close"].ewm(span=26, adjust=False).mean()
    d["MACD"]        = d["EMA_12"] - d["EMA_26"]
    d["MACD_Signal"] = d["MACD"].ewm(span=9, adjust=False).mean()
    d["MACD_Hist"]   = d["MACD"] - d["MACD_Signal"]
    delta = d["Close"].diff()
    avg_g = delta.clip(lower=0).rolling(14, min_periods=1).mean()
    avg_l = (-delta).clip(lower=0).rolling(14, min_periods=1).mean()
    d["RSI"] = (100 - 100/(1 + avg_g/avg_l.replace(0,np.nan))).fillna(50)
    bb_mid = d["Close"].rolling(20, min_periods=1).mean()
    bb_std = d["Close"].rolling(20, min_periods=1).std().fillna(0)
    d["BB_Upper"] = bb_mid + 2*bb_std
    d["BB_Lower"] = bb_mid - 2*bb_std
    d["BB_Width"] = (d["BB_Upper"]-d["BB_Lower"])/(bb_mid+1e-9)
    d["BB_Pos"]   = (d["Close"]-d["BB_Lower"])/(d["BB_Upper"]-d["BB_Lower"]+1e-9)
    d["Return"]       = d["Close"].pct_change().fillna(0)
    d["Volatility5"]  = d["Return"].rolling(5, min_periods=1).std().fillna(0)
    d["Volatility10"] = d["Return"].rolling(10,min_periods=1).std().fillna(0)
    d["Mom5"]  = (d["Close"]/d["Close"].shift(5).replace(0,np.nan)-1).fillna(0)
    d["Mom10"] = (d["Close"]/d["Close"].shift(10).replace(0,np.nan)-1).fillna(0)
    vsma = d["Volume"].rolling(5,min_periods=1).mean().replace(0,np.nan)
    d["VolRatio"] = (d["Volume"]/vsma).fillna(1)
    d["OBV"] = (np.sign(d["Return"])*d["Volume"]).cumsum()
    for lag in (1,2,3,5):
        d[f"Lag{lag}"] = d["Close"].shift(lag).bfill()
    d["Target"] = d["Close"].shift(-1)
    d.dropna(subset=["Target"], inplace=True)
    d.reset_index(drop=True, inplace=True)
    return d

FEATURES = [
    "Open","High","Low","Close","Volume",
    "SMA_5","SMA_10","SMA_20","EMA_12","EMA_26",
    "MACD","MACD_Signal","MACD_Hist",
    "RSI","BB_Upper","BB_Lower","BB_Width","BB_Pos",
    "Return","Volatility5","Volatility10","Mom5","Mom10",
    "VolRatio","OBV","Lag1","Lag2","Lag3","Lag5",
]


def build_models():
    return {
        "SVR_RBF":      SVR(kernel="rbf", C=1e3, gamma=0.01, epsilon=0.1),
        "SVR_Linear":   SVR(kernel="linear", C=1e3),
        "SVR_Poly":     SVR(kernel="poly", C=1e3, degree=2, gamma="scale"),
        "Ridge":        Ridge(alpha=1.0),
        "RandomForest": RandomForestRegressor(n_estimators=200, max_depth=8,
                                               random_state=42, n_jobs=-1),
    }


def walk_forward(model, X, y, n_splits=3):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    rmses, maes, r2s = [], [], []
    for tr, va in tscv.split(X):
        m = copy.deepcopy(model)
        m.fit(X[tr], y[tr]); p = m.predict(X[va])
        rmses.append(float(np.sqrt(mean_squared_error(y[va], p))))
        maes.append(float(mean_absolute_error(y[va], p)))
        r2s.append(float(r2_score(y[va], p)))
    return dict(rmse_mean=round(float(np.mean(rmses)),4),
                rmse_std=round(float(np.std(rmses)),4),
                mae_mean=round(float(np.mean(maes)),4),
                r2_mean=round(float(np.mean(r2s)),4))


def train_symbol(df_feat, symbol):
    X_raw = df_feat[FEATURES].values
    y     = df_feat["Target"].values
    scaler = MinMaxScaler()
    X = scaler.fit_transform(X_raw)
    models, results, trained = build_models(), {}, {}
    for name, mdl in models.items():
        log.info(f"[{symbol}] Training {name}...")
        mdl.fit(X, y)
        n_sp = min(3, max(2, len(X)//5))
        cv = walk_forward(mdl, X, y, n_splits=n_sp)
        p_all = mdl.predict(X)
        ins = dict(rmse=round(float(np.sqrt(mean_squared_error(y,p_all))),4),
                   mae=round(float(mean_absolute_error(y,p_all)),4),
                   r2=round(float(r2_score(y,p_all)),4))
        results[name] = dict(cv=cv, in_sample=ins)
        trained[name] = mdl
    joblib.dump(dict(scaler=scaler, models=trained, features=FEATURES,
                     trained_at=datetime.utcnow().isoformat(), n=len(df_feat)),
                MODELS_DIR / f"{symbol}.pkl")
    log.info(f"[{symbol}] Saved.")
    return results


def _load(symbol):
    p = MODELS_DIR / f"{symbol}.pkl"
    return joblib.load(p) if p.exists() else None


def _forecast(art, df_feat, model_name, n_days):
    mdl, scaler, fcols = art["models"][model_name], art["scaler"], art["features"]
    row = df_feat[fcols].iloc[-1:].copy()
    preds = []
    for _ in range(n_days):
        p = float(mdl.predict(scaler.transform(row.values))[0])
        preds.append(round(p, 4))
        nr = row.copy(); prev = float(row["Close"].iloc[0])
        nr["Close"] = p; nr["Return"] = (p-prev)/(prev+1e-9)
        if "Lag5" in nr: nr["Lag5"] = row.get("Lag3", row["Close"]).iloc[0]
        if "Lag3" in nr: nr["Lag3"] = row.get("Lag2", row["Close"]).iloc[0]
        if "Lag2" in nr: nr["Lag2"] = row.get("Lag1", row["Close"]).iloc[0]
        if "Lag1" in nr: nr["Lag1"] = prev
        row = nr
    return preds


def _trading_dates(last, n):
    out, d = [], last + timedelta(days=1)
    while len(out) < n:
        if d.weekday() < 5: out.append(d.strftime("%d-%b-%y"))
        d += timedelta(days=1)
    return out


@app.route("/health")
def health():
    return jsonify(status="ok", ts=datetime.utcnow().isoformat())


@app.route("/api/symbols")
def symbols_route():
    out = []
    for c in sorted(DATA_DIR.glob("*.csv")):
        trained = (MODELS_DIR / f"{c.stem}.pkl").exists()
        art = _load(c.stem) if trained else None
        try: rows = sum(1 for _ in open(c)) - 1
        except: rows = 0
        out.append(dict(symbol=c.stem, trained=trained, rows=rows,
                        trained_at=art["trained_at"] if art else None))
    return jsonify(symbols=out)


@app.route("/api/train", methods=["POST"])
def train_route():
    body = request.get_json(force=True) or {}
    sym  = body.get("symbol","").strip()
    if not sym: return jsonify(error="symbol required"), 400
    csv_p = DATA_DIR / f"{sym}.csv"
    if not csv_p.exists(): return jsonify(error=f"CSV not found: {sym}.csv"), 404
    try:
        df  = load_csv(csv_p)
        dff = engineer_features(df)
        if len(dff) < 5:
            return jsonify(error=f"Only {len(dff)} usable rows — need ≥5"), 400
        results = train_symbol(dff, sym)
        best = min(results, key=lambda k: results[k]["cv"]["rmse_mean"])
        return jsonify(symbol=sym, rows=len(dff), best_model=best, metrics=results)
    except Exception:
        log.error(traceback.format_exc())
        return jsonify(error="Training failed"), 500


@app.route("/api/predict", methods=["POST"])
def predict_route():
    body  = request.get_json(force=True) or {}
    sym   = body.get("symbol","").strip()
    model = body.get("model","RandomForest")
    n     = min(int(body.get("n_days",7)), 30)
    if not sym: return jsonify(error="symbol required"), 400
    art = _load(sym)
    if not art: return jsonify(error=f"'{sym}' not trained — POST /api/train first"), 400
    if model not in art["models"]:
        return jsonify(error=f"Unknown model. Available: {list(art['models'])}"), 400
    try:
        df  = load_csv(DATA_DIR / f"{sym}.csv")
        dff = engineer_features(df)
        preds   = _forecast(art, dff, model, n)
        fdates  = _trading_dates(df["Date"].iloc[-1], n)
        all_next = {}
        for mn in art["models"]:
            try: all_next[mn] = round(_forecast(art,dff,mn,1)[0],4)
            except: pass
        hist = df[["Date","Open","High","Low","Close","Volume"]].copy()
        hist["Date"] = hist["Date"].dt.strftime("%d-%b-%y")
        icols = ["Date","SMA_5","SMA_20","RSI","MACD","BB_Upper","BB_Lower","Volatility10","Return"]
        ind = dff[[c for c in icols if c in dff.columns]].copy()
        if "Date" in ind.columns: ind["Date"] = ind["Date"].dt.strftime("%d-%b-%y")
        return jsonify(symbol=sym, model_used=model, n_days=n,
                       last_close=float(df["Close"].iloc[-1]),
                       last_date=df["Date"].iloc[-1].strftime("%d-%b-%y"),
                       forecast_dates=fdates, forecast_prices=preds,
                       all_model_next=all_next,
                       historical=hist.tail(60).to_dict(orient="records"),
                       indicators=ind.tail(60).to_dict(orient="records"))
    except Exception:
        log.error(traceback.format_exc())
        return jsonify(error="Prediction failed"), 500


@app.route("/api/history/<symbol>")
def history_route(symbol):
    csv_p = DATA_DIR / f"{symbol}.csv"
    if not csv_p.exists(): return jsonify(error=f"No CSV for {symbol}"), 404
    try:
        df  = load_csv(csv_p)
        dff = engineer_features(df)
        cols = ["Date","Open","High","Low","Close","Volume","SMA_5","SMA_20","RSI","MACD","BB_Upper","BB_Lower"]
        out = dff[[c for c in cols if c in dff]].copy()
        out["Date"] = out["Date"].dt.strftime("%d-%b-%y")
        return jsonify(symbol=symbol, data=out.to_dict(orient="records"))
    except Exception:
        log.error(traceback.format_exc()); return jsonify(error="Failed"), 500


@app.errorhandler(404)
def e404(_): return jsonify(error="Not found"), 404
@app.errorhandler(405)
def e405(_): return jsonify(error="Method not allowed"), 405


if __name__ == "__main__":
    log.info(f"Data    -> {DATA_DIR}")
    log.info(f"Models  -> {MODELS_DIR}")
    app.run(host="0.0.0.0", port=5000, debug=True)