"""
Train and evaluate production ML models and Time Series models for the Air Quality Index (AQI) Platform.
Generates model artifacts, evaluation benchmarks, and time-series forecasts.
"""

import os
import json
import logging
from datetime import datetime, timedelta
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

FEATURE_COLS = ["PM2.5", "NO", "NO2", "NOx", "SO2", "CO", "Day", "Month", "Week", "Hour"]
TARGET_COL = "AQI"

def train_ml_models():
    logger.info("Loading hourly CPCB dataset for ML model training...")
    df_path = os.path.join(DATA_DIR, "df_imputed_AQI_FINAL.csv")
    df = pd.read_csv(df_path)
    
    # Filter valid features and target
    clean_df = df[FEATURE_COLS + [TARGET_COL]].dropna()
    logger.info(f"Cleaned dataset records: {len(clean_df)}")
    
    # Split train/test
    X = clean_df[FEATURE_COLS]
    y = clean_df[TARGET_COL]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    
    # Define model candidates
    candidate_models = {
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100, max_depth=16, min_samples_split=4, random_state=42, n_jobs=-1
        ),
        "Hist Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=150, max_depth=12, learning_rate=0.08, random_state=42
        ),
        "Scaled Distance-Weighted kNN (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("knn", KNeighborsRegressor(n_neighbors=5, weights="distance"))
        ]),
        "Ridge Regression (Baseline)": Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=1.0))
        ])
    }
    
    benchmarks = {}
    fitted_models = {}
    
    for name, model in candidate_models.items():
        logger.info(f"Training {name}...")
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        
        r2 = float(r2_score(y_test, preds))
        mae = float(mean_absolute_error(y_test, preds))
        rmse = float(root_mean_squared_error(y_test, preds))
        mape = float(np.mean(np.abs((y_test - preds) / np.maximum(y_test, 1))) * 100)
        
        benchmarks[name] = {
            "r2": round(r2, 4),
            "mae": round(mae, 2),
            "rmse": round(rmse, 2),
            "mape": round(mape, 2)
        }
        fitted_models[name] = model
        logger.info(f"{name} -> R2: {r2:.4f}, MAE: {mae:.2f}, RMSE: {rmse:.2f}, MAPE: {mape:.2f}%")
        
    # Feature importances from Random Forest
    rf_model = fitted_models["Random Forest Regressor"]
    importances = rf_model.feature_importances_
    feature_importance_dict = {
        feat: round(float(imp * 100), 2)
        for feat, imp in sorted(zip(FEATURE_COLS, importances), key=lambda x: x[1], reverse=True)
    }
    
    # Save artifacts
    logger.info("Saving model artifacts...")
    joblib.dump(fitted_models["Random Forest Regressor"], os.path.join(MODELS_DIR, "rf_aqi_model.joblib"))
    joblib.dump(fitted_models["Hist Gradient Boosting"], os.path.join(MODELS_DIR, "gbr_aqi_model.joblib"))
    joblib.dump(fitted_models["Scaled Distance-Weighted kNN (k=5)"], os.path.join(MODELS_DIR, "knn_aqi_model.joblib"))
    
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "total_training_samples": len(X_train),
        "total_test_samples": len(X_test),
        "feature_columns": FEATURE_COLS,
        "target_column": TARGET_COL,
        "benchmarks": benchmarks,
        "feature_importances_pct": feature_importance_dict,
        "dataset_statistics": {
            "PM25_mean": round(float(clean_df["PM2.5"].mean()), 2),
            "PM25_max": round(float(clean_df["PM2.5"].max()), 2),
            "NO2_mean": round(float(clean_df["NO2"].mean()), 2),
            "SO2_mean": round(float(clean_df["SO2"].mean()), 2),
            "CO_mean": round(float(clean_df["CO"].mean()), 2),
            "AQI_mean": round(float(clean_df["AQI"].mean()), 2),
            "AQI_std": round(float(clean_df["AQI"].std()), 2)
        }
    }
    
    with open(os.path.join(MODELS_DIR, "model_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
        
    logger.info("ML models successfully trained and serialized.")
    return metadata

def train_and_generate_forecast():
    logger.info("Training SARIMAX time-series model on daily AQI series...")
    daily_csv = os.path.join(DATA_DIR, "sector_51_daily_aqi.csv")
    df = pd.read_csv(daily_csv)
    df["Date"] = pd.to_datetime(df["Date"])
    df.set_index("Date", inplace=True)
    df["AQI"] = df["AQI"].ffill()
    
    # Clean series
    series = df["AQI"]
    
    # Fit SARIMAX (1, 0, 1) x (1, 0, 1, 7)
    order = (1, 0, 1)
    seasonal_order = (1, 0, 1, 7)
    
    logger.info(f"Fitting SARIMAX{order}x{seasonal_order} on {len(series)} daily records...")
    model = SARIMAX(series, order=order, seasonal_order=seasonal_order, enforce_stationarity=False, enforce_invertibility=False)
    fitted = model.fit(disp=False)
    
    # Save SARIMAX model fit
    joblib.dump(fitted, os.path.join(MODELS_DIR, "sarimax_forecast_model.joblib"))
    
    # Forecast 7 days ahead
    forecast_res = fitted.get_forecast(steps=7)
    forecast_mean = forecast_res.predicted_mean
    conf_int = forecast_res.conf_int(alpha=0.05) # 95% CI
    
    # Generate dates starting from tomorrow or next day
    last_date = series.index[-1]
    forecast_dates = [last_date + timedelta(days=i) for i in range(1, 8)]
    
    forecast_records = []
    for i in range(7):
        pt_est = max(10, round(float(forecast_mean.iloc[i])))
        lower_b = max(10, round(float(conf_int.iloc[i, 0])))
        upper_b = max(pt_est + 5, round(float(conf_int.iloc[i, 1])))
        d_str = forecast_dates[i].strftime("%Y-%m-%d")
        
        # Category scale
        if pt_est <= 50:
            category = "Good"
            color = "#10b981"
        elif pt_est <= 100:
            category = "Satisfactory"
            color = "#84cc16"
        elif pt_est <= 200:
            category = "Moderate"
            color = "#eab308"
        elif pt_est <= 300:
            category = "Poor"
            color = "#f97316"
        elif pt_est <= 400:
            category = "Very Poor"
            color = "#ef4444"
        else:
            category = "Severe"
            color = "#881337"
            
        forecast_records.append({
            "date": d_str,
            "day_name": forecast_dates[i].strftime("%A"),
            "aqi": pt_est,
            "lower_bound": lower_b,
            "upper_bound": upper_b,
            "category": category,
            "color": color
        })
        
    # Save 7-day forecast JSON
    with open(os.path.join(DATA_DIR, "forecast_7days.json"), "w") as f:
        json.dump(forecast_records, f, indent=2)
        
    # Save the last 90 days historical series for fast chart rendering
    recent_history = df.tail(90).reset_index()
    recent_records = [
        {
            "date": row["Date"].strftime("%Y-%m-%d"),
            "aqi": round(float(row["AQI"]))
        }
        for _, row in recent_history.iterrows()
    ]
    with open(os.path.join(DATA_DIR, "historical_recent_90d.json"), "w") as f:
        json.dump(recent_records, f, indent=2)
        
    logger.info("Time-series forecast and historical series successfully generated.")

if __name__ == "__main__":
    train_ml_models()
    train_and_generate_forecast()
    print("ALL TRAINING AND FORECASTING PIPELINES COMPLETE!")

