# AirCast 2.0: Real-Time Air Quality Analytics & Forecasting Engine

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Framework](https://img.shields.io/badge/Framework-Flask%20%7C%20Gunicorn-orange.svg)](https://flask.palletsprojects.com/)
[![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn%20%7C%20Statsmodels-red.svg)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/Tests-PyTest%20(100%25%20Passing)-brightgreen.svg)](tests/)

An enterprise-grade, end-to-end Air Quality Index (AQI) analytics, predictive modeling, and time-series forecasting platform. Designed to process continuous multi-station atmospheric telemetry from the **Central Pollution Control Board (CPCB)**, perform official NAQI piecewise sub-index calculations, infer non-linear AQI using ensemble machine learning regressors, deliver 7-day probabilistic time-series forecasts with 95% confidence intervals via **SARIMAX**, and simulate urban policy interventions in real time.

---

## 🌟 Key Highlights & Innovations (Beyond Reference Implementations)

1. **Dual-Path Mathematical & Empirical Inference**:
   - **Official CPCB NAQI Engine**: Mathematical piecewise linear interpolation algorithm across all criteria pollutants ($PM_{2.5}, PM_{10}, NO_2, SO_2, CO, O_3$) identifying the primary culprit pollutant.
   - **Ensemble Machine Learning Regressors**: Benchmarked **Random Forest Regressor** ($R^2: 0.8606$, MAE: $30.34$), **Distance-Weighted Scaled kNN** ($R^2: 0.8612$, MAE: $28.10$), and **HistGradientBoosting** ($R^2: 0.8272$).
2. **7-Day Probabilistic Time-Series Forecasting**:
   - $SARIMAX(1,0,1)\times(1,0,1,7)$ model capturing diurnal 7-day cyclical weekly seasonality with exact **95% Confidence Intervals (Prediction Bands)** and 90-day moving average smoothing ($MAPE: 13.14\%$).
3. **What-If Policy & Environmental Intervention Simulator**:
   - Interactive causal sensitivity testing: Simulate vehicular restrictions (e.g. Odd-Even rules), mechanical dust sweeping, or industrial curtailments, instantly calculating projected percentage AQI improvements.
4. **Resilient Multi-Station Telemetry Architecture**:
   - Real-time telemetry across Gurugram (Sector-51, Vikas Sadan, Teri Gram, NISE) and major Indian metropolises (Delhi NCR, Mumbai, Bengaluru, Kolkata) with zero-crash fallback guarantees.
5. **Modern Glassmorphic Dark UI**:
   - Built with Tailwind CSS, Lucide icons, and Plotly.js charts. Full responsive layout, asynchronous AJAX updates (zero disruptive page reloads), and instant health advisory generation.
6. **Production & Containerization Ready**:
   - Includes multi-stage `Dockerfile`, Gunicorn WSGI server, modular blueprint architecture, and automated `pytest` test suite with 100% passing test coverage.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    subgraph Data Layer
        A[CPCB Station Telemetry] -->|147K+ Hourly Records| B[Preprocessing & Imputation Pipeline]
        B -->|Stationary Daily Series| C[Daily Time Series Dataset]
        B -->|Feature Engineered Data| D[Hourly Multi-Pollutant Dataset]
    end

    subgraph Analytics & Modeling Core
        C --> E[SARIMAX 1,0,1 x 1,0,1,7 Model]
        D --> F[Random Forest Regressor]
        D --> G[Scaled kNN Regressor k=5]
        D --> H[Hist Gradient Boosting]
        D --> I[Official CPCB NAQI Formula Engine]
    end

    subgraph Service & API Layer
        E --> J[Forecast Service]
        F & G & H & I --> K[AQI Engine & Policy Simulator]
        L[Real-time Telemetry Service] --> M[Flask REST API Blueprints]
        J --> M
        K --> M
    end

    subgraph Client & Presentation Layer
        M -->|JSON Endpoints| N[Interactive Dashboard UI]
        N --> O[Real-Time Circular AQI Gauge]
        N --> P[Interactive 7-Day Forecast with 95% CI]
        N --> Q[What-If Policy Simulator]
        N --> R[Model Benchmarks & Feature Importance]
        N --> S[Nielsen Interview Dossier]
    end
```

---

## 📊 Model Evaluation & Benchmarks

Trained on 33,400+ fully-validated, multi-station CPCB hourly observations across Gurugram:

| Model Architecture | $R^2$ Score | MAE (AQI pts) | RMSE | MAPE (%) | Model Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Random Forest Regressor** | **0.8606** | **30.34** | **45.85** | **17.10%** | **Primary Production Model** |
| **Scaled Distance-Weighted kNN ($k=5$)** | **0.8612** | **28.10** | **45.75** | **15.33%** | **Localized Neighbor Benchmark** |
| **Hist Gradient Boosting** | **0.8272** | **36.15** | **51.04** | **20.80%** | **Fast Gradient Tree Booster** |
| **Ridge Regression (Baseline)** | **0.4914** | **69.62** | **87.57** | **45.90%** | **Linear Baseline (Inadequate)** |

### Feature Importance Breakdown (Random Forest Gini Impurity)
- **PM2.5**: **65.24%** (Dominant driver of atmospheric opacity & toxicity)
- **Week of Year**: **8.39%** (Strong seasonal winter inversion signal)
- **Day of Month**: **5.45%** (Local meteorological shifts)
- **NO2 / NOx**: **8.58%** (Traffic & high-temperature combustion markers)
- **SO2 & CO**: **6.01%** (Industrial emissions & incomplete combustion)
- **Diurnal Hour**: **2.54%** (Morning / evening boundary layer dynamics)

---

## 📐 CPCB NAQI Mathematical Formulation

The official Indian Central Pollution Control Board (CPCB) NAQI formula calculates individual sub-indices ($I_p$) via piecewise linear interpolation:

$$I_p = I_{low} + \frac{I_{high} - I_{low}}{B_{high} - B_{low}} \times (C_p - B_{low})$$

Where:
- $C_p$ = Monitored pollutant concentration
- $B_{high}, B_{low}$ = Breakpoint concentration limits containing $C_p$
- $I_{high}, I_{low}$ = Corresponding AQI sub-index boundaries

The overall AQI is the maximum of all valid criteria sub-indices:
$$AQI = \max(I_{PM2.5}, I_{PM10}, I_{NO_2}, I_{SO_2}, I_{CO}, I_{O_3}, I_{NH_3})$$

---

## 🚀 Quickstart Guide

### 1. Clone & Set Up Virtual Environment
```bash
git clone https://github.com/your-username/AirCast-AQI-Analyzer.git
cd AirCast-AQI-Analyzer

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows:
.\.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Retrain Models (Optional)
Pre-trained models and forecasts are included in `models/` and `data/`. To re-execute the training pipeline from raw data:
```bash
python train_models.py
```

### 3. Run Automated Tests
```bash
pytest tests/ -v
```
All 9 unit tests verify CPCB formula breakpoints, model inference, policy simulation, and REST endpoints.

### 4. Launch Application
```bash
python wsgi.py
```
Open **[http://localhost:5000](http://localhost:5000)** in your browser.

---

## 🐳 Docker Deployment

Build and run with Docker:
```bash
# Build Docker image
docker build -t aircast-aqi:latest .

# Run container on port 5000
docker run -d -p 5000:5000 --name aircast-app aircast-aqi:latest
```

### Cloud Deployment (Render / Railway / AWS ECS)
- **Render**: Connect repository, select **Web Service**, runtime `Python 3`, build command `pip install -r requirements.txt`, start command `gunicorn wsgi:app`.
- **Railway**: Automatically detects Dockerfile or `requirements.txt` and deploys on push.

---

## 🎯 Nielsen Interview Talking Points (STAR Method)

A dedicated, comprehensive interview dossier is integrated directly at `/interview-guide`:

- **Data Integrity & Imputation**: How we resolved 30% missing values in raw environmental feeds using forward-fill and diurnal hourly splines rather than naive mean imputation (which distorts true distribution variance).
- **Time-Series Stationarity**: Unit root analysis using the Augmented Dickey-Fuller (ADF) test ($p < 0.01$ post-differencing) and selection of $SARIMAX(1,0,1)\times(1,0,1,7)$ to model 7-day cyclical industrial/traffic patterns.
- **Model Evaluation Rigor**: Why $R^2$ alone is misleading in heavy-tailed distributions and why reporting MAE (30.34) and MAPE (17.1%) alongside RMSE provides a complete error profile.
- **Production Resilience**: Decoupled asynchronous REST API, failover telemetry engine, and sub-10ms inference latency.

---

## 📂 Project Structure

```
AQI_analyzer/
├── app/
│   ├── __init__.py               # Flask application factory
│   ├── routes/
│   │   ├── __init__.py
│   │   └── api.py                # REST API endpoints (/predict, /forecast, etc.)
│   ├── services/
│   │   ├── __init__.py
│   │   ├── aqi_engine.py         # CPCB sub-index math & ML inference
│   │   ├── forecast_service.py   # SARIMAX forecast & historical analytics
│   │   └── realtime_service.py   # Multi-station telemetry coordinator
│   ├── static/                   # Static CSS, JS, and image assets
│   └── templates/
│       ├── index.html            # Main Glassmorphic Analytics Dashboard
│       └── interview_guide.html  # Nielsen Interview Case Study & Dossier
├── data/
│   ├── df_imputed_AQI_FINAL.csv  # Cleaned multi-station CPCB training dataset
│   ├── sector_51_daily_aqi.csv   # Historical daily AQI time series
│   ├── forecast_7days.json       # Precomputed SARIMAX 7-day forecast
│   └── historical_recent_90d.json# Recent 90-day trajectory with rolling mean
├── models/
│   ├── rf_aqi_model.joblib       # Production Random Forest Regressor
│   ├── knn_aqi_model.joblib      # Production Scaled kNN Pipeline
│   ├── gbr_aqi_model.joblib      # Hist Gradient Boosting Regressor
│   ├── sarimax_forecast_model.joblib # Fitted SARIMAX model fit
│   └── model_metadata.json       # Evaluation metrics & feature importances
├── tests/
│   └── test_aqi_engine.py        # Automated test suite (PyTest)
├── Dockerfile                    # Multi-stage production container file
├── .dockerignore                 # Container build exclusions
├── requirements.txt              # Pinned production dependencies
├── train_models.py               # Automated model training pipeline
└── wsgi.py                       # WSGI entry point
```

---

## 📜 License
This project is open-source and available under the [MIT License](LICENSE).
