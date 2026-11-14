"""
Unit and integration tests for AQI Analyzer & Forecasting Platform.
"""

import pytest
from app import create_app
from app.services.aqi_engine import aqi_engine
from app.services.forecast_service import forecast_service
from app.services.realtime_service import realtime_service

@pytest.fixture
def client():
    app = create_app()
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client

def test_cpcb_subindex_calculation():
    """Verify CPCB NAQI formula across standard breakpoints."""
    # PM2.5: 30 µg/m3 -> AQI 50 (Good)
    assert round(aqi_engine.calculate_cpcb_subindex("PM2.5", 30)) == 50
    # PM2.5: 60 µg/m3 -> AQI 100 (Satisfactory)
    assert round(aqi_engine.calculate_cpcb_subindex("PM2.5", 60)) == 100
    # PM2.5: 90 µg/m3 -> AQI 200 (Moderate)
    assert round(aqi_engine.calculate_cpcb_subindex("PM2.5", 90)) == 200
    # PM2.5: 120 µg/m3 -> AQI 300 (Poor)
    assert round(aqi_engine.calculate_cpcb_subindex("PM2.5", 120)) == 300
    # PM2.5: 250 µg/m3 -> AQI 400 (Very Poor)
    assert round(aqi_engine.calculate_cpcb_subindex("PM2.5", 250)) == 400

def test_cpcb_category_mapping():
    """Verify category thresholds and advisory structure."""
    cat_good = aqi_engine.get_cpcb_category(45)
    assert cat_good["category"] == "Good"
    
    cat_mod = aqi_engine.get_cpcb_category(150)
    assert cat_mod["category"] == "Moderate"
    
    cat_sev = aqi_engine.get_cpcb_category(450)
    assert cat_sev["category"] == "Severe"

def test_ml_prediction():
    """Verify ML regression inference."""
    res = aqi_engine.predict_ml(
        pm25=120, no=30, no2=45, nox=55, so2=15, co=1.8, model_type="rf"
    )
    assert "predicted_aqi" in res
    assert res["predicted_aqi"] > 0
    assert "cpcb_comparison" in res
    assert res["model_used"] == "Random Forest Regressor"

def test_knn_prediction():
    """Verify Scaled KNN inference."""
    res = aqi_engine.predict_ml(
        pm25=80, no=20, no2=30, nox=40, so2=10, co=1.2, model_type="knn"
    )
    assert "predicted_aqi" in res
    assert res["predicted_aqi"] > 0
    assert "Scaled Distance-Weighted kNN" in res["model_used"]

def test_scenario_simulation():
    """Verify what-if policy intervention calculations."""
    baseline = {"PM2.5": 150, "NO": 35, "NO2": 50, "NOx": 65, "SO2": 20, "CO": 2.0}
    sim = aqi_engine.simulate_scenario(baseline, traffic_reduction_pct=30, dust_control_pct=25)
    assert sim["baseline_aqi"] > 0
    assert sim["simulated_aqi"] <= sim["baseline_aqi"]
    assert "pct_improvement" in sim

def test_api_health_endpoint(client):
    """Verify /api/health."""
    rv = client.get("/api/health")
    assert rv.status_code == 200
    json_data = rv.get_json()
    assert json_data["status"] == "healthy"

def test_api_predict_endpoint(client):
    """Verify /api/predict."""
    payload = {
        "PM2.5": 110,
        "NO": 25,
        "NO2": 40,
        "NOx": 50,
        "SO2": 12,
        "CO": 1.5,
        "model_type": "rf"
    }
    rv = client.post("/api/predict", json=payload)
    assert rv.status_code == 200
    data = rv.get_json()
    assert data["success"] is True
    assert "predicted_aqi" in data["result"]

def test_api_forecast_endpoint(client):
    """Verify /api/forecast."""
    rv = client.get("/api/forecast")
    assert rv.status_code == 200
    data = rv.get_json()
    assert data["success"] is True
    assert len(data["data"]["forecast_days"]) == 7

def test_api_stations_endpoint(client):
    """Verify /api/stations."""
    rv = client.get("/api/stations")
    assert rv.status_code == 200
    data = rv.get_json()
    assert data["success"] is True
    assert len(data["stations"]) >= 4

