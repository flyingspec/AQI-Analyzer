"""
RESTful API endpoints for the AQI Analyzer & Forecasting Platform.
"""

from datetime import datetime
from flask import Blueprint, request, jsonify
from app.services.aqi_engine import aqi_engine
from app.services.forecast_service import forecast_service
from app.services.realtime_service import realtime_service
from app.services.pipeline_runner import pipeline_runner

api_bp = Blueprint("api", __name__, url_prefix="/api")

@api_bp.route("/pipeline/status", methods=["GET"])
def pipeline_status():
    """Returns status and logs of the running AirCast architecture pipeline."""
    return jsonify({"success": True, "data": pipeline_runner.get_pipeline_status()}), 200

@api_bp.route("/pipeline/run", methods=["POST"])
def pipeline_run():
    """Manually triggers execution of the AirCast retraining & forecast pipeline."""
    res = pipeline_runner.run_pipeline(force_retrain=True)
    return jsonify({"success": True, "result": res}), 200

@api_bp.route("/health", methods=["GET"])
def health():
    """Health check endpoint for deployment monitoring."""
    return jsonify({
        "status": "healthy",
        "service": "AQI Analytics & Forecasting Engine",
        "version": "2.0.0",
        "timestamp": datetime.now().isoformat(),
        "models_loaded": {
            "random_forest": aqi_engine.rf_model is not None,
            "scaled_knn": aqi_engine.knn_model is not None,
            "hist_gradient_boost": aqi_engine.gbr_model is not None
        }
    }), 200

@api_bp.route("/leaderboard", methods=["GET"])
def get_leaderboard():
    """Returns top 5 cleanest vs top 5 most polluted stations across India."""
    board = realtime_service.get_national_leaderboard(aqi_engine.compute_cpcb_overall)
    return jsonify({"success": True, "data": board}), 200

@api_bp.route("/stations", methods=["GET"])
def list_stations():
    """List all monitored real-time air quality stations."""
    data = realtime_service.get_all_stations_summary(aqi_engine.compute_cpcb_overall)
    return jsonify({"success": True, "count": len(data), "stations": data}), 200

@api_bp.route("/stations/<station_id>", methods=["GET"])
def get_station(station_id):
    """Get live telemetry for a specific monitoring station."""
    data = realtime_service.get_station_telemetry(station_id, aqi_engine.compute_cpcb_overall)
    return jsonify({"success": True, "data": data}), 200

@api_bp.route("/predict", methods=["POST"])
def predict():
    """
    Predict AQI using Machine Learning models + CPCB Sub-Index comparison.
    Accepts JSON body or Form Data.
    """
    data = request.get_json(silent=True) or request.form.to_dict()
    
    try:
        pm25 = float(data.get("PM2.5", 0.0))
        no = float(data.get("NO", 0.0))
        no2 = float(data.get("NO2", 0.0))
        nox = float(data.get("NOx", 0.0))
        so2 = float(data.get("SO2", 0.0))
        co = float(data.get("CO", 0.0))
        model_type = str(data.get("model_type", "rf"))
        
        # Optional manual temporal overrides
        day = int(data["Day"]) if "Day" in data and str(data["Day"]).isdigit() else None
        month = int(data["Month"]) if "Month" in data and str(data["Month"]).isdigit() else None
        week = int(data["Week"]) if "Week" in data and str(data["Week"]).isdigit() else None
        hour = int(data["Hour"]) if "Hour" in data and str(data["Hour"]).isdigit() else None

        result = aqi_engine.predict_ml(
            pm25=pm25, no=no, no2=no2, nox=nox, so2=so2, co=co,
            model_type=model_type, day=day, month=month, week=week, hour=hour
        )
        return jsonify({"success": True, "result": result}), 200
    except ValueError as ve:
        return jsonify({"success": False, "error": f"Invalid numerical parameter: {str(ve)}"}), 400
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

@api_bp.route("/forecast", methods=["GET"])
def get_forecast():
    """Returns 7-day SARIMAX AQI forecast with 95% confidence intervals."""
    station = request.args.get("station")
    data = forecast_service.get_7day_forecast(station_id=station)
    return jsonify({"success": True, "data": data}), 200

@api_bp.route("/history", methods=["GET"])
def get_history():
    """Returns recent 90-day historical daily AQI series and moving average."""
    days = request.args.get("days", default=90, type=int)
    data = forecast_service.get_historical_trends(days=days)
    return jsonify({"success": True, "data": data}), 200

@api_bp.route("/metrics", methods=["GET"])
def get_metrics():
    """Returns ML benchmark metrics, feature importances, and statistical properties."""
    benchmarks = forecast_service.get_model_benchmarks()
    importances = forecast_service.get_feature_importances()
    stats = aqi_engine.metadata.get("dataset_statistics", {})
    return jsonify({
        "success": True,
        "benchmarks": benchmarks,
        "feature_importances": importances,
        "dataset_statistics": stats
    }), 200

@api_bp.route("/simulate", methods=["POST"])
def simulate():
    """
    Simulate environmental policy interventions (Traffic, Dust, Industry).
    """
    data = request.get_json(silent=True) or request.form.to_dict()
    try:
        baseline = {
            "PM2.5": float(data.get("PM2.5", 120)),
            "NO": float(data.get("NO", 30)),
            "NO2": float(data.get("NO2", 45)),
            "NOx": float(data.get("NOx", 55)),
            "SO2": float(data.get("SO2", 15)),
            "CO": float(data.get("CO", 1.8))
        }
        traffic = float(data.get("traffic_reduction_pct", 0.0))
        dust = float(data.get("dust_control_pct", 0.0))
        industry = float(data.get("industrial_curb_pct", 0.0))
        
        sim_result = aqi_engine.simulate_scenario(
            baseline_inputs=baseline,
            traffic_reduction_pct=traffic,
            dust_control_pct=dust,
            industrial_curb_pct=industry
        )
        return jsonify({"success": True, "simulation": sim_result}), 200
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

