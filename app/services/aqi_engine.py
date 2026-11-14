"""
Core AQI calculation and Machine Learning inference engine.
Complies with Central Pollution Control Board (CPCB) NAQI guidelines.
"""

import os
import json
import logging
from datetime import datetime
import joblib
import numpy as np

logger = logging.getLogger(__name__)

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "models")

class AQIEngine:
    def __init__(self):
        self.rf_model = None
        self.knn_model = None
        self.gbr_model = None
        self.metadata = {}
        self._load_artifacts()
        
    def _load_artifacts(self):
        try:
            rf_path = os.path.join(MODELS_DIR, "rf_aqi_model.joblib")
            knn_path = os.path.join(MODELS_DIR, "knn_aqi_model.joblib")
            gbr_path = os.path.join(MODELS_DIR, "gbr_aqi_model.joblib")
            meta_path = os.path.join(MODELS_DIR, "model_metadata.json")
            
            if os.path.exists(rf_path):
                self.rf_model = joblib.load(rf_path)
            if os.path.exists(knn_path):
                self.knn_model = joblib.load(knn_path)
            if os.path.exists(gbr_path):
                self.gbr_model = joblib.load(gbr_path)
            if os.path.exists(meta_path):
                with open(meta_path, "r") as f:
                    self.metadata = json.load(f)
            logger.info("AQIEngine initialized with trained models and metadata.")
        except Exception as e:
            logger.error(f"Error loading models in AQIEngine: {e}")

    # -------------------------------------------------------------
    # Official CPCB National Air Quality Index (NAQI) Breakpoint Logic
    # Formula: Ip = I_low + ((I_high - I_low) / (B_high - B_low)) * (Cp - B_low)
    # -------------------------------------------------------------
    @staticmethod
    def calculate_cpcb_subindex(pollutant: str, conc: float) -> float:
        """Computes sub-index for a specific pollutant according to CPCB NAQI standard."""
        if conc < 0:
            return 0.0
        
        # Breakpoints: list of tuples (B_low, B_high, I_low, I_high)
        breakpoints = {
            "PM2.5": [
                (0, 30, 0, 50),
                (31, 60, 51, 100),
                (61, 90, 101, 200),
                (91, 120, 201, 300),
                (121, 250, 301, 400),
                (251, 500, 401, 500)
            ],
            "PM10": [
                (0, 50, 0, 50),
                (51, 100, 51, 100),
                (101, 250, 101, 200),
                (251, 350, 201, 300),
                (351, 430, 301, 400),
                (431, 600, 401, 500)
            ],
            "NO2": [
                (0, 40, 0, 50),
                (41, 80, 51, 100),
                (81, 180, 101, 200),
                (181, 280, 201, 300),
                (281, 400, 301, 400),
                (401, 600, 401, 500)
            ],
            "SO2": [
                (0, 40, 0, 50),
                (41, 80, 51, 100),
                (81, 380, 101, 200),
                (381, 800, 201, 300),
                (801, 1600, 301, 400),
                (1601, 2500, 401, 500)
            ],
            "CO": [
                (0, 1.0, 0, 50),
                (1.1, 2.0, 51, 100),
                (2.1, 10.0, 101, 200),
                (10.1, 17.0, 201, 300),
                (17.1, 34.0, 301, 400),
                (34.1, 50.0, 401, 500)
            ],
            "O3": [
                (0, 50, 0, 50),
                (51, 100, 51, 100),
                (101, 168, 101, 200),
                (169, 208, 201, 300),
                (209, 748, 301, 400),
                (749, 1000, 401, 500)
            ]
        }
        
        table = breakpoints.get(pollutant)
        if not table:
            return 0.0
            
        for b_low, b_high, i_low, i_high in table:
            if b_low <= conc <= b_high:
                return i_low + ((i_high - i_low) / (b_high - b_low)) * (conc - b_low)
                
        # If beyond maximum breakpoint
        max_b_low, max_b_high, max_i_low, max_i_high = table[-1]
        if conc > max_b_high:
            # Linear extrapolation beyond scale
            extra = conc - max_b_high
            rate = (max_i_high - max_i_low) / (max_b_high - max_b_low)
            return min(800.0, max_i_high + extra * rate)
            
        return 0.0

    @classmethod
    def get_cpcb_category(cls, aqi_val: float) -> dict:
        """Determines official CPCB classification, color code, and health advisory."""
        val = round(aqi_val)
        if val <= 50:
            return {
                "category": "Good",
                "color": "#10b981", # emerald
                "badge_class": "bg-emerald-500",
                "health_impact": "Air quality is considered satisfactory, and air pollution poses little or no risk.",
                "advisory": {
                    "general": "Ideal air quality for outdoor workouts, cycling, and walking.",
                    "sensitive": "No special precautions needed.",
                    "children_elderly": "Safe to engage in routine open-air sports and recreation."
                }
            }
        elif val <= 100:
            return {
                "category": "Satisfactory",
                "color": "#84cc16", # lime
                "badge_class": "bg-lime-500",
                "health_impact": "Minor breathing discomfort may occur to sensitive individuals.",
                "advisory": {
                    "general": "Acceptable air quality for all standard outdoor activities.",
                    "sensitive": "Individuals unusually sensitive to ozone or particulate matter should monitor cough/fatigue.",
                    "children_elderly": "Normal outdoor activities permitted."
                }
            }
        elif val <= 200:
            return {
                "category": "Moderate",
                "color": "#eab308", # amber/yellow
                "badge_class": "bg-amber-500",
                "health_impact": "May cause breathing discomfort to people with lung disease, asthma, or heart conditions.",
                "advisory": {
                    "general": "Safe for casual outdoor presence; avoid intense prolonged cardiovascular training beside traffic.",
                    "sensitive": "Keep quick-relief inhalers nearby; reduce heavy outdoor physical exertion.",
                    "children_elderly": "Take regular rest breaks during prolonged outdoor play."
                }
            }
        elif val <= 300:
            return {
                "category": "Poor",
                "color": "#f97316", # orange
                "badge_class": "bg-orange-500",
                "health_impact": "Breathing discomfort to most people on prolonged exposure; significant strain on sensitive groups.",
                "advisory": {
                    "general": "Wear an N95 mask during prolonged commutes. Close windows during peak traffic hours.",
                    "sensitive": "Avoid outdoor workouts; run HEPA air purifiers indoors.",
                    "children_elderly": "Keep outdoor recess and play periods under 30 minutes."
                }
            }
        elif val <= 400:
            return {
                "category": "Very Poor",
                "color": "#ef4444", # red
                "badge_class": "bg-red-500",
                "health_impact": "Respiratory illness on prolonged exposure. Significant cardiovascular and pulmonary stress.",
                "advisory": {
                    "general": "Avoid outdoor strenuous activity. Use N95/FFP2 respirators when stepping out.",
                    "sensitive": "Remain indoors; maintain closed indoor environment with active air filtration.",
                    "children_elderly": "Restrict elderly and toddlers entirely to filtered indoor spaces."
                }
            }
        else:
            return {
                "category": "Severe",
                "color": "#881337", # deep crimson/maroon
                "badge_class": "bg-rose-900",
                "health_impact": "Emergency conditions. Health alert: everyone may experience serious health effects.",
                "advisory": {
                    "general": "Emergency episode. Avoid all non-essential outdoor travel. Wear sealed N95 masks.",
                    "sensitive": "Strict isolation in filtered indoor environments; seek medical attention if chest tightness develops.",
                    "children_elderly": "Do not permit open-air exposure; avoid ventilating with untreated outdoor air."
                }
            }

    def compute_cpcb_overall(self, pollutant_dict: dict) -> dict:
        """
        Calculates official CPCB overall AQI as the maximum of sub-indices
        (requiring PM2.5 or PM10 present).
        """
        sub_indices = {}
        for pollutant in ["PM2.5", "PM10", "NO2", "SO2", "CO", "O3"]:
            if pollutant in pollutant_dict and pollutant_dict[pollutant] is not None:
                sub_indices[pollutant] = round(self.calculate_cpcb_subindex(pollutant, float(pollutant_dict[pollutant])), 1)
                
        if not sub_indices:
            return {"aqi": 0, "dominant_pollutant": "None", "sub_indices": {}}
            
        dominant_pollutant = max(sub_indices.items(), key=lambda x: x[1])
        overall_cpcb_aqi = round(dominant_pollutant[1])
        
        category_info = self.get_cpcb_category(overall_cpcb_aqi)
        
        return {
            "cpcb_aqi": overall_cpcb_aqi,
            "dominant_pollutant": dominant_pollutant[0],
            "dominant_subindex": dominant_pollutant[1],
            "sub_indices": sub_indices,
            "category_info": category_info
        }

    def predict_ml(self, pm25: float, no: float, no2: float, nox: float, so2: float, co: float,
                   model_type: str = "rf", day: int = None, month: int = None,
                   week: int = None, hour: int = None) -> dict:
        """
        Predicts AQI using trained Machine Learning models (Random Forest, Scaled kNN, or HistGB).
        """
        now = datetime.now()
        day = day if day is not None else now.day
        month = month if month is not None else now.month
        week = week if week is not None else int(now.isocalendar()[1])
        hour = hour if hour is not None else now.hour

        import pandas as pd
        feature_cols = ["PM2.5", "NO", "NO2", "NOx", "SO2", "CO", "Day", "Month", "Week", "Hour"]
        features = pd.DataFrame([[pm25, no, no2, nox, so2, co, day, month, week, hour]], columns=feature_cols)
        
        # Select model
        selected_model = self.rf_model
        model_name = "Random Forest Regressor"
        
        if model_type.lower() == "knn":
            selected_model = self.knn_model if self.knn_model else self.rf_model
            model_name = "Scaled Distance-Weighted kNN"
        elif model_type.lower() == "gbr":
            selected_model = self.gbr_model if self.gbr_model else self.rf_model
            model_name = "Hist Gradient Boosting"
            
        if selected_model is None:
            # Fallback estimation if model failed to load
            pred_aqi = max(20.0, pm25 * 1.5 + no2 * 0.3 + so2 * 0.4 + co * 10)
        else:
            pred_aqi = float(selected_model.predict(features)[0])
            
        pred_aqi = max(10, round(pred_aqi))
        category_info = self.get_cpcb_category(pred_aqi)
        
        # Also compute CPCB standard for side-by-side verification
        pollutant_dict = {"PM2.5": pm25, "NO2": no2, "SO2": so2, "CO": co}
        cpcb_result = self.compute_cpcb_overall(pollutant_dict)
        
        return {
            "predicted_aqi": pred_aqi,
            "model_used": model_name,
            "category": category_info["category"],
            "color": category_info["color"],
            "badge_class": category_info["badge_class"],
            "health_impact": category_info["health_impact"],
            "advisory": category_info["advisory"],
            "cpcb_comparison": cpcb_result,
            "input_features": {
                "PM2.5": pm25, "NO": no, "NO2": no2, "NOx": nox, "SO2": so2, "CO": co,
                "Day": day, "Month": month, "Week": week, "Hour": hour
            }
        }

    def simulate_scenario(self, baseline_inputs: dict, traffic_reduction_pct: float = 0.0,
                          dust_control_pct: float = 0.0, industrial_curb_pct: float = 0.0) -> dict:
        """
        Policy and Environmental 'What-If' Scenario Simulator.
        Simulates interventions like vehicular restrictions, dust mitigation, or industrial curbing.
        """
        # Baseline values
        b_pm25 = float(baseline_inputs.get("PM2.5", 120))
        b_no = float(baseline_inputs.get("NO", 30))
        b_no2 = float(baseline_inputs.get("NO2", 45))
        b_nox = float(baseline_inputs.get("NOx", 55))
        b_so2 = float(baseline_inputs.get("SO2", 15))
        b_co = float(baseline_inputs.get("CO", 1.8))
        
        # Calculate policy impacts
        # Traffic reduction primarily reduces NOx, NO, CO, and secondary PM2.5
        traffic_factor = 1.0 - (traffic_reduction_pct / 100.0)
        # Dust control reduces PM2.5
        dust_factor = 1.0 - (dust_control_pct / 100.0)
        # Industrial curbs reduce SO2 and NOx
        ind_factor = 1.0 - (industrial_curb_pct / 100.0)
        
        sim_pm25 = max(5.0, b_pm25 * dust_factor * (0.8 + 0.2 * traffic_factor))
        sim_no = max(1.0, b_no * traffic_factor)
        sim_no2 = max(2.0, b_no2 * traffic_factor * (0.85 + 0.15 * ind_factor))
        sim_nox = max(3.0, b_nox * traffic_factor * (0.85 + 0.15 * ind_factor))
        sim_so2 = max(1.0, b_so2 * ind_factor)
        sim_co = max(0.2, b_co * traffic_factor)
        
        # Predict baseline vs scenario
        baseline_pred = self.predict_ml(b_pm25, b_no, b_no2, b_nox, b_so2, b_co)
        sim_pred = self.predict_ml(sim_pm25, sim_no, sim_no2, sim_nox, sim_so2, sim_co)
        
        aqi_delta = sim_pred["predicted_aqi"] - baseline_pred["predicted_aqi"]
        pct_improvement = round(abs(aqi_delta) / max(baseline_pred["predicted_aqi"], 1) * 100, 1)
        
        # Cigarette Equivalence (Berkeley Earth Formula: PM2.5 / 22 = 1 Cigarette/day)
        b_cigs = round(b_pm25 / 22.0, 1)
        sim_cigs = round(sim_pm25 / 22.0, 1)
        cigs_avoided = max(0.0, round(b_cigs - sim_cigs, 1))
        
        return {
            "baseline_aqi": baseline_pred["predicted_aqi"],
            "baseline_category": baseline_pred["category"],
            "baseline_color": baseline_pred["color"],
            "baseline_cigarettes": b_cigs,
            "simulated_aqi": sim_pred["predicted_aqi"],
            "simulated_category": sim_pred["category"],
            "simulated_color": sim_pred["color"],
            "simulated_cigarettes": sim_cigs,
            "cigarettes_avoided": cigs_avoided,
            "aqi_change": aqi_delta,
            "pct_improvement": pct_improvement,
            "interventions": {
                "traffic_reduction_pct": traffic_reduction_pct,
                "dust_control_pct": dust_control_pct,
                "industrial_curb_pct": industrial_curb_pct
            },
            "simulated_concentrations": {
                "PM2.5": round(sim_pm25, 1),
                "NO": round(sim_no, 1),
                "NO2": round(sim_no2, 1),
                "NOx": round(sim_nox, 1),
                "SO2": round(sim_so2, 1),
                "CO": round(sim_co, 2)
            }
        }

# Global singleton
aqi_engine = AQIEngine()

