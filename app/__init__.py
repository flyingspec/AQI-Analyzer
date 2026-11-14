"""
Flask Application Factory for AQI Analyzer Platform.
"""

import os
from flask import Flask, render_template

def create_app():
    base_dir = os.path.dirname(__file__)
    app = Flask(
        __name__,
        template_folder=os.path.join(base_dir, "templates"),
        static_folder=os.path.join(base_dir, "static")
    )
    
    # App configuration
    app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "aqi-analyzer-dev-key-2026")
    app.config["JSON_SORT_KEYS"] = False

    # Register API blueprint
    from app.routes.api import api_bp
    app.register_blueprint(api_bp)

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/interview-guide")
    def interview_guide():
        return render_template("interview_guide.html")

    return app

