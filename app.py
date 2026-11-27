"""
Personalized Multimodal AI Health Screening Research Workstation (Phase 1 Web GUI)
"""

from flask import Flask, render_template, request, jsonify
import os
import sys

# Ensure local src package is accessible
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
from src.engine import HealthScreeningEngine

app = Flask(__name__, template_folder="templates", static_folder="static")
engine = HealthScreeningEngine()

@app.route("/")
def index():
    """Renders the main Research GUI Workstation."""
    return render_template("index.html")

@app.route("/api/screen", methods=["POST"])
def screen():
    """Runs the 6-layer health screening evaluation on input data."""
    try:
        data = request.get_json(force=True)
        results = engine.evaluate_screening(data)
        return jsonify({"status": "success", "data": results})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route("/api/scenario/<scenario_id>", methods=["GET"])
def get_scenario(scenario_id):
    """Returns preset scenario data for Scenarios A through F."""
    try:
        sc = engine.get_preset_scenario(scenario_id)
        # Also run screening on this scenario to return both the raw data and the evaluation
        eval_res = engine.evaluate_screening(sc["data"])
        return jsonify({
            "status": "success",
            "scenario": sc,
            "evaluation": eval_res
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "healthy", "version": "1.0.0-phase1"})

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n==================================================================")
    print(f"  Personalized Multimodal AI Health Screening Research GUI")
    print(f"  Running locally at: http://127.0.0.1:{port}")
    print(f"==================================================================\n")
    app.run(host="0.0.0.0", port=port, debug=True)
