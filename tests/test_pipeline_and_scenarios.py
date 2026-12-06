"""End-to-end automated tests for 6-layer pipeline, Scenarios A-F, benchmarks, and JS parity."""

import json
import subprocess
from pathlib import Path
import sys
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.quality.sqi import evaluate_sqi
from src.baseline.adaptive_baseline import compute_robust_z, should_freeze_baseline, classify_context
from src.simulator.cohort_generator import build_scenario, extract_feature_vector
from src.models.pipeline_models import StageDMultimodalAttentionNet
from src.decision.alert_gates import evaluate_full_pipeline, enforce_safety_copy


def _load_bundle_as_python_model() -> tuple[StageDMultimodalAttentionNet, dict]:
    bundle_path = ROOT / "mobile" / "data" / "model_bundle.json"
    assert bundle_path.exists(), "Run python scripts/train_local.py first"
    bundle = json.loads(bundle_path.read_text(encoding="utf-8"))

    import numpy as np
    model = StageDMultimodalAttentionNet()
    model.mean = np.array(bundle["normalization"]["mean"], dtype=np.float64)
    model.std = np.array(bundle["normalization"]["std"], dtype=np.float64)
    w = bundle["weights"]
    model.W_gate = np.array(w["W_gate"], dtype=np.float64)
    model.b_gate = np.array(w["b_gate"], dtype=np.float64)
    model.W1 = np.array(w["W1"], dtype=np.float64)
    model.b1 = np.array(w["b1"], dtype=np.float64)
    model.W2 = np.array(w["W2"], dtype=np.float64)
    model.b2 = np.array(w["b2"], dtype=np.float64)
    model.W_out = np.array(w["W_out"], dtype=np.float64)
    model.b_out = np.array(w["b_out"], dtype=np.float64)
    model.platt_a = np.array(w["platt_a"], dtype=np.float64)
    model.platt_b = np.array(w["platt_b"], dtype=np.float64)
    return model, bundle


def test_sqi_bounds_and_artifact_rejection():
    clean = evaluate_sqi(kurtosis=3.1, skewness=0.5, perfusion_index_pct=1.4, motion_variance=0.06)
    assert clean["is_adequate_quality"] is True
    assert clean["sqi_composite"] >= 0.85

    noisy = evaluate_sqi(kurtosis=1.05, skewness=-1.8, perfusion_index_pct=0.12, motion_variance=1.35)
    assert noisy["is_adequate_quality"] is False
    assert noisy["sqi_composite"] < 0.60


def test_adaptive_baseline_z_and_freeze_rules():
    z_res = compute_robust_z(value=73.0, median=58.0, mad=2.8)
    assert z_res["z_score"] > 3.0
    assert z_res["is_outlier"] is True

    frozen_fever, _ = should_freeze_baseline(body_temp_c=38.2, max_risk_score=0.1, sqi_composite=0.9)
    frozen_risk, _ = should_freeze_baseline(body_temp_c=36.6, max_risk_score=0.78, sqi_composite=0.9)
    frozen_sqi, _ = should_freeze_baseline(body_temp_c=36.6, max_risk_score=0.1, sqi_composite=0.35)
    ok, _ = should_freeze_baseline(body_temp_c=36.6, max_risk_score=0.2, sqi_composite=0.9)

    assert frozen_fever and frozen_risk and frozen_sqi
    assert not ok
    assert classify_context(7.5, "exercise")[0] == 4


def test_scenarios_a_through_f_end_to_end():
    cfg = load_config()
    model, _ = _load_bundle_as_python_model()

    # A: Normal -> Level 0
    res_a = evaluate_full_pipeline(build_scenario("A"), model, cfg)
    assert res_a["overall_level"] == 0

    # B: POTS -> Level 2 POTS
    res_b = evaluate_full_pipeline(build_scenario("B"), model, cfg)
    assert res_b["overall_level"] == 2
    assert res_b["conditions"]["pots"]["alert_level"] == 2
    assert res_b["conditions"]["pots"]["stand_delta_bpm"] >= 30.0

    # C: Vigorous Exercise -> Level 0 (Suppressed by MET despite 152 bpm & Standard Watch alarm)
    res_c = evaluate_full_pipeline(build_scenario("C"), model, cfg)
    assert res_c["overall_level"] == 0
    assert res_c["standard_watch_false_or_missed"]["standard_watch_alarm"] is True

    # D: Dehydration -> Level 2 Dehydration (Standard Watch missed it)
    res_d = evaluate_full_pipeline(build_scenario("D"), model, cfg)
    assert res_d["overall_level"] == 2
    assert res_d["conditions"]["dehydration"]["alert_level"] == 2
    assert res_d["standard_watch_false_or_missed"]["standard_watch_alarm"] is False

    # E: Heart Failure -> Level 2 HF with >=4 day lead time (Standard Watch missed it)
    sc_e = build_scenario("E")
    res_e = evaluate_full_pipeline(sc_e, model, cfg)
    assert sc_e["lead_time_days"] >= 4.0
    assert res_e["overall_level"] == 2
    assert res_e["conditions"]["heart_failure"]["alert_level"] == 2
    assert res_e["standard_watch_false_or_missed"]["standard_watch_alarm"] is False

    # F: Loose Sensor -> Level 0 Suppressed by SQI
    res_f = evaluate_full_pipeline(build_scenario("F"), model, cfg)
    assert res_f["overall_level"] == 0
    assert res_f["suppressed_flag"] == "POOR_SIGNAL_QUALITY_ARTIFACT"


def test_stage_d_beats_standard_watch_on_far_and_auprc():
    _, bundle = _load_bundle_as_python_model()
    stages = bundle["benchmarks"]["stages"]
    std_watch = stages["stage_a_standard_watch"]
    our_ai = stages["stage_d_multimodal_ai"]

    assert our_ai["auprc"] > std_watch["auprc"]
    assert our_ai["f1"] > std_watch["f1"]
    assert our_ai["far_per_day"] < 0.20
    assert our_ai["far_per_day"] < std_watch["far_per_day"]


def test_safety_copy_blocklist():
    with pytest.raises(ValueError):
        enforce_safety_copy("We detected heart failure in your telemetry.")
    with pytest.raises(ValueError):
        enforce_safety_copy("You are dehydrated right now.")


def test_python_to_mobile_js_parity():
    cfg = load_config()
    model, _ = _load_bundle_as_python_model()

    js_script = r"""
    const fs = require('fs');
    const ai = require('./mobile/js/ai_engine.js');
    const bundle = JSON.parse(fs.readFileSync('./mobile/data/model_bundle.json', 'utf8'));
    const out = {};
    for (const sid of ['A', 'B', 'C', 'D', 'E', 'F']) {
      const r = ai.evaluateScreening(ai.SCENARIOS[sid], bundle);
      out[sid] = {
        level: r.overall_level,
        sqi: r.sqi.sqi_composite,
        dehyd: r.conditions.dehydration.risk_percent,
        pots: r.conditions.pots.risk_percent,
        hf: r.conditions.heart_failure.risk_percent,
        suppressed: r.suppressed_flag
      };
    }
    console.log(JSON.stringify(out));
    """
    proc = subprocess.run(["node", "-e", js_script], cwd=str(ROOT), capture_output=True, text=True, check=True)
    js_results = json.loads(proc.stdout.strip())

    for sid in ["A", "B", "C", "D", "E", "F"]:
        py_res = evaluate_full_pipeline(build_scenario(sid), model, cfg)
        js_res = js_results[sid]
        assert js_res["level"] == py_res["overall_level"], f"Level mismatch on {sid}"
        assert abs(js_res["sqi"] - py_res["sqi"]["sqi_composite"]) < 1e-3
        assert abs(js_res["dehyd"] - py_res["conditions"]["dehydration"]["risk_percent"]) <= 1
        assert abs(js_res["pots"] - py_res["conditions"]["pots"]["risk_percent"]) <= 1
        assert abs(js_res["hf"] - py_res["conditions"]["heart_failure"]["risk_percent"]) <= 1
        assert js_res["suppressed"] == py_res["suppressed_flag"]


def test_colab_notebook_valid_nbformat():
    nb_path = ROOT / "notebooks" / "Train_Health_AI_Colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 6


def test_mobile_demo_presets_low_dehyd_and_high_bp():
    js_script = r"""
    const fs = require('fs');
    const ai = require('./mobile/js/ai_engine.js');
    const bundle = JSON.parse(fs.readFileSync('./mobile/data/model_bundle.json', 'utf8'));
    const lowD = ai.evaluateScreening(ai.SCENARIOS.LOW_DEHYD, bundle);
    const highBp = ai.evaluateScreening(ai.SCENARIOS.HIGH_BP, bundle);
    console.log(JSON.stringify({ lowD, highBp }));
    """
    proc = subprocess.run(["node", "-e", js_script], cwd=str(ROOT), capture_output=True, text=True, check=True)
    res = json.loads(proc.stdout.strip())
    assert res["lowD"]["conditions"]["dehydration"]["alert_level"] in (1, 2)
    assert res["highBp"]["bp"]["level"] == 2
    assert res["highBp"]["overall_level"] >= 1
    assert len(res["highBp"]["conditions"]["heart_failure"]["factor_chips"]) >= 3


def test_adaptive_thermal_model_and_js_parity():
    from src.models.thermal_model import evaluate_adaptive_thermal, compute_heat_index_c

    # 1. Brief transient spike against calm 2-hour average MUST stay suppressed (no fuss)
    calm_hist = [
        {"body_temp": 36.6, "outside_temp": 23.0, "humidity": 50.0, "heat_index": 23.0},
        {"body_temp": 36.6, "outside_temp": 23.0, "humidity": 50.0, "heat_index": 23.0},
        {"body_temp": 36.7, "outside_temp": 24.0, "humidity": 50.0, "heat_index": 24.0},
        {"body_temp": 37.5, "outside_temp": 25.0, "humidity": 55.0, "heat_index": 25.2},
    ]
    transient = evaluate_adaptive_thermal(37.5, 25.0, 55.0, history_window=calm_hist)
    assert transient["level"] == 0
    assert transient["transient_suppressed"] is True

    # 2. Sustained hot weather + rising body heat -> Heat Strain warning + dehydration boost
    hot_hi = compute_heat_index_c(37.0, 65.0)
    hot_hist = [{"body_temp": 37.6, "outside_temp": 37.0, "humidity": 65.0, "heat_index": hot_hi} for _ in range(5)]
    heat_strain = evaluate_adaptive_thermal(37.6, 37.0, 65.0, history_window=hot_hist)
    assert heat_strain["status"] == "Heat Strain"
    assert heat_strain["level"] == 2
    assert heat_strain["dehydration_boost"] > 0

    # 3. Sustained high body temp in cool weather -> Possible Fever (not heat strain)
    cool_hist = [{"body_temp": 38.1, "outside_temp": 20.0, "humidity": 45.0, "heat_index": 20.0} for _ in range(4)]
    fever = evaluate_adaptive_thermal(38.1, 20.0, 45.0, history_window=cool_hist)
    assert fever["status"] == "Possible Fever"
    assert fever["level"] == 2

    # 4. Python <-> Mobile JS Parity
    js_script = r"""
    const th = require('./mobile/js/thermal_model.js');
    const hi = th.computeHeatIndexC(37.0, 65.0);
    const hotHist = Array.from({length: 5}, () => ({body_temp: 37.6, outside_temp: 37.0, humidity: 65.0, heat_index: hi}));
    const coolHist = Array.from({length: 4}, () => ({body_temp: 38.1, outside_temp: 20.0, humidity: 45.0, heat_index: 20.0}));
    console.log(JSON.stringify({
      heat: th.evaluateAdaptiveThermal({live_body_temp_c: 37.6, live_outside_temp_c: 37.0, live_humidity_pct: 65.0, history_window: hotHist}),
      fever: th.evaluateAdaptiveThermal({live_body_temp_c: 38.1, live_outside_temp_c: 20.0, live_humidity_pct: 45.0, history_window: coolHist})
    }));
    """
    proc = subprocess.run(["node", "-e", js_script], cwd=str(ROOT), capture_output=True, text=True, check=True)
    js_res = json.loads(proc.stdout.strip())
    assert js_res["heat"]["status"] == heat_strain["status"]
    assert js_res["heat"]["level"] == heat_strain["level"]
    assert js_res["fever"]["status"] == fever["status"]
    assert js_res["fever"]["level"] == fever["level"]
