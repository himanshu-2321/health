"""Layer 6: Conservative 4-Gate Decision Engine, Explainability, and Safety Copy Guardrails."""

from typing import Any, Dict, List
from src.config import load_config
from src.quality.sqi import evaluate_sqi
from src.baseline.adaptive_baseline import classify_context, compute_robust_z, should_freeze_baseline


def enforce_safety_copy(text: str, cfg: Dict[str, Any] | None = None) -> str:
    """Verify generated copy never violates E9 non-diagnostic safety phrasing rules."""
    cfg = cfg or load_config()
    lowered = text.lower()
    for bad in cfg["safety_copy"]["forbidden_phrases"]:
        if bad in lowered:
            raise ValueError(f"Safety copy violation: forbidden phrase '{bad}' found in output.")
    return text


def evaluate_alert_gates(
    risk_score: float,
    confidence: float,
    sqi: float,
    persistence_count: int,
    condition_type: str,
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Evaluate all 4 safety gates using config.yaml thresholds."""
    cfg = cfg or load_config()
    gates_cfg = cfg["alert_decision_gates"]
    cond_cfg = cfg["risk_heads"][condition_type]

    risk_thresh = cond_cfg["threshold_risk"]
    monitor_thresh = cond_cfg["monitor_threshold"]
    conf_thresh = gates_cfg["confidence_threshold"]
    sqi_thresh = gates_cfg["adequate_sqi_threshold"]

    persist_map = {
        "heart_failure": gates_cfg["persistence_windows"]["heart_failure_windows"],
        "pots": gates_cfg["persistence_windows"]["pots_windows"],
        "dehydration": gates_cfg["persistence_windows"]["dehydration_windows"],
    }
    req_persist = persist_map[condition_type]

    g_risk = bool(risk_score >= risk_thresh)
    g_conf = bool(confidence >= conf_thresh)
    g_sqi = bool(sqi >= sqi_thresh)
    g_persist = bool(persistence_count >= req_persist)

    if not g_sqi:
        alert_level = 0
        status_label = "Suppressed (Poor Signal)"
    elif g_risk and g_conf and g_sqi and g_persist:
        alert_level = 2
        status_label = "High Risk"
    elif risk_score >= monitor_thresh and g_sqi:
        alert_level = 1
        status_label = "Mild Warning"
    else:
        alert_level = 0
        status_label = "Normal"

    return {
        "alert_level": alert_level,
        "status_label": status_label,
        "gates": {
            "risk_gate": g_risk,
            "confidence_gate": g_conf,
            "sqi_gate": g_sqi,
            "persistence_gate": g_persist,
        },
        "thresholds": {
            "risk": risk_thresh,
            "confidence": conf_thresh,
            "sqi": sqi_thresh,
            "persistence_required": req_persist,
        },
    }


def evaluate_full_pipeline(
    sample: Dict[str, Any],
    model: Any,
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Run L1 -> L2 -> L3 -> L4/L5 -> L6 on a single telemetry window + shadow Stage A watch check."""
    cfg = cfg or load_config()

    # Layer 2: SQI
    sqi_res = evaluate_sqi(
        kurtosis=float(sample.get("kurtosis", 3.0)),
        skewness=float(sample.get("skewness", 0.5)),
        perfusion_index_pct=float(sample.get("perfusion_index_pct", 1.2)),
        motion_variance=float(sample.get("motion_variance", 0.08)),
        missing_ratio=float(sample.get("missing_ratio", 0.0)),
        sensor_shaky=bool(sample.get("sensor_shaky", False)),
        cfg=cfg,
    )

    # Layer 3: Context & Personal Baseline Z-Score
    met = float(sample.get("met_mean", 1.2))
    posture = str(sample.get("posture", "sitting"))
    ctx_id, ctx_name = classify_context(met, posture=posture)
    resting_hr = float(sample.get("resting_hr", 68.0))
    standing_hr = float(sample.get("standing_hr", resting_hr + 10.0))
    stand_delta = standing_hr - resting_hr
    baseline_hr = float(sample.get("baseline_hr", 68.0))
    baseline_mad = float(sample.get("baseline_hr_mad", 3.0))

    z_hr = compute_robust_z(resting_hr, baseline_hr, baseline_mad, cfg)

    # Shadow Standard Watch (Stage A) comparison
    steps = float(sample.get("steps_today", 8000.0))
    spo2 = float(sample.get("spo2", 98.0))
    standard_watch_alarm = bool(resting_hr > 100.0 or standing_hr > 100.0 or spo2 < 92.0 or steps < 2000.0)

    # Layer 4 & 5: Model Prediction
    if not sqi_res["is_adequate_quality"]:
        raw_probs = {"dehydration": 0.05, "pots": 0.05, "heart_failure": 0.05, "attributions": {}}
    else:
        raw_probs = model.predict_sample_with_xai(sample)
        # Layer 6 Context-Exertion Gate: high HR + low HRV during active workout (MET >= 2.5)
        # is physiological exertion, not resting Heart Failure drift or quiet-standing POTS.
        if ctx_id == 4 and not bool(sample.get("woke_up_breathless", False)) and float(sample.get("hr_drift_days", 0.0)) < 6.0:
            raw_probs["heart_failure"] = min(raw_probs["heart_failure"], 0.12)
            raw_probs["pots"] = min(raw_probs["pots"], 0.08)

    # Layer 6: 4-Gate Evaluation per Condition
    confidence = round(float(max(0.15, min(0.98, 0.55 + 0.43 * sqi_res["sqi_composite"]))), 4)

    # Persistence defaults to sufficient for single-check screening unless explicitly passed
    p_dehyd = int(sample.get("persistence_dehyd", cfg["alert_decision_gates"]["persistence_windows"]["dehydration_windows"]))
    p_pots = int(sample.get("persistence_pots", cfg["alert_decision_gates"]["persistence_windows"]["pots_windows"]))
    p_hf = int(sample.get("persistence_hf", cfg["alert_decision_gates"]["persistence_windows"]["heart_failure_windows"]))

    gate_dehyd = evaluate_alert_gates(raw_probs["dehydration"], confidence, sqi_res["sqi_composite"], p_dehyd, "dehydration", cfg)
    gate_pots = evaluate_alert_gates(raw_probs["pots"], confidence, sqi_res["sqi_composite"], p_pots, "pots", cfg)
    gate_hf = evaluate_alert_gates(raw_probs["heart_failure"], confidence, sqi_res["sqi_composite"], p_hf, "heart_failure", cfg)

    max_risk = max(raw_probs["dehydration"], raw_probs["pots"], raw_probs["heart_failure"])
    frozen, freeze_reason = should_freeze_baseline(float(sample.get("body_temp", 36.6)), max_risk, sqi_res["sqi_composite"], cfg)

    # Overall level & E9 safe summary
    overall_level = max(gate_dehyd["alert_level"], gate_pots["alert_level"], gate_hf["alert_level"])
    if not sqi_res["is_adequate_quality"]:
        overall_label = "Poor Signal Quality"
        summary = "Watch signal was noisy or loose. Tighten strap and keep still for 30 seconds before screening."
        suppressed_flag = "POOR_SIGNAL_QUALITY_ARTIFACT"
    elif overall_level == 2:
        overall_label = "Attention Advised"
        drivers: List[str] = []
        if gate_dehyd["alert_level"] == 2:
            drivers.append("elevated dehydration risk")
        if gate_pots["alert_level"] == 2:
            drivers.append("POTS-compatible orthostatic pattern")
        if gate_hf["alert_level"] == 2:
            drivers.append("elevated heart failure deterioration risk")
        summary = f"Screen identified {', '.join(drivers)}. Review guidance below."
        suppressed_flag = None
    elif overall_level == 1:
        overall_label = "Monitor Closely"
        summary = "Mild persistent change from your personal baseline detected. Recheck after rest."
        suppressed_flag = None
    else:
        overall_label = "All Clear"
        if met >= 2.5:
            summary = "Elevated heart rate matches physical exertion context. No resting risk pattern."
        else:
            summary = "Vitals and daily activity remain within your personal baseline range."
        suppressed_flag = None

    enforce_safety_copy(summary, cfg)

    return {
        "sqi": sqi_res,
        "context": {"id": ctx_id, "name": ctx_name},
        "baseline": {
            "median_hr": baseline_hr,
            "z_hr": z_hr["z_score"],
            "is_outlier": z_hr["is_outlier"],
            "frozen": frozen,
            "freeze_reason": freeze_reason,
        },
        "confidence": confidence,
        "overall_level": overall_level,
        "overall_label": overall_label,
        "summary": summary,
        "suppressed_flag": suppressed_flag,
        "standard_watch_false_or_missed": {
            "standard_watch_alarm": standard_watch_alarm,
            "our_ai_alarm": overall_level == 2,
        },
        "conditions": {
            "dehydration": {
                "risk": round(raw_probs["dehydration"], 4),
                "risk_percent": int(round(raw_probs["dehydration"] * 100)),
                **gate_dehyd,
            },
            "pots": {
                "risk": round(raw_probs["pots"], 4),
                "risk_percent": int(round(raw_probs["pots"] * 100)),
                "stand_delta_bpm": round(stand_delta, 1),
                **gate_pots,
            },
            "heart_failure": {
                "risk": round(raw_probs["heart_failure"], 4),
                "risk_percent": int(round(raw_probs["heart_failure"] * 100)),
                **gate_hf,
            },
        },
        "attributions": raw_probs.get("attributions", {}),
        "disclaimer": cfg["safety_copy"]["disclaimer"],
    }
