"""Layer 3: Context-Conditioned Adaptive Personal Baseline Engine."""

from typing import Any, Dict, Tuple
from src.config import load_config


CONTEXT_NAMES = {
    0: "Sleep",
    1: "Resting_Supine",
    2: "Sedentary_Sitting",
    3: "Active_Standing",
    4: "Physical_Exertion",
}


def classify_context(met_mean: float, posture: str = "sitting", is_sleep: bool = False) -> Tuple[int, str]:
    """Map activity MET and posture into the 5 canonical context bins (0..4)."""
    if is_sleep or met_mean < 1.0:
        return 0, CONTEXT_NAMES[0]
    if met_mean >= 2.5 or posture == "exercise":
        return 4, CONTEXT_NAMES[4]
    if posture == "standing" or (1.5 <= met_mean < 2.5 and posture != "sitting"):
        return 3, CONTEXT_NAMES[3]
    if posture == "supine" or met_mean < 1.2:
        return 1, CONTEXT_NAMES[1]
    return 2, CONTEXT_NAMES[2]


def compute_robust_z(
    value: float,
    median: float,
    mad: float,
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, float | bool]:
    """Compute robust Z-score using 1.4826*MAD + eps and modified-Z outlier flag."""
    cfg = cfg or load_config()
    pb = cfg["personal_baseline"]
    scale = pb["mad_scale_factor"]
    eps = pb["epsilon_scale"] * (abs(median) + 1.0)
    sigma_hat = scale * max(mad, 0.0) + eps
    z = (value - median) / sigma_hat
    mod_z = 0.6745 * (value - median) / max(mad, eps)
    return {
        "z_score": round(float(z), 4),
        "modified_z": round(float(mod_z), 4),
        "is_outlier": bool(abs(mod_z) > pb["outlier_modified_z_threshold"]),
    }


def should_freeze_baseline(
    body_temp_c: float,
    max_risk_score: float,
    sqi_composite: float,
    cfg: Dict[str, Any] | None = None,
) -> Tuple[bool, str]:
    """Freeze baseline adaptation during fever, severe risk, or low signal quality."""
    cfg = cfg or load_config()
    fr = cfg["personal_baseline"]["freeze_rules"]
    if body_temp_c >= fr["freeze_on_fever_temp_c"]:
        return True, "Fever detected"
    if max_risk_score >= fr["freeze_on_severe_risk"]:
        return True, "Elevated clinical risk"
    if sqi_composite < fr["freeze_on_low_sqi"]:
        return True, "Low signal quality"
    return False, "Active adaptation"


def ewma_update_baseline(
    current_median: float,
    current_mad: float,
    new_value: float,
    body_temp_c: float,
    max_risk_score: float,
    sqi_composite: float,
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Update baseline median/MAD via slow EWMA only if freeze rules do not trigger."""
    cfg = cfg or load_config()
    frozen, reason = should_freeze_baseline(body_temp_c, max_risk_score, sqi_composite, cfg)
    if frozen:
        return {
            "median": float(current_median),
            "mad": float(current_mad),
            "frozen": True,
            "reason": reason,
        }
    alpha = cfg["personal_baseline"]["learning_rate_alpha"]
    new_median = (1.0 - alpha) * current_median + alpha * new_value
    new_mad = (1.0 - alpha) * current_mad + alpha * abs(new_value - new_median)
    return {
        "median": round(float(new_median), 4),
        "mad": round(float(max(new_mad, 0.5)), 4),
        "frozen": False,
        "reason": reason,
    }
