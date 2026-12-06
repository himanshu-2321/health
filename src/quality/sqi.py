"""Layer 2: Signal Quality Index (SQI) engine for optical PPG and inertial motion."""

from typing import Any, Dict
from src.config import load_config


def evaluate_sqi(
    kurtosis: float = 3.0,
    skewness: float = 0.5,
    perfusion_index_pct: float = 1.2,
    motion_variance: float = 0.08,
    missing_ratio: float = 0.0,
    sensor_shaky: bool = False,
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Compute composite Signal Quality Index Q in [0.0, 1.0] using unified config bounds."""
    cfg = cfg or load_config()
    sqi_cfg = cfg["signal_quality"]

    k_min, k_max = sqi_cfg["kurtosis_bounds"]
    k_ideal_min, k_ideal_max = sqi_cfg["kurtosis_ideal"]
    s_min, s_max = sqi_cfg["skewness_bounds"]
    s_ideal_min, s_ideal_max = sqi_cfg["skewness_ideal"]
    pi_min = sqi_cfg["perfusion_min_percent"]
    motion_norm = sqi_cfg["motion_variance_norm"]
    max_missing = sqi_cfg["max_missing_ratio_in_window"]
    min_q = sqi_cfg["min_sqi_threshold"]

    if sensor_shaky:
        return {
            "sqi_ppg": 0.18,
            "sqi_motion": 0.20,
            "sqi_composite": 0.19,
            "is_adequate_quality": False,
            "reason": "Loose strap or high wrist motion detected",
        }

    # PPG morphology score
    if k_ideal_min <= kurtosis <= k_ideal_max:
        k_score = 1.0
    elif k_min <= kurtosis <= k_max:
        k_score = 0.72
    else:
        k_score = max(0.0, 1.0 - abs(kurtosis - 3.0) / 3.0)

    if s_ideal_min <= skewness <= s_ideal_max:
        s_score = 1.0
    elif s_min <= skewness <= s_max:
        s_score = 0.75
    else:
        s_score = max(0.0, 1.0 - abs(skewness - 0.35) / 2.2)

    pi_score = 0.0 if perfusion_index_pct < pi_min else min(1.0, 0.6 + 0.4 * min(1.0, perfusion_index_pct / 1.5))
    miss_score = 0.0 if missing_ratio > max_missing else max(0.0, 1.0 - missing_ratio / max(max_missing, 1e-6))

    sqi_ppg = float(max(0.0, min(1.0, 0.35 * k_score + 0.25 * s_score + 0.25 * pi_score + 0.15 * miss_score)))

    # Motion stability score
    sqi_motion = float(max(0.0, min(1.0, 1.0 - (motion_variance / motion_norm))))

    # Hard optical failure caps composite SQI below gate
    if perfusion_index_pct < pi_min or missing_ratio > max_missing:
        sqi_composite = min(0.35, 0.65 * sqi_ppg + 0.35 * sqi_motion)
    else:
        sqi_composite = 0.65 * sqi_ppg + 0.35 * sqi_motion

    sqi_composite = round(float(max(0.0, min(1.0, sqi_composite))), 4)
    is_adequate = bool(sqi_composite >= min_q)

    reason = "Clean optical and motion signal"
    if not is_adequate:
        if sqi_motion < 0.5:
            reason = "Excessive wrist motion artifact"
        elif perfusion_index_pct < pi_min:
            reason = "Low optical perfusion (loose strap or cold skin)"
        else:
            reason = "Irregular optical pulse morphology"

    return {
        "sqi_ppg": round(sqi_ppg, 4),
        "sqi_motion": round(sqi_motion, 4),
        "sqi_composite": sqi_composite,
        "is_adequate_quality": is_adequate,
        "reason": reason,
    }
