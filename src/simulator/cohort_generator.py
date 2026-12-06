"""Physiologically grounded longitudinal multi-patient cohort & Scenarios A-F generator."""

from typing import Any, Dict, List, Tuple
import numpy as np

from src.config import load_config


FEATURE_NAMES: List[str] = [
    "resting_hr_z",
    "stand_hr_delta",
    "hrv_rmssd_z",
    "spo2_pct",
    "body_temp_c",
    "fluid_deficit_ratio",
    "hours_without_water",
    "ambient_temp_c",
    "step_drop_ratio",
    "hr_drift_bpm",
    "sleep_awakenings",
    "met_mean",
    "symptom_dizzy",
    "symptom_breathless",
    "symptom_racing",
    "symptom_fatigue",
]


def extract_feature_vector(sample: Dict[str, Any]) -> np.ndarray:
    """Convert a telemetry+context dictionary into the canonical 16-feature vector."""
    baseline_hr = float(sample.get("baseline_hr", 68.0))
    baseline_mad = float(sample.get("baseline_hr_mad", 3.5))
    resting_hr = float(sample.get("resting_hr", baseline_hr))
    standing_hr = float(sample.get("standing_hr", resting_hr + 10.0))
    stand_delta = float(sample.get("stand_hr_delta", standing_hr - resting_hr))

    # Robust Z-score for resting HR
    sigma_hr = 1.4826 * max(baseline_mad, 0.5) + 0.001 * (abs(baseline_hr) + 1.0)
    resting_hr_z = (resting_hr - baseline_hr) / sigma_hr

    baseline_hrv = float(sample.get("baseline_hrv", 38.0))
    hrv_rmssd = float(sample.get("hrv_rmssd", baseline_hrv))
    hrv_z = (hrv_rmssd - baseline_hrv) / (1.4826 * 6.0)

    water_ml = float(sample.get("water_ml", 2200.0))
    fluid_deficit_ratio = max(0.0, min(1.0, (2400.0 - water_ml) / 2400.0))

    normal_steps = max(500.0, float(sample.get("normal_daily_steps", 8000.0)))
    steps_today = float(sample.get("steps_today", normal_steps))
    step_drop_ratio = max(-0.5, min(1.0, (normal_steps - steps_today) / normal_steps))

    return np.array([
        resting_hr_z,
        stand_delta,
        hrv_z,
        float(sample.get("spo2", 98.0)),
        float(sample.get("body_temp", 36.6)),
        fluid_deficit_ratio,
        float(sample.get("hours_without_water", 1.5)),
        float(sample.get("room_temp", 23.0)),
        step_drop_ratio,
        float(sample.get("hr_drift_days", 0.0)),
        float(sample.get("sleep_awakenings", 1.0)),
        float(sample.get("met_mean", 1.2)),
        1.0 if sample.get("dizzy_standing", False) else 0.0,
        1.0 if sample.get("woke_up_breathless", False) else 0.0,
        1.0 if sample.get("heart_racing", False) else 0.0,
        1.0 if sample.get("extreme_fatigue", False) else 0.0,
    ], dtype=np.float64)


def generate_longitudinal_cohort(
    n_subjects: int = 40,
    n_days: int = 28,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Generate realistic 28-day multi-patient wearable windows (daily + orthostatic episodes)
    with strict subject IDs, calibration phase (days 1-14) and prospective evaluation phase (days 15-28).
    """
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, Any]] = []
    X_list: List[np.ndarray] = []
    y_list: List[List[int]] = []  # [dehyd, pots, hf]
    subject_ids: List[int] = []
    days: List[int] = []
    sqi_list: List[float] = []
    raw_hr_list: List[float] = []
    raw_standing_hr_list: List[float] = []
    raw_spo2_list: List[float] = []
    raw_steps_list: List[float] = []
    raw_met_list: List[float] = []

    for pid in range(n_subjects):
        # Individual physiological profile (athlete 54 bpm -> sedentary older adult 82 bpm)
        base_hr = float(np.clip(rng.normal(68.0, 7.5), 52.0, 86.0))
        base_mad = float(np.clip(rng.normal(3.2, 0.7), 1.8, 5.5))
        base_hrv = float(np.clip(rng.normal(40.0, 9.0), 18.0, 68.0))
        base_steps = float(np.clip(rng.normal(8200.0, 1600.0), 4200.0, 13000.0))

        # Assign cohort phenotype in test/evaluation half (days 15-28)
        cohort_type = pid % 5  # 0: Healthy/Exercise, 1: Dehydration, 2: POTS, 3: HF Decomp, 4: Mixed/Artifact

        for day in range(1, n_days + 1):
            # 3 windows per day (Morning rest/stand, Afternoon thermal/exertion, Night/sleep check)
            for slot in range(3):
                is_prospective = day >= 15
                sqi = float(np.clip(rng.normal(0.90, 0.05), 0.72, 0.99))
                body_temp = float(np.clip(rng.normal(36.6, 0.18), 36.1, 37.3))
                spo2 = float(np.clip(rng.normal(97.8, 0.7), 95.0, 99.5))
                room_temp = float(np.clip(rng.normal(23.5, 2.5), 18.0, 29.0))
                water_ml = float(np.clip(rng.normal(2250.0, 280.0), 1550.0, 3200.0))
                hours_no_water = float(np.clip(rng.exponential(1.8), 0.3, 4.5))
                met = 1.15 if slot != 1 else float(np.clip(rng.normal(1.4, 0.25), 1.0, 2.2))

                resting_hr = base_hr + float(rng.normal(0.0, base_mad * 1.15))
                standing_hr = resting_hr + float(np.clip(rng.normal(12.0, 5.0), 3.0, 26.0))
                hrv = base_hrv + float(rng.normal(0.0, 6.5))
                steps = base_steps * float(np.clip(rng.normal(1.0, 0.18), 0.55, 1.45))
                hr_drift = float(np.clip(rng.normal(0.0, 2.0), -3.0, 5.0))
                awakenings = int(rng.poisson(1.0))

                dizzy = False
                breathless = False
                racing = False
                fatigue = False

                y_dehyd, y_pots, y_hf = 0, 0, 0

                # Confounder: Vigorous Exercise (Healthy days for many subjects)
                if slot == 1 and rng.random() < 0.28 and cohort_type != 3:
                    met = float(rng.uniform(4.2, 8.0))
                    resting_hr = base_hr + float(rng.uniform(45.0, 82.0))
                    standing_hr = resting_hr + float(rng.uniform(4.0, 12.0))
                    steps = base_steps + float(rng.uniform(2500, 5000))
                    sqi = float(np.clip(rng.normal(0.83, 0.06), 0.68, 0.95))

                # Confounder: Motion artifact burst (SQI < 0.45)
                elif rng.random() < 0.05:
                    sqi = float(np.clip(rng.uniform(0.18, 0.42), 0.15, 0.48))
                    resting_hr = float(rng.uniform(145.0, 198.0))
                    standing_hr = resting_hr + float(rng.uniform(-10.0, 18.0))
                    spo2 = float(rng.uniform(86.0, 93.0))

                # Pathological trajectories during prospective window (days 15-28)
                elif is_prospective:
                    if cohort_type == 1 and 18 <= day <= 23:
                        # Dehydration heatwave trajectory (includes realistic borderline transition days)
                        room_temp = float(rng.uniform(30.5, 38.5))
                        water_ml = float(rng.uniform(350.0, 1150.0))
                        hours_no_water = float(rng.uniform(4.5, 11.0))
                        fdr = (2400.0 - water_ml) / 2400.0
                        resting_hr = base_hr + 8.0 * fdr + 0.5 * max(0.0, room_temp - 28.0) + float(rng.normal(0, 2.5))
                        standing_hr = resting_hr + float(rng.uniform(13.0, 24.0))
                        hrv = base_hrv - float(rng.uniform(4.0, 11.0))
                        fatigue = bool(rng.random() < 0.60)
                        racing = bool(rng.random() < 0.45)
                        y_dehyd = 1

                    elif cohort_type == 2 and (day % 2 == 0 or day >= 20):
                        # POTS orthostatic pattern (MET < 1.5, stand delta >= 30 bpm, supine floor >= 60)
                        met = float(rng.uniform(1.05, 1.48))
                        resting_hr = max(60.0, base_hr + float(rng.normal(0.0, 3.0)))
                        delta = float(rng.uniform(28.5, 48.0))
                        standing_hr = resting_hr + delta
                        dizzy = bool(rng.random() < 0.80)
                        racing = bool(rng.random() < 0.72)
                        if delta >= 30.0:
                            y_pots = 1

                    elif cohort_type == 3 and day >= 16:
                        # 7+ day insidious HF decompensation trajectory
                        d_prog = min(8.0, float(day - 15))
                        hr_drift = min(16.0, 2.1 * d_prog + float(rng.normal(0.0, 1.8)))
                        resting_hr = base_hr + hr_drift
                        standing_hr = resting_hr + float(rng.uniform(7.0, 16.0))
                        steps = base_steps * max(0.28, 1.0 - 0.105 * d_prog + float(rng.normal(0.0, 0.08)))
                        hrv = max(12.0, base_hrv - 1.7 * d_prog + float(rng.normal(0.0, 2.0)))
                        spo2 = float(np.clip(97.5 - 0.35 * d_prog + rng.normal(0, 0.6), 92.5, 98.5))
                        awakenings = int(min(6, 1 + round(0.55 * d_prog)))
                        breathless = bool(d_prog >= 3.0 and rng.random() < 0.75)
                        fatigue = bool(d_prog >= 2.0 and rng.random() < 0.80)
                        if d_prog >= 2.0:
                            y_hf = 1

                    elif cohort_type == 4 and 19 <= day <= 24:
                        # Combined dehydration triggering secondary orthostatic intolerance
                        room_temp = float(rng.uniform(31.5, 36.0))
                        water_ml = float(rng.uniform(550.0, 1100.0))
                        hours_no_water = float(rng.uniform(5.0, 9.5))
                        resting_hr = max(60.0, base_hr + float(rng.uniform(7.0, 13.0)))
                        standing_hr = resting_hr + float(rng.uniform(28.0, 38.0))
                        dizzy = True
                        y_dehyd = 1
                        if (standing_hr - resting_hr) >= 30.0:
                            y_pots = 1

                sample = {
                    "patient_id": f"P{pid:03d}",
                    "day": day,
                    "baseline_hr": base_hr,
                    "baseline_hr_mad": base_mad,
                    "baseline_hrv": base_hrv,
                    "normal_daily_steps": base_steps,
                    "resting_hr": resting_hr,
                    "standing_hr": standing_hr,
                    "hrv_rmssd": hrv,
                    "spo2": spo2,
                    "body_temp": body_temp,
                    "water_ml": water_ml,
                    "hours_without_water": hours_no_water,
                    "room_temp": room_temp,
                    "steps_today": steps,
                    "hr_drift_days": max(0.0, hr_drift),
                    "sleep_awakenings": awakenings,
                    "met_mean": met,
                    "dizzy_standing": dizzy,
                    "woke_up_breathless": breathless,
                    "heart_racing": racing,
                    "extreme_fatigue": fatigue,
                    "sqi_composite": sqi,
                }
                rows.append(sample)
                X_list.append(extract_feature_vector(sample))
                y_list.append([y_dehyd, y_pots, y_hf])
                subject_ids.append(pid)
                days.append(day)
                sqi_list.append(sqi)
                raw_hr_list.append(resting_hr)
                raw_standing_hr_list.append(standing_hr)
                raw_spo2_list.append(spo2)
                raw_steps_list.append(steps)
                raw_met_list.append(met)

    return {
        "rows": rows,
        "X": np.vstack(X_list),
        "y": np.array(y_list, dtype=np.int64),
        "subject_ids": np.array(subject_ids, dtype=np.int64),
        "days": np.array(days, dtype=np.int64),
        "sqi": np.array(sqi_list, dtype=np.float64),
        "raw_hr": np.array(raw_hr_list, dtype=np.float64),
        "raw_standing_hr": np.array(raw_standing_hr_list, dtype=np.float64),
        "raw_spo2": np.array(raw_spo2_list, dtype=np.float64),
        "raw_steps": np.array(raw_steps_list, dtype=np.float64),
        "raw_met": np.array(raw_met_list, dtype=np.float64),
    }


def build_scenario(scenario_id: str) -> Dict[str, Any]:
    """Build exact standardized Scenarios A through F from docs/08 for testing and live demo."""
    sid = scenario_id.strip().upper()
    scenarios = {
        "A": {
            "id": "A",
            "name": "Stable Normal Day",
            "tag": "Healthy baseline, well hydrated, steady heart",
            "baseline_hr": 68.0,
            "baseline_hr_mad": 3.0,
            "baseline_hrv": 42.0,
            "resting_hr": 69.0,
            "standing_hr": 79.0,
            "hrv_rmssd": 43.0,
            "body_temp": 36.6,
            "spo2": 98.0,
            "water_ml": 2400.0,
            "hours_without_water": 1.2,
            "room_temp": 22.0,
            "steps_today": 8400.0,
            "normal_daily_steps": 8200.0,
            "hr_drift_days": 0.0,
            "sleep_awakenings": 1,
            "met_mean": 1.3,
            "posture": "sitting",
            "dizzy_standing": False,
            "woke_up_breathless": False,
            "heart_racing": False,
            "extreme_fatigue": False,
            "sensor_shaky": False,
            "kurtosis": 3.1,
            "skewness": 0.6,
            "perfusion_index_pct": 1.4,
            "motion_variance": 0.06,
            "persistence_dehyd": 0,
            "persistence_pots": 0,
            "persistence_hf": 0,
        },
        "B": {
            "id": "B",
            "name": "POTS Orthostatic Episode",
            "tag": "Standing HR jumps +39 bpm without exercise",
            "baseline_hr": 65.0,
            "baseline_hr_mad": 3.0,
            "baseline_hrv": 40.0,
            "resting_hr": 65.0,
            "standing_hr": 104.0,
            "hrv_rmssd": 33.0,
            "body_temp": 36.5,
            "spo2": 98.0,
            "water_ml": 1900.0,
            "hours_without_water": 2.0,
            "room_temp": 23.0,
            "steps_today": 6600.0,
            "normal_daily_steps": 8000.0,
            "hr_drift_days": 0.0,
            "sleep_awakenings": 1,
            "met_mean": 1.2,
            "posture": "standing",
            "dizzy_standing": True,
            "woke_up_breathless": False,
            "heart_racing": True,
            "extreme_fatigue": False,
            "sensor_shaky": False,
            "kurtosis": 3.0,
            "skewness": 0.5,
            "perfusion_index_pct": 1.2,
            "motion_variance": 0.08,
            "persistence_dehyd": 0,
            "persistence_pots": 3,
            "persistence_hf": 0,
        },
        "C": {
            "id": "C",
            "name": "Vigorous Exercise (Jogging)",
            "tag": "HR 152 bpm during running (suppressed by MET)",
            "baseline_hr": 66.0,
            "baseline_hr_mad": 3.2,
            "baseline_hrv": 42.0,
            "resting_hr": 152.0,
            "standing_hr": 156.0,
            "hrv_rmssd": 18.0,
            "body_temp": 37.1,
            "spo2": 98.0,
            "water_ml": 2100.0,
            "hours_without_water": 0.8,
            "room_temp": 24.0,
            "steps_today": 11500.0,
            "normal_daily_steps": 8000.0,
            "hr_drift_days": 0.0,
            "sleep_awakenings": 1,
            "met_mean": 7.5,
            "posture": "exercise",
            "dizzy_standing": False,
            "woke_up_breathless": False,
            "heart_racing": False,
            "extreme_fatigue": False,
            "sensor_shaky": False,
            "kurtosis": 2.8,
            "skewness": 0.4,
            "perfusion_index_pct": 1.1,
            "motion_variance": 0.25,
            "persistence_dehyd": 0,
            "persistence_pots": 0,
            "persistence_hf": 0,
        },
        "D": {
            "id": "D",
            "name": "Heatwave & Dehydration Strain",
            "tag": "35.5°C heat, 600 ml water in 14h, elevated resting HR",
            "baseline_hr": 68.0,
            "baseline_hr_mad": 3.0,
            "baseline_hrv": 40.0,
            "resting_hr": 86.0,
            "standing_hr": 100.0,
            "hrv_rmssd": 29.0,
            "body_temp": 36.8,
            "spo2": 98.0,
            "water_ml": 600.0,
            "hours_without_water": 10.0,
            "room_temp": 35.5,
            "steps_today": 5400.0,
            "normal_daily_steps": 8000.0,
            "hr_drift_days": 1.5,
            "sleep_awakenings": 1,
            "met_mean": 1.3,
            "posture": "sitting",
            "dizzy_standing": False,
            "woke_up_breathless": False,
            "heart_racing": True,
            "extreme_fatigue": True,
            "sensor_shaky": False,
            "kurtosis": 3.0,
            "skewness": 0.5,
            "perfusion_index_pct": 1.1,
            "motion_variance": 0.08,
            "persistence_dehyd": 180,
            "persistence_pots": 0,
            "persistence_hf": 0,
        },
        "E": {
            "id": "E",
            "name": "Multi-Day Heart Failure Drift",
            "tag": "5-day HR drift +15 bpm, -74% steps, night breathlessness",
            "baseline_hr": 58.0,
            "baseline_hr_mad": 2.8,
            "baseline_hrv": 38.0,
            "resting_hr": 73.0,
            "standing_hr": 83.0,
            "hrv_rmssd": 22.0,
            "body_temp": 36.6,
            "spo2": 94.5,
            "water_ml": 1600.0,
            "hours_without_water": 2.5,
            "room_temp": 22.0,
            "steps_today": 2100.0,
            "normal_daily_steps": 8200.0,
            "hr_drift_days": 15.0,
            "sleep_awakenings": 4,
            "met_mean": 1.1,
            "posture": "supine",
            "dizzy_standing": False,
            "woke_up_breathless": True,
            "heart_racing": False,
            "extreme_fatigue": True,
            "sensor_shaky": False,
            "kurtosis": 3.1,
            "skewness": 0.6,
            "perfusion_index_pct": 1.3,
            "motion_variance": 0.05,
            "persistence_dehyd": 0,
            "persistence_pots": 0,
            "persistence_hf": 1800,
            "lead_time_days": 5.5,
        },
        "F": {
            "id": "F",
            "name": "Loose Watch / Motion Artifact",
            "tag": "Sudden 198 bpm spike with poor SQI (Q=0.22)",
            "baseline_hr": 68.0,
            "baseline_hr_mad": 3.0,
            "baseline_hrv": 40.0,
            "resting_hr": 198.0,
            "standing_hr": 202.0,
            "hrv_rmssd": 15.0,
            "body_temp": 36.5,
            "spo2": 90.0,
            "water_ml": 2100.0,
            "hours_without_water": 1.5,
            "room_temp": 23.0,
            "steps_today": 7500.0,
            "normal_daily_steps": 8000.0,
            "hr_drift_days": 0.0,
            "sleep_awakenings": 1,
            "met_mean": 1.4,
            "posture": "sitting",
            "dizzy_standing": False,
            "woke_up_breathless": False,
            "heart_racing": False,
            "extreme_fatigue": False,
            "sensor_shaky": True,
            "kurtosis": 1.05,
            "skewness": -1.8,
            "perfusion_index_pct": 0.12,
            "motion_variance": 1.35,
            "persistence_dehyd": 0,
            "persistence_pots": 0,
            "persistence_hf": 0,
        },
    }
    return scenarios.get(sid, scenarios["A"])
