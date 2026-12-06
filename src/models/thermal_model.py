"""Adaptive 1-2 Hour Rolling Thermal Strain & Weather-vs-Body-Heat Model."""

from typing import Any, Dict, List


def compute_heat_index_c(temp_c: float, humidity_pct: float) -> float:
    """Compute NOAA apparent temperature (Heat Index) in Celsius."""
    if temp_c < 26.7:
        # Below ~80F, Steadman apparent adjustment for high humidity
        return round(float(temp_c + 0.04 * max(0.0, humidity_pct - 50.0)), 2)

    t_f = temp_c * 9.0 / 5.0 + 32.0
    rh = max(0.0, min(100.0, humidity_pct))
    hi_f = (
        -42.379
        + 2.04901523 * t_f
        + 10.14333127 * rh
        - 0.22475541 * t_f * rh
        - 0.00683783 * (t_f ** 2)
        - 0.05481717 * (rh ** 2)
        + 0.00122874 * (t_f ** 2) * rh
        + 0.00085282 * t_f * (rh ** 2)
        - 0.00000199 * (t_f ** 2) * (rh ** 2)
    )
    return round(float((hi_f - 32.0) * 5.0 / 9.0), 2)


def evaluate_adaptive_thermal(
    live_body_temp_c: float,
    live_outside_temp_c: float,
    live_humidity_pct: float = 50.0,
    history_window: List[Dict[str, float]] | None = None,
    sqi_adequate: bool = True,
    met_mean: float = 1.3,
) -> Dict[str, Any]:
    """
    Compare live body heat & outside weather against a 1-2 hour rolling adaptive average.
    Suppresses brief transient spikes so warnings only fire on sustained thermal strain or fever.
    """
    live_hi = compute_heat_index_c(live_outside_temp_c, live_humidity_pct)
    window = list(history_window or [])

    if not window:
        window = [{
            "body_temp": float(live_body_temp_c),
            "outside_temp": float(live_outside_temp_c),
            "humidity": float(live_humidity_pct),
            "heat_index": live_hi,
        }]

    n = len(window)
    avg_body_2h = sum(float(w.get("body_temp", live_body_temp_c)) for w in window) / n
    avg_outside_2h = sum(float(w.get("outside_temp", live_outside_temp_c)) for w in window) / n
    avg_hi_2h = sum(float(w.get("heat_index", compute_heat_index_c(float(w.get("outside_temp", live_outside_temp_c)), float(w.get("humidity", 50.0))))) for w in window) / n

    # Check persistence: how many recent samples in the 1-2h window show elevated body temp or high heat load
    elevated_body_count = sum(1 for w in window if float(w.get("body_temp", 36.6)) >= 37.3)
    fever_body_count = sum(1 for w in window if float(w.get("body_temp", 36.6)) >= 37.8)
    hot_weather_count = sum(1 for w in window if float(w.get("heat_index", 22.0)) >= 30.0)

    body_delta_vs_2h = live_body_temp_c - avg_body_2h
    thermal_gradient = live_body_temp_c - live_hi  # Narrow gradient (< 6°C) impairs passive cooling

    # Require sustained pattern (>= 3 window points or sustained 2h average elevation) to avoid single-spike fuss
    sustained_body_rise = (elevated_body_count >= 3 and avg_body_2h >= 37.15) or (n >= 4 and body_delta_vs_2h >= 0.45 and live_body_temp_c >= 37.3 and elevated_body_count >= 2)
    sustained_fever = fever_body_count >= 3 or (avg_body_2h >= 37.75 and live_body_temp_c >= 37.75)
    sustained_hot_env = hot_weather_count >= 3 or avg_hi_2h >= 30.0

    # Transient spike check: live temp jumped, but rolling 1-2h average is still normal and not persistent
    is_transient_spike = (live_body_temp_c >= 37.4) and not sustained_body_rise and not sustained_fever and n >= 3

    status = "Balanced"
    level = 0  # 0 normal, 1 watch, 2 high risk
    dehyd_boost = 0.0
    why = f"Body heat ({live_body_temp_c:.1f}°C) is steady relative to your 2-hr average ({avg_body_2h:.1f}°C) and outside weather ({live_outside_temp_c:.0f}°C)."
    action = "No thermal strain detected."

    if not sqi_adequate:
        status = "Balanced"
        level = 0
    elif met_mean >= 3.0 and live_body_temp_c < 38.3:
        # Exercise warmth is normal physiological thermogenesis unless severe hyperthermia
        status = "Exercise Warmth"
        level = 0
        why = f"Warmth ({live_body_temp_c:.1f}°C) matches active workout exertion."
        action = "Cool down and drink water after exercise."
    elif sustained_fever and not sustained_hot_env:
        status = "Possible Fever"
        level = 2
        why = f"Body heat stayed elevated (live {live_body_temp_c:.1f}°C, 2-hr avg {avg_body_2h:.1f}°C) even though weather is mild ({live_outside_temp_c:.0f}°C)."
        action = "Rest, check with an oral thermometer, and monitor for infection symptoms."
    elif (sustained_hot_env and sustained_body_rise) or (live_hi >= 34.0 and avg_hi_2h >= 32.0 and live_body_temp_c >= 37.2 and n >= 3):
        status = "Heat Strain"
        level = 2 if (live_hi >= 34.0 or live_body_temp_c >= 37.6) else 1
        dehyd_boost = 0.22 if level == 2 else 0.12
        why = f"Sustained heat ({live_hi:.0f}°C feels-like, 2-hr avg {avg_hi_2h:.0f}°C) narrowed cooling and pushed body heat up ({live_body_temp_c:.1f}°C)."
        action = "Move to shade or AC, cool your skin, and drink water with electrolytes."
    elif sustained_hot_env and thermal_gradient < 6.5 and n >= 3:
        status = "Hot Weather"
        level = 1
        dehyd_boost = 0.10
        why = f"Outdoor Heat Index stayed near {avg_hi_2h:.0f}°C over the last 1–2 hours, increasing fluid loss."
        action = "Drink fluids regularly and limit direct sun exposure."
    elif is_transient_spike:
        status = "Balanced"
        level = 0
        why = f"Brief warmth ({live_body_temp_c:.1f}°C) hasn't persisted against your 2-hr average ({avg_body_2h:.1f}°C)—suppressed to avoid false alerts."
        action = "No alert needed; system continues watching the 2-hour trend."

    return {
        "status": status,
        "level": level,
        "live_body_temp": round(float(live_body_temp_c), 2),
        "avg_body_temp_2h": round(float(avg_body_2h), 2),
        "live_outside_temp": round(float(live_outside_temp_c), 1),
        "live_humidity": round(float(live_humidity_pct), 0),
        "live_heat_index": round(float(live_hi), 1),
        "avg_heat_index_2h": round(float(avg_hi_2h), 1),
        "thermal_gradient": round(float(thermal_gradient), 1),
        "window_samples": n,
        "transient_suppressed": bool(is_transient_spike),
        "dehydration_boost": dehyd_boost,
        "why": why,
        "action": action,
    }
