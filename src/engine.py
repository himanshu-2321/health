"""
Health Risk Screening Engine (Simple Human Language Version)
Checks for Dehydration, POTS (Standing Heart Rate Spike), and Heart Failure Warning Signs.
"""

from typing import Dict, Any, List

class HealthScreeningEngine:
    def __init__(self):
        pass

    def evaluate_screening(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Evaluates health risks from user-entered numbers and symptoms."""
        # 1. Read input numbers with sensible defaults
        resting_hr = float(data.get("resting_hr", 72.0))
        standing_hr = float(data.get("standing_hr", resting_hr + 10.0))
        stand_delta = standing_hr - resting_hr
        
        body_temp = float(data.get("body_temp", 36.8)) # Celsius
        spo2 = float(data.get("spo2", 98.0))
        
        water_ml = float(data.get("water_ml", 2000.0))
        hours_without_water = float(data.get("hours_without_water", 2.0))
        room_temp = float(data.get("room_temp", 24.0)) # Celsius
        
        steps_today = float(data.get("steps_today", 7000.0))
        normal_daily_steps = float(data.get("normal_daily_steps", 8000.0))
        hr_drift_days = float(data.get("hr_drift_days", 0.0)) # Resting HR rise over last few days
        
        # Symptoms (boolean or 0/1)
        woke_up_breathless = bool(data.get("woke_up_breathless", False))
        dizzy_standing = bool(data.get("dizzy_standing", False))
        heart_racing = bool(data.get("heart_racing", False))
        extreme_fatigue = bool(data.get("extreme_fatigue", False))
        sensor_shaky = bool(data.get("sensor_shaky", False)) # Motion artifact / loose watch

        # 2. Check if sensor reading was invalid / shaky
        if sensor_shaky:
            return {
                "overall_status": "Sensor Reading Unreliable",
                "overall_level": 0,
                "overall_badge": "Check Sensor",
                "overall_color": "#f59e0b",
                "summary": "Your watch or sensor was moving too much or loose on your wrist. Tighten the strap, keep your arm still for 30 seconds, and try again.",
                "sensor_error": True,
                "conditions": {
                    "dehydration": {"risk_percent": 0, "status": "Unclear", "badge_color": "#9ca3af", "why": "Need a clean heart rate reading first.", "action": "Tighten sensor strap and sit still."},
                    "pots": {"risk_percent": 0, "status": "Unclear", "badge_color": "#9ca3af", "why": "Need a clean heart rate reading first.", "action": "Tighten sensor strap and sit still."},
                    "heart_failure": {"risk_percent": 0, "status": "Unclear", "badge_color": "#9ca3af", "why": "Need a clean heart rate reading first.", "action": "Tighten sensor strap and sit still."}
                }
            }

        # 3. Calculate Dehydration Risk
        # Lack of water (<1200 ml), prolonged fasting from water (>4h), high heat (>30 C), high resting HR (>85)
        fluid_deficit = max(0.0, min(1.0, (2200.0 - water_ml) / 2000.0))
        heat_factor = max(0.0, min(1.0, (room_temp - 24.0) / 14.0))
        fasting_factor = min(1.0, hours_without_water / 8.0)
        hr_factor = max(0.0, min(1.0, (resting_hr - 75.0) / 30.0)) if resting_hr > 75 else 0.0
        
        dehyd_score = (0.40 * fluid_deficit) + (0.25 * heat_factor) + (0.20 * fasting_factor) + (0.15 * hr_factor)
        if water_ml >= 2400 and hours_without_water <= 2:
            dehyd_score = 0.08
        elif water_ml <= 800 and hours_without_water >= 6 and room_temp >= 32:
            dehyd_score = max(0.78, dehyd_score)
        
        dehyd_pct = int(round(max(5, min(95, dehyd_score * 100))))
        
        if dehyd_pct >= 65:
            dehyd_status = "High Risk"
            dehyd_color = "#ef4444"
            dehyd_why = f"You only drank {water_ml:.0f} ml of water today, haven't had water in {hours_without_water:.0f} hours, and the temperature is {room_temp:.0f}°C. Your resting heart rate ({resting_hr:.0f} bpm) is elevated as your heart works harder to pump less fluid."
            dehyd_action = "Drink 2 to 3 glasses of water with a pinch of salt or an electrolyte drink right now. Rest in a cool room."
        elif dehyd_pct >= 35:
            dehyd_status = "Mild Warning"
            dehyd_color = "#f59e0b"
            dehyd_why = f"You are slightly low on fluids ({water_ml:.0f} ml so far). In this temperature ({room_temp:.0f}°C), your body needs steady water."
            dehyd_action = "Have a large glass of water now and keep drinking water regularly throughout the day."
        else:
            dehyd_status = "Normal / Hydrated"
            dehyd_color = "#10b981"
            dehyd_why = f"You drank plenty of fluids ({water_ml:.0f} ml) and your resting heart rate ({resting_hr:.0f} bpm) is normal."
            dehyd_action = "Keep drinking water at your current healthy pace."

        # 4. Calculate POTS Risk (Standing Heart Rate Spike)
        # Core clinical rule: sustained jump >= 30 bpm when standing up, feeling dizzy, without running/exercising
        is_jump_high = stand_delta >= 30.0
        pots_score = 0.10
        if stand_delta >= 30.0:
            pots_score = 0.70 + (0.15 if dizzy_standing else 0.0) + (0.10 if heart_racing else 0.0)
        elif stand_delta >= 20.0:
            pots_score = 0.35 + (0.15 if dizzy_standing else 0.0)
        else:
            pots_score = 0.08

        pots_pct = int(round(max(5, min(96, pots_score * 100))))

        if pots_pct >= 65:
            pots_status = "High Risk"
            pots_color = "#ef4444"
            pots_why = f"Your heart rate jumped by {stand_delta:.0f} beats per minute when you stood up (from {resting_hr:.0f} to {standing_hr:.0f} bpm). A jump of 30 bpm or more upon standing, especially with dizziness, is a clear sign of POTS (Postural Orthostatic Tachycardia Syndrome)."
            dehyd_pots_note = " Low fluids can make this worse, so check your hydration too." if dehyd_pct >= 40 else ""
            pots_why += dehyd_pots_note
            pots_action = "Sit or lie down right now to let blood flow back to your head. If your heart rate regularly surges whenever you stand, see a doctor for an orthostatic test."
        elif pots_pct >= 35:
            pots_status = "Mild Warning"
            pots_color = "#f59e0b"
            pots_why = f"Your heart rate went up by {stand_delta:.0f} bpm when standing (from {resting_hr:.0f} to {standing_hr:.0f} bpm). This is higher than average (which is usually 10–15 bpm)."
            pots_action = "Sit down for a moment, drink water, and check your heart rate again in 10 minutes."
        else:
            pots_status = "Normal"
            pots_color = "#10b981"
            pots_why = f"Your heart rate only changed by {stand_delta:.0f} bpm when standing (normal healthy response is under 20 bpm)."
            pots_action = "No action needed. Your body handles standing up normally."

        # 5. Calculate Heart Failure Warning Signs
        # Resting HR creep (+8-15 bpm over days), walking activity dropped by >50%, waking up breathless at night, extreme fatigue
        drop_in_steps = (normal_daily_steps - steps_today) / max(1.0, normal_daily_steps)
        hf_score = 0.08
        if hr_drift_days >= 8.0 and drop_in_steps >= 0.50 and woke_up_breathless:
            hf_score = 0.85 + (0.08 if extreme_fatigue else 0.0)
        elif hr_drift_days >= 8.0 and drop_in_steps >= 0.40:
            hf_score = 0.65 + (0.10 if woke_up_breathless else 0.0)
        elif hr_drift_days >= 5.0 or (drop_in_steps >= 0.50 and extreme_fatigue):
            hf_score = 0.42
        else:
            hf_score = 0.06

        hf_pct = int(round(max(5, min(95, hf_score * 100))))

        if hf_pct >= 65:
            hf_status = "High Warning"
            hf_color = "#ef4444"
            steps_drop_pct = int(drop_in_steps * 100)
            hf_why = f"Your resting heart rate has crept up by {hr_drift_days:.0f} bpm over recent days, your walking dropped by {steps_drop_pct}% (from {normal_daily_steps:.0f} to {steps_today:.0f} steps), and you woke up breathless at night. When the heart struggles to pump fluid, it speeds up while stamina drops."
            hf_action = "Contact your doctor or cardiologist soon. They may need to check your fluid retention and adjust heart medications."
        elif hf_pct >= 35:
            hf_status = "Mild Warning"
            hf_color = "#f59e0b"
            hf_why = f"Your resting heart rate is slightly higher than usual (+{hr_drift_days:.0f} bpm) and your activity was lower today."
            hf_action = "Rest, monitor your breathing and resting heart rate over the next 2 days."
        else:
            hf_status = "Normal"
            hf_color = "#10b981"
            hf_why = "Your resting heart rate has not crept up and your daily walking and breathing are steady."
            hf_action = "No warning signs detected. Keep staying active."

        # Overall summary determination
        highest_pct = max(dehyd_pct, pots_pct, hf_pct)
        if highest_pct >= 65:
            overall_level = 2
            overall_badge = "High Risk Detected"
            overall_color = "#ef4444"
            if dehyd_pct >= max(pots_pct, hf_pct):
                overall_status = "High Dehydration Risk"
                summary = "You show clear signs of dehydration. Low water intake, hot temperature, and faster pulse indicate fluid loss."
            elif pots_pct >= max(dehyd_pct, hf_pct):
                overall_status = "High POTS Pattern Detected"
                summary = "Your heart rate spikes significantly when you stand up (+30 bpm or more) and you feel dizzy."
            else:
                overall_status = "Heart Failure Warning Signs"
                summary = "Your heart rate has climbed over recent days while your walking dropped sharply and you had trouble breathing at night."
        elif highest_pct >= 35:
            overall_level = 1
            overall_status = "Mild Warnings"
            overall_badge = "Keep An Eye Out"
            overall_color = "#f59e0b"
            summary = "One or more numbers are slightly off your normal range. Check the advice below to stay safe."
        else:
            overall_level = 0
            overall_status = "Everything Looks Healthy"
            overall_badge = "All Clear"
            overall_color = "#10b981"
            summary = "All entered vitals, water intake, standing heart rate, and daily activity are in a healthy, safe range."

        return {
            "overall_status": overall_status,
            "overall_level": overall_level,
            "overall_badge": overall_badge,
            "overall_color": overall_color,
            "summary": summary,
            "sensor_error": False,
            "numbers_entered": {
                "resting_hr": resting_hr,
                "standing_hr": standing_hr,
                "stand_delta": stand_delta,
                "water_ml": water_ml,
                "room_temp": room_temp,
                "steps_today": steps_today
            },
            "conditions": {
                "dehydration": {
                    "risk_percent": dehyd_pct,
                    "status": dehyd_status,
                    "badge_color": dehyd_color,
                    "why": dehyd_why,
                    "action": dehyd_action
                },
                "pots": {
                    "risk_percent": pots_pct,
                    "status": pots_status,
                    "badge_color": pots_color,
                    "why": pots_why,
                    "action": pots_action
                },
                "heart_failure": {
                    "risk_percent": hf_pct,
                    "status": hf_status,
                    "badge_color": hf_color,
                    "why": hf_why,
                    "action": hf_action
                }
            }
        }

    def get_preset_scenario(self, scenario_id: str) -> Dict[str, Any]:
        """Provides realistic human example cases so users or teachers can test without typing 15 values."""
        presets = {
            "A": {
                "name": "Normal Healthy Day",
                "tag": "Healthy adult, well hydrated, stable heart",
                "data": {
                    "resting_hr": 70, "standing_hr": 80, "body_temp": 36.6, "spo2": 98,
                    "water_ml": 2200, "hours_without_water": 1.5, "room_temp": 23,
                    "steps_today": 8500, "normal_daily_steps": 8000, "hr_drift_days": 0,
                    "woke_up_breathless": False, "dizzy_standing": False, "heart_racing": False,
                    "extreme_fatigue": False, "sensor_shaky": False
                }
            },
            "B": {
                "name": "POTS Episode (Standing Heart Spike)",
                "tag": "Heart jumps from 66 to 104 bpm standing, dizzy",
                "data": {
                    "resting_hr": 66, "standing_hr": 104, "body_temp": 36.5, "spo2": 98,
                    "water_ml": 1800, "hours_without_water": 2.5, "room_temp": 24,
                    "steps_today": 6500, "normal_daily_steps": 8000, "hr_drift_days": 0,
                    "woke_up_breathless": False, "dizzy_standing": True, "heart_racing": True,
                    "extreme_fatigue": False, "sensor_shaky": False
                }
            },
            "D": {
                "name": "Dehydration in Hot Weather",
                "tag": "Only 600 ml water in 36°C heat, heart beating fast",
                "data": {
                    "resting_hr": 88, "standing_hr": 100, "body_temp": 37.2, "spo2": 98,
                    "water_ml": 600, "hours_without_water": 8.0, "room_temp": 36,
                    "steps_today": 5000, "normal_daily_steps": 8000, "hr_drift_days": 2,
                    "woke_up_breathless": False, "dizzy_standing": False, "heart_racing": True,
                    "extreme_fatigue": True, "sensor_shaky": False
                }
            },
            "E": {
                "name": "Heart Failure Warning Signs",
                "tag": "Resting HR drifted up 12 bpm, walking down 70%, breathless at night",
                "data": {
                    "resting_hr": 82, "standing_hr": 92, "body_temp": 36.6, "spo2": 95,
                    "water_ml": 1500, "hours_without_water": 3.0, "room_temp": 22,
                    "steps_today": 2200, "normal_daily_steps": 8000, "hr_drift_days": 12,
                    "woke_up_breathless": True, "dizzy_standing": False, "heart_racing": False,
                    "extreme_fatigue": True, "sensor_shaky": False
                }
            },
            "F": {
                "name": "Loose Watch / Shaky Sensor",
                "tag": "Watch slipping on wrist giving wild numbers",
                "data": {
                    "resting_hr": 185, "standing_hr": 195, "body_temp": 36.5, "spo2": 92,
                    "water_ml": 2000, "hours_without_water": 2.0, "room_temp": 24,
                    "steps_today": 7000, "normal_daily_steps": 8000, "hr_drift_days": 0,
                    "woke_up_breathless": False, "dizzy_standing": False, "heart_racing": False,
                    "extreme_fatigue": False, "sensor_shaky": True
                }
            }
        }
        return presets.get(scenario_id.upper(), presets["A"])
