# Testing, Validation, and Scenarios A Through F Specification

## 1. Experimental Validation Framework

Before deploying any clinical machine learning algorithm to live patients, the decision pipeline must undergo **exhaustive functional and physiological stress testing**.

The framework defines **six standardized benchmark scenarios (Scenarios A through F)** that simulate real-world physiological and artifact states. These scenarios test whether the model correctly discriminates between true disease decompensation and confounding benign states:

```
+---------------------------------------------------------------------------------------------------+
| SUMMARY OF EXPERIMENTAL TEST SCENARIOS                                                            |
+----------+--------------------------------------+-------------------+-----------------------------+
| Scenario | Clinical / Physiological State       | Key Challenge     | Required System Behavior    |
+----------+--------------------------------------+-------------------+-----------------------------+
| **A**    | Stable Normal Health Day             | Normal baseline   | Level 0: Zero Alerts        |
| **B**    | Orthostatic POTS Episode             | Posture Delta     | Level 2: POTS Alert         |
| **C**    | Vigorous Exercise (Jogging)          | High HR Confounder| Level 0: Suppressed by MET  |
| **D**    | Heatwave & Fluid Deficit             | Thermal Stress    | Level 2: Dehydration Alert  |
| **E**    | Multi-Day Heart Failure Decomp       | Insidious Drift   | Level 2: HF Alert (5d Lead) |
| **F**    | Loose Sensor / Motion Artifact       | Noise Confounder  | Level 0: Suppressed by SQI  |
+---------------------------------------------------------------------------------------------------+
```

---

## 2. In-Depth Scenario Specifications

### 2.1 Scenario A: Stable Normal Day
- **Physiological Observations:**
  - Resting sleep heart rate: 62–66 bpm ($z_{\text{HR, rest}} = +0.2$).
  - Daytime resting/sitting heart rate: 70–78 bpm ($z_{\text{HR, sit}} = -0.1$).
  - Daily steps: 8,400 steps; ordinary physical exertion (MET 1.0–2.2).
  - Nightly sleep: 7.6 hours; 1 brief awakening.
  - Fluid intake: 2,400 mL; ambient temperature: $22^\circ\text{C}$.
  - Signal Quality: Clean PPG ($K=3.1, S=0.6, Q=0.92$).
- **Pipeline Execution:**
  - Robust deviations remain within normal range ($|z| < 1.0$).
  - Risk heads: $R_{\text{HF}} = 0.08, R_{\text{POTS}} = 0.04, R_{\text{Dehyd}} = 0.12$.
  - 4-Gate Decision: Risk Gate = FAIL ($\text{Risk} < 0.65$).
- **Expected Outcome:** **Level 0 (Normal)**. Routine monitoring continues silently.

---

### 2.2 Scenario B: Orthostatic POTS Pattern
- **Physiological Observations:**
  - Patient transitions from supine rest to upright stationary standing ($t_0$).
  - Supine heart rate (5 min prior): 65 bpm ($z = 0.0$).
  - Standing heart rate (minutes 2 to 10): Sustained 104 bpm ($\Delta \text{HR}_{\text{stand}} = +39\text{ bpm}$).
  - Accelerometer: Upright standing pitch ($>70^\circ$), low motion energy ($\text{MET} = 1.2$, steps $= 0$).
  - Self-reported symptom: Dizziness / lightheadedness logged.
  - Episode repeats across 3 separate standing transitions over 48 hours.
  - Signal Quality: Clean optical signal ($Q = 0.88$).
- **Pipeline Execution:**
  - Posture encoder notes stationary standing without exertion.
  - POTS Head detects sustained $\Delta \text{HR} \ge 30\text{ bpm}$: $R_{\text{POTS}} = 0.84$.
  - Heart Failure Head: Low ($R_{\text{HF}} = 0.14$).
  - Dehydration Head: Mild ($R_{\text{Dehyd}} = 0.32$).
  - 4-Gate Decision: Risk $\ge 0.65$ (PASS), Conf $\ge 0.75$ (PASS), SQI $\ge 0.60$ (PASS), Persistence $\ge 3$ stands (PASS).
- **Expected Outcome:** **Level 2 (Attention - POTS Alert)**. Actionable advisory: *"Sustained orthostatic heart rate rise (+39 bpm upon standing) confirmed across 3 episodes without exercise. Consider clinical evaluation for orthostatic intolerance."*

---

### 2.3 Scenario C: Vigorous Exercise Tachycardia (Benign)
- **Physiological Observations:**
  - Heart rate spikes sharply to 152 bpm ($z_{\text{HR}} = +5.4$).
  - Accelerometer: Intense rhythmic arm swinging and body motion ($\text{MET} = 7.5$, 145 steps/min).
  - Post-exercise: Heart rate returns to baseline within 25 minutes.
  - Signal Quality: Motion-affected during running, but clean during post-run rest ($Q=0.84$).
- **Pipeline Execution:**
  - Context classifier tags state as `Physical_Exertion` (Bin 4).
  - Behavioral encoder recognizes exertional tachycardia.
  - Risk heads: $R_{\text{HF}} = 0.12, R_{\text{POTS}} = 0.05, R_{\text{Dehyd}} = 0.22$.
- **Expected Outcome:** **Level 0 (Normal)**. The system successfully demonstrates that high heart rate alone does not trigger false disease alerts when contextualized by physical motion.

---

### 2.4 Scenario D: Heatwave & Low Fluid Intake Dehydration
- **Physiological Observations:**
  - Ambient environmental temperature: $35.5^\circ\text{C}$ ($96^\circ\text{F}$).
  - Self-reported fluid intake: Only 600 mL logged over 14 hours.
  - Estimated fluid deficit ratio: $\text{FDR} = 3.8\%$.
  - Resting heart rate elevates to 86 bpm ($z_{\text{HR, rest}} = +2.4$) without fever ($T_{\text{skin}} = 36.6^\circ\text{C}$).
  - Electrodermal activity shows suppressed tonic variability.
  - Condition sustains for $>3$ continuous hours.
  - Signal Quality: High ($Q = 0.85$).
- **Pipeline Execution:**
  - Context encoder combines thermal exposure and fluid deficit.
  - Dehydration Head: $R_{\text{Dehyd}} = 0.76$.
  - Heart Failure Head: Mild non-specific elevation ($R_{\text{HF}} = 0.38$).
  - 4-Gate Decision: All 4 gates satisfy criteria for Dehydration.
- **Expected Outcome:** **Level 2 (Attention - Dehydration Alert)**. Non-alarmist prompt: *"Elevated resting heart rate under high ambient heat and low logged fluid intake. Prioritize oral rehydration."*

---

### 2.5 Scenario E: Progressive Heart Failure Decompensation Trajectory
- **Physiological Observations (7-Day Insidious Progression):**
  - *Days 1–2:* Normal baseline (Resting HR 58 bpm, 8,200 steps/day).
  - *Days 3–4:* Subtle resting HR rise to 65 bpm ($z = +1.6$), daily steps drop to 5,500. Sleep awakenings increase from 1 to 2.
  - *Days 5–7:* Resting HR reaches 73 bpm ($z = +2.8$), daily steps drop to 2,100 ($-74\%$), sleep fragmentation worsens (4 awakenings/night, nocturnal orthopnea).
  - Signal Quality: Consistent and pristine ($Q = 0.90$).
- **Pipeline Execution:**
  - *Day 3:* $R_{\text{HF}} = 0.44 \implies$ **Level 1 (Monitor)**. Held internally for review.
  - *Day 5:* $R_{\text{HF}} = 0.78$. Risk $\ge 0.65$ (PASS), Conf $\ge 0.75$ (PASS), SQI $\ge 0.60$ (PASS), Persistence $\ge 24\text{h}$ (PASS).
- **Expected Outcome:** **Level 2 (Attention - HF Decompensation Alert)**. Fired **5.5 days in advance** of simulated acute admission: *"Multi-day upward drift in resting heart rate (+15 bpm above baseline) coupled with severe activity decline (-74%) and sleep disruption. Prompt clinical review advised to evaluate fluid status."*

---

### 2.6 Scenario F: Sensor Disconnection / Optical Motion Artifact
- **Physiological Observations:**
  - Sudden erratic heart rate jump: 68 bpm $\to$ 198 bpm in 2 seconds.
  - Raw optical PPG waveform exhibits clipping and platykurtic distribution ($K = 1.05, S = -1.8$).
  - High accelerometer variance without locomotion cadence.
  - Signal Quality Index collapses: $Q = 0.22$.
- **Pipeline Execution:**
  - Layer 2 computes composite quality: $Q = 0.22 < 0.60$.
  - Adequate Quality Gate FAILS ($\text{Gate}_{\text{SQI}} = \text{False}$).
  - Baseline update gate is frozen.
  - Alert gate suppresses user notification.
- **Expected Outcome:** **Level 0 (Normal - Suppressed)**. Sample is internally flagged as `POOR_SIGNAL_QUALITY_ARTIFACT`. Zero user false alarms generated.

---

## 3. Automated PyTest Validation Suite Code

```python
# tests/test_scenarios_a_to_f.py
import pytest
import numpy as np
from src.simulator.scenario_builder import build_scenario
from src.quality.ppg_sqi import evaluate_sqi
from src.baseline.robust_stats import compute_robust_z
from src.decision.alert_gates import evaluate_alert_gates

def test_scenario_a_stable_day():
    data = build_scenario('A')
    # Stable day must produce Alert Level 0
    decision = evaluate_alert_gates(
        risk_score=data['risk_hf'],
        confidence=data['confidence'],
        sqi=data['sqi'],
        persistence_count=data['persistence'],
        condition_type='heart_failure'
    )
    assert decision['alert_level'] == 0
    assert decision['gates']['risk_gate'] is False

def test_scenario_b_pots_orthostatic():
    data = build_scenario('B')
    # Standing delta must be >= 30 bpm
    assert data['stand_hr_delta'] >= 30.0
    # Must trigger Level 2 POTS alert
    decision = evaluate_alert_gates(
        risk_score=data['risk_pots'],
        confidence=data['confidence'],
        sqi=data['sqi'],
        persistence_count=data['persistence'],
        condition_type='pots'
    )
    assert decision['alert_level'] == 2
    assert all(decision['gates'].values())

def test_scenario_c_exercise_suppression():
    data = build_scenario('C')
    # Even though HR is 148 bpm, MET > 4.0 must suppress HF risk
    assert data['hr_mean'] > 140.0
    assert data['met_mean'] > 4.0
    assert data['risk_hf'] < 0.30

def test_scenario_d_dehydration_heat():
    data = build_scenario('D')
    decision = evaluate_alert_gates(
        risk_score=data['risk_dehyd'],
        confidence=data['confidence'],
        sqi=data['sqi'],
        persistence_count=data['persistence'],
        condition_type='dehydration'
    )
    assert decision['alert_level'] == 2

def test_scenario_e_hf_decompensation_lead_time():
    data = build_scenario('E')
    # Must trigger Level 2 with lead time >= 4 days
    assert data['lead_time_days'] >= 4.0
    decision = evaluate_alert_gates(
        risk_score=data['risk_hf'],
        confidence=data['confidence'],
        sqi=data['sqi'],
        persistence_count=data['persistence'],
        condition_type='heart_failure'
    )
    assert decision['alert_level'] == 2

def test_scenario_f_sensor_artifact_suppression():
    data = build_scenario('F')
    # Poor SQI must force Level 0 despite extreme HR spike
    assert data['sqi'] < 0.50
    decision = evaluate_alert_gates(
        risk_score=0.95, # Even if raw risk was high
        confidence=0.85,
        sqi=data['sqi'],
        persistence_count=10,
        condition_type='heart_failure'
    )
    assert decision['alert_level'] == 0
    assert decision['gates']['sqi_gate'] is False
```
