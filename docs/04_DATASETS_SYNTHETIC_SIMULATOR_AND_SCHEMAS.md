# Datasets, Synthetic Cohort Generator, and Database Schemas

## 1. Public Datasets Analysis and Benchmarking Mapping

In clinical wearable research, no single public dataset currently contains continuous multi-week free-living data spanning **Heart Failure decompensation, POTS active standing tests, and Dehydration events** in the same subjects. Therefore, the project utilizes a dual evaluation strategy:
1. Public datasets for isolated modular benchmarking (SQI and activity/posture validation).
2. A high-fidelity **Synthetic Longitudinal Multi-Patient Generator** to evaluate the complete multi-week 6-layer pipeline across all three conditions and confounders.

### Table 1: Public Wearable Datasets Evaluation

| Dataset Name | Source / Repository | Modalities Recorded | Primary Utility in Project | Limitations |
| :--- | :--- | :--- | :--- | :--- |
| **WESAD** (Wearable Stress and Affect Detection) | UCI / PhysioNet (Schmidt et al.) | Chest (RespiBAN) & Wrist (Empatica E4): PPG, EDA, $T_{\text{skin}}$, 3-axis Accel, Respiration. 15 subjects. | Benchmark for Layer 2 PPG/EDA SQI and physiological feature extraction. | Laboratory protocol; lacks longitudinal weeks of disease decompensation. |
| **PPG-DaLiA** | UCI Machine Learning Repository (Reiss et al.) | Wrist PPG, 3-axis Accel, reference chest ECG. 15 subjects performing 8 daily living activities. | Validates PPG motion artifact handling and activity-conditioned heart rate extraction. | Acute protocol (2.5 hours per subject); no orthostatic disease states. |
| **MIMIC-III / MIMIC-IV** | PhysioNet (Johnson et al.) | High-resolution ICU vitals (HR, SpO2, BP, temp), laboratory osmolality, heart failure admissions. | Validates clinical trajectory shapes and decompensation risk distributions. | In-hospital bed-side monitors, not ambulatory wrist wearables. |
| **LINK-HF Study Summary Parameters** | Stehlik et al., *Circulation: Heart Failure* 2020 | Multisensor chest patch (VitalConnect) on 100 HF patients across 3 months. | Defines the ground-truth statistical target: 6.5-day lead time, 76–88% sensitivity, 85% specificity. | Raw continuous sensor signals are proprietary to PhysIQ. |

---

## 2. High-Fidelity Synthetic Longitudinal Cohort Generator

To rigorously evaluate the personal baseline adaptation, drift tracking, and condition-specific risk heads, we implement a **Physiologically Grounded Longitudinal Multi-Patient Simulator**.

```mermaid
flowchart TD
    subgraph SubjectProfile [Subject Initialization]
        P["Individual Baseline (Age, Baseline Resting HR, Baseline Steps, Baseline HRV)"]
    end

    subgraph StateMachine [Behavioral Context Markov Chain]
        M["Context Transition Matrix (Sleep &harr; Supine &harr; Sitting &harr; Standing &harr; Exercise)"]
    end

    subgraph DiurnalCosinor [Circadian Pacemaker]
        C["Diurnal Circadian Rhythm: HR(t) = HR_base + A cos(2&pi;(t - &phi;)/24)"]
    end

    subgraph DiseaseInjectors [Dynamic Trajectory Injectors]
        D_HF["HF Decompensation: 7-day insidious HR drift (+12 bpm), Step Drop (-65%), Sleep Fragmentation"]
        D_POTS["POTS Stand Events: Stand transition with &Delta;HR = +35 to +50 bpm without exercise MET"]
        D_Dehyd["Dehydration Stress: Heatwave (35&deg;C) + Low Intake (&lt;800mL) &rarr; +8 bpm resting, EDA drop"]
        D_Noise["Sensor Noise: Motion artifact bursts, strap loosening (&Delta;SQI &lt; 0.40), missing data"]
    end

    subgraph Synthesizer [Output Telemetry Synthesizer]
        Out["Synchronized 1-Minute Windowed Stream with Ground Truth Labels"]
    end

    P --> StateMachine
    StateMachine --> DiurnalCosinor
    DiurnalCosinor --> DiseaseInjectors
    D_HF --> Synthesizer
    D_POTS --> Synthesizer
    D_Dehyd --> Synthesizer
    D_Noise --> Synthesizer
```

### 2.1 The Mathematical Generative Model
For patient $i$ on day $d$ at minute $t \in [0, 1439]$:

1. **Circadian Basal Heart Rate ($HR_{\text{circadian}}$):**
   $$\text{HR}_{\text{circadian}}(t) = \text{HR}_{\text{base}, i} + A_i \cdot \cos\left( \frac{2\pi (t - \phi_i)}{1440} \right)$$
   where $\text{HR}_{\text{base}, i} \sim \mathcal{N}(68, 6)$, amplitude $A_i \sim \mathcal{N}(10, 2)$, and phase acrophase $\phi_i \approx 14:00\text{ (minute 840)}$.
2. **Context-Driven Exertion Heart Rate ($HR_{\text{activity}}$):**
   $$\text{HR}_{\text{activity}}(t) = \beta_{\text{MET}} \cdot \big(\text{MET}(t) - 1.0\big)$$
3. **Injected Pathological Trajectories:**
   - **Heart Failure Decompensation (Days 15–21):**
     $$\delta_{\text{HF\_HR}}(d) = \begin{cases} 0 & \text{if } d < 15 \\ \min\big(15.0, 2.5 \times (d - 14)\big) & \text{if } 15 \le d \le 21 \end{cases}$$
     $$\text{Daily\_Steps}(d) = \text{Steps}_{\text{normal}} \times \max\big(0.35, 1.0 - 0.10 \times (d - 14)\big)$$
   - **POTS Active Stand Event:**
     Upon transition to standing ($\text{posture} = \text{Standing}$ and $\text{MET} < 1.5$):
     $$\delta_{\text{POTS\_HR}}(t) = 35.0 + 10.0 \cdot \sin\left(\frac{\pi (t - t_{\text{stand}})}{600}\right) + \mathcal{N}(0, 2)$$
   - **Dehydration Thermal Strain:**
     $$\delta_{\text{Dehyd\_HR}}(t) = 8.0 \cdot \text{Fluid\_Deficit\_Ratio}(t) + 0.5 \cdot \max\big(0, T_{\text{ambient}}(t) - 28.0\big)$$

---

## 3. Database Architecture & SQL Schema Specifications

The storage engine uses an embedded relational time-series architecture (implemented in SQLite or DuckDB for zero-configuration, edge-capable local execution):

```mermaid
erDiagram
    PATIENTS ||--o{ TELEMETRY_WINDOWS : logs
    PATIENTS ||--o{ PATIENT_BASELINES : maintains
    TELEMETRY_WINDOWS ||--o{ RISK_PREDICTIONS : generates
    RISK_PREDICTIONS ||--o{ ALERTS : triggers

    PATIENTS {
        string patient_id PK
        int age
        string gender
        string baseline_status
        datetime created_at
    }

    TELEMETRY_WINDOWS {
        int window_id PK
        string patient_id FK
        datetime timestamp
        int context_id
        float heart_rate_mean
        float hrv_rmssd
        float spo2_mean
        float skin_temp_mean
        float eda_mean
        float step_count
        float met_mean
        float sqi_composite
        int is_adequate_quality
    }

    PATIENT_BASELINES {
        int baseline_id PK
        string patient_id FK
        int context_id
        string feature_name
        float robust_median
        float robust_mad
        float sample_count
        datetime last_updated
        int is_frozen
    }

    RISK_PREDICTIONS {
        int prediction_id PK
        int window_id FK
        float risk_hf
        float risk_pots
        float risk_dehyd
        float confidence_score
        string top_shap_factors
    }

    ALERTS {
        int alert_id PK
        string patient_id FK
        datetime timestamp
        string condition_type
        int alert_level
        int gate_risk_passed
        int gate_conf_passed
        int gate_sqi_passed
        int gate_persist_passed
        string explanation_summary
        int acknowledged_by_user
    }
```

---

## 4. SQL DDL Table Creation Scripts

```sql
-- 1. Patients Table
CREATE TABLE IF NOT EXISTS patients (
    patient_id VARCHAR(64) PRIMARY KEY,
    age INTEGER NOT NULL,
    gender VARCHAR(16) NOT NULL,
    known_conditions TEXT,
    baseline_calibrated BOOLEAN DEFAULT 0,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. Telemetry Windows Table (1-minute aggregated epochs)
CREATE TABLE IF NOT EXISTS telemetry_windows (
    window_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id VARCHAR(64) NOT NULL,
    timestamp TIMESTAMP NOT NULL,
    context_id INTEGER NOT NULL, -- 0: Sleep, 1: Rest_Supine, 2: Sit, 3: Stand, 4: Active
    heart_rate_mean REAL NOT NULL,
    heart_rate_min REAL,
    heart_rate_max REAL,
    hrv_rmssd REAL,
    spo2_mean REAL,
    skin_temp_mean REAL,
    eda_mean REAL,
    step_count REAL DEFAULT 0,
    met_mean REAL DEFAULT 1.0,
    posture_label VARCHAR(32),
    sqi_ppg REAL NOT NULL,
    sqi_motion REAL NOT NULL,
    sqi_composite REAL NOT NULL,
    is_adequate_quality BOOLEAN NOT NULL,
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
);
CREATE INDEX IF NOT EXISTS idx_telemetry_patient_time ON telemetry_windows(patient_id, timestamp);

-- 3. Patient Baselines Table (Context-Conditioned Robust Distributions)
CREATE TABLE IF NOT EXISTS patient_baselines (
    baseline_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id VARCHAR(64) NOT NULL,
    context_id INTEGER NOT NULL,
    feature_name VARCHAR(64) NOT NULL,
    robust_median REAL NOT NULL,
    robust_mad REAL NOT NULL,
    sample_count INTEGER DEFAULT 0,
    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    is_frozen BOOLEAN DEFAULT 0,
    UNIQUE(patient_id, context_id, feature_name),
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
);

-- 4. Risk Predictions Table
CREATE TABLE IF NOT EXISTS risk_predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    window_id INTEGER NOT NULL,
    timestamp TIMESTAMP NOT NULL,
    risk_hf REAL NOT NULL,
    risk_pots REAL NOT NULL,
    risk_dehyd REAL NOT NULL,
    confidence_score REAL NOT NULL,
    top_shap_factors TEXT,
    FOREIGN KEY (window_id) REFERENCES telemetry_windows(window_id)
);
CREATE INDEX IF NOT EXISTS idx_predictions_time ON risk_predictions(timestamp);

-- 5. System Alerts Table
CREATE TABLE IF NOT EXISTS alerts (
    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id VARCHAR(64) NOT NULL,
    timestamp TIMESTAMP NOT NULL,
    condition_type VARCHAR(32) NOT NULL, -- 'heart_failure', 'pots', 'dehydration'
    alert_level INTEGER NOT NULL, -- 0: Normal, 1: Monitor, 2: Attention
    gate_risk_passed BOOLEAN NOT NULL,
    gate_conf_passed BOOLEAN NOT NULL,
    gate_sqi_passed BOOLEAN NOT NULL,
    gate_persist_passed BOOLEAN NOT NULL,
    explanation_summary TEXT NOT NULL,
    acknowledged_by_user BOOLEAN DEFAULT 0,
    clinical_feedback TEXT,
    FOREIGN KEY (patient_id) REFERENCES patients(patient_id)
);
CREATE INDEX IF NOT EXISTS idx_alerts_patient ON alerts(patient_id, timestamp);
```
