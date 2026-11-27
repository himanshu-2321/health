# Master Executive Summary & Technical Implementation Roadmap

## 1. Executive Summary

The project **"Personalized Multimodal AI for Continuous Early Health-Risk Screening: Detecting Heart Failure Deterioration, POTS-Compatible Orthostatic Patterns, and Dehydration Risk Using Wearable Data"** represents an end-to-end clinical machine learning framework that transforms noisy, continuous wearable sensor streams into actionable, context-aware early-warning indicators.

Rather than attempting autonomous medical diagnosis or replacing specialized clinical diagnostic tests (such as echocardiograms, tilt table tests, or serum osmolality panels), this system is engineered as an **intelligent early-warning and decision-support prototype**. Its core mission is to solve the pervasive problem of **alert fatigue** and **diagnostic confounding** in remote health monitoring.

### The Fundamental Medical & Technical Bottlenecks
1. **Universal Thresholds Fail:** A resting heart rate of 82 bpm is unremarkable for an athlete recovering from a marathon, yet could signal an impending decompensation cascade for a heart failure patient whose calibrated baseline is 56 bpm.
2. **Conflicting Hypotheses for Shared Phenotypes:** Tachycardia, dizziness, and extreme fatigue occur in:
   - *Heart Failure:* Due to neurohormonal activation, compensatory adrenergic overdrive, and pulmonary/systemic congestion.
   - *POTS (Postural Orthostatic Tachycardia Syndrome):* Due to excessive upright pooling of blood, impaired peripheral vasoconstriction, and excessive sympathetic activation upon standing.
   - *Dehydration:* Due to reduced intravascular plasma volume, lower stroke volume, and thermal strain.
3. **Sensor Noise in the Wild:** Consumer photoplethysmography (PPG) and inertial sensors suffer from motion artifacts, loose sensor straps, microvascular vasoconstriction in cold weather, and missing data intervals. Alerting a user based on an isolated noisy spike degrades trust.

---

## 2. Six-Layer Technical Pipeline Architecture

The end-to-end framework is designed as a modular 6-layer pipeline:

```
[ Wearable Raw Data Stream ] (PPG, 3-Axis Accel, Gyro, Temp, EDA, Sleep, Fluid Logs)
            │
            ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Layer 1: Ingestion & Sensing Layer                                    │
│ - Multi-modal data ingestion (1 Hz - 50 Hz raw / 1-min aggregates)     │
│ - Time-synchronization & timestamp normalization                       │
└────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Layer 2: Signal Quality Index (SQI) Engine                             │
│ - PPG Morphological SQI (Kurtosis, Skewness, Perfusion Index)          │
│ - Accelerometer movement masking & artifact flags                     │
│ - Computes Continuous Quality Vector Q(t) in [0.0, 1.0]                │
└────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Layer 3: Adaptive Personal Baseline Engine                            │
│ - Context Bins: c in {Sleep, Rest-Supine, Sitting, Standing, Exercise} │
│ - Robust Estimators: Context-conditioned Median and MAD (not mean/std) │
│ - Standardized Deviation: z(t) = [x(t) - mu_{i,c,t}] / [sigma_{i,c,t}]│
│ - Drift adaptation via EWMA; Freeze updates during acute illness/fever │
└────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Layer 4: Multimodal Feature Encoders & Fusion Network                  │
│ - Physiological Encoder: E_phys (HR, HRV, SpO2, Temp, Respiration)     │
│ - Behavioral Encoder: E_motion (Steps, MET, Posture Transition, Immob) │
│ - Contextual Encoder: E_ctx (Sleep metrics, Fluid Intake, Ambient Temp)│
│ - Late Cross-Modal Attention: Softmax(Q K^T / sqrt(d)) * V             │
└────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Layer 5: Tri-Head Condition-Specific Risk Estimators                   │
│ - Risk Head 1: Heart Failure Decompensation Risk R_HF in [0.0, 1.0]   │
│ - Risk Head 2: POTS-Compatible Orthostatic Risk R_POTS in [0.0, 1.0]   │
│ - Risk Head 3: Dehydration Vulnerability Risk R_Dehyd in [0.0, 1.0]    │
└────────────────────────────────────────────────────────────────────────┘
            │
            ▼
┌────────────────────────────────────────────────────────────────────────┐
│ Layer 6: Conservative Alert Decision & Explainability Engine           │
│ - Multi-Gate Safety Rule: User alert ONLY IF                          │
│   (Risk >= theta_r) AND (Conf >= theta_c) AND                         │
│   (SQI >= theta_q) AND (Persistence >= tau_p)                         │
│ - Alert Categorization: Level 0 (Normal), Level 1 (Monitor), Level 2   │
│ - XAI: SHAP values + Natural Language Clinical Explanation Engine      │
└────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Technology Stack & Component Specifications

| Tier | Technology | Selected Version / Library | Purpose in Project |
| :--- | :--- | :--- | :--- |
| **Interactive UI** | Python Streamlit | `streamlit >= 1.38.0` | Live telemetry dashboard, scenario selector, clinical inspection interface, SHAP visualization. |
| **Plotting & Graphs** | Plotly Express / Graph Objects | `plotly >= 5.24.0` | Interactive high-resolution time-series, baseline envelopes, multi-gauge risk dials. |
| **Backend API** | FastAPI + Uvicorn | `fastapi >= 0.112.0`, `uvicorn >= 0.30.0` | High-throughput asynchronous RESTful API for signal ingestion, baseline maintenance, and model evaluation. |
| **Data Validation** | Pydantic v2 | `pydantic >= 2.8.0` | Strict data contracts for raw telemetry packets, user context logs, and alert payloads. |
| **Data Processing** | NumPy, Pandas, SciPy | `numpy >= 1.26.0`, `pandas >= 2.2.0`, `scipy >= 1.14.0` | Signal resampling, windowing, filtering, Butterworth digital bandpass filters, statistical dispersion calculations. |
| **Storage / Database**| SQLite / DuckDB | `sqlite3`, `duckdb >= 1.0.0` | Embedded high-speed time-series and tabular persistence for patient baseline profiles and historical windows. |
| **Machine Learning** | Scikit-Learn | `scikit-learn >= 1.5.0` | Robust statistical models, Isolation Forest, One-Class SVM, Random Forest baselines, ROC-AUC / PR-AUC evaluators. |
| **Deep Learning** | PyTorch | `torch >= 2.4.0` | Temporal LSTM Autoencoder for baseline reconstruction error; Multi-Head Attention Late Fusion Network. |
| **Explainability (XAI)**| SHAP | `shap >= 0.46.0` | Shapley Additive exPlanations for feature attributions and transparent risk scoring. |
| **Testing Harness** | PyTest | `pytest >= 8.3.0` | Automated testing suite for all 6 synthetic scenarios (Scenarios A through F), SQI algorithms, and API endpoints. |

---

## 4. Repository Structure & Directory Organization

The codebase is organized into clean, production-grade micro-modules:

```
d:/projecttt/health/
│
├── books/                                     # Original reference PDFs, DOCX, and university guidelines
│   ├── Personalized_Multimodal_AI_Health_Screening_Expanded_Final_Year_Report.pdf
│   ├── Refined_Project_Report.docx
│   ├── Repo.pdf
│   └── Screenshot_*.jpg
│
├── docs/                                      # Complete Technical Documentation & Academic Guides
│   ├── README.md                              # Documentation Master Index
│   ├── 00_MASTER_EXECUTIVE_SUMMARY_AND_ROADMAP.md # This Roadmap Document
│   ├── 01_CLINICAL_BACKGROUND_AND_PROBLEM_FORMULATION.md
│   ├── 02_SYSTEM_ARCHITECTURE_AND_PIPELINE_SPECIFICATION.md
│   ├── 03_MATHEMATICAL_MODELING_AND_ALGORITHMS.md
│   ├── 04_DATASETS_SYNTHETIC_SIMULATOR_AND_SCHEMAS.md
│   ├── 05_MACHINE_LEARNING_PIPELINE_AND_TRAINING_STRATEGY.md
│   ├── 06_SOFTWARE_ARCHITECTURE_AND_BACKEND_IMPLEMENTATION.md
│   ├── 07_FRONTEND_DASHBOARD_AND_CLINICAL_UX_SPEC.md
│   ├── 08_TESTING_VALIDATION_AND_SCENARIOS_A_THROUGH_F.md
│   └── 09_CAPSTONE_ACADEMIC_REPORT_AND_VIVA_ALIGNMENT.md
│
├── src/                                       # Core Source Code Package
│   ├── __init__.py
│   ├── config.py                              # Central Configuration Settings & YAML Loader
│   │
│   ├── ingestion/                             # Layer 1: Data Ingestion & Formatting
│   │   ├── __init__.py
│   │   ├── schema.py                          # Pydantic Schemas for Multi-Stream Data
│   │   ├── stream_handler.py                  # Live & Batch Stream Ingestion Handler
│   │   └── data_loader.py                     # Historical File/CSV/Parquet Loader
│   │
│   ├── quality/                               # Layer 2: Signal Quality Index (SQI)
│   │   ├── __init__.py
│   │   ├── ppg_sqi.py                         # Kurtosis, Skewness, Perfusion Index Filters
│   │   ├── imu_sqi.py                         # Accelerometer Clipping & Stability Analyzer
│   │   └── quality_fusion.py                  # Composite Quality Vector Evaluator
│   │
│   ├── baseline/                              # Layer 3: Adaptive Personal Baseline Engine
│   │   ├── __init__.py
│   │   ├── context_classifier.py              # Context Bins: Sleep, Rest, Stand, Active
│   │   ├── robust_stats.py                    # Moving Median, MAD, and Robust Z-Scores
│   │   ├── baseline_store.py                  # Baseline State Persistence (SQLite/DuckDB)
│   │   └── drift_manager.py                   # EWMA Updates & Acute Deterioration Freeze Logic
│   │
│   ├── models/                                # Layer 4 & 5: Feature Encoders, Fusion & Risk Heads
│   │   ├── __init__.py
│   │   ├── feature_extractor.py               # Time-Domain, Frequency-Domain, Context Features
│   │   ├── encoders.py                        # Physiological, Behavioral, Context Encoders
│   │   ├── attention_fusion.py                # PyTorch Cross-Modal Attention Layer
│   │   ├── classical_benchmarks.py            # Fixed Threshold, Logistic, Random Forest, Isolation Forest
│   │   ├── deep_models.py                     # PyTorch LSTM Autoencoder & Risk Heads
│   │   └── risk_heads.py                      # Condition Heads: HF, POTS, Dehydration
│   │
│   ├── decision/                              # Layer 6: Alert Decision & Explainability
│   │   ├── __init__.py
│   │   ├── alert_gates.py                     # 4-Gate Evaluator (Risk, Conf, SQI, Persistence)
│   │   ├── alert_manager.py                   # Level 0, 1, 2 Alert State Machine & Cooldowns
│   │   ├── explainer.py                       # SHAP Feature Attribution Calculator
│   │   └── natural_language.py                # Plain-Language Clinical Summary Formatter
│   │
│   ├── simulator/                             # Synthetic Cohort & Physiological Simulator
│   │   ├── __init__.py
│   │   ├── synthetic_generator.py             # Realistic Longitudinal Wearable Data Generator
│   │   └── scenario_builder.py                # Scenario Generators: Scenarios A to F
│   │
│   └── database/                              # Persistence & Schema Management
│       ├── __init__.py
│       ├── db_manager.py                      # SQLite/DuckDB Connection Handler
│       └── models.py                          # SQLAlchemy / SQL Table Definitions
│
├── api/                                       # FastAPI Service Layer
│   ├── __init__.py
│   ├── main.py                                # Application Server Entry Point
│   ├── routes_ingest.py                       # Telemetry Streaming Endpoints
│   ├── routes_baseline.py                     # Baseline Profile & Drift Inspection
│   ├── routes_screen.py                       # Multi-Risk Screening & Alert Status
│   └── routes_scenarios.py                    # Scenario Generation & Testing Endpoints
│
├── dashboard/                                 # Streamlit Presentation Dashboard
│   ├── app.py                                 # Main Streamlit Application
│   ├── components/                            # Modular UI Widgets
│   │   ├── telemetry_view.py                  # Live Multi-Sensor Telemetry Charts
│   │   ├── baseline_inspector.py              # Context-Aware Baseline Envelopes
│   │   ├── risk_gauges.py                     # Dynamic Condition-Specific Gauges
│   │   ├── gate_checker.py                    # Real-time 4-Gate Decision Flow
│   │   └── explanation_view.py                # SHAP Attributions & Clinical Notes
│   └── pages/                                 # Multi-page App Sections
│       ├── 1_Live_Monitoring.py
│       ├── 2_Scenario_Simulator.py
│       └── 3_Model_Benchmarks.py
│
├── tests/                                     # Unit, Integration & Scenario Test Suite
│   ├── test_sqi.py
│   ├── test_baseline.py
│   ├── test_risk_heads.py
│   ├── test_alert_gates.py
│   ├── test_scenarios_a_to_f.py
│   └── test_api.py
│
├── config.yaml                                # Master YAML Configuration File
├── requirements.txt                           # Python Dependencies Specification
└── run_dashboard.py                           # Quick Launcher Script
```

---

## 5. Development Roadmap & Milestones

The project development follows a 6-phase engineering lifecycle mapped to academic project deliverables:

```mermaid
gantt
    title Project Engineering & Academic Timeline
    dateFormat  YYYY-MM-DD
    section Phase 1: Foundations
    Clinical Research & Architecture Docs    :done, 2026-10-01, 2026-10-15
    Database Schemas & Data Contracts         :active, 2026-10-16, 2026-10-25
    section Phase 2: Ingestion & Quality
    Multi-sensor Ingestion Pipeline          :2026-10-26, 2026-11-08
    Signal Quality Index (SQI) Algorithms     :2026-11-09, 2026-11-20
    section Phase 3: Baseline & Models
    Context Bins & Adaptive Personal Baseline:2026-11-21, 2026-12-05
    Interim Project Report-I (7th Sem MTE)   :crit, 2026-12-06, 2026-12-10
    Synthetic Longitudinal Simulator (A-F)   :2026-12-11, 2026-12-25
    Stage A/B/C ML Development                :2026-12-26, 2027-01-15
    section Phase 4: Fusion & Gating
    Stage D PyTorch Attention Fusion & Heads :2027-01-16, 2027-02-05
    Conservative 4-Gate Decision Engine      :2027-02-06, 2027-02-20
    Interim Project Report-II (7th Sem ETE)  :crit, 2027-02-21, 2027-02-28
    section Phase 5: XAI & Dashboard
    SHAP Feature Attribution & NLG Engine    :2027-03-01, 2027-03-20
    Streamlit Interactive Clinical Dashboard :2027-03-21, 2027-04-10
    Interim Project Report-III (8th Sem MTE) :crit, 2027-04-11, 2027-04-18
    section Phase 6: Finalization & Viva
    Benchmarking vs LINK-HF / Baselines      :2027-04-19, 2027-05-05
    Final Capstone Report & Defense (FPR)    :crit, 2027-05-06, 2027-05-20
```

---

## 6. Master Configuration Specification (`config.yaml`)

Below is the design contract for the global configuration file managing all hyperparameters:

```yaml
system:
  project_name: "Personalized Multimodal AI Health Screening"
  version: "1.0.0"
  random_seed: 42
  environment: "development"
  storage_backend: "sqlite" # sqlite | duckdb
  db_path: "data/health_telemetry.db"

sensing:
  sampling_rate_hz:
    ppg_raw: 25.0
    imu_raw: 50.0
    derived_hr: 1.0
  window_size_seconds: 60
  aggregation_step_seconds: 30

signal_quality:
  min_sqi_threshold: 0.60
  # Unified bounds (see docs/14_DOCS_ERROR_AUDIT_AND_FIXES.md E1): accept vs ideal
  kurtosis_bounds: [1.5, 5.0] # accept; ideal clean PPG 2.0-4.5
  skewness_bounds: [-0.5, 1.2] # accept; ideal clean 0.0-1.2
  perfusion_min_percent: 0.2 # PI <0.2% = inadequate optical absorption
  motion_acceleration_clip_g: 2.5
  max_missing_ratio_in_window: 0.20

personal_baseline:
  warmup_days_required: 5
  robust_statistic: "median_mad" # median_mad | mean_std
  mad_scale_factor: 1.4826 # Gaussian consistency factor
  epsilon_variance: 0.001 # Prevents division by zero
  learning_rate_alpha: 0.02 # Slow adaptation EWMA weight
  freeze_rules:
    freeze_on_fever_temp_c: 37.8
    freeze_on_severe_risk: 0.70
    freeze_on_low_sqi: 0.50

context_bins:
  bins:
    - id: 0
      name: "Sleep"
      met_range: [0.8, 1.0]
      hours: [23, 7]
    - id: 1
      name: "Resting_Supine"
      met_range: [1.0, 1.2]
      posture: "supine"
    - id: 2
      name: "Sedentary_Sitting"
      met_range: [1.2, 1.5]
      posture: "sitting"
    - id: 3
      name: "Active_Standing"
      met_range: [1.5, 2.5]
      posture: "standing"
    - id: 4
      name: "Physical_Exertion"
      met_range: [2.5, 12.0]
      posture: "any"

risk_heads:
  heart_failure:
    lead_time_days: 7
    features: ["resting_hr_z", "activity_decline_z", "sleep_fragmentation_z", "hrv_rmssd_z"]
    threshold_risk: 0.65
  pots:
    active_stand_min_duration_s: 180
    stand_hr_delta_threshold_bpm: 30
    features: ["orthostatic_hr_delta", "posture_transition_duration", "dizziness_log"]
    threshold_risk: 0.70
  dehydration:
    features: ["fluid_deficit_ratio", "ambient_temp_c", "resting_hr_elevation", "eda_tonic_change"]
    threshold_risk: 0.60

alert_decision_gates:
  high_risk_threshold: 0.65
  confidence_threshold: 0.75
  adequate_sqi_threshold: 0.60
  persistence_windows:
    heart_failure_windows: 1440 # minutes = 24 hours of sustained elevation
    pots_windows: 3 # episodes = 3 repeated standing episodes
    dehydration_windows: 120 # minutes = 2 hours of sustained elevation
  cooldown_hours: 6
```

> **Safety copy (applies to all outputs):** Use `elevated risk`, `persistent change from baseline`, `POTS-compatible orthostatic pattern`. Never `detected heart failure` / `diagnosed POTS`. Screening decision-support only; emergency symptoms → urgent care regardless of score. See `docs/14_DOCS_ERROR_AUDIT_AND_FIXES.md`.
