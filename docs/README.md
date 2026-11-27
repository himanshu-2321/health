# Personalized Multimodal AI for Continuous Early Health-Risk Screening
## Comprehensive Engineering, Research, and Implementation Documentation

> **Research Focus:** Continuous Wearable Sensing, Adaptive Personalized Baselines, Multimodal Machine Learning  
> **Primary Targets:** Heart Failure Deterioration, POTS-Compatible Orthostatic Patterns, Dehydration Risk  
> **System Role:** Continuous Early-Warning & Clinical Decision-Support Prototype (Software Pipeline)  
> **Academic Affiliation:** School of Computer Science and Engineering, Galgotias University (Capstone Project Guidelines & Annexure-C Compliant)  
> **Project Horizon:** 7th Semester (MTE/ETE) to 8th Semester (MTE/ETE Final Capstone Defense)

---

## 1. Executive Summary & Vision

Modern healthcare remains predominantly episodic: clinical encounters occur at sporadic intervals, attempting to reconstruct weeks of fluctuating health from a brief consultation and a handful of instantaneous snapshots. Wearable technology provides continuous physiological telemetry (heart rate, heart rate variability, peripheral oxygen saturation, accelerometry, skin temperature, and electrodermal activity). However, **more data does not inherently yield better decisions**.

Traditional wearable alert systems rely on fixed, population-wide thresholds (e.g., standard tachycardia thresholds like HR > 100 bpm). Such universal boundaries cause catastrophic failures in real-world health monitoring:
1. **Rampant False Alarms (Alert Fatigue):** Benign physical exertion, temporary thermal stress, emotional arousal, or post-prandial states trigger false alarms.
2. **Missed Decompensation:** Clinically dangerous physiological deterioration (such as an insidious resting heart rate rise from 58 bpm to 78 bpm in a patient with chronic heart failure) is completely missed because it remains within "normal" population boundaries (60–100 bpm).
3. **Diagnostic Confounding:** Overlapping physiological presentations—specifically tachycardia, fatigue, orthostatic dizziness, and reduced exercise tolerance—frequently confound clinicians and simple AI models across three common yet distinct conditions:
   - **Heart Failure (HF) Decompensation:** Progressive systemic congestion and pump failure requiring timely outpatient diuretic titration to prevent hospitalization.
   - **Postural Orthostatic Tachycardia Syndrome (POTS):** Non-fatal yet severely debilitating autonomic dysregulation with sustained orthostatic heart rate spikes ($\ge 30\text{ bpm}$) upon standing without orthostatic hypotension.
   - **Dehydration:** Intravascular volume depletion driving compensatory tachycardia, reduced HRV, and elevated skin temperature proxies.

### The Breakthrough Principle: The Adaptive Personal Baseline
This project introduces a **Personalized Multimodal AI Architecture** governed by an adaptive individual baseline. Rather than evaluating whether a biometric reading is unusual relative to a global population, the framework asks:
$$\text{"How unusual is this physiological reading for this specific individual under this exact behavioral and environmental context?"}$$

```mermaid
flowchart TD
    subgraph L1 ["Layer 1: Multimodal Sensing & Ingestion"]
        S1["PPG (HR, HRV, SpO2)"]
        S2["3-Axis IMU (Motion, Posture)"]
        S3["Temperature & EDA"]
        S4["Sleep, Symptoms & Intake Logs"]
    end

    subgraph L2 ["Layer 2: Signal Quality Index (SQI) Engine"]
        Q1["PPG Morphology & Kurtosis Check"]
        Q2["Motion Artifact & Clipping Filter"]
        Q3["Quality Vector [0.0 - 1.0] Generation"]
    end

    subgraph L3 ["Layer 3: Adaptive Personal Baseline Engine"]
        B1["Contextual Partitioning (Sleep, Rest, Stand, Active)"]
        B2["Robust Statistical Estimator (Median, MAD)"]
        B3["Drift Adaptation with Acute Deterioration Freeze"]
    end

    subgraph L4 ["Layer 4: Multimodal Feature Encoders & Fusion"]
        E1["Physiological Encoder"]
        E2["Behavioral/Posture Encoder"]
        E3["Environmental/Context Encoder"]
        F1["Late Cross-Modal Attention Fusion"]
    end

    subgraph L5 ["Layer 5: Tri-Head Condition Risk Estimators"]
        H1["Heart Failure Decompensation Head"]
        H2["POTS Orthostatic Pattern Head"]
        H3["Dehydration Risk Head"]
    end

    subgraph L6 ["Layer 6: Conservative Alert Decision & XAI"]
        G1{"4-Gate Safety Rule\nRisk &ge; &theta;_r\nConfidence &ge; &theta;_c\nSQI &ge; &theta;_q\nPersistence &ge; &tau;_p"}
        A0["Level 0: Normal / Routine Tracking"]
        A1["Level 1: Monitor / Trend Held for Review"]
        A2["Level 2: Attention / Clinical Verification Required"]
        XAI["SHAP Attributions & Plain-Language Clinical Summary"]
    end

    L1 --> L2
    L2 --> L3
    L3 --> L4
    L4 --> L5
    L5 --> L6
    G1 -- "Fails Gate" --> A0
    G1 -- "Moderate/Sub-threshold" --> A1
    G1 -- "All Gates Satisfied" --> A2
    A1 --> XAI
    A2 --> XAI
```

---

## 2. Documentation Suite Navigation

This comprehensive repository documentation has been split into dedicated, exhaustive technical manuals located within the `docs/` folder:

| File Name | Document Title | Primary Scope & Contents |
| :--- | :--- | :--- |
| **[`00_MASTER_EXECUTIVE_SUMMARY_AND_ROADMAP.md`](file:///d:/projecttt/health/docs/00_MASTER_EXECUTIVE_SUMMARY_AND_ROADMAP.md)** | Master Executive Summary & Project Roadmap | High-level architectural overview, tech stack matrix, sprint timelines, and master configuration guide. |
| **[`01_CLINICAL_BACKGROUND_AND_PROBLEM_FORMULATION.md`](file:///d:/projecttt/health/docs/01_CLINICAL_BACKGROUND_AND_PROBLEM_FORMULATION.md)** | Clinical Background & Mathematical Problem Formulation | Deep clinical pathology (HF, POTS, Dehydration), confounding factors, formal mathematical problem formulation. |
| **[`02_SYSTEM_ARCHITECTURE_AND_PIPELINE_SPECIFICATION.md`](file:///d:/projecttt/health/docs/02_SYSTEM_ARCHITECTURE_AND_PIPELINE_SPECIFICATION.md)** | 6-Layer Architecture & Pipeline Technical Specification | Deep-dive into each pipeline layer: Ingestion, SQI, Personal Baseline, Multimodal Encoders, Risk Heads, and Gating Logic. |
| **[`03_MATHEMATICAL_MODELING_AND_ALGORITHMS.md`](file:///d:/projecttt/health/docs/03_MATHEMATICAL_MODELING_AND_ALGORITHMS.md)** | Mathematical Modeling, Equations & Algorithmic Pseudocode | Exact mathematical formulations ($z(t)$, MAD, context binning, EWMA adaptation, 10-min active stand test, attention formulas). |
| **[`04_DATASETS_SYNTHETIC_SIMULATOR_AND_SCHEMAS.md`](file:///d:/projecttt/health/docs/04_DATASETS_SYNTHETIC_SIMULATOR_AND_SCHEMAS.md)** | Datasets, Synthetic Cohort Generator & Database Schemas | Public dataset analysis (WESAD, DaLiA, MIMIC), multi-patient synthetic longitudinal data generator, SQLite/DuckDB DDL schemas. |
| **[`05_MACHINE_LEARNING_PIPELINE_AND_TRAINING_STRATEGY.md`](file:///d:/projecttt/health/docs/05_MACHINE_LEARNING_PIPELINE_AND_TRAINING_STRATEGY.md)** | Machine Learning Strategy & Model Progression | 4-Stage Progressive ML (Fixed Rules $\to$ Population ML $\to$ Personal Isolation Forest $\to$ Deep Temporal Attention), Subject-Level Holdout. |
| **[`06_SOFTWARE_ARCHITECTURE_AND_BACKEND_IMPLEMENTATION.md`](file:///d:/projecttt/health/docs/06_SOFTWARE_ARCHITECTURE_AND_BACKEND_IMPLEMENTATION.md)** | Software Engineering & Backend API Architecture | Production codebase directory tree, FastAPI REST API schemas, Pydantic data contracts, service class architecture. |
| **[`07_FRONTEND_DASHBOARD_AND_CLINICAL_UX_SPEC.md`](file:///d:/projecttt/health/docs/07_FRONTEND_DASHBOARD_AND_CLINICAL_UX_SPEC.md)** | Streamlit Interactive Dashboard & Clinical UX | Detailed layout wireframes, real-time Plotly charts, baseline envelope inspector, alert gate breakdown, and SHAP visualizer. |
| **[`08_TESTING_VALIDATION_AND_SCENARIOS_A_THROUGH_F.md`](file:///d:/projecttt/health/docs/08_TESTING_VALIDATION_AND_SCENARIOS_A_THROUGH_F.md)** | Comprehensive Testing Suite & Scenarios A–F | Complete validation harness for Scenarios A–F (Stable, POTS Stand, Exercise, Dehydration Heat, HF Decompensation, Sensor Noise). |
| **[`09_CAPSTONE_ACADEMIC_REPORT_AND_VIVA_ALIGNMENT.md`](file:///d:/projecttt/health/docs/09_CAPSTONE_ACADEMIC_REPORT_AND_VIVA_ALIGNMENT.md)** | Academic Project Report Alignment & Viva Guide | Capstone compliance (Annexure-C, MTE/ETE milestones), 30+ IEEE references, viva defense Q&A guide. |
| **[`10_EIGHT_PHASE_UPGRADE_ROADMAP_WITH_IEEE_BACKING.md`](file:///d:/projecttt/health/docs/10_EIGHT_PHASE_UPGRADE_ROADMAP_WITH_IEEE_BACKING.md)** | 8-Phase Upgrade Roadmap with IEEE Literature Backing | Structured 8-phase incremental development roadmap where each phase delivers an upgrade backed by verified IEEE papers. |

---

## 3. Technology Stack Summary

```
+---------------------------------------------------------------------------------------+
|                                    PRESENTATION LAYER                                 |
|  Streamlit (Interactive Medical Dashboard)  *  Plotly (High-Frequency Time Series)     |
+---------------------------------------------------------------------------------------+
|                                    APPLICATION BACKEND                                |
|  FastAPI (RESTful Microservices)  *  Pydantic v2 (Validation)  *  Uvicorn (ASGI)      |
+---------------------------------------------------------------------------------------+
|                                DATA & ANALYTICS PIPELINE                              |
|  Pandas / NumPy / SciPy (Vectorized Signal Processing)  *  SQLite / DuckDB (Storage)  |
+---------------------------------------------------------------------------------------+
|                             MACHINE LEARNING & EXPLAINABILITY                         |
|  Scikit-Learn (Robust Z-scores, Isolation Forest)  *  PyTorch (LSTM/Attention)        |
|  SHAP (Shapley Additive exPlanations)  *  Natural Language NLG Explanation Engine   |
+---------------------------------------------------------------------------------------+
```

---

## 4. Academic Compliance Notice
This project and documentation suite are strictly aligned with the **Galgotias University School of Computer Science & Engineering Capstone Project Guidelines (Annexure-C)**. All chapters, milestones, report formatting standards (16pt/14pt/12pt typography, equation numbering, IEEE references), and academic rubrics are systematically integrated.
