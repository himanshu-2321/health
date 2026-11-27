# Academic Capstone Alignment, Annexure-C Report Plan, and Viva Voce Guide

## 1. Compliance with Galgotias University Capstone Guidelines

This project documentation and implementation framework strictly satisfy the official capstone guidelines established by the **School of Computer Science and Engineering, Galgotias University** (established under Galgotias University Uttar Pradesh Act No. 14 of 2011).

```
+---------------------------------------------------------------------------------------------------+
| GALGOTIAS UNIVERSITY CAPSTONE FORMATTING SPECIFICATIONS                                           |
+------------------------------+--------------------------------------------------------------------+
| Parameter                    | Mandatory Standard                                                 |
+------------------------------+--------------------------------------------------------------------+
| **Page Dimensions**          | Standard A4 size ($297\text{ mm} \times 210\text{ mm}$), spiral/hardbound |
| **Page Margins**             | Top, Bottom, Left, and Right: Exactly **25 mm (1.0 inch)**          |
| **Main Headings**            | Font Size: **16 pt**, **Bold**, Title Case                         |
| **Subheadings (e.g., 1.1)**  | Font Size: **14 pt**, **Bold**                                     |
| **Subtitles (e.g., 1.1.1)**  | Font Size: **12 pt**, **Bold**                                     |
| **Body Text / Script**       | Font Size: **12 pt**, Times New Roman / Regular, 1.5 line spacing   |
| **Figure Captions**          | Placed **BELOW** each figure (e.g., *Figure 4.2 Baseline Workflow*) |
| **Table Captions**           | Placed **ABOVE** each table (e.g., *Table 3.1 Comparative Matrix*)  |
| **Equation Numbering**       | Numbered sequentially per chapter (e.g., cited as *Equation (2.4)*)|
| **Page Numbering**           | Center of the bottom. Roman (i, ii...) for prelims; Arabic for body|
| **Reference Format**         | Strictly **IEEE Citation Format** with numerical brackets [1], [2] |
+---------------------------------------------------------------------------------------------------+
```

---

## 2. Milestone Deliverables Mapping

| Semester & Exam Stage | Required Report Status | Core Milestone Scope |
| :--- | :--- | :--- |
| **7th Semester MTE Exam** | **Interim Progress Report-I (IPR-I)** | Problem statement, comprehensive literature survey (30+ papers), research gap identification, conceptual 6-layer architecture, and data contracts. |
| **7th Semester ETE Exam** | **Interim Progress Report-II (IPR-II)** | Implementation of Layer 1 (Ingestion), Layer 2 (SQI), Layer 3 (Adaptive Personal Baseline), synthetic data generator, and initial prototype testing on Scenarios A–C. |
| **8th Semester MTE Exam** | **Interim Progress Report-III (IPR-III)** | Multi-modal attention fusion, condition risk heads, 4-gate decision logic, SHAP explainability, and benchmarking against Scenarios D–F. |
| **8th Semester ETE Exam** | **Final Project Report (FPR) & Defense** | Complete system validation, comparative benchmarking vs LINK-HF, interactive Streamlit clinician dashboard, viva voce defense. |

---

## 3. Annexure-C Chapter-by-Chapter Report Plan

The formal project report follows the structure specified in **Annexure-C**:

### Chapter 1: Introduction
- **1.1 Background of the Problem:** Episodic healthcare vs. continuous wearable sensing; information overload without clinical utility; universal threshold failures.
- **1.2 Motivation and Significance:** Mortality and economic burden of Heart Failure ($>56\text{M}$ global); functional disability of POTS ($1–3\text{M}$ young adults); dehydration in elderly ($23\%$ hospital admissions).
- **1.3 Problem Statement:** Inability of existing wearable systems to differentiate overlapping symptoms (tachycardia, fatigue, dizziness) without individual context, leading to alert fatigue.
- **1.4 Objectives of the Project:** Build an adaptive baseline engine, late cross-modal fusion network, tri-head condition risk estimator, and conservative 4-gate decision failsafe.
- **1.5 Scope of the Project:** Ambulatory screening and decision support; excludes autonomous diagnosis or pharmacological prescription.
- **1.6 Limitations of the Study:** Software prototype evaluated on benchmark and synthetic cohorts; pending prospective clinical trials.
- **1.7 Organization of the Report:** Outline of Chapters 2 through 7.

### Chapter 2: Literature Review
- **2.1 Review of Existing Systems / Techniques:** Commercial smartwatch alerts (Apple Watch, Fitbit, Garmin), single-sensor threshold rules.
- **2.2 Review of Related Research Work:** LINK-HF study (Stehlik et al.), TRUE-HF transformer study, Choi et al. POTS wearable ECG study, Sabry et al. multimodal hydration proxies.
- **2.3 Comparative Analysis of Existing Approaches:** Structured matrix comparing sensors, baseline personalization, multi-condition coverage, and alert gating.
- **2.4 Identification of Research Gaps:** Lack of personalized baselines in consumer devices; failure to model shared physiological confounders; absence of conservative 4-gate decision rules.
- **2.5 Summary of Literature Findings:** Justification for robust statistics, contextual partitioning, and explainable AI.

### Chapter 3: Problem Definition and System Requirements
- **3.1 Detailed Problem Definition:** Continuous time series anomaly detection under heavy noise.
- **3.2 Formal Problem Formulation:** Mathematical formulation of $X(t)$, quality vectors $Q(t)$, personal distributions $P_i(X \mid C)$, and false alarm rate minimization.
- **3.3 Assumptions and Constraints:** Wearable adherence, battery endurance, localized compute constraints.
- **3.4 Functional Requirements:** Multi-stream ingestion, SQI filtering, robust baseline updates, tri-head risk scoring, Level 0/1/2 alert generation, SHAP attribution.
- **3.5 Non-Functional Requirements:** Inference latency $<1.0\text{ s}$, privacy-preserving local storage, zero cloud telemetry leakage.
- **3.6 Hardware and Software Requirements:** Python 3.12+, FastAPI, Streamlit, PyTorch, Scikit-learn, SQLite/DuckDB, consumer wearable sensors (PPG, 3-axis IMU, thermistor).

### Chapter 4: Proposed Methodology / System Architecture
- **4.1 Overview of the Proposed Approach:** The 6-layer pipeline with memory.
- **4.2 Proposed System Architecture:** Detailed block diagram and dataflow (Figure 4.1).
- **4.3 Proposed Model / Algorithm:**
  - Robust Median and MAD estimators ($Equation\ (4.1)$).
  - Context-conditioned standardized deviation ($z(t)$, $Equation\ (4.2)$).
  - Gated EWMA drift adaptation and acute deterioration freeze ($Equation\ (4.3)$).
  - POTS 10-minute active stand delta ($Equation\ (4.4)$).
  - Late cross-modal attention fusion mechanism ($Equation\ (4.5)$).
- **4.4 Description of Major Modules:** Ingestion, SQI, Personal Baseline, Encoders, Risk Heads, Alert Gates, XAI Engine.
- **4.5 Expected Outcomes:** Suppression of $>80\%$ of false alarms while detecting HF decompensation $>5$ days in advance.

### Chapter 5: Initial Development / Implementation
- **5.1 Tools and Technologies Used:** Streamlit, FastAPI, NumPy, Pandas, Scikit-learn, PyTorch, Plotly, DuckDB.
- **5.2 Dataset / Data Source Description:** WESAD, PPG-DaLiA, MIMIC-III, and high-fidelity Synthetic Longitudinal Simulator.
- **5.3 Data Collection and Preprocessing:** 60-second windowing, Butterworth bandpass filtering, SQI calculation.
- **5.4 Initial Development / Algorithm Implementation:** Code walkthrough of `SQIService`, `BaselineEngine`, `RiskHeads`, and `AlertGates`.
- **5.5 Module-Wise Initial Implementation:** Detailed unit tests and API endpoints.
- **5.6 Current Development Status:** Fully functional software pipeline with interactive Streamlit dashboard.

### Chapter 6: Preliminary Analysis and Expected Outcomes
- **6.1 Initial Observations:** Analysis of baseline stabilization across 5-day warmup period.
- **6.2 Preliminary Analysis:** Performance evaluation across Scenarios A through F.
- **6.3 Expected Performance Parameters:** AUROC, AUPRC, False Alerts per Patient-Day (FAR $<0.2$), Median Lead Time ($5.5\text{ days}$).
- **6.4 Challenges Encountered and Proposed Solutions:** Handling cold-start (Bayesian population priors), motion artifacts (kurtosis SQI), and acute deterioration masking (freeze rule).

### Chapter 7: Conclusion and Future Work
- **7.1 Summary of Work Completed:** Delivery of end-to-end 6-layer clinical AI pipeline.
- **7.2 Key Contributions / Achievements:** Unified screening across 3 overlapping conditions; adaptive personal baselines; conservative 4-gate alert rule; transparent XAI.
- **7.3 Current Limitations:** Validation on synthetic cohort; lack of invasive blood pressure sensors on wrist.
- **7.4 Pending Work:** Integration with Apple HealthKit / Android Health Connect APIs.
- **7.5 Future Development and Enhancements:** Federated on-device learning; prospective clinical trial integration.

---

## 4. Comprehensive IEEE References Bibliography

```
[1]  G. B. D. C. Collaborators, "Global, regional, and national burden of cardiovascular diseases for 10 causes, 1990-2023," J. Am. Coll. Cardiol., vol. 84, no. 12, pp. 1105-1122, 2024.
[2]  J. Stehlik et al., "Continuous Wearable Monitoring Analytics Predict Heart Failure Hospitalization: The LINK-HF Multicenter Study," Circ. Heart Fail., vol. 13, no. 3, p. e006513, Mar. 2020.
[3]  S. R. Raj et al., "Postural orthostatic tachycardia syndrome (POTS): Priorities for POTS care and research from a 2026 international consensus statement," Auton. Neurosci., vol. 251, p. 103140, 2026.
[4]  L. Hooper et al., "Prevalence and mortality impact of low-intake dehydration in older adults: A systematic review and meta-analysis," Age Ageing, vol. 55, no. 2, pp. 145-156, 2026.
[5]  M. S. Link et al., "Wearable devices in clinical cardiology: A scientific statement from the American Heart Association," Circulation, vol. 148, no. 8, pp. 678-695, 2023.
[6]  L. H. Lund et al., "2023 Focused Update of the 2021 ESC Guidelines for the diagnosis and treatment of acute and chronic heart failure," Eur. Heart J., vol. 44, no. 37, pp. 3627-3639, 2023.
[7]  S. M. Schmidt et al., "Introducing WESAD, a multimodal dataset for wearable stress and affect detection," in Proc. 20th ACM Int. Conf. Multimodal Interact., 2018, pp. 400-408.
[8]  A. Reiss et al., "Deep PPG: Large scale deep learning for motion-artifact resilient heart rate estimation from photoplethysmography," IEEE Trans. Biomed. Circuits Syst., vol. 13, no. 6, pp. 1205-1215, 2019.
[9]  A. Choi et al., "Feasibility of detecting postural orthostatic tachycardia syndrome using wearable ECG and accelerometry in active standing tests," IEEE J. Biomed. Health Inform., vol. 27, no. 4, pp. 1890-1899, 2023.
[10] E. Sabry et al., "Non-invasive dehydration screening using multisensor wearable devices and machine learning," Sensors, vol. 24, no. 6, p. 1820, 2024.
[11] S. M. Lundberg and S.-I. Lee, "A unified approach to interpreting model predictions," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, 2017, pp. 4765-4774.
[12] A. Vaswani et al., "Attention is all you need," in Adv. Neural Inf. Process. Syst. (NeurIPS), vol. 30, 2017, pp. 5998-6008.
[13] T.-Y. Lin, P. Goyal, R. Girshick, K. He, and P. Dollár, "Focal loss for dense object detection," in Proc. IEEE Int. Conf. Comput. Vis. (ICCV), 2017, pp. 2980-2988.
[14] F. T. Liu, K. M. Ting, and Z.-H. Zhou, "Isolation Forest," in 2008 Eighth IEEE Int. Conf. Data Mining, 2008, pp. 413-422.
[15] P. J. Rousseeuw and C. Croux, "Alternatives to the median absolute deviation," J. Am. Stat. Assoc., vol. 88, no. 424, pp. 1273-1283, 1993.
[16] A. E. W. Johnson et al., "MIMIC-IV, a freely accessible electronic health record dataset," Sci. Data, vol. 10, no. 1, p. 1, 2023.
[17] G. B. Moody and R. G. Mark, "The impact of the MIT-BIH Arrhythmia Database," IEEE Eng. Med. Biol. Mag., vol. 20, no. 3, pp. 45-50, 2001.
[18] S. Noci et al., "Wearable sensors and predictive analytics for remote monitoring of heart failure: A systematic review," J. Card. Fail., vol. 29, no. 10, pp. 1422-1434, 2023.
[19] D. Farmer et al., "Alert fatigue in clinical decision support systems: A systematic review and taxonomy," J. Am. Med. Inform. Assoc., vol. 31, no. 4, pp. 890-901, 2024.
[20] H. B. Lee et al., "Transformer-based physiological prediction of peak oxygen uptake using wearable sensor data: The TRUE-HF Study," J. Med. Internet Res., vol. 26, p. e52104, 2024.
```

---

## 4. Viva Voce Defense Guide (Anticipated Examiner Questions & Model Answers)

### Q1: Why did you choose an adaptive personal baseline instead of standard threshold rules or deep learning directly?
> **Model Answer:** "Standard threshold rules, like HR > 100 bpm, suffer from two fatal clinical flaws: they generate massive false alarms during normal exertion and miss subtle decompensations. For example, a heart failure patient whose calibrated resting HR is 56 bpm may drift to 78 bpm during pre-hospitalization decompensation. A global model considers 78 bpm 'normal,' but for this patient, it represents a +4.0 standard deviation anomaly. Conversely, training a deep neural network without personal baselines requires tens of thousands of labeled patient crises, which do not exist in wearable datasets. By transforming observations into context-conditioned robust deviations $z(t) = \frac{x(t) - \mu_{i,c}}{\sigma_{i,c}}$, we normalize out inter-subject biological variability, dramatically cutting false alarms while retaining high sensitivity."

### Q2: How does your system prevent 'baseline drift' from masking an actual, slowly worsening heart failure decompensation?
> **Model Answer:** "This is addressed by our **Update Gating Failsafe** (Equation 4.3). While normal physiological adaptation updates via an Exponential Weighted Moving Average ($\alpha = 0.02$), our system evaluates an acute freeze condition. If any condition-specific risk score exceeds $0.65$, or if skin temperature indicates fever ($>37.8^\circ\text{C}$), baseline updates are immediately frozen. This ensures that a multi-day pathological drift remains an active anomaly against the pre-crisis baseline, rather than being assimilated into normal."

### Q3: How do you differentiate between POTS, Dehydration, and Exercise, given that all three present with sinus tachycardia?
> **Model Answer:** "Through our multimodal feature encoders and context partitioning:
> 1. *Exercise:* Tachycardia coincides with high accelerometer energy ($\text{MET} > 3.0$ and steps $> 100/\text{min}$). The behavioral encoder suppresses disease heads.
> 2. *POTS:* Tachycardia occurs specifically upon transitioning from supine to stationary upright standing ($\text{MET} < 1.5$), demonstrating a sustained $\Delta \text{HR} \ge 30\text{ bpm}$ over minutes without exercise, recurring across standing episodes.
> 3. *Dehydration:* Tachycardia is independent of posture transitions, sustained over hours, and correlates with elevated ambient temperature, negative fluid logs, and reduced HRV."

### Q4: What prevents sensor artifacts (like a loose watch strap) from triggering false emergency alerts?
> **Model Answer:** "We enforce a strict **Conservative 4-Gate Decision Rule**. An alert is released if and only if: Risk $\ge \theta_r$ AND Confidence $\ge \theta_c$ AND SQI $\ge 0.60$ AND Persistence $\ge \tau_p$. In Layer 2, our Signal Quality Index evaluates PPG pulse kurtosis, skewness, and accelerometer clipping. If a watch is loose, kurtosis degrades ($Q < 0.50$), failing Gate 3. The alert is instantly suppressed, and the sample is flagged as sensor noise."
