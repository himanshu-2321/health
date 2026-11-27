# Research GUI Workstation & Wearable Device Connectivity Specification

## 1. Research GUI Philosophy: An Interactive Clinical AI Workstation

This project is explicitly engineered as a **Research GUI Workstation** for multimodal wearable AI investigations. It is not an opaque consumer gadget; it is an interactive clinical research laboratory where a researcher, physician, or academic examiner can:
1. **Connect Directly to Wearable Devices:** Stream live physiological signals from consumer or research wearables via Bluetooth Low Energy (BLE), companion app APIs, or high-fidelity simulated hardware streams.
2. **Input Essential Contextual & Symptom Data:** Dynamically record the non-wearable data required for accurate disease detection—specifically fluid intake logs, ambient thermal exposure, sleep diary metrics, medication changes, and self-reported orthostatic dizziness.
3. **Execute Controlled Clinical Tests:** Run structured tests in real-time, such as the **10-Minute Active Stand Test** for POTS screening.
4. **Inspect the 6-Layer Decision Logic:** Observe how raw PPG and accelerometer signals are converted into Signal Quality Vectors, robust personal deviations ($z$-scores), cross-modal attention weights, and conservative 4-gate safety alerts.
5. **Conduct Live Model Ablation Studies:** Compare performance side-by-side between Fixed Thresholds (Stage A), Population ML (Stage B), Personal Baseline Anomaly Detection (Stage C), and Deep Multimodal Attention (Stage D).

```
+---------------------------------------------------------------------------------------------------------+
| [GUI] PERSONALIZED MULTIMODAL AI RESEARCH WORKSTATION                                v1.0 [RESEARCH MODE]|
+---------------------------------------------------------------------------------------------------------+
| [CONN STATUS]  BLE Watch: CONNECTED (Polar H10/Apple)  |  Battery: 92%  |  Quality Index: 0.94 (EXCELLENT)|
+---------------------------------------------------------------------------------------------------------+
| TAB 1: DEVICE CONNECTIVITY  |  TAB 2: CLINICAL INPUT STUDIO  |  TAB 3: LIVE SCREENING  |  TAB 4: ABLATION |
+---------------------------------------------------------------------------------------------------------+
|                                  TAB 3: LIVE SCREENING & TELEMETRY                                      |
|  [ Plotly High-Res: Instantaneous HR (bpm) vs. Context-Conditioned Personal Baseline Envelope (Median)]  |
|  [ Accelerometer MET & Posture Ribbon (Supine, Sitting, Standing, Exertion) ]                           |
|  [ Peripheral Skin Temperature (C) & EDA Electrodermal Conductance ]                                    |
+---------------------------------------------------------------------------------------------------------+
|                   TRI-HEAD CONDITION RISK GAUGES                |         CONSERVATIVE 4-GATE SAFETY    |
|  [ Heart Failure Head ]   [ POTS Stand Head ]   [ Dehydration ] |  [X] Risk Gate (0.76 >= 0.65)   PASS  |
|         76% (HIGH)               14% (LOW)          31% (LOW)   |  [X] Confidence Gate (84%)       PASS  |
|     Conf: 84% (High)         Conf: 92% (High)   Conf: 79% (Med) |  [X] SQI Gate (0.94 >= 0.60)    PASS  |
|                                                                 |  [X] Persistence Gate (4 Days)   PASS  |
+---------------------------------------------------------------------------------------------------------+
|                                    EXPLAINABLE AI & CLINICAL NARRATIVE                                  |
|  "RESEARCH SUMMARY: The patient's resting nighttime heart rate has remained 14 bpm above their          |
|   calibrated baseline for 4 consecutive nights (z = +2.7), accompanied by a 58% reduction in daily     |
|   step counts and increased sleep fragmentation. Sensor quality is verified pristine (SQI = 0.94)."     |
|                                                                                                         |
|  [ SHAP Feature Attributions: +0.34 Resting HR Drift, +0.26 Activity Drop, +0.18 Sleep Awakenings ]     |
+---------------------------------------------------------------------------------------------------------+
```

---

## 2. Wearable Device Connectivity Studio (Tab 1)

To support real-world research workflows without locking the researcher to a single proprietary device brand, the GUI includes a dedicated **Device Connectivity Studio** supporting three ingestion modes:

```mermaid
flowchart LR
    subgraph Inputs [Wearable Hardware Sources]
        BLE["Direct Bluetooth Low Energy (GATT UUID 0x180D)"]
        CSV["Wearable File Export (Apple Health, Garmin, Empatica)"]
        SIM["Virtual Hardware Streamer (Controlled Scenarios A-F)"]
    end

    subgraph Hub [GUI Ingestion Hub]
        Manager["Device Connection Manager (src/ingestion/stream_handler.py)"]
        Buffer["Synchronized Ring Buffer (1-sec Raw & 60-sec Epochs)"]
    end

    subgraph Pipeline [6-Layer Core]
        SQI["Layer 2: Signal Quality Index"]
    end

    BLE --> Manager
    CSV --> Manager
    SIM --> Manager
    Manager --> Buffer
    Buffer --> SQI
```

### 2.1 Mode A: Direct Bluetooth Low Energy (BLE) Live Pairing
- **Standard Protocol:** Leverages standard Bluetooth GATT profiles:
  - *Heart Rate Service:* Standard UUID `0x180D` (Measurement Characteristic `0x2A37`), streaming live instantaneous heart rate and RR/PPI intervals.
  - *Custom IMU / PPG Stream:* BLE characteristic streaming 3-axis accelerometer values ($a_x, a_y, a_z$) from compatible open research wristbands (e.g., Polar Verity Sense, Polar H10, Empatica E4/EmbracePlus, or custom ESP32/nRF52 research sensors).
- **GUI Controls:**
  - `[Scan for BLE Devices]` button.
  - Device dropdown showing detected device name, RSSI signal strength, and MAC address.
  - `[Connect / Disconnect]` toggle with real-time connection status indicator.

### 2.2 Mode B: Wearable File Ingestion & Data Replay
- **Supported Formats:**
  - *Apple Health Export:* XML and CSV records containing continuous heart rate, resting heart rate, step counts, and sleep analysis.
  - *Garmin / Polar Activity Files:* FIT, TCX, or CSV exports.
  - *Research Datasets:* WESAD, PPG-DaLiA, or Empatica E4 CSV exports.
- **GUI Controls:**
  - Drag-and-drop file uploader (`st.file_uploader`).
  - Interactive timeline playback scrubber with variable playback speeds ($1\times, 5\times, 60\times$ real-time).

### 2.3 Mode C: Virtual Hardware Streamer (Research Simulation)
- Built for controlled academic demonstration when live human subjects are unavailable.
- One-click selection of physiologically calibrated scenarios:
  - Stable Normal Day
  - POTS Active Stand Episode ($\Delta \text{HR} \ge 30\text{ bpm}$)
  - Vigorous Exercise Tachycardia (Benign)
  - Heatwave & Low Fluid Dehydration
  - Progressive Heart Failure Decompensation Trajectory (Days 1–7)
  - Sensor Motion Artifact / Loose Strap

---

## 3. Clinical & Contextual Input Studio (Tab 2)

Wearable sensors alone cannot measure fluid intake or subjective symptoms. The GUI features a **Researcher & Patient Input Studio** where non-wearable data required to evaluate Heart Failure, POTS, and Dehydration can be entered:

### 3.1 Input Module Breakdown

| Input Category | Parameters & Controls in GUI | Primary Condition Target | Clinical Rationale in Model |
| :--- | :--- | :--- | :--- |
| **Fluid & Hydration Intake** | - Volume consumed (mL) via numeric input slider [0–4000 mL]<br>- Beverage type (Water, Electrolyte, Caffeine, Alcohol)<br>- Timestamp of consumption | **Dehydration Head** | Computes cumulative fluid balance $B_{\text{fluid}}(t)$. Prolonged fluid deficit directly drives the dehydration vulnerability score. |
| **Self-Reported Symptoms** | - Dizziness / Lightheadedness (Likert 0–3)<br>- Palpitations (Likert 0–3)<br>- Orthostatic Presyncope (Yes/No checkbox)<br>- Shortness of Breath / Dyspnea (Likert 0–3)<br>- Generalized Fatigue (Likert 0–3) | **POTS Head** & **Heart Failure Head** | Confirms whether tachycardia coincides with orthostatic intolerance (POTS) or exertional dyspnea (HF). |
| **Active Stand Test Controller** | - `[Start Active Stand Test]` Button<br>- 5-min Supine countdown timer<br>- Posture transition prompt ("Stand Up Now")<br>- 10-min Standing tracking with live $\Delta \text{HR}$ display | **POTS Head** | Replicates clinical 10-minute active stand test ("poor man's tilt table test") with live automated criteria evaluation. |
| **Sleep Diary & Nocturnal Symptoms** | - Bedtime and Wake time<br>- Number of nighttime awakenings<br>- Orthopnea / Paroxysmal Nocturnal Dyspnea (PND) (Yes/No checkbox) | **Heart Failure Head** | Heart failure decompensation characteristically fragments sleep architecture and causes nocturnal orthopnea. |
| **Ambient Environment** | - Ambient Temperature ($^\circ\text{C}$ or $^\circ\text{F}$)<br>- Relative Humidity (%)<br>- Thermal exposure duration (hours outdoors) | **Dehydration Head** & **POTS Head** | Ambient heat accelerates perspiration fluid loss and causes splanchnic vasodilation, exacerbating POTS and dehydration. |
| **Medication & Treatment Log** | - Diuretic dosage (e.g., Furosemide taken)<br>- Beta-blocker taken<br>- Salt supplement intake (grams) | **Confounder Defense** | Adjusts baseline interpretation (e.g., beta-blockers suppress normal heart rate response; diuretics alter fluid expectations). |

---

## 4. Live Screening, Anomaly Detection & Explainability (Tab 3)

Once wearable telemetry and contextual inputs are active, Tab 3 presents the live research screening interface:

```
+---------------------------------------------------------------------------------------------------------+
|                                    LIVE MULTI-MODAL TELEMETRY PANEL                                     |
|  [ Heart Rate (bpm): 78 bpm ]   [ Baseline Expectation: 58 bpm (Night) ]   [ Deviation: z = +2.6 ]      |
|  [ Synchronized Plotly Time-Series with Personal Baseline Tolerance Envelope ]                          |
+---------------------------------------------------------------------------------------------------------+
|                                    TRI-HEAD CONDITION RISK GAUGES                                       |
|  +-------------------------+  +-------------------------+  +-------------------------+                  |
|  | HEART FAILURE DECOMP    |  | POTS ORTHOSTATIC RISK   |  | DEHYDRATION RISK        |                  |
|  |        [ 78% ]          |  |         [ 12% ]         |  |         [ 25% ]         |                  |
|  |  Confidence: 86% (High) |  |  Confidence: 91% (High) |  |  Confidence: 80% (High) |                  |
|  |  Status: ELEVATED       |  |  Status: NORMAL         |  |  Status: NORMAL         |                  |
|  +-------------------------+  +-------------------------+  +-------------------------+                  |
+---------------------------------------------------------------------------------------------------------+
|                                    CONSERVATIVE 4-GATE SAFETY EVALUATOR                                 |
|  Gate 1: Condition Risk (0.78 >= 0.65)   ==> [ PASS ] (Pathological deviation detected)                 |
|  Gate 2: Model Confidence (0.86 >= 0.75) ==> [ PASS ] (High epistemic & data certainty)                 |
|  Gate 3: Signal Quality (0.92 >= 0.60)    ==> [ PASS ] (Waveform morphology is clean)                   |
|  Gate 4: Persistence (4 Days >= 24h)     ==> [ PASS ] (Multi-day continuous elevation confirmed)        |
|                                                                                                         |
|  --> FINAL DECISION: [ LEVEL 2: ATTENTION - ACTIONABLE CLINICAL ADVISORY ]                             |
+---------------------------------------------------------------------------------------------------------+
|                                    EXPLAINABLE AI ATTRIBUTIONS & CLINICAL NOTES                         |
|  [ SHAP Feature Importance: +38% Resting HR Drift | +31% Daily Step Drop | +19% Sleep Awakenings ]      |
|                                                                                                         |
|  CLINICAL SUMMARY NOTE:                                                                                 |
|  "The patient exhibits a persistent 4-day resting heart rate upward drift (+14 bpm above calibrated    |
|   nighttime baseline, z = +2.6) concurrent with a 58% suppression in daily physical activity and        |
|   orthopnea-associated sleep fragmentation. The 4-gate failsafe verifies adequate sensor quality.       |
|   Finding is consistent with impending heart failure decompensation. Outpatient review recommended."    |
+---------------------------------------------------------------------------------------------------------+
```

---

## 5. Model Ablation & Comparative Research Benchmarking (Tab 4)

Built specifically for academic rigor and viva voce defense, Tab 4 provides an interactive **Model Ablation Studio** where the researcher can run comparative evaluations across all 4 modeling stages on the same telemetry window:

```
+---------------------------------------------------------------------------------------------------------+
|                                   MODEL ABLATION & COMPARATIVE BENCHMARK                                |
+-----------------------+-----------------------+-----------------------+---------------------------------+
| Metric / Parameter    | Stage A: Fixed Rules  | Stage B: Pop. ML      | Stage C: Personal Baseline (Ours|
+-----------------------+-----------------------+-----------------------+---------------------------------+
| Model Type            | HR > 100 bpm          | Random Forest (Pop.)  | Robust Z-Score + Isolation Tree |
| Alert Decision        | [ FALSE ALARM ]       | [ MISSED EVENT ]      | [ ACCURATE LEVEL 2 ALERT ]      |
| False Alerts / Pt-Day | **18.4 alerts/day**   | **4.2 alerts/day**    | **0.12 alerts/day (93% cut)**   |
| Lead Time to Crisis   | 0.0 days (Immediate)  | 1.5 days              | **5.5 days in advance**         |
| Explainability        | None                  | Feature Gini Impurity | **SHAP Additive Waterfall**     |
+-----------------------+-----------------------+-----------------------+---------------------------------+
```
