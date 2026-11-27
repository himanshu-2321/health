# Six-Layer System Architecture & Pipeline Technical Specification

## 1. Architectural Philosophy: A Pipeline with Memory

The framework operates as a **stream-processing pipeline with adaptive stateful memory**. Raw wearable signals do not immediately trigger classification models. Instead, incoming observations pass through a six-stage hierarchical transformation:

```mermaid
graph TD
    subgraph L1 [Layer 1: Multimodal Sensing & Ingestion]
        RawData["Raw Telemetry Stream (PPG, IMU, Temp, EDA, Context Logs)"]
    end

    subgraph L2 [Layer 2: Signal Quality Assessment SQI]
        SQI["PPG SQI + IMU Motion Masking + Missing-Data Filter"]
    end

    subgraph L3 [Layer 3: Adaptive Personal Baseline]
        Base["Contextual Binning + Moving Median/MAD + Freeze Controller"]
    end

    subgraph L4 [Layer 4: Multimodal Feature Encoders & Fusion]
        EncPhys["Physiological Encoder"]
        EncMot["Motion/Posture Encoder"]
        EncCtx["Context/Sleep/Log Encoder"]
        Fuse["Late Cross-Modal Attention Layer"]
    end

    subgraph L5 [Layer 5: Condition-Specific Risk Heads]
        HeadHF["Heart Failure Decompensation Head"]
        HeadPOTS["POTS Orthostatic Pattern Head"]
        HeadDehyd["Dehydration Vulnerability Head"]
    end

    subgraph L6 [Layer 6: Conservative Decision & Explainability]
        GateCheck{"4-Gate Safety Rule\nRisk &ge; &theta;_r\nConf &ge; &theta;_c\nSQI &ge; &theta;_q\nPersist &ge; &tau;_p"}
        Level0["Level 0: Normal"]
        Level1["Level 1: Monitor"]
        Level2["Level 2: Attention"]
        XAI["SHAP Attribution + Clinical NLG Summary"]
    end

    L1 --> L2
    L2 --> L3
    L3 --> L4
    L4 --> L5
    L5 --> L6
    GateCheck -- All Satisfied --> Level2
    GateCheck -- Sub-threshold --> Level1
    GateCheck -- Suppressed --> Level0
    Level1 --> XAI
    Level2 --> XAI
```

---

## 2. Layer 1: Sensing and Ingestion Layer

The ingestion layer normalizes, timestamps, and aligns asynchronous heterogeneous sensor streams into uniform observation windows.

### Ingestion Streams and Modalities
1. **Continuous High-Frequency Physiological Stream:**
   - *PPG Waveform / Pulse Rate (1–50 Hz):* Heart rate (bpm), pulse-to-pulse intervals (IBI/PPI in ms) for heart rate variability calculation (RMSSD, SDNN, pNN50).
   - *Peripheral Oxygen Saturation ($\text{SpO}_2$):* Optical dual-wavelength red/infrared reflectance ratio.
   - *Peripheral Skin Temperature ($T_{\text{skin}}$ in $^\circ\text{C}$):* Surface thermistor tracking microvascular thermoregulation.
   - *Electrodermal Activity (EDA in $\mu\text{S}$):* Tonic skin conductance level (SCL) and phasic skin conductance responses (SCR).
2. **Inertial & Kinematic Stream:**
   - *3-Axis Accelerometer & Gyroscope (25–50 Hz):* $a_x, a_y, a_z$ in $g$ ($9.81\text{ m/s}^2$). Computes Vector Magnitude ($\text{VM} = \sqrt{a_x^2 + a_y^2 + a_z^2}$) and orientation angles (pitch, roll) to identify posture (lying, sitting, standing) and locomotion (steps/min, METs).
3. **Episodic Contextual & User-Reported Stream:**
   - *Sleep Metrics:* Nightly sleep duration, sleep efficiency, awakening count, deep/REM ratio.
   - *Fluid & Hydration Intake Logs:* Milliliters of fluid consumed with timestamps.
   - *Self-Reported Symptoms:* Discrete binary or ordinal Likert scores (dizziness [0–3], fatigue [0–3], shortness of breath [0–3], palpitations [0–3]).
   - *Ambient Weather & Environment:* Ambient temperature ($^\circ\text{C}$) and relative humidity (%).

### Synchronization & Windowing
Incoming signals are windowed into discrete 60-second epochs with a 30-second sliding step. In addition to 1-minute epochs, the system maintains rolling summary buffers:
- **Acute Window:** 10 minutes (critical for POTS active stand tests).
- **Sub-acute Window:** 4 hours (critical for thermal dehydration tracking).
- **Longitudinal Window:** 7 days (critical for multi-day heart failure decompensation drift).

---

## 3. Layer 2: Signal Quality Index (SQI) Engine

Signal quality is treated as a **first-class system input**, not merely a pre-processing footnote. When a user jogs, adjusts a watch strap, or experiences vasoconstriction from cold weather, PPG optical signals degrade into pure motion noise.

### 2.1 PPG Morphological Quality Index ($\text{SQI}_{\text{PPG}}$)
For each 60-second window, the raw PPG signal $s(t)$ undergoes morphological validation (unified bounds — see `docs/14_DOCS_ERROR_AUDIT_AND_FIXES.md` E1: accept vs ideal):
1. **Kurtosis ($K$):** Evaluates pulse peak sharpness relative to a Gaussian distribution:
   $$K = \frac{\frac{1}{N} \sum_{i=1}^N \big(s(i) - \bar{s}\big)^4}{\left(\frac{1}{N} \sum_{i=1}^N \big(s(i) - \bar{s}\big)^2\right)^2}$$
    *Clean PPG exhibits leptokurtic distribution (ideal $2.0 \le K \le 4.5$; accept $1.5 \le K \le 5.0$ outside which score decays as $1-|K-3|/3$). White noise or motion clipping exhibits flat platykurtic or extreme outlier distributions.*
2. **Skewness ($S$):** Measures asymmetric waveform pulse contours:
   $$S = \frac{\frac{1}{N} \sum_{i=1}^N \big(s(i) - \bar{s}\big)^3}{\left(\frac{1}{N} \sum_{i=1}^N \big(s(i) - \bar{s}\big)^2\right)^{3/2}}$$
    *Clean diastolic/systolic pulse profiles produce slight positive skewness (ideal $0.0 \le S \le 1.2$; accept $-0.5 \le S \le 1.2$).*
3. **Perfusion Index (PI):** Ratio of pulsating AC signal component to non-pulsating static DC component:
   $$\text{PI} = \frac{\text{AC}_{\text{peak-to-peak}}}{\text{DC}} \times 100\%$$
   *If $\text{PI} < 0.2\%$, optical absorption is inadequate, indicating loose strap or severe hypoperfusion.*

### 2.2 Accelerometer Motion Artifact Masking ($\text{SQI}_{\text{motion}}$)
During intense wrist motion ($|\nabla \mathbf{a}| > 1.8g$), PPG pulse extraction algorithms exhibit frequency pulling towards wrist cadence. $\text{SQI}_{\text{motion}}$ calculates:
$$\text{SQI}_{\text{motion}} = \max\left(0.0, 1.0 - \frac{\text{Var}(\text{VM})}{1.5}\right)$$

### 2.3 Composite Quality Vector
Each window receives a quality score $Q(t) \in [0.0, 1.0]$:
$$Q(t) = \text{SQI}_{\text{PPG}}(t) \times \text{SQI}_{\text{motion}}(t) \times \big(1.0 - \text{Ratio}_{\text{missing}}(t)\big)$$

If $Q(t) < 0.60$, the window is tagged with an **Adequate Quality Flag = False**, preventing it from triggering user alerts or contaminating baseline calculations.

---

## 4. Layer 3: Adaptive Personal Baseline Engine

The personal baseline engine captures the expected distribution of an individual's physiology across distinct contexts.

### 4.1 Context Partitioning Matrix
Comparing daytime standing heart rate against midnight sleeping heart rate produces meaningless deviations. The system partitions observations into 5 discrete context bins:

| Bin ID ($c$) | Context Label | Posture Classification | Activity Level (MET) | Circadian Window |
| :---: | :--- | :--- | :--- | :--- |
| **0** | `Sleep` | Supine / Lateral | $< 1.0\text{ MET}$ | Nighttime sleep interval (23:00–07:00) |
| **1** | `Resting_Supine` | Supine ($|\text{roll}| < 20^\circ$) | $< 1.1\text{ MET}$, stationary | Daytime rest |
| **2** | `Sedentary_Sitting` | Upright Sitting | $1.1–1.5\text{ MET}$, stationary | Daytime working/sitting |
| **3** | `Active_Standing` | Upright Standing ($|\text{pitch}| > 60^\circ$) | $1.2–2.0\text{ MET}$, stationary | Active stand / orthostatic test |
| **4** | `Physical_Exertion` | Moving / Walking / Running | $> 2.5\text{ MET}$, steps $> 60/\text{min}$ | Intentional exercise |

### 4.2 Robust Location and Scale Estimators
Standard sample mean ($\bar{x}$) and standard deviation ($\sigma$) are fragile: a single erroneous 180 bpm sensor spike heavily corrupts both. The engine uses **Median** and **Median Absolute Deviation (MAD)**:

$$\mu_{i, c, d} = \text{Median}\big(X_{i, c, d}\big)$$
$$\text{MAD}_{i, c, d} = \text{Median}\Big(\big|X_{i, c, d} - \mu_{i, c, d}\big|\Big)$$
$$\hat{\sigma}_{i, c, d} = 1.4826 \times \text{MAD}_{i, c, d}$$

The scale factor $1.4826$ ensures asymptotic consistency with the standard deviation under normal distributions while offering a 50% breakdown point against outliers.

### 4.3 Standardized Personalized Deviation
For incoming measurement $x_d(t)$ in context $c(t)$:
$$z_d(t) = \frac{x_d(t) - \mu_{i, c(t), d}}{\hat{\sigma}_{i, c(t), d} + \epsilon}$$

### 4.4 Baseline Update and Freeze Heuristics
Baselines must adapt to physiological recovery or training, but **must never adapt to pathological deterioration**:
1. **Exponential Moving Update:** During normal stable health ($R_{\text{all}} < 0.50$ and $Q(t) \ge 0.60$):
   $$\mu_{i, c, d}^{(t)} = (1 - \alpha) \cdot \mu_{i, c, d}^{(t-1)} + \alpha \cdot x_d(t), \quad \text{where } \alpha = 0.02$$
2. **Acute Freeze Logic:** Baseline updates are **immediately frozen** if:
   - Elevated Disease Risk: Any risk head score exceeds $0.65$.
   - Febrile Illness: Skin temperature exceeds $37.8^\circ\text{C}$ ($100.0^\circ\text{F}$).
   - Low Signal Quality: Composite $Q(t) < 0.60$.
   - Device Swap: Hardware device identifier changes.

---

## 5. Layer 4: Multimodal Feature Encoders & Late Fusion

Rather than simple early concatenation (where a high-amplitude noisy channel can overwhelm subtler channels), the architecture adopts **Late Cross-Modal Attention Fusion**:

```mermaid
flowchart LR
    subgraph Encoders
        E1["Physiological Encoder (z-HR, HRV, SpO2, Temp)"]
        E2["Behavioral Encoder (Posture, Steps, MET)"]
        E3["Context Encoder (Sleep, Fluid Deficit, Weather)"]
    end
    subgraph Fusion
        Attn["Cross-Modal Multi-Head Attention Layer"]
        SharedRep["Fused Latent Representation (H_shared)"]
    end
    E1 --> Attn
    E2 --> Attn
    E3 --> Attn
    Attn --> SharedRep
```

### 5.1 Encoder Specifications
1. **Physiological Encoder ($\mathcal{E}_{\text{phys}}$):** 2-layer MLP with LayerNorm mapping 12-dimensional physiological deviation vectors ($z$-scores for HR, RMSSD, SDNN, SpO2, temperature, plus raw values) to latent dimension $d=64$.
2. **Behavioral/Motion Encoder ($\mathcal{E}_{\text{motion}}$):** 1D Temporal Convolutional Network (TCN) processing 10-minute posture transition vectors and step frequency into latent dimension $d=64$.
3. **Contextual Encoder ($\mathcal{E}_{\text{context}}$):** Feedforward projection mapping sleep deficit, hours since last fluid log, estimated fluid deficit ratio, and ambient temperature into latent dimension $d=64$.

### 5.2 Cross-Modal Attention
The three representations $\mathbf{h}_{\text{phys}}, \mathbf{h}_{\text{motion}}, \mathbf{h}_{\text{context}} \in \mathbb{R}^{64}$ are stacked as tokens $\mathbf{H} \in \mathbb{R}^{3 \times 64}$.
A multi-head cross-attention layer computes:
$$\mathbf{H}_{\text{fused}} = \text{LayerNorm}\left( \mathbf{H} + \text{MultiHeadAttention}(\mathbf{H}, \mathbf{H}, \mathbf{H}) \right)$$
This allows the network to dynamically weight physiological changes against behavioral and environmental contexts. For example, when upright standing posture is detected, attention heavily bridges $\mathbf{h}_{\text{motion}}$ and $\mathbf{h}_{\text{phys}}$.

---

## 6. Layer 5: Condition-Specific Risk Heads

The fused latent embedding $\mathbf{H}_{\text{fused}}$ feeds three specialized task heads:

### 6.1 Head 1: Heart Failure Decompensation Head ($R_{\text{HF}}$)
- **Primary Driver:** Multi-day resting heart rate upward drift ($z_{\text{HR, rest}} > +2.0$), progressive reduction in daily step counts ($-30\%$ over 4 days), and disrupted sleep architecture.
- **Output:** Continuous risk score $R_{\text{HF}}(t) \in [0.0, 1.0]$.
- **Lead Time Target:** 5 to 7 days before acute crisis (mirroring the LINK-HF early-warning profile).

### 6.2 Head 2: POTS-Compatible Orthostatic Risk Head ($R_{\text{POTS}}$)
- **Primary Driver:** Stand test delta calculation:
  $$\Delta \text{HR}_{\text{stand}} = \text{Median}\big(\text{HR}_{\text{stand}}[2..10\text{ min}]\big) - \text{Median}\big(\text{HR}_{\text{supine}}[-5..0\text{ min}]\big)$$
- **Output:** $R_{\text{POTS}}(t) \in [0.0, 1.0]$. Evaluates whether $\Delta \text{HR}_{\text{stand}} \ge 30\text{ bpm}$ is sustained over minutes and recurs across standing transitions, while down-weighting if high MET indicates exercise.

### 6.3 Head 3: Dehydration Vulnerability Head ($R_{\text{Dehyd}}$)
- **Primary Driver:** Cumulative fluid deficit ratio, ambient heat exposure ($>30^\circ\text{C}$), elevated resting heart rate without fever, and suppressed EDA variability.
- **Output:** $R_{\text{Dehyd}}(t) \in [0.0, 1.0]$.

---

## 7. Layer 6: Decision Gating & Explainability Engine

### 7.1 The Conservative 4-Gate Decision Rule
To eliminate alert fatigue, **no user-facing alert is ever released based on risk score alone**. An alert is released **if and only if all four safety gates evaluate to TRUE**:

$$\text{User Alert} = \Big( R_{\text{head}}(t) \ge \theta_{\text{risk}} \Big) \land \Big( C_{\text{head}}(t) \ge \theta_{\text{conf}} \Big) \land \Big( Q(t) \ge \theta_{\text{quality}} \Big) \land \Big( \text{Persistence} \ge \tau_{\text{persistence}} \Big)$$

```
                                 ┌───────────────────────┐
                                 │   Condition Risk Head │
                                 │      R_head(t) >= 0.65 │
                                 └───────────┬───────────┘
                                             │
                        ┌────────────────────┴────────────────────┐
                        ▼                                         ▼
                     [ TRUE ]                                  [ FALSE ]
                        │                                         │
                        ▼                                         ▼
            ┌───────────────────────┐                        [ Level 0 ]
            │ Model Confidence Gate │                         (Normal)
            │      Conf(t) >= 0.75   │
            └───────────┬───────────┘
                        │
                        ▼
            ┌───────────────────────┐
            │  Signal Quality Gate  │
            │       Q(t) >= 0.60    │
            └───────────┬───────────┘
                        │
                        ▼
            ┌───────────────────────┐
            │   Persistence Gate    │
            │  HF: >= 24h drift     │
            │  POTS: >= 3 repeats   │
            │  Dehyd: >= 2h heat    │
            └───────────┬───────────┘
                        │
         ┌──────────────┴──────────────┐
         ▼                             ▼
      [ PASS ]                      [ FAIL ]
         │                             │
         ▼                             ▼
   [ Level 2 Alert ]             [ Level 1 Alert ]
(Attention / Action)         (Monitor / Held internally)
```

### 7.2 Three-Tier Alert Hierarchy

| Alert Level | Designation | Internal Logic | User / Clinician Presentation |
| :---: | :--- | :--- | :--- |
| **Level 0** | **Normal** | Risk $< 0.40$ or Signal Quality $Q < 0.50$. | Green status. "Vitals within individual expected baseline." Continuous passive logging. |
| **Level 1** | **Monitor** | Moderate risk ($0.40 \le R < 0.65$) OR high risk with sub-threshold persistence or mixed quality. | Amber status. Held in background trend review. Non-urgent notification: "Trend noted; continuing observation." |
| **Level 2** | **Attention** | High risk ($R \ge 0.65$) supported by high confidence, pristine SQI ($Q \ge 0.60$), and confirmed persistence. | Red status. Actionable clinical advisory: "Persistent multi-day deviation detected. Review recent symptoms and consult care team." |

### 7.3 Explainable AI (XAI) Engine
Every alert is accompanied by an automated, plain-language clinical summary and feature attribution breakdown powered by **SHAP (Shapley Additive exPlanations)**:
- **Relative Comparison:** Replaces raw numbers ("HR 98 bpm") with personalized context: *"Your resting heart rate has averaged 14 bpm above your usual nighttime sleep baseline for 4 consecutive nights, while daily step counts have dropped by 45%."*
- **Transparent Attribution:** Displays top-3 contributing factors with their percentage impact on the risk score, eliminating black-box opacity.
