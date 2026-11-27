# Machine Learning Pipeline, Training Strategy, and Evaluation

## 1. Four-Stage Progressive Model Development Framework

To definitively prove that **personalization** and **multimodal context** improve health-risk screening (rather than claiming unverified improvements from model complexity alone), the project adheres to a four-stage progressive benchmarking strategy:

```mermaid
flowchart LR
    StageA["Stage A: Fixed Population Rules\n(Universal Thresholds)"]
    StageB["Stage B: Population ML\n(Random Forest / One-Class SVM)"]
    StageC["Stage C: Personalized Baseline Anomaly\n(Robust Z-scores + Isolation Forest)"]
    StageD["Stage D: Deep Multimodal Temporal\n(PyTorch Attention Fusion + LSTM)"]

    StageA -->|Benchmark Alert Count| StageB
    StageB -->|Benchmark Discrimination| StageC
    StageC -->|Benchmark Personalization Benefit| StageD
```

### Table 1: Model Development Stages Matrix

| Stage | Model Family | Key Inputs | Primary Purpose | Key Comparison Endpoint |
| :---: | :--- | :--- | :--- | :--- |
| **A** | Fixed Threshold Rules | Raw absolute values (HR $>100$, SpO2 $<92\%$) | Classical reference rule-based system | Raw Alert Count & False Alarm Burden |
| **B** | Population Machine Learning | Population normalized features | Non-personalized statistical benchmark | AUROC, AUPRC, Discrimination |
| **C** | Personalized Anomaly Detection | Contextual Robust $z$-scores + Isolation Forest | Tests value of personal baseline alone | **False Alerts per Patient-Day (FAR)** |
| **D** | Personalized Multimodal Model | Late Cross-Modal Attention + PyTorch Temporal Heads | Full proposed architecture | Multi-day lead time, multi-condition F1 |

---

## 2. Stage-by-Stage Implementation Details

### 2.1 Stage A: Fixed Population Thresholds
- **Algorithm:** Universal conditional logic:
  - $\text{Alert}_{\text{tachycardia}} = \mathbb{I}(\text{HR} > 100\text{ bpm})$
  - $\text{Alert}_{\text{hypoxia}} = \mathbb{I}(\text{SpO}_2 < 92\%)$
  - $\text{Alert}_{\text{inactivity}} = \mathbb{I}(\text{Daily\_Steps} < 2000)$
- **Expected Failure Mode:** Produces rampant false alarms during daytime walking and exercise, while missing subtle nighttime resting heart rate elevations in heart failure patients whose baseline is 56 bpm.

### 2.2 Stage B: Population Machine Learning
- **Algorithm:** Train an ensemble **Random Forest Classifier** and an **Isolation Forest** on population-normalized features (standard min-max or z-score based on population cohorts).
- **Limitation:** Inter-subject physiological variability creates high dispersion. A resting heart rate of 78 bpm is placed in the average population bin, masking dangerous decompensation.

### 2.3 Stage C: Personalized Anomaly Detection (The Core Benchmark)
- **Algorithm:** Each observation is transformed into an individual, context-conditioned robust deviation:
  $$\mathbf{z}_i(t) = \frac{\mathbf{x}_i(t) - \tilde{\boldsymbol{\mu}}_{i, c(t)}}{\hat{\boldsymbol{\sigma}}_{i, c(t)} + \epsilon}$$
- **Model:** An **Isolation Forest** is fitted on the standardized residual space $\mathbf{z}_i(t)$. Because normal days cluster around $\mathbf{z} \approx \mathbf{0}$, true physiological anomalies isolate with very short path lengths in the isolation trees.
- **Hypothesis H1:** Stage C will achieve an **$>80\%$ reduction in False Alerts per Patient-Day** compared to Stage A and Stage B.

### 2.4 Stage D: Deep Multimodal Temporal Network
- **Architecture:** 
  1. *Unimodal Encoders:* 1D-CNN + LayerNorm for physiology and motion.
  2. *Attention Fusion:* Multi-Head Cross-Attention Layer ($h=4$, $d=64$) allowing context to gate physiological interpretation.
  3. *Temporal Sequence Model:* Bidirectional GRU / LSTM processing rolling 24-hour window sequences to capture multi-day drift.
  4. *Tri-Head Sigmoid Regressors:* Outputting calibrated risks $R_{\text{HF}}, R_{\text{POTS}}, R_{\text{Dehyd}} \in [0.0, 1.0]$.
- **Condition for Adoption:** Stage D is accepted into production **only if it demonstrates statistically significant improvement** over Stage C on AUPRC and lead time under the same validation split.

---

## 3. Data Splitting and Leakage Prevention

A frequent methodological error in wearable AI literature is naive random train/test splitting. In continuous time-series data, adjacent minutes from the same patient have nearly identical physiological states. A model evaluated on randomly partitioned minutes has essentially "seen the test questions."

```
CORRECT CLINICAL SPLITTING METHODOLOGY:

[ Subject 1: Day 1 - 14 ] ──▶ Train Baseline
[ Subject 1: Day 15 - 28] ──▶ Prospective Temporal Test (Time-Aware Split)

[ Subject 2: Day 1 - 28 ] ──▶ Prospective Subject Holdout (GroupKFold Split)
```

1. **Strict Subject-Level Holdout (GroupKFold):**
   - No individual patient appears in both the training set and the test set. All hyperparameters and fusion weights are learned on training subjects and tested on unseen subjects.
2. **Time-Aware Chronological Split (Within-Subject Validation):**
   - For longitudinal validation of baseline adaptation, the first 14 calendar days are allocated for calibration and baseline establishment.
   - The subsequent 14 days (containing injected or real decompensation crises) are strictly held out for prospective evaluation.

---

## 4. Loss Functions and Model Calibration

### 4.1 Focal Loss for Rare Clinical Events
In free-living longitudinal health monitoring, normal stable days constitute $>98\%$ of all data, while decompensation crises represent $<2\%$. Standard Binary Cross-Entropy (BCE) causes gradients to be overwhelmed by easy normal negatives.

We formulate the **Multi-Task Balanced Focal Loss**:

$$\mathcal{L}_{\text{total}} = \lambda_{\text{HF}} \mathcal{L}_{\text{Focal}}(\hat{y}_{\text{HF}}, y_{\text{HF}}) + \lambda_{\text{POTS}} \mathcal{L}_{\text{Focal}}(\hat{y}_{\text{POTS}}, y_{\text{POTS}}) + \lambda_{\text{Dehyd}} \mathcal{L}_{\text{Focal}}(\hat{y}_{\text{Dehyd}}, y_{\text{Dehyd}})$$

Where the Focal Loss is defined as:
$$\mathcal{L}_{\text{Focal}}(p_t) = -\alpha_t (1 - p_t)^\gamma \log(p_t)$$
with focusing parameter $\gamma = 2.0$ and balancing factor $\alpha = 0.25$. This down-weights well-classified normal windows and focuses gradient updates on ambiguous, difficult transition states.

### 4.2 Probability Calibration (Platt Scaling & Isotonic Regression)
Uncalibrated deep neural networks frequently output overconfident probabilities. For medical decision support, a predicted risk score of $0.30$ must mean that the event occurs approximately 30% of the time.
- The raw logits are post-calibrated on an independent validation set using **Platt Scaling** (logistic sigmoid on logits) or **Isotonic Regression**.
- Calibration fidelity is rigorously monitored using the **Brier Score**:
  $$\text{Brier} = \frac{1}{N} \sum_{i=1}^N \big(\hat{p}_i - y_i\big)^2$$

---

## 5. Formal Evaluation Metrics Suite

### Table 2: Evaluation Metrics and Clinical Justification

| Metric | Mathematical Formula | Clinical Importance in Screening |
| :--- | :--- | :--- |
| **Sensitivity (Recall)** | $\frac{\text{TP}}{\text{TP} + \text{FN}}$ | Proportion of true crises detected; critical to prevent missed decompensation. |
| **Specificity** | $\frac{\text{TN}}{\text{TN} + \text{FP}}$ | Proportion of stable normal periods correctly left unflagged. |
| **PPV (Precision)** | $\frac{\text{TP}}{\text{TP} + \text{FP}}$ | Clinician confidence: When an alert fires, how often is it real? |
| **AUROC** | Area Under Receiver Operating Characteristic | Discrimination ability across all decision thresholds. Flattering when negatives dominate. |
| **AUPRC** | Area Under Precision-Recall Curve | **Critical metric:** Accurately reflects performance under extreme class imbalance. |
| **False Alerts per Patient-Day (FAR)** | $\frac{\text{Total False Positives}}{\text{Total Monitored Patient-Days}}$ | **Primary Personalization Endpoint:** Must be $<0.2$ (less than 1 false alarm every 5 days). |
| **Median Early Lead Time** | $\text{Median}\big(t_{\text{hospitalization}} - t_{\text{first\_alert}}\big)$ | Target: 5.0 to 7.0 days advance notice to enable outpatient intervention. |
| **Data Quality Coverage** | $\frac{\sum \mathbb{I}(\text{Alert fired } \land Q \ge 0.60)}{\text{Total Alerts}}$ | Verifies that alerts are driven by clean physiology, not sensor motion artifacts. |
