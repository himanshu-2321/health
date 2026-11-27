# Mathematical Modeling, Equations, and Algorithmic Specifications

## 1. Robust Location and Dispersion Estimation

Wearable sensor streams collected in ambulatory, real-world environments are inherently contaminated by non-Gaussian impulsive noise, motion artifacts, and physiological transients. Standard statistical estimators (sample mean and sample standard deviation) possess a **breakdown point of 0%**, meaning that a single extreme outlier (e.g., an optical PPG sensor clipping artifact of 240 bpm) corrupts the entire baseline estimate.

```
+---------------------------------------------------------------------------------------+
|  Estimator Comparison: Classical vs. Robust                                          |
+---------------------------------------------------------------------------------------+
|  Parameter           | Classical (Mean / Std)      | Robust (Median / MAD)            |
+----------------------+-----------------------------+----------------------------------+
|  Location            | $\bar{x} = \frac{1}{N}\sum x_i$ | $\tilde{x} = \text{median}(X)$   |
|  Dispersion          | $s = \sqrt{\frac{\sum(x_i - \bar{x})^2}{N-1}}$ | $\text{MAD} = \text{median}(|X - \tilde{x}|)$ |
|  Breakdown Point     | **0%** (1 artifact fails it)| **50%** (Resistant to half noise)|
|  Asymptotic Scale    | $s$                         | $\hat{\sigma} = 1.4826 \times \text{MAD}$ |
+---------------------------------------------------------------------------------------+
```

### 1.1 The Median Absolute Deviation (MAD)
For a vector of scalar observations $\mathbf{x} = [x_1, x_2, \dots, x_N]^T$ recorded for person $i$ in context $c$:

$$\tilde{\mu}_{i, c} = \text{median}(\mathbf{x})$$

The raw Median Absolute Deviation is defined as:
$$\text{MAD}(\mathbf{x}) = \text{median}\big( |x_k - \tilde{\mu}_{i, c}| \big) \quad \text{for } k \in \{1, \dots, N\}$$

To render the MAD an unbiased, consistent estimator of the standard deviation $\sigma$ for a Gaussian distribution:
$$\hat{\sigma}_{i, c} = b \cdot \text{MAD}(\mathbf{x}) \quad \text{where } b = \frac{1}{\Phi^{-1}(0.75)} \approx 1.4826$$
where $\Phi^{-1}$ is the inverse cumulative distribution function of the standard normal distribution.

---

## 2. Context-Conditioned Standardized Deviation (Robust Z-Score)

Let the continuous physiological vector at time $t$ be $\mathbf{x}(t) \in \mathbb{R}^D$, and let $c(t) \in \mathcal{C}$ be the active context state. For each biometric channel $d \in \{1, \dots, D\}$:

$$z_{i, d}(t) = \frac{x_{i, d}(t) - \tilde{\mu}_{i, c(t), d}(t)}{\hat{\sigma}_{i, c(t), d}(t) + \epsilon}$$

Where:
- $x_{i, d}(t)$ is the instantaneous feature value (e.g., resting heart rate in bpm).
- $\tilde{\mu}_{i, c(t), d}(t)$ is the person's robust baseline expectation for context $c(t)$.
- $\hat{\sigma}_{i, c(t), d}(t)$ is the person's robust dispersion for context $c(t)$.
- $\epsilon > 0$ is a stability regularization constant (set to $0.001 \times \tilde{\mu}$) preventing division by zero during hyper-stable physiological states (such as deep Stage 3 NREM sleep).

### Interpretation of $z_{i, d}(t)$
- $|z| < 1.5$: Normal physiological variation within the person's typical range.
- $1.5 \le |z| < 2.5$: Mild-to-moderate context-adjusted deviation.
- $|z| \ge 2.5$: Clinically significant deviation for this individual ($p < 0.012$ under normality).

---

## 3. Gated Exponential Weighted Moving Baseline Adaptation

A static baseline fails to account for genuine physiological shifts (e.g., cardiovascular conditioning, deconditioning, healthy seasonal shifts, or gradual aging). However, naively updating the baseline during an acute health deterioration would **assimilate the pathological signal into normal**, effectively blinding the algorithm to the crisis.

### 3.1 The Gated EWMA Formulation
At each discrete baseline evaluation interval (e.g., daily at 04:00 AM for sleep, or rolling hourly):

$$\tilde{\mu}_{i, c, d}^{(t)} = (1 - \alpha) \cdot \tilde{\mu}_{i, c, d}^{(t-1)} + \alpha \cdot \bar{x}_{\text{clean}, d}(t) \quad \text{if } \Gamma_{\text{update}}(t) = 1$$
$$\tilde{\mu}_{i, c, d}^{(t)} = \tilde{\mu}_{i, c, d}^{(t-1)} \quad \text{if } \Gamma_{\text{update}}(t) = 0$$

Where $\alpha \in [0.01, 0.05]$ is the learning rate corresponding to an effective adaptation half-life of:
$$T_{1/2} = \frac{\ln(0.5)}{\ln(1 - \alpha)} \approx \frac{0.693}{\alpha} \approx 35 \text{ evaluation epochs (approx. 35 days)}$$

### 3.2 The Update Gating Function $\Gamma_{\text{update}}(t)$
The binary update gate $\Gamma_{\text{update}}(t) \in \{0, 1\}$ is governed by:

$$\Gamma_{\text{update}}(t) = \mathbb{I}\Big( \big(Q(t) \ge \tau_Q\big) \land \big(\max_k R_k(t) < \tau_{\text{freeze}}\big) \land \big(T_{\text{skin}}(t) < T_{\text{fever}}\big) \land \big(\text{Dev\_ID}(t) == \text{Dev\_ID}(t-1)\big) \Big)$$

Where:
- $Q(t) \ge \tau_Q$ ensures sensor quality is adequate ($Q \ge 0.60$).
- $\max_k R_k(t) < \tau_{\text{freeze}}$ freezes adaptation if Heart Failure, POTS, or Dehydration risk exceeds $0.65$.
- $T_{\text{skin}}(t) < 37.8^\circ\text{C}$ freezes adaptation during acute febrile infections.
- $\text{Dev\_ID}$ verification freezes adaptation if the user switches to a different physical wearable watch.

---

## 4. Condition-Specific Diagnostic Algorithms

### 4.1 POTS Active Stand Test Orthostatic Delta

The diagnostic signature for POTS is evaluated during transitions from supine/seated positions to upright standing:

```
[ Supine Baseline: -5 min to 0 min ] ──▶ [ Posture Shift at t0 ] ──▶ [ Upright Stand: 2 min to 10 min ]
      HR_supine = median(HR)                     (Delta HR)                 HR_stand = median(HR)
```

1. **Supine Baseline Heart Rate:**
   $$\text{HR}_{\text{supine}} = \text{median}\big( \{\text{HR}(\tau) \mid \tau \in [t_0 - 300\text{s}, t_0], \ \text{posture}(\tau) = \text{Supine}\} \big)$$
2. **Standing Heart Rate Window:**
   To account for the initial benign transient baroreflex spike (which occurs within the first 30–60 seconds of standing in healthy individuals), the standing evaluation window starts at $t_0 + 120\text{s}$ and extends through $t_0 + 600\text{s}$:
   $$\text{HR}_{\text{standing}} = \text{median}\big( \{\text{HR}(\tau) \mid \tau \in [t_0 + 120\text{s}, t_0 + 600\text{s}], \ \text{posture}(\tau) = \text{Standing}\} \big)$$
3. **Orthostatic Delta:**
   $$\Delta \text{HR}_{\text{ortho}}(t_0) = \text{HR}_{\text{standing}} - \text{HR}_{\text{supine}}$$
4. **POTS Screening Criterion:**
   $$\text{POTS\_Pattern}(t_0) = \begin{cases} 1 & \text{if } \Delta \text{HR}_{\text{ortho}}(t_0) \ge 30\text{ bpm} \land \text{MET}_{\text{standing}} < 2.0 \\ 0 & \text{otherwise} \end{cases}$$

---

### 4.2 Heart Failure Decompensation Trajectory Index

Heart failure decompensation is a multi-day progressive process. The trajectory score $S_{\text{HF}}(t)$ aggregates 4 normalized orthogonal biometric trends over a 7-day sliding window:

$$S_{\text{HF}}(t) = w_1 \cdot \overline{z}_{\text{HR, rest}}^{(7\text{d})} + w_2 \cdot \left(-\Delta \text{Steps}_{\text{trend}}^{(7\text{d})}\right) + w_3 \cdot \overline{z}_{\text{Sleep\_Frag}}^{(7\text{d})} + w_4 \cdot \left(-\overline{z}_{\text{RMSSD}}^{(7\text{d})}\right)$$

Where:
- $\overline{z}_{\text{HR, rest}}^{(7\text{d})}$ is the average resting heart rate deviation across the last 7 sleep periods.
- $-\Delta \text{Steps}_{\text{trend}}^{(7\text{d})}$ is the normalized negative slope of daily step counts (reflecting activity suppression).
- $\overline{z}_{\text{Sleep\_Frag}}^{(7\text{d})}$ is the deviation in nocturnal awakenings and sleep disruption.
- $-\overline{z}_{\text{RMSSD}}^{(7\text{d})}$ is the reduction in parasympathetic heart rate variability.
- Normalized weights: $w_1 = 0.35, w_2 = 0.25, w_3 = 0.20, w_4 = 0.20$.

The raw trajectory index is mapped to probability space via a calibrated sigmoid:
$$R_{\text{HF}}(t) = \frac{1}{1 + \exp\big(-(\beta_0 + \beta_1 S_{\text{HF}}(t))\big)}$$

---

### 4.3 Dehydration Fluid-Thermal Risk Formulation

Dehydration estimation integrates dynamic fluid balance modeling with physiological thermal strain:

1. **Estimated Fluid Loss Rate ($L_{\text{loss}}$ in mL/hour):**
   $$L_{\text{loss}}(t) = L_{\text{basal}} + \lambda_{\text{activity}} \cdot \max(0, \text{MET}(t) - 1.0) + \lambda_{\text{thermal}} \cdot \max(0, T_{\text{ambient}}(t) - 24.0)$$
   where $L_{\text{basal}} \approx 40\text{ mL/hr}$, $\lambda_{\text{activity}} \approx 150\text{ mL/hr/MET}$, and $\lambda_{\text{thermal}} \approx 60\text{ mL/hr/}^\circ\text{C}$.
2. **Cumulative Net Fluid Balance ($B_{\text{fluid}}$ in mL over 24 hours):**
   $$B_{\text{fluid}}(t) = \sum_{k} \text{Intake}_k - \int_{t-24\text{h}}^t L_{\text{loss}}(\tau) \, d\tau$$
3. **Fluid Deficit Ratio ($\text{FDR}$):**
   $$\text{FDR}(t) = \frac{\max(0, -B_{\text{fluid}}(t))}{\text{Total Body Water}} \quad \text{where TBW} \approx 0.60 \times \text{Weight}_{\text{kg}}$$
4. **Physiological Thermal Strain ($P_{\text{strain}}$):**
   $$P_{\text{strain}}(t) = \gamma_1 \cdot z_{\text{HR, rest}}(t) + \gamma_2 \cdot \max\big(0, T_{\text{skin}}(t) - \tilde{T}_{\text{skin, base}}\big) - \gamma_3 \cdot \Delta \text{EDA}_{\text{tonic}}(t)$$
5. **Composite Dehydration Risk:**
   $$R_{\text{Dehyd}}(t) = \sigma\big(\kappa_1 \cdot \text{FDR}(t) + \kappa_2 \cdot P_{\text{strain}}(t)\big)$$

---

## 5. Cross-Modal Attention Mathematical Formulation

In Layer 4, the three unimodal latent embeddings $\mathbf{h}_{\text{phys}} \in \mathbb{R}^d$, $\mathbf{h}_{\text{motion}} \in \mathbb{R}^d$, and $\mathbf{h}_{\text{context}} \in \mathbb{R}^d$ ($d=64$) are structured into an input token matrix:

$$\mathbf{H} = \begin{bmatrix} \mathbf{h}_{\text{phys}}^T \\ \mathbf{h}_{\text{motion}}^T \\ \mathbf{h}_{\text{context}}^T \end{bmatrix} \in \mathbb{R}^{3 \times d}$$

For a multi-head cross-attention layer with $h=4$ attention heads and head dimension $d_k = d/h = 16$:
$$\mathbf{Q}_i = \mathbf{H} \mathbf{W}_i^Q, \quad \mathbf{K}_i = \mathbf{H} \mathbf{W}_i^K, \quad \mathbf{V}_i = \mathbf{H} \mathbf{W}_i^V \quad \text{for } i \in \{1, \dots, h\}$$

The scaled dot-product attention for each head is:
$$\text{head}_i = \text{softmax}\left(\frac{\mathbf{Q}_i \mathbf{K}_i^T}{\sqrt{d_k}}\right) \mathbf{V}_i \in \mathbb{R}^{3 \times d_k}$$

The multi-head output is projected back to dimension $d$:
$$\text{MHA}(\mathbf{H}) = \text{Concat}\big(\text{head}_1, \dots, \text{head}_h\big) \mathbf{W}^O \in \mathbb{R}^{3 \times d}$$

Following residual addition and Layer Normalization:
$$\mathbf{H}_{\text{fused}} = \text{LayerNorm}\big(\mathbf{H} + \text{MHA}(\mathbf{H})\big)$$
A global average pooling vector $\bar{\mathbf{h}} = \frac{1}{3}\sum_{j=1}^3 \mathbf{H}_{\text{fused}}[j, :] \in \mathbb{R}^d$ forms the unified cross-modal patient representation.

---

## 6. Algorithmic Pseudocode Specifications

### Algorithm 1: Signal Quality Index (SQI) Computation
```python
def compute_signal_quality(ppg_raw, imu_accel, fs_ppg=25.0, fs_imu=50.0):
    """
    Computes window-level composite Signal Quality Index Q(t) in [0.0, 1.0].
    """
    # 1. Check for missing data
    missing_ratio = np.isnan(ppg_raw).sum() / len(ppg_raw)
    if missing_ratio > 0.20:
        return 0.0, False

    # 2. PPG Kurtosis and Skewness
    ppg_clean = ppg_raw[~np.isnan(ppg_raw)]
    mean_val = np.mean(ppg_clean)
    std_val = np.std(ppg_clean) + 1e-6
    kurt = np.mean(((ppg_clean - mean_val) / std_val) ** 4)
    skew = np.mean(((ppg_clean - mean_val) / std_val) ** 3)

    sqi_kurt = 1.0 if (1.5 <= kurt <= 5.0) else max(0.0, 1.0 - abs(kurt - 3.0) / 3.0)
    sqi_skew = 1.0 if (-0.5 <= skew <= 1.2) else max(0.0, 1.0 - abs(skew) / 2.0)
    sqi_ppg = (sqi_kurt + sqi_skew) / 2.0

    # 3. IMU Motion Interference Masking
    vm = np.sqrt(imu_accel[:, 0]**2 + imu_accel[:, 1]**2 + imu_accel[:, 2]**2)
    accel_var = np.var(vm)
    sqi_motion = max(0.0, min(1.0, 1.0 - (accel_var / 1.5)))

    # 4. Composite Quality
    Q = sqi_ppg * sqi_motion * (1.0 - missing_ratio)
    is_adequate = (Q >= 0.60)
    return float(Q), bool(is_adequate)
```

---

### Algorithm 2: Adaptive Personal Baseline Engine
```python
class AdaptiveBaselineEngine:
    def __init__(self, alpha=0.02, freeze_risk_threshold=0.65, freeze_temp_c=37.8):
        self.alpha = alpha
        self.freeze_risk_threshold = freeze_risk_threshold
        self.freeze_temp_c = freeze_temp_c
        self.baselines = {}  # (context_id, feature_name) -> {'median': val, 'mad': val}

    def compute_robust_z(self, value, context_id, feature_name):
        key = (context_id, feature_name)
        if key not in self.baselines:
            return 0.0  # Cold-start fallback
        med = self.baselines[key]['median']
        mad = self.baselines[key]['mad']
        sigma_hat = 1.4826 * mad
        epsilon = 0.001 * (abs(med) + 1.0)
        return (value - med) / (sigma_hat + epsilon)

    def update_baseline(self, new_value, context_id, feature_name, sqi, max_risk, skin_temp, device_unchanged):
        # Evaluate update gate
        gate = (
            (sqi >= 0.60) and
            (max_risk < self.freeze_risk_threshold) and
            (skin_temp < self.freeze_temp_c) and
            device_unchanged
        )
        if not gate:
            return  # Baseline frozen

        key = (context_id, feature_name)
        if key not in self.baselines:
            self.baselines[key] = {'median': new_value, 'mad': max(2.0, abs(new_value) * 0.1)}
        else:
            old_med = self.baselines[key]['median']
            # Gated exponential moving update
            self.baselines[key]['median'] = (1.0 - self.alpha) * old_med + self.alpha * new_value
```

---

### Algorithm 3: Conservative 4-Gate Decision Gating
```python
def evaluate_alert_gates(risk_score, confidence, sqi, persistence_count, condition_type):
    """
    Implements the conservative 4-Gate Safety Rule:
    Alert ONLY IF (Risk >= theta_r) AND (Conf >= theta_c) AND (SQI >= theta_q) AND (Persist >= tau_p)
    """
    THETA_RISK = 0.65
    THETA_CONF = 0.75
    THETA_SQI = 0.60

    # Condition-specific persistence requirements
    PERSISTENCE_THRESHOLDS = {
        'heart_failure': 1440,  # 24 hours (1440 minutes) of continuous elevation
        'pots': 3,              # 3 repeated standing episodes with delta >= 30 bpm
        'dehydration': 120      # 2 hours (120 minutes) of sustained thermal/fluid deficit
    }
    tau_p = PERSISTENCE_THRESHOLDS.get(condition_type, 60)

    # Individual gate evaluations
    gate_risk = (risk_score >= THETA_RISK)
    gate_conf = (confidence >= THETA_CONF)
    gate_sqi = (sqi >= THETA_SQI)
    gate_persist = (persistence_count >= tau_p)

    # 4-Gate Composite Rule
    all_gates_pass = gate_risk and gate_conf and gate_sqi and gate_persist

    if all_gates_pass:
        alert_level = 2  # Attention: Actionable Clinical Advisory
    elif (risk_score >= 0.40) or (gate_risk and not all_gates_pass):
        alert_level = 1  # Monitor: Trend held internally for clinical review
    else:
        alert_level = 0  # Normal: Routine passive tracking

    return {
        'alert_level': alert_level,
        'gates': {
            'risk_gate': bool(gate_risk),
            'confidence_gate': bool(gate_conf),
            'sqi_gate': bool(gate_sqi),
            'persistence_gate': bool(gate_persist)
        }
    }
```
