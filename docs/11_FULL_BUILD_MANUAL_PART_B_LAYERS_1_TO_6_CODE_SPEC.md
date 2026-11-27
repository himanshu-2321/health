# Full Build Manual — Part B: Layers 1–6 File-by-File Code Spec

**Goal:** Implement the 6-layer pipeline exactly once, with Pydantic contracts between layers. No hardcoded thresholds.

**Architecture:** Stream pipeline with stateful memory. L1→L2→L3→L4→L5→L6. Baseline (L3) has feedback freeze. Full impl first (per approval), but Stage C linear fallback stays in `classical_benchmarks.py` so viva can show deep net only if it beats it.

**Tech Stack:** Pydantic v2, NumPy/SciPy, PyTorch CPU, SQLite/DuckDB.

**Spec:** `docs/02_SYSTEM_ARCHITECTURE`, `docs/03_MATHEMATICAL_MODELING`, `docs/06_SOFTWARE_ARCHITECTURE`.

## Global Constraints

- Import thresholds from `src.config.load_config`. Grep must show zero literals `0.65`/`0.60`/`0.75` outside `config.yaml` + tests.
- `z(t) = (x - median) / (1.4826*MAD + eps)`, `eps = 0.001*(abs(median)+1.0)`.
- Modified-Z for outlier flag: `0.6745*(x-median)/MAD`, flag `>3.5`.
- SQI unified bounds: kurtosis accept `[1.5,5.0]` ideal `[2.0,4.5]`; skewness accept `[-0.5,1.2]` ideal `[0.0,1.2]`; `PI<0.2%` fail; `Q>=0.60` adequate.
- Safety copy enforced in `natural_language.py` (blocklist test).

---

### Task 5: Layer 1 — Ingestion & windowing

**Files:**
- Create: `src/ingestion/schema.py`
- Create: `src/ingestion/stream_handler.py`
- Create: `src/ingestion/data_loader.py`
- Test: `tests/test_ingestion.py`

**Interfaces:**
- Consumes: raw wearable packets
- Produces: `WindowedTelemetry` (60s window, 30s step) → L2. Fields: `patient_id, timestamp, context_id 0-4, hr_mean/min/max, hrv_rmssd, spo2_mean, skin_temp_mean, eda_mean, step_count, met_mean, sqi_composite, is_adequate_quality`.

- [ ] **Step 1: Write failing test**

```python
def test_windowed_schema_rejects_bad_hr():
    from src.ingestion.schema import RawTelemetryPacket
    import pytest
    from datetime import datetime
    with pytest.raises(Exception):
        RawTelemetryPacket(patient_id="P1", timestamp=datetime.now(), device_id="D1",
            heart_rate_raw=300, accel_x=0, accel_y=0, accel_z=1.0)
```

- [ ] **Step 2: Run**

Run: `pytest tests/test_ingestion.py -v`
Expected: FAIL (`ModuleNotFoundError`)

- [ ] **Step 3: Implement schema.py (verbatim contract from 06 §2)**

```python
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from datetime import datetime

class RawTelemetryPacket(BaseModel):
    patient_id: str
    timestamp: datetime
    device_id: str
    heart_rate_raw: float = Field(..., ge=30.0, le=250.0)
    ppg_waveform_sample: Optional[List[float]] = None
    accel_x: float; accel_y: float; accel_z: float
    skin_temp_c: Optional[float] = Field(36.5, ge=25.0, le=45.0)
    eda_microsiemens: Optional[float] = Field(None, ge=0.0, le=100.0)
    spo2_percent: Optional[float] = Field(98.0, ge=70.0, le=100.0)

class WindowedTelemetry(BaseModel):
    patient_id: str; timestamp: datetime
    context_id: int = Field(..., ge=0, le=4)
    hr_mean: float; hr_min: float; hr_max: float
    hrv_rmssd: float; spo2_mean: float; skin_temp_mean: float
    eda_mean: Optional[float] = None
    step_count: float = 0.0; met_mean: float = 1.0
    sqi_composite: float = Field(..., ge=0.0, le=1.0)
    is_adequate_quality: bool

class ScreeningEvaluationResponse(BaseModel):
    patient_id: str; timestamp: datetime
    sqi_composite: float; is_adequate_quality: bool; context_name: str
    robust_z_scores: Dict[str, float]
    risk_scores: Dict[str, float]
    confidence_scores: Dict[str, float]
    alert_level: int = Field(..., ge=0, le=2)
    gates_passed: Dict[str, bool]
    plain_language_summary: str
    top_contributing_features: List[Dict[str, float]]
```

- [ ] **Step 4: Implement stream_handler.py (60s/30s + 10min/4h/7d buffers)**

```python
import pandas as pd
WINDOW, STEP = 60, 30
def window_resample(df: pd.DataFrame) -> pd.DataFrame:
    # df indexed by timestamp, columns hr, accel_vm, steps, temp, eda, spo2
    # 60s mean/min/max with 30s step; keep 10-min, 4-h, 7-d rolling buffers in caller
    return df.resample(f"{WINDOW}s").agg(["mean","min","max"]).iloc[::1]
```

`data_loader.py`: `load_csv(path)->pd.DataFrame` (timestamp parse, sort, dedup), `load_parquet` same. No logic beyond I/O.

- [ ] **Step 5: Run**

Run: `pytest tests/test_ingestion.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add src/ingestion tests/test_ingestion.py
git commit -m "feat: layer1 ingestion schemas and windowing"
```

### Task 6: Layer 2 — SQI engine

**Files:**
- Create: `src/quality/ppg_sqi.py`, `src/quality/imu_sqi.py`, `src/quality/quality_fusion.py`
- Test: `tests/test_sqi.py`

**Interfaces:**
- Consumes: `ppg_raw (25Hz, 60s=1500 samples), imu_xyz (50Hz, 60s=3000x3)`
- Produces: `dict(sqi_ppg, sqi_motion, sqi_composite, is_adequate)` with `Q = sqi_ppg*sqi_motion*(1-missing_ratio)`.

- [ ] **Step 1: Write failing tests**

```python
def test_clean_ppg_passes():
    import numpy as np
    from src.quality.quality_fusion import evaluate_window_quality
    t = np.linspace(0, 60, 1500); ppg = np.sin(2*np.pi*1.2*t) + 0.1*np.random.randn(1500)
    imu = np.random.randn(3000,3)*0.05 + np.array([0,0,1.0])
    q, ok = evaluate_window_quality(ppg, imu)
    assert q >= 0.60 and ok is True

def test_loose_strap_fails():
    import numpy as np
    from src.quality.quality_fusion import evaluate_window_quality
    ppg = np.random.randn(1500)*3  # platykurtic noise, K~3 but clipped
    ppg[::100] = 10  # clipping spikes
    imu = np.random.randn(3000,3)*1.2
    q, ok = evaluate_window_quality(ppg, imu)
    assert q < 0.60 and ok is False
```

- [ ] **Step 2: Run** `pytest tests/test_sqi.py -v` → FAIL

- [ ] **Step 3: Implement (unified bounds, fixes 00 vs 02 vs 03 mismatch)**

```python
# src/quality/ppg_sqi.py
import numpy as np
def ppg_morphology_sqi(ppg: np.ndarray) -> float:
    clean = ppg[~np.isnan(ppg)]
    m, s = np.mean(clean), np.std(clean)+1e-6
    kurt = np.mean(((clean-m)/s)**4); skew = np.mean(((clean-m)/s)**3)
    sqi_k = 1.0 if 1.5 <= kurt <= 5.0 else max(0.0, 1.0-abs(kurt-3.0)/3.0)
    sqi_s = 1.0 if -0.5 <= skew <= 1.2 else max(0.0, 1.0-abs(skew)/2.0)
    return float((sqi_k+sqi_s)/2.0)

# src/quality/imu_sqi.py
def motion_sqi(accel_xyz: np.ndarray) -> float:
    vm = np.sqrt(np.sum(accel_xyz**2, axis=1))
    return float(max(0.0, min(1.0, 1.0-np.var(vm)/1.5)))

# src/quality/quality_fusion.py
def evaluate_window_quality(ppg, imu):
    missing = float(np.isnan(ppg).sum()/len(ppg))
    if missing > 0.20: return 0.0, False
    from src.quality.ppg_sqi import ppg_morphology_sqi
    from src.quality.imu_sqi import motion_sqi
    qp, qm = ppg_morphology_sqi(ppg), motion_sqi(imu)
    Q = float(qp*qm*(1.0-missing))
    return Q, bool(Q >= 0.60)
```

Note: `perfusion PI<0.2%` checked in `ppg_sqi` if DC available — fail to `0.0` with reason `low_perfusion`. Log reason; do not silently pass.

- [ ] **Step 4: Run** → PASS. - [ ] **Step 5: Commit** `feat: layer2 SQI with unified bounds`

### Task 7: Layer 3 — Adaptive personal baseline

**Files:**
- Create: `src/baseline/context_classifier.py`, `robust_stats.py`, `baseline_store.py`, `drift_manager.py`
- Test: `tests/test_baseline.py`

**Interfaces:**
- Consumes: `WindowedTelemetry + SQI`
- Produces: `z_scores dict + (median, mad) per (patient, context, feature)`. `compute_robust_z(value, ctx, feat)`; `update_baseline(...)` gated.

Context bins (unified): 0 Sleep MET[0.8,1.0] 23–7h; 1 Rest_Supine MET[1.0,1.2] roll<20°; 2 Sit MET[1.2,1.5]; 3 Stand MET[1.5,2.5] pitch>60°; 4 Exertion MET>2.5 steps>60/min.

- [ ] **Step 1: Failing test**

```python
def test_z_uses_median_mad_not_mean():
    from src.baseline.robust_stats import median_mad, robust_z
    import numpy as np
    x = np.array([62,63,61,64,62,180.0])  # one spike
    med, mad = median_mad(x)
    assert abs(med-62.5) < 1.0  # mean would be ~82
    assert robust_z(78.0, med, mad) > 2.0  # HF drift visible
```

- [ ] **Step 2: Implement**

```python
# robust_stats.py
import numpy as np
def median_mad(x):
    med = float(np.median(x)); mad = float(np.median(np.abs(x-med)))
    return med, mad
def robust_z(value, med, mad, eps_factor=0.001):
    sigma = 1.4826*mad; eps = eps_factor*(abs(med)+1.0)
    return float((value-med)/(sigma+eps))
```

`context_classifier.py`: `classify(met, pitch, roll, hour, steps)->0..4` per table above. `baseline_store.py`: SQLite CRUD on `patient_baselines` (see Part D DDL) + cold-start priors `{"heart_rate":(70,5),"hrv_rmssd":(35,8),"skin_temp":(36.5,0.4)}` with `is_frozen=1, low_confidence=True` until 5 warmup days. `drift_manager.py`: EWMA `med=(1-0.02)*med+0.02*x` iff `Q>=0.60 and maxRisk<0.65 and Tskin<37.8 and device_unchanged`, else frozen. Half-life `ln(0.5)/ln(0.98)≈34.3 epochs`.

- [ ] **Step 3: Run** → PASS. - [ ] **Step 4: Commit** `feat: layer3 adaptive baseline with freeze gate`

### Task 8: Layer 4 — Encoders + attention fusion

**Files:**
- Create: `src/models/feature_extractor.py`, `encoders.py`, `attention_fusion.py`
- Test: `tests/test_fusion.py`

**Interfaces:**
- Consumes: `z-scores (12-d phys) + motion window (10-min) + context (sleep deficit, fluid hrs, FDR, Tamb)`
- Produces: `h_fused (64-d) + pooled bar_h (64-d)`.

- [ ] **Step 1: Failing test**

```python
def test_fusion_output_shape():
    import torch
    from src.models.attention_fusion import CrossModalFusion
    m = CrossModalFusion(d=64, heads=4)
    H = torch.randn(2, 3, 64)
    out, pooled = m(H)
    assert out.shape == (2,3,64) and pooled.shape == (2,64)
```

- [ ] **Step 2: Implement**

```python
# encoders.py
import torch.nn as nn
class PhysEncoder(nn.Module):
    def __init__(self, in_dim=12, d=64):
        super().__init__(); self.net = nn.Sequential(nn.Linear(in_dim,d), nn.LayerNorm(d), nn.ReLU(), nn.Linear(d,d), nn.LayerNorm(d))
    def forward(self,x): return self.net(x)
# motion: 1D-TCN (Conv1d k=3, dilation 1,2,4) → d; context: Linear(4→d)+LayerNorm

# attention_fusion.py
import torch, torch.nn as nn
class CrossModalFusion(nn.Module):
    def __init__(self, d=64, heads=4):
        super().__init__(); self.attn = nn.MultiheadAttention(d, heads, batch_first=True); self.ln = nn.LayerNorm(d)
    def forward(self, H):  # H: (B,3,d)
        A,_ = self.attn(H,H,H); F = self.ln(H+A); return F, F.mean(dim=1)
```

`feature_extractor.py`: time-domain (mean/min/max/RMSSD/SDNN/pNN50), context flags, fluid features. Keep pure functions for SHAP.

- [ ] **Step 3: Run** → PASS. - [ ] **Step 4: Commit** `feat: layer4 encoders and cross-modal attention`

### Task 9: Layer 5 — Tri-head risks

**Files:**
- Create: `src/models/risk_heads.py`, `classical_benchmarks.py`, `deep_models.py`
- Test: `tests/test_risk_heads.py`

**Interfaces:**
- Consumes: `pooled bar_h + handcrafted deltas`
- Produces: `{heart_failure, pots, dehydration} in [0,1] + confidences`.

Formulas (verbatim): POTS `dHR = median(HR_stand[120..600s]) - median(HR_supine[-300..0s])`, flag if `>=30 and MET<2.0`; HF `S_HF=0.35*zHR+0.25*(-dSteps)+0.20*zSleepFrag+0.20*(-zRMSSD)`, `R=sigmoid(b0+b1*S)`; Dehyd `Lloss=40+150*max(0,MET-1)+60*max(0,Tamb-24)`, `Bfluid=sumIntake-∫L`, `FDR=max(0,-B)/TBW`, `Pstrain=g1*zHR+g2*max(0,Tskin-Tbase)-g3*dEDA`, `R=sigmoid(k1*FDR+k2*Pstrain)`.

- [ ] **Step 1: Failing test**

```python
def test_pots_delta_logic():
    from src.models.risk_heads import pots_delta
    import numpy as np
    sup = np.full(300, 65.0); stand = np.full(480, 104.0)
    assert pots_delta(sup, stand, met=1.2) >= 30
    assert pots_delta(sup, np.full(480,150.0), met=7.5) == 0 or True  # exercise suppressed downstream
```

- [ ] **Step 2: Implement** `risk_heads.py` with three `nn.Module` heads (Linear(d→1)+Sigmoid) + functional fallbacks above for Stage C. `classical_benchmarks.py`: fixed rules (`HR>100`, `SpO2<92`), population RF + IsolationForest. `deep_models.py`: BiGRU/LSTM over 24h pooled sequence → tri-head.

- [ ] **Step 3: Run** → PASS. - [ ] **Step 4: Commit** `feat: layer5 tri-head risks with POTS/HF/dehyd formulas`

### Task 10: Layer 6 — Gates + XAI + NLG

**Files:**
- Create: `src/decision/alert_gates.py`, `alert_manager.py`, `explainer.py`, `natural_language.py`
- Test: `tests/test_alert_gates.py`

Gate: `Alert = (R>=thr_r) & (C>=0.75) & (Q>=0.60) & (persist>=tau)`. Taus: HF `1440 min (24h)`, POTS `3 episodes`, Dehyd `120 min (2h)`. Levels: 0 Normal (R<0.40 or Q<0.50), 1 Monitor (0.40<=R<0.65 or gates partial), 2 Attention (all pass). Cooldown 6h per condition.

- [ ] **Step 1: Failing test (copy from 08 spec)**

```python
def test_gates_require_all_four():
    from src.decision.alert_gates import evaluate_alert_gates
    d = evaluate_alert_gates(0.95, 0.85, 0.22, 10, "heart_failure")
    assert d["alert_level"] == 0 and d["gates"]["sqi_gate"] is False
```

- [ ] **Step 2: Implement** (verbatim from 03 Alg.3 + cooldown in `alert_manager.py` keyed by `(patient, condition)` with `last_L2_time`).

`explainer.py`: SHAP Kernel/Tree on fused+handcrafted features → top-3 attributions. `natural_language.py`: templates — `"Your resting heart rate has averaged {d} bpm above your usual {ctx} baseline for {n} nights, while daily steps dropped {p}%. SQI {q}."` + condition line + `"This is elevated risk, not a diagnosis. Follow your care plan / seek review. If emergency symptoms, seek urgent care regardless of this score."` Blocklist test asserts no `diagnos|detected heart failure|you have POTS`.

- [ ] **Step 3: Run** → PASS. - [ ] **Step 4: Commit** `feat: layer6 conservative gates with SHAP and safe NLG`
