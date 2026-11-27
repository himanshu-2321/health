# Full Build Manual — Part C: ML Training, Synthetic Data & Evaluation Runbook

**Goal:** Prove personalization helps (A→B→C→D) without leakage, with FAR as primary endpoint.

**Architecture:** 4-stage ladder. Adopt D only if it beats C on AUPRC + lead time on same subject-holdout split.

**Tech Stack:** scikit-learn (RF, IsolationForest, One-Class SVM, Platt/Isotonic), PyTorch (LSTM-AE, BiGRU, MHA), focal loss γ=2.0 α=0.25.

**Spec:** `docs/04_DATASETS_SYNTHETIC`, `docs/05_ML_PIPELINE`, LINK-HF (Stehlik 2020), WESAD/PPG-DaLiA repos, Sabry 2022 (3386 min, 11 subjects).

## Global Constraints

- Subject-level GroupKFold. No patient in train+test. Chronological 14d calibrate / 14d prospective test. No tuning on holdout.
- Report N subjects, N events, N patient-days + 95% CIs. FAR = FP / patient-days, target `<0.2`. Accuracy never headline.
- LINK-HF numbers cited as: `76.0% sens @84.8% spec (10-day window, AUC 0.86); 87.5% sens @86.0% spec (event-specific, AUC 0.89); median 6.5d [IQR 4.2–13.7], mean 10.4d; n=100, 68.4±10.2y, 98% male veterans, chest patch VitalConnect/PhysIQ, 35 events (24 HF worsening)`. Always add limitations (male, HFrEF-majority, patch≠wrist, 5 events excluded for missing data, no treatment-change tested).

---

### Task 11: Stages A–D ladder

**Files:**
- Modify: `src/models/classical_benchmarks.py`, `src/models/deep_models.py`
- Create: `scripts/train_stage_b.py`, `scripts/train_stage_c.py`, `scripts/train_stage_d.py`
- Test: `tests/test_stages.py`

**Interfaces:**
- Consumes: `WindowedTelemetry + z-scores + labels (7-day HF horizon, stand labels, FDR labels)`
- Produces: calibrated `R in [0,1]` + `C in [0,1]` per head.

- [ ] **Step 1: Failing test**

```python
def test_stage_c_beats_population_on_far():
    # synthetic: HF drift +6bpm invisible to population (78bpm "normal") but z>2.5 personal
    from src.models.classical_benchmarks import population_rf_risk, personalized_iforest_risk
    assert personalized_iforest_risk < 1.0  # placeholder wiring
```

- [ ] **Step 2: Implement**

Stage A (rules): `tachy=(HR>100)`, `hypox=(SpO2<92)`, `inactive=(steps<2000)`. Count alerts/day — expect flood on exercise, miss on 58→78 HF drift.
Stage B (population): RF + IsolationForest on min-max/pop-z features. Expect masking (78bpm = average bin).
Stage C (personal, core): `z=(x-median)/(1.4826*MAD+eps)` → IsolationForest on z-space (normal clusters at 0, anomalies short path). Hypothesis H1: `>80% FAR drop` vs A/B — hypothesis, not claim.
Stage D (deep): 1D-CNN+LayerNorm phys/motion → MHA(h=4,d=64) → BiGRU 24h → 3×Sigmoid. Focal `L=-α(1-pt)^γ log(pt)`, `λ_HF/λ_POTS/λ_Dehyd` weights, Platt/Isotonic on val, Brier monitored.

- [ ] **Step 3: Loss + calibration snippet**

```python
import torch.nn.functional as F
def focal_loss(logits, targets, alpha=0.25, gamma=2.0):
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    pt = torch.exp(-bce); return float(((alpha*(1-pt)**gamma)*bce).mean())
# calibrate: sklearn.isotonic.IsotonicRegression or LogisticRegression on val logits
```

- [ ] **Step 4: Run** `pytest tests/test_stages.py -v` → PASS. - [ ] **Step 5: Commit** `feat: ABCD training ladder with focal loss`

### Task 12: Synthetic generator + schemas

**Files:**
- Create: `src/simulator/synthetic_generator.py`, `scenario_builder.py`
- Test: `tests/test_scenarios_a_to_f.py` (verbatim from 08 + lead-time asserts)

Generative math (verbatim): `HR_circ(t)=HRbase+A*cos(2π(t-φ)/1440)`, `HRbase~N(68,6)`, `A~N(10,2)`, `φ=840`; `HR_act=β_MET*(MET-1)`; HF Days15–21 `δ=min(15,2.5*(d-14))`, `steps*=max(0.35,1-0.10*(d-14))`; POTS `δ=35+10*sin(π(t-t0)/600)+N(0,2)` on stand MET<1.5; Dehyd `δ=8*FDR+0.5*max(0,Tamb-28)`.

| ID | State | Must produce |
|---|---|---|
| A Stable | HR 62–78, steps 8400, sleep 7.6h/1 wake, 2400mL, 22°C, Q 0.92 | R_HF 0.08, R_POTS 0.04, R_Dehyd 0.12 → L0 |
| B POTS | sup 65 → stand 104 (Δ39), MET1.2, dizzy, ×3/48h, Q0.88 | R_POTS 0.84 → L2 POTS-compatible |
| C Exercise | HR152 z+5.4, MET7.5 145spm, recover 25m, Q0.84 | R_HF 0.12 → L0 (MET suppress) |
| D Dehyd | 35.5°C, 600mL/14h, FDR3.8%, HR86 z+2.4 no fever, >3h, Q0.85 | R_Dehyd 0.76 → L2 |
| E HF | D1-2 HR58/8200 → D3-4 HR65/5500/2 wakes → D5-7 HR73 z+2.8/2100/-74%/4 wakes, Q0.90 | D3 R0.44 L1 → D5 R0.78 L2, lead ≥4d |
| F Artifact | 68→198 in 2s, K1.05 S-1.8, Q0.22 | L0 suppressed, flag POOR_QUALITY |

- [ ] **Step 1-5:** Write `build_scenario('A'..'F')` returning dicts the 08 pytest expects (`risk_hf/pots/dehyd, confidence, sqi, persistence, stand_hr_delta, hr_mean, met_mean, lead_time_days`). Run `pytest tests/test_scenarios_a_to_f.py -v` → 6 PASS. Commit `feat: synthetic A-F with ground-truth labels`.

DB DDL: copy verbatim the 5-table SQL from `04 §4` (`patients, telemetry_windows + idx_patient_time, patient_baselines UNIQUE(patient,ctx,feat), risk_predictions + idx_time, alerts + idx_patient`). `db_manager.py`: `get_conn()` sqlite/duckdb switch from config.

### Task 13: Metrics + reporting gate

**Files:**
- Create: `scripts/evaluate.py`, `docs/15_EVAL_TEMPLATE.md`
- Test: `tests/test_metrics.py`

Metrics (verbatim): Sens `TP/(TP+FN)`, Spec `TN/(TN+FP)`, PPV `TP/(TP+FP)`, AUROC (flattering if imbalanced), AUPRC (critical), FAR `FP/patient-days <0.2`, median lead `t_hosp - t_firstAlert` target `5–7d`, coverage `P(Q≥0.60|alert)`, Brier `mean((p-y)²)`.

- [ ] **Step 1: Failing test**

```python
def test_far_computed_per_patient_day():
    from scripts.evaluate import false_alerts_per_day
    assert false_alerts_per_day(fp=2, patient_days=20) == 0.1
```

- [ ] **Step 2-4:** Implement `evaluate.py` (GroupKFold + time split, bootstrap 95% CI, stratify by device if n allows). Gate: D ships only if `AUPRC_D > AUPRC_C` + `lead_D ≥ lead_C` with CIs non-overlapping or paired test p<0.05. Commit `feat: eval harness with FAR gate`.
