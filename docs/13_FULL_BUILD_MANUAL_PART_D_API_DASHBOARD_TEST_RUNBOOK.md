# Full Build Manual — Part D: API, Dashboard & Testing Runbook

**Goal:** Expose L1–L6 as REST + Streamlit inspection tool with A–F sandbox. Viva can click every gate.

**Architecture:** FastAPI service layer (`S_Ingest→S_SQI→DB`, `S_Base→DB`, `S_Screen→S_Base→S_Model→S_Gate→S_XAI→DB`, `S_Sim`) + Streamlit presentation (Plotly). All thresholds from config.

**Tech Stack:** FastAPI/Uvicorn, Pydantic v2, Streamlit, Plotly GO, pytest.

## Global Constraints

- Routes verbatim: `POST /api/v1/telemetry/ingest`, `POST /api/v1/screening/evaluate`, `GET /api/v1/baseline/{patient_id}`, `POST /api/v1/baseline/freeze`, `GET /api/v1/alerts/{patient_id}`, `POST /api/v1/scenarios/run`.
- Inference latency `<1.0s` per window (non-functional req, 09 Ch.3).
- Safety copy + audit log of suppressed alerts (silence inspectable).

---

### Task 14: FastAPI service + persistence

**Files:**
- Modify: `api/main.py`, `api/routes_ingest.py`, `routes_baseline.py`, `routes_screen.py`, `routes_scenarios.py`
- Create: `src/database/db_manager.py`, `models.py`
- Test: `tests/test_api.py`

**Interfaces:**
- Consumes: `RawTelemetryPacket / WindowedTelemetry`
- Produces: `ScreeningEvaluationResponse` (see Part B Task 5).

- [ ] **Step 1: Failing API test**

```python
def test_screen_evaluate_returns_gates():
    from fastapi.testclient import TestClient
    from api.main import app
    c = TestClient(app)
    r = c.post("/api/v1/screening/evaluate", json={
      "patient_id":"P1","timestamp":"2026-10-12T10:00:00","context_id":1,
      "hr_mean":73,"hr_min":70,"hr_max":76,"hrv_rmssd":28,"spo2_mean":97,
      "skin_temp_mean":36.6,"eda_mean":2.0,"step_count":100,"met_mean":1.1,
      "sqi_composite":0.90,"is_adequate_quality": True})
    assert r.status_code == 200 and "gates_passed" in r.json()
```

- [ ] **Step 2: Implement DDL (verbatim from 04 §4)**

```sql
CREATE TABLE IF NOT EXISTS patients(patient_id VARCHAR(64) PRIMARY KEY, age INTEGER NOT NULL, gender VARCHAR(16) NOT NULL, known_conditions TEXT, baseline_calibrated BOOLEAN DEFAULT 0, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP);
CREATE TABLE IF NOT EXISTS telemetry_windows(window_id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id VARCHAR(64) NOT NULL, timestamp TIMESTAMP NOT NULL, context_id INTEGER NOT NULL, heart_rate_mean REAL NOT NULL, heart_rate_min REAL, heart_rate_max REAL, hrv_rmssd REAL, spo2_mean REAL, skin_temp_mean REAL, eda_mean REAL, step_count REAL DEFAULT 0, met_mean REAL DEFAULT 1.0, posture_label VARCHAR(32), sqi_ppg REAL NOT NULL, sqi_motion REAL NOT NULL, sqi_composite REAL NOT NULL, is_adequate_quality BOOLEAN NOT NULL, FOREIGN KEY(patient_id) REFERENCES patients(patient_id));
CREATE INDEX IF NOT EXISTS idx_telemetry_patient_time ON telemetry_windows(patient_id, timestamp);
CREATE TABLE IF NOT EXISTS patient_baselines(baseline_id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id VARCHAR(64) NOT NULL, context_id INTEGER NOT NULL, feature_name VARCHAR(64) NOT NULL, robust_median REAL NOT NULL, robust_mad REAL NOT NULL, sample_count INTEGER DEFAULT 0, last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP, is_frozen BOOLEAN DEFAULT 0, UNIQUE(patient_id, context_id, feature_name), FOREIGN KEY(patient_id) REFERENCES patients(patient_id));
CREATE TABLE IF NOT EXISTS risk_predictions(prediction_id INTEGER PRIMARY KEY AUTOINCREMENT, window_id INTEGER NOT NULL, timestamp TIMESTAMP NOT NULL, risk_hf REAL NOT NULL, risk_pots REAL NOT NULL, risk_dehyd REAL NOT NULL, confidence_score REAL NOT NULL, top_shap_factors TEXT, FOREIGN KEY(window_id) REFERENCES telemetry_windows(window_id));
CREATE INDEX IF NOT EXISTS idx_predictions_time ON risk_predictions(timestamp);
CREATE TABLE IF NOT EXISTS alerts(alert_id INTEGER PRIMARY KEY AUTOINCREMENT, patient_id VARCHAR(64) NOT NULL, timestamp TIMESTAMP NOT NULL, condition_type VARCHAR(32) NOT NULL, alert_level INTEGER NOT NULL, gate_risk_passed BOOLEAN NOT NULL, gate_conf_passed BOOLEAN NOT NULL, gate_sqi_passed BOOLEAN NOT NULL, gate_persist_passed BOOLEAN NOT NULL, explanation_summary TEXT NOT NULL, acknowledged_by_user BOOLEAN DEFAULT 0, clinical_feedback TEXT, FOREIGN KEY(patient_id) REFERENCES patients(patient_id));
CREATE INDEX IF NOT EXISTS idx_alerts_patient ON alerts(patient_id, timestamp);
```

`db_manager.py`: `get_conn()` reads `system.storage_backend/db_path` from config. `ScreeningService.screen_window` verbatim from `06 §4.3` (z → predict → gates → SHAP+NLG).

- [ ] **Step 3: Run** `pytest tests/test_api.py -v` → PASS. - [ ] **Step 4: Commit** `feat: api routes with Pydantic contracts and DDL`

### Task 15: Streamlit dashboard (5 panels)

**Files:**
- Modify: `dashboard/app.py`
- Create: `dashboard/components/*.py`, `dashboard/pages/1_Live_Monitoring.py`, `2_Scenario_Simulator.py`, `3_Model_Benchmarks.py`
- Test: manual click-through checklist (no unit test for pixels)

Layout (verbatim 07 wireframe): header `PATIENT-042 [Sync:OK]` → status banner L0/L1/L2 + SQI + context → Panel1 telemetry (HR + `median±2σ̂` envelope, orange z>2 red z>3; steps bar + posture ribbon blue/purple/yellow/green; temp+EDA) → Panel2 tri-gauges (green<40 amber40–65 red>65 + confidence sub-bar) → Panel3 4-gate cards → Panel4 XAI (SHAP waterfall + NLG) → Panel5 sandbox (A–F selector + Run + Reset).

- [ ] **Step 1: App shell**

```python
import streamlit as st
from src.simulator.scenario_builder import build_scenario
from src.decision.alert_gates import evaluate_alert_gates
st.set_page_config(page_title="Multimodal AI Health Screening", layout="wide")
st.markdown("<style>.metric-card{background:#1E2530;border-radius:8px;padding:15px;border-left:4px solid #00D4B2}</style>", unsafe_allow_html=True)
st.title("Personalized Multimodal AI Health-Risk Screening")
st.caption("Continuous Wearable Telemetry * Adaptive Baselines * Multimodal Fusion * Conservative Safety Gating")
scenario = st.sidebar.selectbox("Select Test Scenario", ["A: Stable","B: POTS","C: Exercise","D: Dehydration","E: HF","F: Artifact"])
```

- [ ] **Step 2-4:** `telemetry_view.py` (Plotly `go.Figure` synced x), `risk_gauges.py` (`go.Indicator` mode gauge+number), `gate_checker.py` (4 cards PASS/FAIL + badge), `explanation_view.py` (SHAP bar + NLG text), `baseline_inspector.py` (ctx + z table). Pages: Live (header+panels1-4+persistence strip+manual entry form for vitals/posture/symptoms/intake+audit log), Simulator (scenario runner), Benchmarks (A/B/C/D FAR + lead-time bars).
- [ ] **Step 5: Click gate:** A→L0, B→L2 POTS, C→L0, D→L2 Dehyd, E→L1→L2 5.5d, F→L0 suppressed + `POOR_SIGNAL_QUALITY_ARTIFACT` in audit log. Commit `feat: dashboard with 5 panels and sandbox`.

### Task 16: Full pytest gate + runbook

**Files:**
- Modify: all `tests/test_*.py`
- Create: `run_dashboard.py`

```python
# run_dashboard.py
import subprocess, sys
sys.exit(subprocess.call(["streamlit","run","dashboard/app.py"]))
```

Runbook:
```
pytest -q                       # expect 30+ PASS
uvicorn api.main:app --reload   # GET /health 200
streamlit run dashboard/app.py  # click A–F
```

- [ ] **Steps:** Write missing `test_baseline` (freeze on fever/risk/low-Q/device swap), `test_risk_heads` (HF weights sum 1.0, POTS MET suppress, dehyd FDR), `test_api` (ingest→screen→alerts roundtrip). Run `pytest -q` → green. Commit `test: full A-F and api gates green`.

**Done =** API + dashboard + `pytest -q` green on synthetic A–F. Next: error audit fixes + viva pack.
