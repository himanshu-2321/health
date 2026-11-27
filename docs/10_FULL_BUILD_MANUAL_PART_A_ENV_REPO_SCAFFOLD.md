# Full Build Manual — Part A: Environment, Repo Scaffold & Global Config

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Scaffold a runnable `d:/projecttt/health/` repo from zero to `pytest -q` green and dashboard/API bootable.

**Architecture:** Local-first Python monorepo. FastAPI backend + Streamlit dashboard + SQLite/DuckDB storage. No cloud required for MTE/ETE demo. Synthetic generator unblocks all layers before any real watch pairing.

**Tech Stack:** Python 3.12+, Streamlit>=1.38, Plotly>=5.24, FastAPI>=0.112 + Uvicorn>=0.30, Pydantic v2>=2.8, NumPy>=1.26 / Pandas>=2.2 / SciPy>=1.14, SQLite + DuckDB>=1.0, scikit-learn>=1.5, torch>=2.4 CPU, shap>=0.46, pytest>=8.3.

**Spec:** `docs/00_MASTER_EXECUTIVE_SUMMARY_AND_ROADMAP.md` through `docs/09_CAPSTONE_ACADEMIC_REPORT_AND_VIVA_ALIGNMENT.md` + `books/Repo.pdf` (safety/burden source of truth). This plan argues from those specs.

## Global Constraints

- Python `3.12.x` only. Do not use 3.13 (torch/shap wheels unstable for student laptops).
- All thresholds copied verbatim from `config.yaml` in §3. No hardcoded `0.65`/`0.60` in code — import from config.
- Safety copy rule: UI/API text must say `elevated risk`, `persistent change from baseline`, `POTS-compatible orthostatic pattern`. NEVER `detected heart failure`, `diagnosed POTS`, `dehydrated`.
- Storage backend switchable via `system.storage_backend: sqlite | duckdb`. Default `sqlite` for viva laptops.
- Random seed `42` everywhere. Subject-level splits only. Accuracy never headline.
- File paths below are exact. Do not rename without updating API + dashboard + tests.

---

## Task 1: Python environment + dependencies

**Files:**
- Create: `requirements.txt`
- Create: `.gitignore`
- Test: `python --version` + `pip check`

**Interfaces:**
- Consumes: none
- Produces: reproducible env for Tasks 2–12

- [ ] **Step 1: Create requirements.txt**

```txt
# requirements.txt — pinned floors from 00_MASTER §3
streamlit>=1.38.0
plotly>=5.24.0
fastapi>=0.112.0
uvicorn>=0.30.0
pydantic>=2.8.0
numpy>=1.26.0
pandas>=2.2.0
scipy>=1.14.0
duckdb>=1.0.0
scikit-learn>=1.5.0
torch>=2.4.0
shap>=0.46.0
pytest>=8.3.0
pyyaml>=6.0
python-multipart>=0.0.9
```

- [ ] **Step 2: Create .gitignore**

```gitignore
__pycache__/
.venv/
data/*.db
data/*.duckdb
*.pyc
.streamlit/
```

- [ ] **Step 3: Create venv and install**

Run: `python -m venv .venv && .venv/Scripts/activate && pip install -r requirements.txt`
Expected: `pip check` → `No broken requirements found`

- [ ] **Step 4: Commit**

```bash
git add requirements.txt .gitignore
git commit -m "chore: add env pins and ignores"
```

## Task 2: Repo scaffold (exact tree)

**Files:**
- Create: `src/__init__.py`, `src/config.py`, `src/ingestion/__init__.py`, `src/ingestion/schema.py`, `src/ingestion/stream_handler.py`, `src/ingestion/data_loader.py`
- Create: `src/quality/__init__.py`, `src/quality/ppg_sqi.py`, `src/quality/imu_sqi.py`, `src/quality/quality_fusion.py`
- Create: `src/baseline/__init__.py`, `src/baseline/context_classifier.py`, `src/baseline/robust_stats.py`, `src/baseline/baseline_store.py`, `src/baseline/drift_manager.py`
- Create: `src/models/__init__.py`, `src/models/feature_extractor.py`, `src/models/encoders.py`, `src/models/attention_fusion.py`, `src/models/classical_benchmarks.py`, `src/models/deep_models.py`, `src/models/risk_heads.py`
- Create: `src/decision/__init__.py`, `src/decision/alert_gates.py`, `src/decision/alert_manager.py`, `src/decision/explainer.py`, `src/decision/natural_language.py`
- Create: `src/simulator/__init__.py`, `src/simulator/synthetic_generator.py`, `src/simulator/scenario_builder.py`
- Create: `src/database/__init__.py`, `src/database/db_manager.py`, `src/database/models.py`
- Create: `api/__init__.py`, `api/main.py`, `api/routes_ingest.py`, `api/routes_baseline.py`, `api/routes_screen.py`, `api/routes_scenarios.py`
- Create: `dashboard/app.py`, `dashboard/components/telemetry_view.py`, `dashboard/components/baseline_inspector.py`, `dashboard/components/risk_gauges.py`, `dashboard/components/gate_checker.py`, `dashboard/components/explanation_view.py`
- Create: `tests/test_sqi.py`, `tests/test_baseline.py`, `tests/test_risk_heads.py`, `tests/test_alert_gates.py`, `tests/test_scenarios_a_to_f.py`, `tests/test_api.py`
- Create: `config.yaml`, `run_dashboard.py`, `data/.gitkeep`

**Interfaces:**
- Consumes: Task 1 env
- Produces: importable packages (`import src.quality.ppg_sqi` works)

- [ ] **Step 1: Write failing import test**

```python
# tests/test_scaffold.py (temporary, delete after green)
def test_packages_importable():
    import src.ingestion.schema, src.quality.ppg_sqi, src.baseline.robust_stats
    import src.models.risk_heads, src.decision.alert_gates, api.main
    assert True
```

- [ ] **Step 2: Run to verify it fails**

Run: `pytest tests/test_scaffold.py -v`
Expected: FAIL with `ModuleNotFoundError`

- [ ] **Step 3: Scaffold via Python (Windows-safe, no bash mkdir chain)**

```python
# run once: python -c "import pathlib; ..."
import pathlib
root = pathlib.Path("d:/projecttt/health")
dirs = ["src/ingestion","src/quality","src/baseline","src/models","src/decision",
"src/simulator","src/database","api","dashboard/components","dashboard/pages",
"tests","data","docs/superpowers/plans"]
for d in dirs:
    (root/d).mkdir(parents=True, exist_ok=True)
    (root/d/"__init__.py").touch(exist_ok=True) if "src" in d or d=="api" else None
```

- [ ] **Step 4: Verify imports pass**

Run: `pytest tests/test_scaffold.py -v`
Expected: PASS (then delete `tests/test_scaffold.py`)

- [ ] **Step 5: Commit**

```bash
git add src api dashboard tests config.yaml run_dashboard.py
git commit -m "chore: scaffold 6-layer repo tree"
```

## Task 3: Master config.yaml (single source of truth)

**Files:**
- Create: `config.yaml`
- Modify: `src/config.py`
- Test: `tests/test_config.py`

**Interfaces:**
- Consumes: 00_MASTER §6
- Produces: `load_config() -> dict` used by every layer. No magic numbers elsewhere.

- [ ] **Step 1: Write failing config test**

```python
def test_config_loads_thresholds():
    from src.config import load_config
    c = load_config("config.yaml")
    assert c["alert_decision_gates"]["high_risk_threshold"] == 0.65
    assert c["signal_quality"]["min_sqi_threshold"] == 0.60
    assert c["personal_baseline"]["learning_rate_alpha"] == 0.02
```

- [ ] **Step 2: Run to verify fail**

Run: `pytest tests/test_config.py -v`
Expected: FAIL

- [ ] **Step 3: Write config.yaml (verbatim + unified SQI bounds — see 14_DOCS_ERROR_AUDIT)**

```yaml
system:
  project_name: "Personalized Multimodal AI Health Screening"
  version: "1.0.0"
  random_seed: 42
  environment: "development"
  storage_backend: "sqlite"
  db_path: "data/health_telemetry.db"

sensing:
  sampling_rate_hz: {ppg_raw: 25.0, imu_raw: 50.0, derived_hr: 1.0}
  window_size_seconds: 60
  aggregation_step_seconds: 30

signal_quality:
  min_sqi_threshold: 0.60
  kurtosis_accept: [1.5, 5.0]
  kurtosis_ideal: [2.0, 4.5]
  skewness_accept: [-0.5, 1.2]
  skewness_ideal: [0.0, 1.2]
  perfusion_min_percent: 0.2
  motion_acceleration_clip_g: 2.5
  motion_var_denominator: 1.5
  max_missing_ratio_in_window: 0.20

personal_baseline:
  warmup_days_required: 5
  robust_statistic: "median_mad"
  mad_scale_factor: 1.4826
  modified_z_factor: 0.6745
  epsilon_variance: 0.001
  learning_rate_alpha: 0.02
  freeze_rules: {freeze_on_fever_temp_c: 37.8, freeze_on_severe_risk: 0.65, freeze_on_low_sqi: 0.60}

context_bins:
  bins:
    - {id: 0, name: "Sleep", met_range: [0.8, 1.0], hours: [23, 7]}
    - {id: 1, name: "Resting_Supine", met_range: [1.0, 1.2], posture: "supine"}
    - {id: 2, name: "Sedentary_Sitting", met_range: [1.2, 1.5], posture: "sitting"}
    - {id: 3, name: "Active_Standing", met_range: [1.5, 2.5], posture: "standing"}
    - {id: 4, name: "Physical_Exertion", met_range: [2.5, 12.0], posture: "any"}

risk_heads:
  heart_failure: {lead_time_days: 7, threshold_risk: 0.65}
  pots: {active_stand_min_duration_s: 180, stand_hr_delta_threshold_bpm: 30, threshold_risk: 0.70}
  dehydration: {threshold_risk: 0.60}

alert_decision_gates:
  high_risk_threshold: 0.65
  confidence_threshold: 0.75
  adequate_sqi_threshold: 0.60
  persistence_windows: {heart_failure_windows: 1440, pots_windows: 3, dehydration_windows: 120}
  persistence_units: {heart_failure_windows: "minutes_24h", pots_windows: "episodes", dehydration_windows: "minutes_2h"}
  cooldown_hours: 6
```

- [ ] **Step 4: Write src/config.py**

```python
import yaml
def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)
```

- [ ] **Step 5: Run test**

Run: `pytest tests/test_config.py -v`
Expected: PASS

- [ ] **Step 6: Commit**

```bash
git add config.yaml src/config.py tests/test_config.py
git commit -m "feat: add master config single source of truth"
```

## Task 4: Boot checks (API + dashboard + tests)

**Files:**
- Create: `run_dashboard.py`, `api/main.py` (minimal hello first)

- [ ] **Step 1: Minimal FastAPI hello**

```python
# api/main.py
from fastapi import FastAPI
app = FastAPI(title="Multimodal AI Health Screening")
@app.get("/health")
def health(): return {"status": "ok"}
```

- [ ] **Step 2: Run boot checks**

Run: `uvicorn api.main:app --reload --port 8000`
Expected: `GET /health → 200 {"status":"ok"}`
Run: `pytest -q`
Expected: all scaffold tests PASS
Run: `streamlit run dashboard/app.py --server.headless true`
Expected: no import errors (empty app ok for Part A)

- [ ] **Step 3: Commit**

```bash
git add api/main.py run_dashboard.py
git commit -m "chore: minimal bootable api and dashboard"
```

**Done =** fresh clone → venv → `pytest -q` green → API `/health` 200 → Streamlit boots. Proceed to Part B (Layers 1–6 code spec).
