# Software Architecture & Backend API Implementation Specification

## 1. Production-Grade Micro-Module Architecture

The backend application is architected around **FastAPI**, **Pydantic v2**, and modular Python service classes designed for local execution or edge edge-compute deployment (such as a local clinician workstation or on-device companion app).

```mermaid
graph TD
    Client["Client / Wearable / Streamlit UI"]

    subgraph FastAPI_Backend [FastAPI Application Layer (api/main.py)]
        RouterIngest["/api/v1/telemetry/ingest"]
        RouterBase["/api/v1/baseline"]
        RouterScreen["/api/v1/screening/evaluate"]
        RouterScenarios["/api/v1/scenarios/run"]
        RouterAlerts["/api/v1/alerts"]
    end

    subgraph Service_Core [Service Layer (src/)]
        S_Ingest["IngestionService (src/ingestion/)"]
        S_SQI["SQIService (src/quality/)"]
        S_Base["BaselineEngine (src/baseline/)"]
        S_Model["FusionModelService (src/models/)"]
        S_Gate["AlertDecisionEngine (src/decision/)"]
        S_XAI["ExplainabilityService (src/decision/)"]
        S_Sim["ScenarioSimulator (src/simulator/)"]
    end

    subgraph Data_Layer [Persistence Layer (data/)]
        DB[(SQLite / DuckDB Storage Engine)]
    end

    Client --> RouterIngest
    Client --> RouterBase
    Client --> RouterScreen
    Client --> RouterScenarios
    Client --> RouterAlerts

    RouterIngest --> S_Ingest
    S_Ingest --> S_SQI
    S_SQI --> DB

    RouterBase --> S_Base
    S_Base --> DB

    RouterScreen --> S_Base
    RouterScreen --> S_Model
    S_Model --> S_Gate
    S_Gate --> S_XAI
    S_Gate --> DB

    RouterScenarios --> S_Sim
```

---

## 2. Pydantic v2 Data Contracts and Schemas

All data entering or leaving the backend system is strictly typed and validated using Pydantic v2:

```python
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
from datetime import datetime

class RawTelemetryPacket(BaseModel):
    patient_id: str = Field(..., description="Unique anonymized patient identifier")
    timestamp: datetime = Field(..., description="ISO-8601 sample collection timestamp")
    device_id: str = Field(..., description="Hardware device UUID to detect swaps")
    heart_rate_raw: float = Field(..., ge=30.0, le=250.0, description="Instantaneous pulse rate in bpm")
    ppg_waveform_sample: Optional[List[float]] = Field(None, description="Raw PPG optical waveform snippet")
    accel_x: float = Field(..., description="X-axis acceleration in g")
    accel_y: float = Field(..., description="Y-axis acceleration in g")
    accel_z: float = Field(..., description="Z-axis acceleration in g")
    skin_temp_c: Optional[float] = Field(36.5, ge=25.0, le=45.0, description="Skin temperature in Celsius")
    eda_microsiemens: Optional[float] = Field(None, ge=0.0, le=100.0, description="Skin conductance")
    spo2_percent: Optional[float] = Field(98.0, ge=70.0, le=100.0, description="Peripheral SpO2 percentage")

class WindowedTelemetry(BaseModel):
    patient_id: str
    timestamp: datetime
    context_id: int = Field(..., ge=0, le=4, description="0: Sleep, 1: Rest_Supine, 2: Sit, 3: Stand, 4: Active")
    hr_mean: float
    hr_min: float
    hr_max: float
    hrv_rmssd: float
    spo2_mean: float
    skin_temp_mean: float
    eda_mean: Optional[float] = None
    step_count: float = 0.0
    met_mean: float = 1.0
    sqi_composite: float = Field(..., ge=0.0, le=1.0)
    is_adequate_quality: bool

class ScreeningEvaluationResponse(BaseModel):
    patient_id: str
    timestamp: datetime
    sqi_composite: float
    is_adequate_quality: bool
    context_name: str
    robust_z_scores: Dict[str, float]
    risk_scores: Dict[str, float]  # {'heart_failure': 0.72, 'pots': 0.15, 'dehydration': 0.22}
    confidence_scores: Dict[str, float]
    alert_level: int = Field(..., ge=0, le=2, description="0: Normal, 1: Monitor, 2: Attention")
    gates_passed: Dict[str, bool]
    plain_language_summary: str
    top_contributing_features: List[Dict[str, float]]
```

---

## 3. RESTful API Endpoints Specification

### 3.1 Endpoint Index

| Method | Route | Request Body | Response Body | Description |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/api/v1/telemetry/ingest` | `RawTelemetryPacket` | `Dict[str, Any]` | Ingests real-time sample, evaluates SQI, stores in rolling buffer. |
| `POST` | `/api/v1/screening/evaluate` | `WindowedTelemetry` | `ScreeningEvaluationResponse` | Executes the 6-layer screening pipeline on a window epoch. |
| `GET` | `/api/v1/baseline/{patient_id}` | None (Path Param) | `Dict[str, Any]` | Retrieves calibrated baseline profiles across all 5 context bins. |
| `POST` | `/api/v1/baseline/freeze` | `{'patient_id': str, 'freeze': bool}` | `Dict[str, str]` | Manually or programmatically freeze/unfreeze baseline updates. |
| `GET` | `/api/v1/alerts/{patient_id}` | Query Params (`min_level`) | `List[AlertPayload]` | Queries active Level 1 and Level 2 clinical alerts. |
| `POST` | `/api/v1/scenarios/run` | `{'scenario_id': 'A'\|'B'\|'C'\|'D'\|'E'\|'F'}` | `ScenarioRunResult` | Simulates synthetic scenario and returns multi-signal trajectory. |

---

## 4. Service Layer Class Implementation Contracts

### 4.1 Ingestion & Quality Service (`SQIService`)
```python
import numpy as np

class SQIService:
    def evaluate_window_quality(self, ppg_samples: np.ndarray, accel_xyz: np.ndarray) -> dict:
        if len(ppg_samples) == 0:
            return {"sqi_composite": 0.0, "is_adequate": False}
        
        # 1. Kurtosis calculation
        mean_p = np.mean(ppg_samples)
        std_p = np.std(ppg_samples) + 1e-6
        kurt = np.mean(((ppg_samples - mean_p) / std_p) ** 4)
        sqi_kurt = 1.0 if (1.5 <= kurt <= 5.0) else max(0.0, 1.0 - abs(kurt - 3.0) / 3.0)

        # 2. Accelerometer motion energy
        vm = np.sqrt(np.sum(accel_xyz ** 2, axis=1))
        motion_var = np.var(vm)
        sqi_motion = max(0.0, min(1.0, 1.0 - (motion_var / 1.5)))

        composite = float(sqi_kurt * sqi_motion)
        return {
            "sqi_ppg": float(sqi_kurt),
            "sqi_motion": float(sqi_motion),
            "sqi_composite": composite,
            "is_adequate": (composite >= 0.60)
        }
```

### 4.2 Baseline Engine Service (`BaselineEngine`)
```python
class BaselineEngine:
    def __init__(self, db_conn):
        self.db = db_conn

    def get_baseline(self, patient_id: str, context_id: int, feature: str) -> tuple:
        cursor = self.db.cursor()
        cursor.execute(
            "SELECT robust_median, robust_mad FROM patient_baselines WHERE patient_id=? AND context_id=? AND feature_name=?",
            (patient_id, context_id, feature)
        )
        row = cursor.fetchone()
        if row:
            return float(row[0]), float(row[1])
        # Default cold-start population priors
        DEFAULTS = {"heart_rate": (70.0, 5.0), "hrv_rmssd": (35.0, 8.0), "skin_temp": (36.5, 0.4)}
        return DEFAULTS.get(feature, (0.0, 1.0))

    def compute_z_score(self, patient_id: str, context_id: int, feature: str, value: float) -> float:
        med, mad = self.get_baseline(patient_id, context_id, feature)
        sigma = 1.4826 * mad
        eps = 0.001 * (abs(med) + 1.0)
        return float((value - med) / (sigma + eps))
```

### 4.3 Screening & Decision Service (`ScreeningService`)
```python
class ScreeningService:
    def __init__(self, baseline_engine, model_engine, alert_engine, xai_engine):
        self.baseline_engine = baseline_engine
        self.model_engine = model_engine
        self.alert_engine = alert_engine
        self.xai_engine = xai_engine

    def screen_window(self, window_data: WindowedTelemetry) -> dict:
        # 1. Compute personal deviations
        z_hr = self.baseline_engine.compute_z_score(
            window_data.patient_id, window_data.context_id, "heart_rate", window_data.hr_mean
        )
        z_scores = {"heart_rate_z": z_hr}

        # 2. Model inference
        risk_scores, conf_scores = self.model_engine.predict_risks(window_data, z_scores)

        # 3. Decision gating
        decision = self.alert_engine.evaluate_gates(
            risk_scores, conf_scores, window_data.sqi_composite, window_data.patient_id
        )

        # 4. Generate SHAP & natural language explanation
        explanation = self.xai_engine.generate_explanation(
            window_data, z_scores, risk_scores, decision["alert_level"]
        )

        return {
            "patient_id": window_data.patient_id,
            "timestamp": window_data.timestamp,
            "sqi_composite": window_data.sqi_composite,
            "is_adequate_quality": window_data.is_adequate_quality,
            "robust_z_scores": z_scores,
            "risk_scores": risk_scores,
            "confidence_scores": conf_scores,
            "alert_level": decision["alert_level"],
            "gates_passed": decision["gates"],
            "plain_language_summary": explanation["text_summary"],
            "top_contributing_features": explanation["attributions"]
        }
```
