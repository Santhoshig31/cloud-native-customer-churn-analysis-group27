import json
from pathlib import Path
from fastapi import FastAPI, HTTPException, Query
import requests

from src.api import prefect_client

PROJECT_ROOT = Path(__file__).resolve().parents[2]
QUALITY_REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "data_quality_report.json"
EDA_SUMMARY_PATH = PROJECT_ROOT / "outputs" / "reports" / "eda_summary.json"

app = FastAPI(
    title="Customer Churn DataOps API — Group 27",
    description=(
        "Cloud-Native API layer for AIMLCZG549 Assignment 1. "
        "Retrieves live Prefect Cloud Flow, Deployment, Flow Runs, Task Runs, "
        "Artifacts, and Data Quality reports."
    ),
    version="1.0.0",
)


def _handle_api_call(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except (EnvironmentError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else 502
        raise HTTPException(status_code=status, detail=f"Prefect API error: {exc}")
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/health", tags=["System"])
def health_check():
    """Verify API service health (HTTP 200 OK)."""
    return {"status": "healthy", "service": "customer-churn-dataops-api", "group": 27}


@app.get("/api/v1/prefect/flow", tags=["Prefect Cloud Built-in APIs"])
def read_flow_details(flow_id: str | None = Query(default=None)):
    """Detail 1: Retrieve Prefect Flow metadata via Built-in REST API."""
    return _handle_api_call(prefect_client.get_flow_details, flow_id)


@app.get("/api/v1/prefect/deployment", tags=["Prefect Cloud Built-in APIs"])
def read_deployment_details(deployment_id: str | None = Query(default=None)):
    """Detail 2: Retrieve Deployment metadata & 2-minute schedule via Built-in REST API."""
    return _handle_api_call(prefect_client.get_deployment_details, deployment_id)


@app.get("/api/v1/prefect/flow-runs", tags=["Prefect Cloud Built-in APIs"])
def read_recent_flow_runs(limit: int = Query(default=5, ge=1, le=20)):
    """Detail 3: Retrieve recent scheduled Flow Runs and their states."""
    return {"count": limit, "flow_runs": _handle_api_call(prefect_client.get_recent_flow_runs, None, limit)}


@app.get("/api/v1/prefect/task-runs", tags=["Prefect Cloud Built-in APIs"])
def read_recent_task_runs(limit: int = Query(default=10, ge=1, le=50)):
    """Detail 4: Retrieve recent Task Runs."""
    return {"count": limit, "task_runs": _handle_api_call(prefect_client.get_recent_task_runs, limit)}


@app.get("/api/v1/prefect/artifacts", tags=["Prefect Cloud Built-in APIs"])
def read_recent_artifacts(limit: int = Query(default=5, ge=1, le=20)):
    """Detail 5: Retrieve published Prefect Cloud Markdown Artifacts."""
    return {"count": limit, "artifacts": _handle_api_call(prefect_client.get_recent_artifacts, limit)}


@app.get("/api/v1/prefect/application-summary", tags=["Prefect Cloud Built-in APIs"])
def read_full_application_summary():
    """Combined endpoint returning all 5 Prefect Cloud application details in one call."""
    return {
        "flow": _handle_api_call(prefect_client.get_flow_details),
        "deployment": _handle_api_call(prefect_client.get_deployment_details),
        "recent_flow_runs": _handle_api_call(prefect_client.get_recent_flow_runs, None, 3),
        "recent_task_runs": _handle_api_call(prefect_client.get_recent_task_runs, 6),
        "recent_artifacts": _handle_api_call(prefect_client.get_recent_artifacts, 3),
    }


@app.get("/api/v1/reports/data-quality", tags=["Pipeline Reports"])
def read_data_quality_report():
    """Retrieve the latest automated Data Quality validation JSON report."""
    if not QUALITY_REPORT_PATH.exists():
        raise HTTPException(status_code=404, detail="Data quality report not generated yet.")
    return json.loads(QUALITY_REPORT_PATH.read_text(encoding="utf-8"))


@app.get("/api/v1/reports/eda-summary", tags=["Pipeline Reports"])
def read_eda_summary():
    """Retrieve the latest Exploratory Data Analysis summary JSON report."""
    if not EDA_SUMMARY_PATH.exists():
        raise HTTPException(status_code=404, detail="EDA summary not generated yet.")
    return json.loads(EDA_SUMMARY_PATH.read_text(encoding="utf-8"))

from fastapi.responses import RedirectResponse

@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")