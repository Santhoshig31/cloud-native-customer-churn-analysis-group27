import requests
from src.api.config import settings


def get_flow_details(flow_id: str | None = None) -> dict:
    """Detail 1: Fetch Prefect Flow metadata."""
    settings.validate()
    fid = flow_id or settings.PREFECT_FLOW_ID
    if not fid:
        raise ValueError("PREFECT_FLOW_ID is not set.")
    url = f"{settings.workspace_base_url}/flows/{fid}"
    resp = requests.get(url, headers=settings.auth_headers, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    return {
        "id": data.get("id"),
        "name": data.get("name"),
        "created": data.get("created"),
        "updated": data.get("updated"),
        "tags": data.get("tags", []),
    }


def get_deployment_details(deployment_id: str | None = None) -> dict:
    """Detail 2: Fetch Deployment metadata and 2-minute schedule."""
    settings.validate()
    did = deployment_id or settings.PREFECT_DEPLOYMENT_ID
    if not did:
        raise ValueError("PREFECT_DEPLOYMENT_ID is not set.")
    url = f"{settings.workspace_base_url}/deployments/{did}"
    resp = requests.get(url, headers=settings.auth_headers, timeout=15)
    resp.raise_for_status()
    data = resp.json()
    return {
        "id": data.get("id"),
        "name": data.get("name"),
        "flow_id": data.get("flow_id"),
        "status": data.get("status"),
        "paused": data.get("paused"),
        "tags": data.get("tags", []),
        "schedules": data.get("schedules", []),
        "created": data.get("created"),
        "updated": data.get("updated"),
    }


def get_recent_flow_runs(flow_id: str | None = None, limit: int = 10) -> list[dict]:
    """Fetch recent executed Flow Runs (excluding future pre-scheduled runs)."""
    settings.validate()
    url = f"{settings.workspace_base_url}/flow_runs/filter"
    payload = {
        "sort": "START_TIME_DESC",
        "limit": limit,
        "flow_runs": {
            "state": {
                "type": {
                    "any_": ["COMPLETED", "RUNNING", "FAILED", "CRASHED"]
                }
            }
        },
    }
    if flow_id:
        payload["flows"] = {"id": {"any_": [flow_id]}}

    resp = requests.post(url, headers=settings.auth_headers, json=payload, timeout=15)
    resp.raise_for_status()
    return [
        {
            "id": r.get("id"),
            "name": r.get("name"),
            "state_name": r.get("state_name"),
            "state_type": r.get("state_type"),
            "start_time": r.get("start_time"),
            "end_time": r.get("end_time"),
            "total_run_time": r.get("total_run_time"),
        }
        for r in resp.json()
    ]


def get_recent_task_runs(limit: int = 10) -> list[dict]:
    """Detail 4: Fetch recent Task Runs."""
    settings.validate()
    url = f"{settings.workspace_base_url}/task_runs/filter"
    payload = {"sort": "EXPECTED_START_TIME_DESC", "limit": limit}
    resp = requests.post(url, headers=settings.auth_headers, json=payload, timeout=15)
    resp.raise_for_status()
    return [
        {
            "id": t.get("id"),
            "name": t.get("name"),
            "state_name": t.get("state_name"),
            "start_time": t.get("start_time"),
            "end_time": t.get("end_time"),
            "total_run_time": t.get("total_run_time"),
        }
        for t in resp.json()
    ]


def get_recent_artifacts(limit: int = 5) -> list[dict]:
    """Detail 5: Fetch published Prefect Cloud Artifacts."""
    settings.validate()
    url = f"{settings.workspace_base_url}/artifacts/filter"
    payload = {"sort": "CREATED_DESC", "limit": limit}
    resp = requests.post(url, headers=settings.auth_headers, json=payload, timeout=15)
    resp.raise_for_status()
    return [
        {
            "id": a.get("id"),
            "key": a.get("key"),
            "type": a.get("type"),
            "description": a.get("description"),
            "created": a.get("created"),
        }
        for a in resp.json()
    ]