"""
flow_api.py -- Standalone Prefect Cloud Flow & Runs CLI
=======================================================
Run:
    python -m src.api.flow_api
"""

import json
import logging
from src.api.prefect_client import get_flow_details, get_recent_flow_runs

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("api.flow_api")


def run() -> dict:
    flow = get_flow_details()
    recent_runs = get_recent_flow_runs(limit=5)
    result = {"flow": flow, "recent_runs": recent_runs}
    logger.info("Flow Info & Recent Runs:\n%s", json.dumps(result, indent=4))
    return result


if __name__ == "__main__":
    run()