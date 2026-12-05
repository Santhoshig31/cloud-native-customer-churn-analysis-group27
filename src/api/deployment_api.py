"""
deployment_api.py -- Standalone Prefect Cloud Deployment CLI
============================================================
Run:
    python -m src.api.deployment_api
"""

import json
import logging
from src.api.prefect_client import get_deployment_details

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("api.deployment_api")


def run() -> dict:
    deployment = get_deployment_details()
    logger.info("Deployment Info:\n%s", json.dumps(deployment, indent=4))
    return deployment


if __name__ == "__main__":
    run()