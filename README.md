# Cloud-Native Customer Churn Analysis Pipeline & API (Group 27)

**Course:** AIMLCZG549 – API-driven Cloud Native Solutions  
**Assignment:** Assignment I  

This repository contains an end-to-end cloud-native data science pipeline for telecom customer churn analysis, automated with **Prefect Cloud** on a 2-minute schedule and exposed through a **FastAPI** service with a **Postman** collection for verification.

---

## Project Highlights

- **Dataset:** Kaggle Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`, 7,043 customer records).
- **Data Preprocessing & Quality Gate:** Detects and imputes 11 hidden blank `TotalCharges` entries (`tenure = 0`), normalizes numeric features (`tenure`, `MonthlyCharges`, `TotalCharges`), and validates outputs with an automated `PASS` quality report.
- **Exploratory Data Analysis (EDA):** Univariate and bivariate visualizations, Pearson correlation, Cramér's V, Chi-Square tests, tenure binning, categorical encoding, and feature importance rankings (Mutual Information, Decision Tree, Random Forest). Key finding: **42.7% churn for month-to-month contracts vs. 2.8% for two-year contracts**.
- **DataOps & Monitoring:** Orchestrated as a Prefect flow (`src/dataops/pipeline.py`) deployed via `prefect.yaml` on a **120-second (2-minute) schedule**, with centralized logging and a Prefect Cloud summary artifact.
- **API Access & Testing:** FastAPI wrapper around Prefect Cloud REST APIs exposing flow, deployment, flow-run, task-run, artifact, and local report metadata, verified via Postman.

---

## Repository Structure

```text
cloud-native-customer-churn-analysis-group27/
├── data/
│   ├── raw/                        # Raw Telco Customer Churn CSV
│   └── processed/                  # cleaned_data.csv, normalized_data.csv, eda_binned_data.csv, eda_encoded_data.csv
├── outputs/
│   ├── logs/                       # dataops_pipeline.log
│   ├── reports/                    # JSON & CSV reports (data quality, EDA summary, correlations, feature importance)
│   └── visualizations/             # Univariate, bivariate, correlation, and feature importance plots
├── postman/
│   └── customer_churn_dataops_api.postman_collection.json
├── src/
│   ├── ingestion/                  # load_data.py, explore_data.py
│   ├── preprocessing/              # clean_data.py, preprocess_data.py, data_quality.py
│   ├── validation/                 # data_quality_report.py
│   ├── eda/                        # univariate.py, bivariate.py, correlation.py, chi_square.py, binning.py, encoding.py, feature_importance.py, run_eda.py
│   ├── dataops/                    # pipeline.py, logging_config.py
│   └── api/                        # main.py, config.py, prefect_client.py, flow_api.py, deployment_api.py
├── tests/
│   ├── test_preprocessing.py
│   └── test_eda.py
├── prefect.yaml                    # Prefect deployment & 120-second schedule configuration
├── requirements.txt
└── .env                            # Local environment variables (Prefect Cloud credentials & IDs)
```

---

## System Architecture

![System Architecture](docs/architecture_diagram.png)

---

## Setup & Installation

### 1. Clone and Create a Virtual Environment

```bash
git clone <repository-url>
cd cloud-native-customer-churn-analysis-group27

python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create or update the `.env` file in the project root with your Prefect Cloud workspace details:

```env
PREFECT_API_URL=[https://api.prefect.cloud/api/accounts/](https://api.prefect.cloud/api/accounts/)<account_id>/workspaces/<workspace_id>
PREFECT_API_KEY=<your_prefect_api_key>
PREFECT_FLOW_ID=<your_flow_id>
PREFECT_DEPLOYMENT_ID=<your_deployment_id>
```

---

## Running the Pipeline (DataOps)

### Run Locally

```bash
python src/dataops/pipeline.py
```

### Deploy & Schedule on Prefect Cloud (Every 2 Minutes)

```bash
prefect cloud login
prefect deploy
```

Start your Prefect worker so the scheduled runs execute every 120 seconds, then monitor runs, task logs, and summary artifacts on the **Prefect Cloud Dashboard**.

---

## Running & Testing the API

### Start the FastAPI Server

```bash
uvicorn src.api.main:app --host 127.0.0.1 --port 8000 --reload
```

Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs`.

### Key API Endpoints

| Method & Endpoint | Description |
| :--- | :--- |
| `GET /health` | Service health check |
| `GET /api/v1/prefect/flow` | Retrieves Flow ID, name, tags, and timestamps |
| `GET /api/v1/prefect/deployment` | Retrieves Deployment ID, name, status, and 120s schedule |
| `GET /api/v1/prefect/flow-runs?limit=10` | Retrieves recent flow runs, states (`COMPLETED`), and runtimes |
| `GET /api/v1/prefect/task-runs?limit=10` | Retrieves recent task runs and execution durations |
| `GET /api/v1/prefect/artifacts?limit=5` | Retrieves published Prefect Cloud summary artifacts |
| `GET /api/v1/prefect/application-summary` | Consolidated summary of flow, deployment, runs, and artifacts |
| `GET /api/v1/reports/data-quality` | Returns the automated data quality validation report (`PASS`) |
| `GET /api/v1/reports/eda-summary` | Returns key exploratory data analysis metrics |

### Test with Postman

Import `postman/customer_churn_dataops_api.postman_collection.json` into Postman and run the requests against `http://127.0.0.1:8000` to verify `200 OK` responses and cross-check live Flow Run IDs and artifacts against Prefect Cloud.

---

## Running Automated Tests

```bash
pytest
```

This runs unit tests in `tests/test_preprocessing.py` and `tests/test_eda.py` to validate data cleaning, normalization, tenure binning, and EDA outputs.

---

## Team Members & Contributions (Group 27)

| Member | Assigned Part | Requirements | Contributions |
| :--- | :--- | :--- | :--- |
| **Sai Prabha** | Part 1 · Business Problem & Data Quality | 1.1 – 1.3 | Business problem framing, 7,043-customer dataset ingestion, imputing 11 blank `TotalCharges` values, normalization, and `PASS` quality validation. |
| **Santhoshi** | Part 2 · Exploratory Analysis | 1.4 | Univariate/bivariate charts, Pearson/Cramér's V/Chi-Square analysis, tenure binning, encoding, feature importance rankings, and churn driver interpretation. |
| **Greeshma K** | Part 3 · Scheduling & Monitoring | 1.5 | Prefect flow orchestration, 120-second scheduled deployment (`prefect.yaml`), centralized logging, cloud dashboard monitoring, and summary artifact verification. |
| **Hemanth T** | Part 4 · API Access & Testing | 3.1 – 3.3 | FastAPI wrapper for Prefect Cloud APIs, Postman collection setup, HTTP status code verification, and cross-checking API responses with Prefect Cloud. |
