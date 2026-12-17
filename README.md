# ProphetAI India — AI Real Estate Price Forecasting

A production-oriented reference implementation combining a natural-language interface, forecasting models, experiment tracking, data versioning, APIs, containers, CI/CD and observability.

> **Data and decision disclaimer:** `data/sample_property_prices.csv` is synthetic demonstration data, not verified market data. Forecasts are experimental estimates, not appraisals, offers, guarantees, or financial advice. Do not use them for purchase, lending, tax, or investment decisions until the pipeline is connected to licensed/verified transaction data and independently validated.

## Architecture

```mermaid
flowchart LR
    U[User] --> UI[Streamlit UI]
    UI --> API[FastAPI]
    API --> AG[LangChain Agent]
    AG --> LLM[Ollama / Llama 3]
    AG --> API
    API --> FS[Forecast Service]
    FS --> M1[Prophet model]
    FS --> M2[XGBoost model]
    FS --> DB[(PostgreSQL optional)]
    TR[Training pipeline] --> DS[(Versioned data via DVC)]
    TR --> M1
    TR --> M2
    TR --> ML[MLflow Tracking]
    M1 --> S3[Amazon S3 artifacts]
    M2 --> S3
    API --> PR[Prometheus]
    PR --> GR[Grafana]
```

### Forecasting and MLOps lifecycle

```mermaid
flowchart TD
    A[Verified transaction data] --> B[Data validation]
    B --> C[DVC versioning]
    C --> D[Feature engineering]
    D --> E[Chronological train / validation split]
    E --> F[Train Prophet]
    E --> G[Train XGBoost]
    F --> H[Backtest metrics]
    G --> H
    H --> I{Quality threshold met?}
    I -- No --> J[Reject model / investigate]
    I -- Yes --> K[Log run and model to MLflow]
    K --> L[Package model artifacts]
    L --> M[Upload to S3]
    M --> N[Deploy API]
    N --> O[Monitor latency, errors and drift]
```

## Repository layout

```text
prophetai-india/
├── app/
│   ├── api/main.py
│   ├── agent/nl_agent.py
│   ├── core/config.py
│   ├── forecasting/{features,models,service}.py
│   └── schemas.py
├── data/sample_property_prices.csv
├── scripts/{generate_sample_data,train}.py
├── tests/{test_api,test_forecasting}.py
├── monitoring/{prometheus.yml,grafana/...}
├── .github/workflows/ci-cd.yml
├── Dockerfile
├── docker-compose.yml
├── dvc.yaml
├── requirements.txt
└── README.md
```

## Forecasting assumptions

- Unit: INR per square foot, with output also estimated as total property value.
- Inputs: city, BHK, property type, target year and optional locality.
- Sample cities: Mumbai, Pune, Hyderabad, Chennai, Bangalore, Delhi NCR, Gurgaon, Noida, Chandigarh, Nagpur, Kolkata, Ahmedabad and Jaipur.
- Historical data is monthly and synthetic. Locality is currently represented by a city-level baseline.
- Prophet captures trend/seasonality. XGBoost uses lag, rolling and calendar features.
- Model evaluation uses a chronological holdout, never a random split.
- Prediction intervals are model-dependent. XGBoost does not inherently produce calibrated prediction intervals; this reference app uses Prophet intervals when available and labels them accordingly.

## Quick start (Docker Compose)

Prerequisites: Docker Engine + Compose plugin, Git, 8 GB+ RAM recommended. Ollama is optional for deterministic rule-based parsing fallback; for Llama 3, allow additional RAM/disk.

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd prophetai-india
cp .env.example .env
docker compose up --build -d
```

Open:
- Streamlit: http://localhost:8501
- API Swagger: http://localhost:8000/docs
- API health: http://localhost:8000/health
- Prometheus: http://localhost:9090
- Grafana: http://localhost:3000 (default local demo credentials: admin / change-me)

Pull the Llama model on a host with Ollama installed:
```bash
ollama pull llama3
```
Set `OLLAMA_BASE_URL=http://host.docker.internal:11434` in `.env` (on Linux, add `host.docker.internal:host-gateway` to the API service's `extra_hosts`). Or run Ollama as a separate managed service. Do not expose Ollama publicly.

## Local development

Python 3.11 is recommended.

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env
python scripts/generate_sample_data.py
python scripts/train.py
uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload
# In another terminal:
streamlit run frontend/streamlit_app.py
```

## Example API call

```bash
curl -X POST http://localhost:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "city":"Hyderabad",
    "bhk":2,
    "property_type":"apartment",
    "target_year":2029,
    "area_sqft":1100,
    "model":"ensemble"
  }'
```

Example response fields:
`city`, `target_year`, `predicted_price_per_sqft_inr`, `estimated_total_price_inr`, `model`, `data_notice`, `assumptions`.

Natural-language endpoint:
```bash
curl -X POST http://localhost:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"question":"I want to buy a 2 BHK flat in Hyderabad in 2029, around 1100 sqft. How much will it cost?"}'
```

## Training and MLflow

```bash
python scripts/train.py
mlflow ui --host 0.0.0.0 --port 5000
```

The training script logs metrics and model artifacts to the configured MLflow tracking URI. Configure remote tracking and a production artifact store separately. Training is not run automatically at API startup.

## DVC

```bash
dvc init
dvc remote add -d s3remote s3://YOUR_BUCKET/prophetai/dvc
# Configure AWS credentials via IAM role or AWS profile.
dvc add data/sample_property_prices.csv
git add data/sample_property_prices.csv.dvc .gitignore .dvc/config
git commit -m "Track training dataset with DVC"
dvc push
```

Do not commit AWS keys. Prefer EC2 instance roles / GitHub OIDC.

## AWS deployment guide (EC2 + S3)

1. Create an S3 bucket in your deployment region with Block Public Access enabled, versioning enabled, encryption enabled and lifecycle policies.
2. Create an EC2 instance (Ubuntu 24.04 LTS, x86_64 or arm64 compatible image) in a private subnet where possible. Use a load balancer / VPN / SSM for access.
3. Attach an IAM instance profile granting least-privilege access only to the required S3 bucket paths. Do not use long-lived access keys.
4. Configure security groups: expose 443 through an ALB/reverse proxy; restrict SSH to a trusted admin CIDR or use SSM. Do not expose PostgreSQL, Ollama, MLflow or Grafana to the internet.
5. Install Docker Engine and Compose plugin using the official Docker Ubuntu installation instructions.
6. Install Git and clone the repository. Create `.env` from `.env.example`; set strong secrets and production endpoints.
7. Configure `AWS_REGION`, `S3_BUCKET`, `MLFLOW_TRACKING_URI` and `DVC_S3_REMOTE`.
8. Build and start:
   ```bash
   docker compose up --build -d
   docker compose ps
   docker compose logs -f api
   ```
9. Put Nginx or an Application Load Balancer in front of the API/UI and configure TLS certificates via ACM (ALB) or Let's Encrypt (Nginx).
10. Configure backups, log retention, alerting, image scanning, patching and a rollback procedure.
11. Validate `/health`, `/metrics`, `/docs`, a test prediction, and Grafana/Prometheus targets.

### Example EC2 bootstrap commands

```bash
sudo apt-get update
sudo apt-get install -y ca-certificates curl git
# Install Docker Engine + Compose plugin from Docker's official apt repository.
# Follow: https://docs.docker.com/engine/install/ubuntu/
sudo usermod -aG docker "$USER"
newgrp docker
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd prophetai-india
cp .env.example .env
nano .env
docker compose up --build -d
```

## GitHub Actions / CI-CD

Add repository secrets/variables:
- `AWS_ROLE_TO_ASSUME`: IAM role ARN trusted for GitHub OIDC.
- `AWS_REGION`
- `ECR_REPOSITORY`
- `EC2_HOST` (only if using SSH deployment)
- `EC2_USER`
- `EC2_SSH_KEY` (prefer SSM-based deployment over SSH keys)
- `DEPLOY_PATH`

The included workflow runs tests and builds a container. It can push to ECR when configured. Production deployment should use OIDC + SSM or an ECS/EKS deployment strategy; the example SSH deploy step is intentionally not enabled.

## API documentation

| Method | Path | Purpose |
|---|---|---|
| GET | `/health` | Liveness and model availability |
| GET | `/metrics` | Prometheus metrics |
| GET | `/cities` | Supported city list |
| POST | `/predict` | Structured forecast |
| POST | `/ask` | Natural-language forecast request |

Swagger/OpenAPI is generated automatically at `/docs`; ReDoc at `/redoc`.

## Security and production hardening checklist

- Replace synthetic data with licensed, auditable property transaction data.
- Add locality, property age, floor, amenities, distance-to-transit and macroeconomic features.
- Use temporal and geographic holdouts; evaluate MAE, RMSE, MAPE and calibration.
- Add request authentication (OIDC/JWT), authorization, rate limiting and WAF.
- Add PII minimization, retention controls, audit logs and consent where applicable.
- Use Secrets Manager / Parameter Store; never bake secrets into images.
- Pin dependencies, generate SBOM, scan images, sign artifacts and enforce CI quality gates.
- Use managed PostgreSQL, S3 versioning, KMS, backups and disaster recovery.
- Add model registry approval, canary rollout, drift detection and retraining governance.
- Use a calibrated conformal/quantile interval before describing uncertainty as a confidence interval.
- Review LLM outputs; the LLM parses intent only and must not invent price predictions.

This repository is a deployable reference implementation, not a certified real-estate valuation system.
