import logging
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response
from app.core.config import SUPPORTED_CITIES
from app.schemas import ForecastRequest, ForecastResponse, NaturalLanguageRequest
from app.forecasting.service import ForecastService
from app.agent.nl_agent import parse_question

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("prophetai")
app = FastAPI(title="ProphetAI India API", version="1.0.0",
              description="Experimental AI-assisted Indian real estate price forecasting API.")
service = ForecastService()
REQUESTS = Counter("prophetai_requests_total", "Total API requests", ["endpoint", "status"])
LATENCY = Histogram("prophetai_request_latency_seconds", "Request latency", ["endpoint"])

@app.get("/health")
def health():
    return {"status": "ok", "service": "prophetai-api"}

@app.get("/cities")
def cities():
    return {"cities": SUPPORTED_CITIES}

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.post("/predict", response_model=ForecastResponse)
def predict(req: ForecastRequest):
    with LATENCY.labels("predict").time():
        try:
            if req.city not in SUPPORTED_CITIES:
                raise HTTPException(status_code=422, detail=f"Unsupported city. Choose from: {SUPPORTED_CITIES}")
            result = service.predict(req)
            REQUESTS.labels("predict", "success").inc()
            return result
        except HTTPException:
            REQUESTS.labels("predict", "error").inc()
            raise
        except Exception as exc:
            logger.exception("Forecast failed")
            REQUESTS.labels("predict", "error").inc()
            raise HTTPException(status_code=503, detail=str(exc))

@app.post("/ask", response_model=ForecastResponse)
def ask(req: NaturalLanguageRequest):
    with LATENCY.labels("ask").time():
        try:
            parsed = parse_question(req.question)
            forecast_req = ForecastRequest(**parsed)
            if forecast_req.city not in SUPPORTED_CITIES:
                raise ValueError("Unsupported city")
            result = service.predict(forecast_req)
            REQUESTS.labels("ask", "success").inc()
            return result
        except Exception as exc:
            REQUESTS.labels("ask", "error").inc()
            raise HTTPException(status_code=400, detail=str(exc))
