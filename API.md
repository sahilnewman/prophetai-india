# API Reference

Base URL: `http://localhost:8000`

## GET /health
Returns service liveness.

## GET /cities
Returns supported cities.

## POST /predict
Request:
```json
{
  "city": "Hyderabad",
  "bhk": 2,
  "property_type": "apartment",
  "target_year": 2029,
  "area_sqft": 1100,
  "model": "ensemble",
  "locality": null
}
```
Response includes estimated INR/sqft, total estimated price, selected model, optional Prophet interval, assumptions and synthetic-data notice.

## POST /ask
Request:
```json
{
  "question": "I want to buy a 2 BHK flat in Hyderabad in 2029 around 1100 sqft. How much will it cost?"
}
```
The LLM extracts structured fields only. The deterministic forecasting service computes the estimate. If Ollama is unavailable, a deterministic parser fallback is used.

## GET /metrics
Prometheus exposition format.
