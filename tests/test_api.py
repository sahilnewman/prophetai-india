from fastapi.testclient import TestClient
from app.api.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_cities():
    response = client.get("/cities")
    assert response.status_code == 200
    assert "Hyderabad" in response.json()["cities"]

def test_invalid_forecast_payload():
    response = client.post("/predict", json={"city":"Atlantis","bhk":2,"target_year":2029})
    assert response.status_code in (422, 503)
