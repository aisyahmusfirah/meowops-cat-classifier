from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "model_version" in data


def test_predict_invalid_input_returns_422():
    response = client.post("/predict", json={"mfcc_1": 0.5})
    assert response.status_code == 422
