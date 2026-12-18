"""Tests für die API. TestClient schickt echte HTTP-Anfragen an die App,
ohne dass ein Server gestartet werden muss."""
import pytest
from fastapi.testclient import TestClient

from forecast.api import app


@pytest.fixture(scope="module")
def client():
    # "with" sorgt dafür, dass lifespan läuft, also das Modell geladen wird
    with TestClient(app) as c:
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_predict_returns_seven_plausible_values(client):
    response = client.post("/predict", json={"temperatures": [10.0] * 30})
    assert response.status_code == 200
    forecast = response.json()["forecast"]
    assert len(forecast) == 7
    # Bei 30 Tagen mit 10 °C sollte keine absurde Zahl herauskommen
    assert all(0 < v < 20 for v in forecast)


@pytest.mark.parametrize(
    "payload",
    [
        {"temperatures": [10.0] * 5},          # zu wenige Werte
        {"temperatures": [10.0] * 31},         # zu viele Werte
        {"temperatures": ["kalt"] * 30},       # keine Zahlen
        {},                                    # Feld fehlt
    ],
)
def test_predict_rejects_invalid_input(client, payload):
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
