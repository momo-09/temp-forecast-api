"""REST-API für das Modell.

Starten (aus src/):  uvicorn forecast.api:app --reload
Dann im Browser:     http://127.0.0.1:8000/docs
"""
import json
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field

from forecast.model import TempForecaster

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"

# Hier merken wir uns Modell und Konfiguration, sobald die App gestartet ist.
state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Läuft EINMAL beim Start: Modell laden, nicht bei jeder Anfrage."""
    config = json.loads((ARTIFACT_DIR / "config.json").read_text())
    model = TempForecaster(horizon=config["horizon"])
    weights = torch.load(ARTIFACT_DIR / "model.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(weights)
    model.eval()  # Dropout aus, wir wollen nur vorhersagen
    state["model"], state["config"] = model, config
    yield
    state.clear()


app = FastAPI(
    title="Temperatur-Vorhersage",
    description="LSTM sagt aus 30 Tagen Tiefsttemperatur die nächsten 7 Tage voraus.",
    version="1.0.0",
    lifespan=lifespan,
)


# Pydantic-Modelle beschreiben, wie Anfrage und Antwort aussehen MÜSSEN.
# FastAPI prüft das automatisch und antwortet sonst mit Fehler 422.
class ForecastRequest(BaseModel):
    temperatures: list[float] = Field(
        ...,
        min_length=30,
        max_length=30,
        description="Tiefsttemperaturen der letzten 30 Tage in °C, älteste zuerst",
    )


class ForecastResponse(BaseModel):
    forecast: list[float] = Field(description="Vorhersage für die nächsten 7 Tage in °C")


@app.get("/health")
def health():
    """Lebenszeichen, z. B. für Docker oder die Cloud."""
    return {"status": "ok", "model_loaded": "model" in state}


@app.get("/model-info")
def model_info():
    """Infos zum Modell, inklusive Testfehler im Vergleich zur Baseline."""
    return state["config"]


@app.post("/predict", response_model=ForecastResponse)
def predict(request: ForecastRequest):
    cfg = state["config"]
    # Gleiche Normalisierung wie im Training, sonst sind die Vorhersagen Unsinn
    x = (torch.tensor(request.temperatures) - cfg["mean"]) / cfg["std"]
    with torch.no_grad():
        y = state["model"](x.unsqueeze(0))[0]       # (1, 30) -> (7,)
    forecast = (y * cfg["std"] + cfg["mean"]).tolist()  # zurück in °C
    return ForecastResponse(forecast=[round(v, 2) for v in forecast])
