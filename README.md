# Temperatur-Vorhersage als API

Ein PyTorch-LSTM sagt aus den Tiefsttemperaturen der letzten 30 Tage die nächsten 7 Tage voraus
(Datensatz: tägliche Tiefsttemperaturen Melbourne, 1981–1990). Das Modell wird über eine
FastAPI-Schnittstelle bereitgestellt und in einem Docker-Container ausgeliefert.

## Ergebnis

| Verfahren | Test-MAE |
|---|---|
| Baseline „morgen wie heute" | 2,59 °C |
| LSTM | 1,98 °C |

## Projektaufbau

```
src/forecast/data.py    Daten laden, zeitlich splitten, Fenster bilden
src/forecast/model.py   LSTM-Modell
src/forecast/train.py   Training, Bewertung, Speichern nach artifacts/
src/forecast/api.py     FastAPI-Schnittstelle (/health, /model-info, /predict)
artifacts/              model.pt (Gewichte) + config.json (Normalisierung, Metriken)
```

## Lokal ausführen

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd src
python -m forecast.train
```

## API starten

```bash
cd src
uvicorn forecast.api:app --reload
```

Interaktive Doku: http://127.0.0.1:8000/docs

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## Mit Docker starten

```bash
docker build -t temp-forecast-api .
docker run -p 8000:8000 temp-forecast-api
```

Danach ist die API unter http://127.0.0.1:8000/docs erreichbar.

## CI

Bei jedem Push führt GitHub Actions die Tests aus, baut das Docker-Image und prüft, ob der Container auf `/health` antwortet (`.github/workflows/ci.yml`).
