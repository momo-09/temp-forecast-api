# Temperatur-Vorhersage als API

[![CI](https://github.com/momo-09/temp-forecast-api/actions/workflows/ci.yml/badge.svg)](https://github.com/momo-09/temp-forecast-api/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.12-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-LSTM-ee4c2c)
![FastAPI](https://img.shields.io/badge/FastAPI-REST-009688)
![Docker](https://img.shields.io/badge/Docker-Container-2496ed)
![Azure](https://img.shields.io/badge/Azure-Container%20Apps-0078d4)

Ein PyTorch-LSTM sagt aus den Tiefsttemperaturen der letzten **30 Tage** die nächsten **7 Tage** voraus.
Das Modell ist als REST-API mit FastAPI verfügbar, läuft in einem Docker-Container und ist auf Azure Container Apps bereitgestellt.
GitHub Actions testet die Anwendung, baut das Docker-Image und veröffentlicht es auf ghcr.io.

**Live-Demo:** https://temp-forecast-api.politedesert-e1fc8fdd.spaincentral.azurecontainerapps.io/docs
*(Der erste Aufruf kann ca. 30 Sekunden dauern, weil die App im Leerlauf auf null skaliert.)*

## Architektur

```mermaid
flowchart LR
    A[Daten<br/>Melbourne 1981-1990] --> B[Training<br/>PyTorch LSTM]
    B --> C[artifacts/<br/>model.pt + config.json]
    C --> D[FastAPI]
    D --> E[Docker-Image]
    E -->|GitHub Actions:<br/>Tests, Build, Push| F[ghcr.io]
    F --> G[Azure Container Apps]
    G --> H((Nutzer))
```

## Ergebnis

Die letzten 15 % der Zeitreihe ergeben 511 überlappende Testfenster mit je 30 Tagen
Vorgeschichte und sieben Prognosetagen. Der MAE mittelt die absoluten Fehler über alle
Fenster und alle sieben Prognosetage.

| Verfahren | MAE über 7 Tage |
|---|---:|
| Naive Baseline („morgen wie heute“) | 2,59 °C |
| PyTorch-LSTM | 1,98 °C |
| **Saisonkurve** | **1,94 °C** |

Das LSTM senkt den MAE gegenüber der naiven Baseline um rund 24 %. Die Saisonkurve
erzielt auf diesem Testabschnitt jedoch einen um 0,04 °C niedrigeren MAE als das LSTM.
Die naive Baseline schreibt den letzten beobachteten Wert für alle sieben Tage fort.
Die Saisonkurve verwendet nur das Kalenderdatum. Sie schätzt einen konstanten Term
sowie eine jährliche Sinus- und Kosinusschwingung per kleinster Quadrate auf den
Trainingsdaten. Die LSTM-Kennzahl stammt aus `artifacts/config.json`.

### Saisonkurve nachrechnen

Im Projektverzeichnis mit installierten Abhängigkeiten ausführen.

```bash
PYTHONPATH=src python - <<'PY'
import numpy as np
from forecast.data import load_series, time_split, make_windows

train, _, test = time_split(load_series())

def basis(series):
    days = np.array([date.toordinal() for date in series.index])
    phase = days * 2 * np.pi / 365.2425
    return np.column_stack((np.ones(len(days)), np.sin(phase), np.cos(phase)))

coef = np.linalg.lstsq(basis(train), train.to_numpy(), rcond=None)[0]
history, actual = make_windows(test.to_numpy())
_, seasonal = make_windows(basis(test) @ coef)
for name, pred in [("Naiv", history[:, -1:]), ("Saisonkurve", seasonal)]:
    print(name, len(actual), np.abs(actual - pred).mean())
PY
```

## API

| Methode | Pfad | Beschreibung |
|---|---|---|
| `GET` | `/health` | Lebenszeichen für Docker-Healthcheck und Cloud |
| `GET` | `/model-info` | Fenstergröße, Horizont, Normalisierung, Testfehler |
| `POST` | `/predict` | 30 Temperaturen rein, 7 Vorhersagen raus |

Beispiel:

```bash
curl -X POST https://temp-forecast-api.politedesert-e1fc8fdd.spaincentral.azurecontainerapps.io/predict \
  -H "Content-Type: application/json" \
  -d '{"temperatures": [8.0, 9.2, 7.5, 6.1, 5.8, 7.0, 8.4, 9.1, 6.6, 5.2,
                        4.9, 6.3, 7.7, 8.8, 7.2, 6.0, 5.5, 6.9, 7.4, 8.1,
                        6.7, 5.9, 6.4, 7.8, 8.3, 7.1, 6.2, 5.7, 6.8, 7.5]}'
```

```json
{"forecast": [7.6, 7.44, 7.53, 7.56, 7.48, 7.42, 7.74]}
```

Ungültige Eingaben (falsche Länge, keine Zahlen) werden durch Pydantic mit HTTP 422 abgelehnt.

## Wichtige Designentscheidungen

- **Zeitlicher Train/Val/Test-Split** statt zufälligem Split, damit keine Informationen aus der Zukunft ins Training gelangen (Data Leakage).
- **Normalisierung nur mit Trainingsstatistiken**; dieselben Werte werden in `config.json` gespeichert und von der API wiederverwendet.
- **Baseline-Vergleich**, damit die Fehlerzahl eine Aussage hat.
- **Modell wird einmal beim Start geladen** (FastAPI `lifespan`), nicht bei jeder Anfrage.
- **Docker:** CPU-Version von PyTorch, Layer-Caching durch frühes Kopieren der `requirements.txt`, Ausführung als Nicht-root-Nutzer, `HEALTHCHECK`.
- **CI:** Jeder Push führt `pytest` aus, baut das Image, startet es und prüft `/health`. Erst dann wird das Image nach `ghcr.io` veröffentlicht.

## Projektaufbau

```
src/forecast/data.py        Daten laden, zeitlich splitten, Fenster bilden
src/forecast/model.py       LSTM-Modell
src/forecast/train.py       Training, Bewertung, Speichern nach artifacts/
src/forecast/api.py         FastAPI-Schnittstelle
tests/                      pytest: Datenaufbereitung und API
artifacts/                  model.pt (Gewichte) + config.json
Dockerfile                  Container-Image
.github/workflows/ci.yml    Tests, Docker-Build, Push nach ghcr.io
```

## Lokal ausführen

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

cd src
python -m forecast.train           # Modell neu trainieren (optional)
uvicorn forecast.api:app --reload  # API auf http://127.0.0.1:8000/docs
cd ..
pytest -v                          # Tests
```

Hinweis: Auf Intel-Macs gibt es PyTorch nur bis Version 2.2.2 (Python ≤ 3.12). `requirements.txt` wählt die passende Version automatisch.

## Mit Docker

```bash
docker build -t temp-forecast-api .
docker run -p 8000:8000 temp-forecast-api
```

## Deployment auf Azure Container Apps

```bash
az containerapp env create --name env-temp-forecast3 --resource-group rg-temp-forecast \
  --location spaincentral --logs-destination none

az containerapp create --name temp-forecast-api --resource-group rg-temp-forecast \
  --environment env-temp-forecast3 --image ghcr.io/momo-09/temp-forecast-api:latest \
  --target-port 8000 --ingress external --cpu 0.5 --memory 1.0Gi \
  --min-replicas 0 --max-replicas 1
```

## Grenzen und mögliche Erweiterungen

- Tagestemperaturen sind stark verrauscht; das Modell glättet vor allem und trifft den saisonalen Verlauf.
- Ideen: Saison-Features (Tag im Jahr), Vergleich mit klassischen Modellen (ARIMA, Gradient Boosting), Vorhersageintervalle, Monitoring der Eingabedaten.

## Daten

Daily Minimum Temperatures in Melbourne, 1981–1990 (Australian Bureau of Meteorology), bezogen über
[jbrownlee/Datasets](https://github.com/jbrownlee/Datasets).
