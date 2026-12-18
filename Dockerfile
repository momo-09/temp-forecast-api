# 1) Basis-Image: ein schlankes Linux mit Python 3.12
FROM python:3.12-slim

# Keine .pyc-Dateien, Logs sofort ausgeben (wichtig für docker logs)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# 2) Abhängigkeiten ZUERST installieren. Docker speichert jeden Schritt als
#    "Layer" im Cache: Solange requirements.txt gleich bleibt, wird dieser
#    langsame Schritt beim nächsten Build übersprungen.
#    torch kommt aus dem CPU-Index von PyTorch (ca. 200 MB statt mehrerer GB mit CUDA).
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir torch --index-url ${TORCH_INDEX_URL} \
 && pip install --no-cache-dir -r requirements.txt

# 3) Dann erst den Code und das trainierte Modell kopieren
COPY src/ src/
COPY artifacts/ artifacts/

# 4) Aus Sicherheitsgründen nicht als root laufen
RUN useradd --create-home appuser
USER appuser

WORKDIR /app/src
EXPOSE 8000

# Docker prüft alle 30 s, ob die App noch antwortet
HEALTHCHECK --interval=30s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

# 5) Startbefehl. 0.0.0.0 heißt: Anfragen von außerhalb des Containers annehmen
CMD ["uvicorn", "forecast.api:app", "--host", "0.0.0.0", "--port", "8000"]
