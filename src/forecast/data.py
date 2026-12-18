"""Daten laden und für das Modell vorbereiten.

Aufgabe: Aus den Tiefsttemperaturen der letzten WINDOW Tage
die nächsten HORIZON Tage vorhersagen.
"""
from pathlib import Path
import urllib.request

import numpy as np
import pandas as pd

DATA_URL = (
    "https://raw.githubusercontent.com/jbrownlee/Datasets/master/"
    "daily-min-temperatures.csv"
)
DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "daily-min-temperatures.csv"

WINDOW = 30   # so viele Tage sieht das Modell
HORIZON = 7   # so viele Tage sagt es voraus


def load_series(path: Path = DATA_PATH) -> pd.Series:
    """Lädt die CSV (lädt sie beim ersten Mal herunter) als Zeitreihe."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(DATA_URL, path)
    df = pd.read_csv(path, parse_dates=["Date"])
    return df.set_index("Date")["Temp"].astype("float32")


def time_split(series: pd.Series, val_frac=0.15, test_frac=0.15):
    """Zeitlich splitten: Vergangenheit = Training, Zukunft = Test.

    Wichtig: bei Zeitreihen NICHT zufällig mischen, sonst sieht das
    Modell beim Training schon Werte aus der 'Zukunft' (Data Leakage).
    """
    n = len(series)
    n_test = int(n * test_frac)
    n_val = int(n * val_frac)
    train = series.iloc[: n - n_val - n_test]
    val = series.iloc[n - n_val - n_test : n - n_test]
    test = series.iloc[n - n_test :]
    return train, val, test


def make_windows(values: np.ndarray, window=WINDOW, horizon=HORIZON):
    """Schneidet die Reihe in (Eingabe, Ziel)-Paare.

    Beispiel mit window=3, horizon=1 und Werten [1,2,3,4,5]:
      X = [[1,2,3], [2,3,4]]   y = [[4], [5]]
    """
    X, y = [], []
    for start in range(len(values) - window - horizon + 1):
        X.append(values[start : start + window])
        y.append(values[start + window : start + window + horizon])
    return np.stack(X).astype("float32"), np.stack(y).astype("float32")
