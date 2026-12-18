"""Training: python -m forecast.train  (aus dem Ordner src/ heraus)

Speichert am Ende alles, was die API später braucht, in artifacts/.
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from forecast.data import HORIZON, WINDOW, load_series, make_windows, time_split
from forecast.model import TempForecaster

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts"
torch.manual_seed(42)


def mae(pred: np.ndarray, true: np.ndarray) -> float:
    """Mittlerer absoluter Fehler in Grad Celsius, gut verständlich."""
    return float(np.mean(np.abs(pred - true)))


def main(epochs: int = 30, batch_size: int = 64, lr: float = 1e-3):
    series = load_series()
    train, val, test = time_split(series)
    print(f"Train: {len(train)} Tage, Val: {len(val)}, Test: {len(test)}")

    # 1) Normalisieren, aber NUR mit Statistiken aus dem Training
    mean, std = float(train.mean()), float(train.std())
    norm = lambda s: (s.to_numpy() - mean) / std

    X_tr, y_tr = make_windows(norm(train))
    X_va, y_va = make_windows(norm(val))
    X_te, y_te = make_windows(norm(test))

    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,  # Fenster mischen ist ok, der Split selbst bleibt zeitlich
    )

    model = TempForecaster(horizon=HORIZON)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()

    # 2) Trainingsschleife, merkt sich das beste Modell auf den Validierungsdaten
    best_val, best_state = float("inf"), None
    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(torch.from_numpy(X_va)), torch.from_numpy(y_va)).item()
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        print(f"Epoche {epoch:2d}  Train-Loss {loss.item():.4f}  Val-Loss {val_loss:.4f}")

    model.load_state_dict(best_state)

    # 3) Ehrliche Bewertung auf dem Testset, in Grad Celsius
    model.eval()
    with torch.no_grad():
        pred = model(torch.from_numpy(X_te)).numpy() * std + mean
    true = y_te * std + mean
    # Baseline: "morgen ist es so kalt wie heute" – das Modell muss besser sein
    naive = np.repeat(X_te[:, -1:] * std + mean, HORIZON, axis=1)
    metrics = {"test_mae_model": mae(pred, true), "test_mae_naive": mae(naive, true)}
    print(f"Test-MAE Modell: {metrics['test_mae_model']:.2f} °C")
    print(f"Test-MAE Baseline (letzter Wert): {metrics['test_mae_naive']:.2f} °C")

    # 4) Alles speichern, was die API braucht
    ARTIFACT_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), ARTIFACT_DIR / "model.pt")
    config = {"window": WINDOW, "horizon": HORIZON, "mean": mean, "std": std, **metrics}
    (ARTIFACT_DIR / "config.json").write_text(json.dumps(config, indent=2))
    print(f"Gespeichert in {ARTIFACT_DIR}")


if __name__ == "__main__":
    main()
