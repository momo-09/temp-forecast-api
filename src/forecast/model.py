"""Das neuronale Netz: ein kleines LSTM."""
import torch
from torch import nn


class TempForecaster(nn.Module):
    """Liest eine Folge von Temperaturen und gibt HORIZON Werte aus.

    Eingabe:  (batch, window)       z. B. (64, 30)
    Ausgabe:  (batch, horizon)      z. B. (64, 7)
    """

    def __init__(self, horizon: int, hidden_size: int = 64, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,          # ein Messwert pro Zeitschritt
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=0.1,
        )
        self.head = nn.Linear(hidden_size, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(-1)              # (batch, window) -> (batch, window, 1)
        out, _ = self.lstm(x)            # (batch, window, hidden)
        last = out[:, -1, :]             # nur der letzte Zeitschritt fasst alles zusammen
        return self.head(last)           # (batch, horizon)
