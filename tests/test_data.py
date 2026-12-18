"""Tests für die Datenvorbereitung."""
import numpy as np
import pandas as pd

from forecast.data import make_windows, time_split


def test_make_windows_shapes_and_values():
    values = np.arange(10, dtype="float32")          # 0, 1, ..., 9
    X, y = make_windows(values, window=3, horizon=2)

    assert X.shape == (6, 3)                          # 10 - 3 - 2 + 1 = 6 Fenster
    assert y.shape == (6, 2)
    np.testing.assert_array_equal(X[0], [0, 1, 2])
    np.testing.assert_array_equal(y[0], [3, 4])       # Ziel folgt direkt auf die Eingabe


def test_time_split_keeps_order_and_has_no_overlap():
    series = pd.Series(range(100), index=pd.date_range("2000-01-01", periods=100))
    train, val, test = time_split(series)

    assert len(train) + len(val) + len(test) == 100
    # Kein Leakage: alles im Training liegt zeitlich VOR Validierung und Test
    assert train.index.max() < val.index.min()
    assert val.index.max() < test.index.min()
