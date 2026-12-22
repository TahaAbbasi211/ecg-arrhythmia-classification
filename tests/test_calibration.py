import numpy as np
import pytest
from src.calibration import temperature, selective, reliability


def test_temperature():
    p = np.array([[0.2, 0.3, 0.5], [1.0, 0.0, 0.0]])
    y = np.array([2, 0])
    np.testing.assert_allclose(temperature(p, 1), p, atol=1e-14)
    assert selective(y, p, 0.5)["coverage"] == 0.5
    assert reliability(y, p)["brier"] == pytest.approx(0.19)
    with pytest.raises(ValueError):
        temperature(p, 0)
