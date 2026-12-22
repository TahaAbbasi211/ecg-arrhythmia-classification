import json
from pathlib import Path
import numpy as np
import pytest
from src.pipeline import analyze_portable
from src.portable import SignalError
from scripts.extended_vectors import cases


def test_transformed_samples():
    expected = json.loads(Path("export/regression.json").read_text())
    assert expected["full"]["pred"].count(1) == 5
    for name, row in cases():
        ref = expected[name]
        for k in ("quality", "pred", "peaks"):
            assert row[k] == ref[k]
        for k in ("scores", "raw"):
            np.testing.assert_allclose(row[k], ref[k], atol=1e-6, rtol=0)
        for actual, check in zip(row["checks"], ref["checks"], strict=True):
            np.testing.assert_allclose(actual["features"], check["features"], atol=1e-10, rtol=0)


def test_extreme_rate_and_input(bundle):
    with pytest.raises(SignalError):
        analyze_portable(np.zeros(50), 1e-20, bundle)
    assert not len(analyze_portable([1e100] * 720, 360, bundle)["pred"])
