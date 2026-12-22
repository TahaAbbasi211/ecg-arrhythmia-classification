import json
import pytest
from src.pipeline import load_model


def test_untrusted(tmp_path):
    with pytest.raises(ValueError, match="original"):
        load_model(tmp_path / "unknown.joblib")


def test_bad_schema(tmp_path, bundle):
    file = tmp_path / "model.json"
    for key, value in [
        ("feature_names", []),
        ("classes", [1, 0, 2]),
        ("decision_weights", [1, 1, 1, 1]),
        ("iterations", []),
    ]:
        file.write_text(json.dumps({**bundle["model"], key: value}))
        with pytest.raises(ValueError):
            load_model(file)
