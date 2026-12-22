# Model export and asset checks
The canonical artifact is export/ecg_model_v3.json. Its companion configuration stores the SOS coefficients, window, rate, classes and multipliers. Registry digests normalize CRLF to LF for platform consistency. Run `uv run python -m scripts.verify_assets` to check the registry and both Flutter copies. Add --sync to copy the validated sources into mobile/assets. No automatic candidate promotion.

Use `uv run python -m scripts.export_model runs/ID` with the directory printed by scripts.train. It writes candidate.json. The historical v3 exporter now writes under runs/historical-v3. The current fitted version may differ from frozen early-stopped training.

The original legacy API recognizes only the exact bundled path and pinned binary SHA. It evaluates the existing exported forest with its original decision multipliers. For the isolated binary check run `uv run --isolated --locked --no-default-groups --group legacy python -m scripts.verify_legacy`. Only this verifier deserializes the digest-checked bytes under scikit-learn 1.6.1. Never unpickle an external model.
