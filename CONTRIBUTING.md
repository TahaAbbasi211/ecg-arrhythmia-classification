# Contributing to BioVanta ECG
Use a topic branch and review [installation](docs/installation.md) and [evaluation](docs/research/evaluation_protocol.md). Include the experiment configuration, seed and subject split for research changes. Choose candidates on DS1 only. Discuss any regression in minority classes, artifacts, portability or latency.

```sh
uv sync --locked
uv run ruff check
uv run ruff format --check
uv run pytest -q
uv run python -m scripts.verify_assets
cd mobile
flutter pub get
flutter analyze
flutter test
```

Golden vectors verify implementations. Keep reference annotations separate and review changes before regenerating fixtures. Do not commit raw databases, personal signals, credentials, signing files or checkpoints. Preserve research-only language and attribution.
