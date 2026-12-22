# Installation
Use Python 3.12 in the project root. For portable inference install NumPy and run `python -c "from src.pipeline import load_model; print(load_model()['feature_count'])"`. Expect 84. Install requirements.txt for the web app. Use `python -m streamlit run app/streamlit_app.py` and select a sample. Avoid identifiable uploads.

Use `uv sync --locked` for tests, web, training and evaluation. Use `uv run --locked --group deep python -m scripts.deep` only after building development inputs. The edge group includes ONNX. With pip, requirements-dev.txt provides an unlocked alternative. Legacy verification is isolated as described in [model export](model_export.md). Flutter setup is in [mobile](mobile.md).
