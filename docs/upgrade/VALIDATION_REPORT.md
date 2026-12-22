# Local verification
| Check | Result |
|---|---|
| Python including optional PyTorch | 93 passed. An unrelated installed Dash pytest plugin emits a deprecation warning. |
| Clean uv sync --locked | 92 passed, 1 optional PyTorch test skipped. NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, WFDB 5.16.0. |
| Isolated legacy | scikit-learn 1.6.1 and JSON RF matched within absolute 1e-6 on 500 seeded 57-feature vectors. Original two failing tests retained. |
| Python tooling | Ruff check and format verification passed. Registry and Flutter asset comparisons passed. |
| Data | 48 MIT-BIH, 78 SVDB and 15 NSTDB checksums and metadata verified. |
| Streamlit | 13 AppTest cases including helper parameters. Local HTTP health returned 200 and ok. No hosted deployment. |
| Flutter 3.47.9 and Dart 3.13.7 | Analyze clean. 80 tests passed, including cancellable worker, original vectors and six transformed samples. |
| APK | Debug ARM64 4.1.0-dev+6, 85,127,315 bytes. Packaged model and configuration checked against authoritative bytes. |
| External | Remote CI, physical Android, Persian PDF rendering, BLE and clinical use unverified. |

Use [contributor commands](../../CONTRIBUTING.md), [training](../training.md) and [evaluation](../evaluation.md). The debug APK is mobile/build/app/outputs/flutter-apk/app-debug.apk with SHA256 9a20f7ba2f62b543c34119d6586e7f9a413472498023aeb878c283cecb135934. The Android debug tooling includes INTERNET permission. The main manifest adds no network permission. No release signing or upload performed. The first APK attempt failed at Kotlin PDF cleanup. An explicit finally block fixed the compile error. Gradle warns about future Flutter support for Android Gradle Plugin 8.11.1.

The original golden set had 78 N, 0 S, 33 V predictions. The separate [regression fixture](../../export/regression.json) adds full sample 100, a drop, shorter duration, deterministic interference, 180 Hz input and flatline. Tests compare complete classified peak and label arrays, raw and weighted scores within 1e-6, selected features and effects within 1e-10, and quality. No calibration is deployed. [Reference annotations](../research/results/sample_annotations.json) were independently recovered using verified notebook offsets. The five predicted S events in sample 100 match five mapped S references. These demonstration clips were selected for ectopy and cannot estimate population performance.
