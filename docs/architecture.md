# Architecture
The [repository overview](../README.md) shows the data flow. Portable inference uses src/portable.py for sanitization, filters, resampling, detection and tree traversal. src/pipeline.py handles model loading and segmentation. src/features_v3.py computes current features. src/features.py supports the older 57-feature forest. Quality and local effects live in independent NumPy modules.

Research-only modules load WFDB, train classifiers, construct grouped folds, compute metrics and simulate streams. scripts/train_v3.py also contains historical prototypes. The versioned scripts and ten notebooks document earlier experiments. Notebook 06 now uses the trusted compact forest. Its saved output describes the former full RF. Notebooks 09 and 10 write to runs/ and 10 requires the legacy environment with WFDB. Treat archived outputs as historical. Current reproduction uses the module commands.

The Dart worker decodes the local bundle and runs DSP and explanation code in an isolate. Result screens receive only analysis data. Android PDF rendering uses a platform channel. The file picker writes only on explicit request. Streamlit caches the shared model only.
