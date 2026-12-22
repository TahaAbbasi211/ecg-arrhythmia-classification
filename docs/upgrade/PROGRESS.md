# BioVanta upgrade

0 IN PROGRESS — clean main 2facb76a1a9c8a032b2ff8e765f3f9077df3bc1a. 1–16 NOT STARTED.
 
0 VERIFIED. 1 IN PROGRESS.

1 PARTIALLY VERIFIED — 81 original and 2 new tests pass, Ruff clean, asset gate passed. Isolated legacy and clean sync running. 2 IN PROGRESS.

1 VERIFIED locally including legacy parity on 500 random inputs (absolute 1e-6). 2 PARTIALLY VERIFIED — MITDB 48 and SVDB 78 validated, NSTDB fetching, training started. 3 IN PROGRESS.

2 VERIFIED on 48/78/15 recordings. Rebuilt 249978-byte candidate in runs. 3 PARTIALLY VERIFIED — A matches historical matrix, B includes 232, protocol tests pass. C and D running. 4 IN PROGRESS.

3 A/B/D VERIFIED. 4 grouped experiments running. 5 VERIFIED sample perturbations and 12 noise ECGs. Rolling RMS REJECTED AFTER EXPERIMENT due to lost peaks. 6 initial quality REJECTED AFTER EXPERIMENT (all scores 100), revised drift and curvature check in progress. 7 Python logit decomposition VERIFIED, Dart pending. 8 IN PROGRESS.

3 C VERIFIED, four outer patient folds. 4 paired ablations completed, diagnostics resumed after OOF generation. 6 curvature/slow-drift heuristic and synthetic tests passed. 7–8 VERIFIED Python attribution and reliability checks. Temperature scaling REJECTED AFTER EXPERIMENT. 9 PARTIALLY VERIFIED three epochs each on CPU. 10 VERIFIED desktop batch and ONNX comparison. 11 IN PROGRESS.

11 PARTIALLY VERIFIED — 79 widget and parity tests, cancellation revision in test, debug APK dependency downloads running. 12 VERIFIED Streamlit AppTest. 13 PARTIALLY VERIFIED simulator, physical sensors unverified. 14 IN PROGRESS including clean locked environment and extended fixtures. 15 IN PROGRESS.

11 PARTIALLY VERIFIED — Flutter analyze clean, 80 tests, corrected Android PdfDocument cleanup, debug ARM64 build succeeded with bundled checksums verified. 12 VERIFIED health 200 and AppTest. 14 VERIFIED 93 tests with torch, clean uv 92 plus 1 optional skip and legacy parity. 15 IN PROGRESS reports. 16 IN PROGRESS locked training check.
