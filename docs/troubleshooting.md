# Troubleshooting
* A missing WFDB file requires the corresponding download command. Preserve files that fail a checksum before acquiring a new copy. Validate the entire dataset.
* If uv reports a locked Windows DLL, close processes using that virtual environment or select a fresh UV_PROJECT_ENVIRONMENT. Use separate isolated legacy verification.
* For mismatched mobile artifacts use the [asset verifier](model_export.md). Do not edit golden expected values to mask discrepancies.
* For empty output check duration, sample rate, polarity, time-column selection, missing runs and clipping. An empty result cannot establish an absence of ectopic beats.
* For Android build issues verify Flutter SDK location, Android components, Gradle cache and connectivity. A test pass alone does not establish APK success.
