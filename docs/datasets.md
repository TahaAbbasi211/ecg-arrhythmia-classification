# Data acquisition
Run the three download commands in the [README](../README.md). Each manifest in configs/ records version 1.0.0, local path, rate, official RECORDS list and the required subset of SHA256SUMS.txt. Only waveform, header and available reference annotation files are acquired over HTTPS from physionet.org/files. Existing files are checked and preserved. Downloads retry up to five times and install only verified bytes.

```sh
uv run python -m scripts.download_data --dataset mitdb --offline
uv run python -m scripts.validate_data --dataset mitdb svdb nstdb
```

Validation never fetches data. It writes ignored metadata.json per dataset with lead names, samples, rate, missing values and annotation counts. The three standalone noise files have no beat labels. See the [dataset card](dataset_card.md) for provenance and [evaluation protocol](research/evaluation_protocol.md) for the documented SVDB boundary exception.
