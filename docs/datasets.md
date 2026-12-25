# Data acquisition
Run the three download commands in the [README](../README.md). Each manifest in configs/ records version 1.0.0, local path, rate, official RECORDS list and the required subset of SHA256SUMS.txt. Only waveform, header and available reference annotation files are acquired over HTTPS from physionet.org/files. Existing files are checked and preserved. Downloads retry up to five times and install only verified bytes.

```sh
uv run python -m scripts.download_data --dataset mitdb --offline
uv run python -m scripts.validate_data --dataset mitdb svdb nstdb
```

Validation never fetches data. It writes ignored metadata.json per dataset with lead names, samples, rate, missing values and annotation counts. The three standalone noise files have no beat labels. See the [dataset card](dataset_card.md) for provenance and [evaluation protocol](research/evaluation_protocol.md) for the documented SVDB boundary exception.

## Optional independent S evaluation

Use `uv run --locked python -m scripts.download_data --dataset incartdb` to acquire the [St Petersburg INCART 12-lead Arrhythmia Database](https://physionet.org/content/incartdb/1.0.0/). The [S study](research/s_specialist.md) uses channel II and groups multiple recordings per patient for paired resampling. The extra database is unnecessary for the default three-database workflow. The [manifest](../configs/incartdb.json) pins RECORDS and the corresponding SHA256SUMS.txt entries at version 1.0.0.

## Optional pre-QRS CNN and RR experiment

The [hybrid study](research/p_hybrid.md) uses MIT-BIH DS1 and INCART for development. It tests on the [European ST-T Database](https://physionet.org/content/edb/1.0.0/) with the [EDB manifest](../configs/edb.json). Run `uv run --locked python -m scripts.download_data --dataset edb` to acquire the 270 pinned files. The [evaluation code](../scripts/p_external.py) groups the 90 records by 79 patients and verifies all file hashes before scoring. Data stay outside version control.

## Optional long-term R-peak evaluation

The [confirmation study](research/r_confirmation.md) uses all seven records of the [MIT-BIH Long-Term ECG Database](https://physionet.org/content/ltdb/1.0.0/) (George Moody, PhysioNet, version 1.0.0, ODC-By 1.0). Run `uv run --locked python -m scripts.download_data --dataset ltdb` to acquire the [21 pinned files](../configs/ltdb.json). The first channel uses digital counts, with a fixed factor of 1/200 for processing. This does not establish physical mV calibration. Group the 151 non-overlapping analysis blocks by source record for resampling.

## Optional external multiclass screening test

The [screening study](research/vf_guard.md) evaluates the first 12 entries of RECORDS from the [Long Term AF Database](https://physionet.org/content/ltafdb/1.0.0/) hosted by PhysioNet, version 1.0.0. Use `uv run --locked python -m scripts.download_data --dataset ltafdb` to acquire the 36 [pinned files](../configs/ltafdb.json). Evaluation verifies the [first six hours](../configs/ltafdb-6h.json) of each waveform separately. The study also uses both channels of the three [NSTDB noise recordings](https://physionet.org/content/nstdb/1.0.0/). The data stay local.
