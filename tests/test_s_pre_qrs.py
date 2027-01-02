"""Patient weighting, archived peak selection and WFDB replay without network access."""

import csv
from hashlib import sha256
import json

import numpy as np
import pytest
import wfdb
from threadpoolctl import threadpool_limits

from scripts import s_pre_qrs as audit, s_pre_qrs_replay as replay
from src.cld import FIELDS, embedding


def test_controls_keep_patients_separate_and_undo_cld_scale():
    x = np.ones((5, len(FIELDS)))
    x[:, FIELDS.index("pre")] = [0.01, 0.03, 0.08, 0.04, 0.09]
    x[:, FIELDS.index("shape")] = 0.95
    bank = dict(owners=list("aaabc"), centers=embedding(x))

    def row(label):
        return dict(ref100=label, ref150=label)

    rows = dict(a=[row("N"), dict(ref100="S", ref150="N")], b=[row("S")], c=[row("S"), row("N")])
    result = audit.profiles(bank, rows)
    assert result["a"]["pre"] == pytest.approx(0.03)
    assert result["b"]["qrs"] == pytest.approx(0.95)
    assert result["c"]["group"] == "mixed"
    scores = audit.compare(result)
    assert scores["patients"] == {"N": 1, "S": 1}
    assert scores["pre"]["probability"] == 1
    assert scores["one_minus_qrs"]["probability"] == 0.5
    with pytest.raises(ValueError, match="Empty"):
        audit.compare(result, exclude=["a"])


def test_archive_and_peak_list_reproduce(tmp_path, monkeypatch):
    expected = audit.checked(audit.OUTPUT)
    ledger = audit.PEAKS
    monkeypatch.setattr(audit, "OUTPUT", tmp_path / "report.json")
    monkeypatch.setattr(audit, "PEAKS", tmp_path / "peaks.csv")
    with threadpool_limits(1):
        audit.run()
    actual = json.loads(audit.OUTPUT.read_text())
    actual["sources"][ledger.as_posix()] = actual["sources"].pop(audit.PEAKS.as_posix())
    assert actual == expected
    assert ledger.read_text() == audit.PEAKS.read_text()
    with ledger.open() as stream:
        events = list(csv.DictReader(stream))
    assert len({(e["patient"], e["peak_360hz"]) for e in events}) == len(events) == 1163
    assert sum(e["reference"] == "N" for e in events) == 1102


def lead():
    t = np.arange(1, 51) * 360
    samples = np.arange(51 * 250)
    x = np.zeros(len(samples))
    for j in range(1, 51):
        offset = samples - j * 250
        x += np.exp(-((offset / 3) ** 2)) + 0.1 * np.exp(-(((offset + 40) / 6) ** 2))
    return x, t, np.repeat("N", len(t))


def test_waveform_change_is_detected_and_queries_excluded():
    signal, t, y = lead()
    peaks = t[[19, 29]]
    signal[30 * 250 - 40 : 30 * 250 - 33] += 0.12
    baseline, altered = list(replay.evidence(signal, t, y, peaks, "N", t[[19, 29, 30]]))
    assert baseline[2:4] == altered[2:4] == ("ok", 46)
    assert baseline[4] < 0.001 and altered[4] > 0.01
    assert baseline[5] > 0.99 and altered[5] > 0.99
    with pytest.raises(ValueError, match="reference"):
        list(replay.evidence(signal, t, y, peaks, "S", peaks))
    with pytest.raises(ValueError, match="peak grid"):
        list(replay.evidence(signal, t, y, peaks[::-1], "N", peaks))


def test_unusable_windows_are_not_zero_residuals():
    signal, t, y = lead()
    for x, calls, reason in [(signal, t, "insufficient_anchors"), (signal * 0, t[:1], "invalid_window")]:
        (event,) = replay.evidence(x, t, y, t[:1], "N", calls)
        assert event[2] == reason and event[4:] == (None, None)


def test_local_wfdb_end_to_end_and_changed_signal(tmp_path, monkeypatch):
    signal, t, y = lead()
    y[24] = "S"
    wfdb.wrsamp(
        "fixture",
        fs=250,
        units=["mV"],
        sig_name=["ECG"],
        p_signal=signal[:, None],
        fmt=["16"],
        write_dir=str(tmp_path),
    )
    wfdb.wrann("fixture", "atr", sample=t * 250 // 360, symbol=list(y), write_dir=str(tmp_path))
    hashes = {
        ext: sha256((tmp_path / f"fixture.{ext}").read_bytes()).hexdigest()
        for ext in ("hea", "dat", "atr")
    }
    record = dict(segment="nested/fixture", hashes=hashes)
    key = "test"
    ledger = tmp_path / "peaks.csv"
    ledger.write_text(f"patient,peak_360hz,reference\n{key},{t[24]},S\n")
    monkeypatch.setattr(audit, "PEAKS", ledger)
    monkeypatch.setattr(audit, "records", lambda: {key: record})
    monkeypatch.setattr(audit, "checked", lambda path: dict(recordings={key: dict(selected=1)}))
    monkeypatch.setattr(audit, "cohort", lambda role: ([], {}, {key: [dict(peak_360hz=t[24])]}))
    output = tmp_path / "results.csv"
    replay.run(output, tmp_path)
    with output.open() as stream:
        (row,) = csv.DictReader(stream)
    assert row["reference"] == "S" and row["status"] == "ok"
    assert float(row["pre_residual"]) < 0.001
    with pytest.raises(FileExistsError):
        replay.run(output, tmp_path)
    (tmp_path / "fixture.dat").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum"):
        replay.load(record, tmp_path)
