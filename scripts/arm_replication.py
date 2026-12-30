"""Replicate frozen operating points and quantify threshold sensitivity."""

from pathlib import Path
from scripts.arm_data import used, manifest
from scripts.arm_repeat import selection, FILE
from scripts.arm_report import score, table, events, summarize
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.research import REPORT, save


def sources():
    files = [
        FILE,
        Path("scripts/arm_repeat.py"),
        Path(__file__).relative_to(Path.cwd()),
        REPORT / "arm-results.json",
        REPORT / "arm-frozen.json",
    ]
    return {p.as_posix(): digest(p) for p in files}


def groups(first, second):
    if not first or not second or set(first) & set(second):
        raise ValueError("Expected independent nonempty screens")
    return dict(replication=summarize(second), pooled=summarize(first | second))


def run():
    frozen = read("arm-frozen")
    primary = read("arm-results")["records"]
    prior = used() | manifest()["records"]
    seen = {r["dat"] for r in prior.values()}
    data = selection()
    records = data["records"]
    if set(records) & set(prior) or len({v["dat"] for v in records.values()} - seen) != len(records):
        raise ValueError("Patient or waveform reuse")
    if set(records) != set(data["yield"]):
        raise ValueError("Incomplete screen")
    rows = {
        k: score(k, records[k], frozen["threshold"]) for k, r in data["yield"].items() if r["sparse"]
    }
    sensitivity = {}
    for k, v in frozen["changed_when_omitted"].items():
        test = score(k, prior[k], v["threshold"])
        sensitivity[k] = dict(threshold=v["threshold"], **{t: test[t]["adaptive"] for t in ("36", "54")})
    result = dict(
        sources=sources(), groups=groups(primary["held"], rows), records=rows, omitted=sensitivity
    )
    save(REPORT / "arm-replication.json", result)
    (REPORT / "arm-replication.csv").write_text(
        table(dict(replication=rows)), encoding="utf8", newline=""
    )
    (REPORT / "arm-replication-events.csv").write_text(
        events(dict(replication=rows)), encoding="utf8", newline=""
    )


if __name__ == "__main__":
    run()
