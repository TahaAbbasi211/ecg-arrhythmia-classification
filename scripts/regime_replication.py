"""Independent low-burden replication, with full rematching and pooled patient coverage."""

from pathlib import Path
from scripts.dro_report import read
from scripts.regime_report import evaluate, log, table, summarize, sources as scoring_sources
from scripts.regime_train import sources as training_sources
from scripts.regime_audit import check, table as audit_table
from scripts.regime_repeat import FILE, selection, initial, rank, history
from scripts.verify_assets import digest
from src.research import save, REPORT


def sources():
    files = [
        Path("scripts/regime_repeat.py"),
        Path("scripts/regime_replication.py"),
        Path("scripts/regime_audit.py"),
        FILE,
        REPORT / "regime-results.json",
    ]
    return scoring_sources() | {p.as_posix(): digest(p) for p in files}


def verify(first, repeat):
    prior = history() | first["records"]
    seen = {r["dat"] for r in prior.values()}
    records = repeat["records"]
    if set(records) & set(prior) or len({r["dat"] for r in records.values()} - seen) != len(records):
        raise ValueError("Repeated patient or waveform")
    if (
        rank(first) != repeat["arms"]
        or set(records) != set(repeat["arms"])
        or set(records) != set(repeat["yield"])
    ):
        raise ValueError("Incomplete selection")
    for k, r in repeat["yield"].items():
        if r["sparse"] != (r["raw"] * 60 * r["fs"] < r["samples"] * 10):
            raise ValueError("Sparse gate changed")


def groups(previous, rows):
    if set(previous) & set(rows) or not rows:
        raise ValueError("Expected new patients")
    return dict(replication=summarize(rows), pooled=summarize(previous | rows))


if __name__ == "__main__":
    frozen = read("regime-frozen")
    if frozen["sources"] != training_sources():
        raise ValueError("Calibration changed")
    earlier = read("regime-results")
    if any(earlier["sources"][k] != v for k, v in scoring_sources().items()):
        raise ValueError("Frozen policy changed")
    first = initial()
    repeat = selection()
    verify(first, repeat)
    rows = {}
    audit = {}
    for k, r in repeat["yield"].items():
        if not r["sparse"]:
            continue
        record = evaluate(k, repeat["records"][k], frozen)
        for t in ("36", "54"):
            for i, c in enumerate("NS"):
                if sum(record[t]["previous"]["cm"][i]) != first["counts"][k][c]:
                    raise ValueError("Annotation mismatch")
        rows[k] = record
        audit[k] = check(k, record, frozen)[0]
    save(
        REPORT / "regime-repeat.json",
        dict(
            sources=sources(),
            records=rows,
            audit=audit,
            groups=groups(earlier["records"]["fresh"], rows),
        ),
    )
    for name, render, data in (
        ("patients", table, rows),
        ("events", log, rows),
        ("audit", audit_table, audit),
    ):
        (REPORT / f"regime-repeat-{name}.csv").write_text(
            render(dict(replication=data)), encoding="utf8", newline=""
        )
