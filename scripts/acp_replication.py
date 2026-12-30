"""Report the second early-N screen and a descriptive combined estimate."""

from pathlib import Path
from threadpoolctl import threadpool_limits
from scripts.acp_repeat import FILE, selection
from scripts.acp_report import score, summarize, table, events, sources as original
from scripts.acp_stability import check
from scripts.dro_report import read
from scripts.verify_assets import digest
from src.research import REPORT, save


def sources():
    files = [
        FILE,
        REPORT / "acp-results.json",
        Path("scripts/acp_replication.py"),
        Path("scripts/acp_repeat.py"),
        Path("scripts/acp_stability.py"),
    ]
    return original() | {p.as_posix(): digest(p) for p in files}


def groups(first, rows):
    if set(first) & set(rows):
        raise ValueError("Overlapping screens")
    return dict(replication=summarize(rows), pooled=summarize(first | rows))


if __name__ == "__main__":
    data = selection()
    first = read("acp-results")["records"]["held"]
    rows = {k: score(k, data["records"][k]) for k, r in data["yield"].items() if r["sparse"]}
    with threadpool_limits(1):
        sensitivity = {k: check(k) for k, r in rows.items() if r["abstentions"]}
    save(
        REPORT / "acp-replication.json",
        dict(records=rows, groups=groups(first, rows), stability=sensitivity, sources=sources()),
    )
    (REPORT / "acp-replication.csv").write_text(
        table(dict(replication=rows)), encoding="utf-8", newline=""
    )
    (REPORT / "acp-replication-events.csv").write_text(
        events(dict(replication=rows)), encoding="utf-8", newline=""
    )
