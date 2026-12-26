"""Check the frozen sparse review on additional full-timeline negative controls."""

import json
from threadpoolctl import threadpool_limits

from scripts.tcp_data import external_signals, events
from scripts.tcp_study import load as temporal
from scripts.ha_study import record as domain_record
from scripts.mr_study import domain, load, extract, patient, frozen
from scripts.s_data import references
from scripts.verify_assets import digest
from src.research import REPORT


def main():
    cfg, trees = domain()
    bundle = load()[1], cfg, trees
    policy = frozen()["primary"]
    parent = cfg, trees, temporal()["models"]["full"], policy
    cohorts = {}
    for db in ("stdb", "ltafdb", "ltafdb2"):
        rows = {}
        for key, meta, args, peaks, sample, labels in external_signals(db):
            y, missed = references(peaks, sample, labels)
            cm = events(y, args[2], missed)
            ha = domain_record(args, y, cm, parent)
            cp = ha.pop("reference")
            data = extract(args, y, cm, bundle)
            rows[key] = dict(
                cp=cp, ha=ha, status=meta["status"], metric=patient(data, cp, ha, cfg, policy)
            )
        cohorts[db] = rows
        print(db, len(rows), flush=True)
    report = dict(groups=cohorts, frozen=digest(REPORT / "mr-frozen.json"))
    (REPORT / "mr-controls.json").write_text(
        json.dumps(report, separators=(",", ":"), allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
