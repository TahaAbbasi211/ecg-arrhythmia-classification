"""Compact paired patient counts for both matching tolerances."""

import csv
from io import StringIO
import numpy as np
from scripts.dro_report import read
from src.research import REPORT


def table(records):
    output = StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(
        [
            "sample",
            "patient",
            "tolerance_ms",
            "class",
            "references",
            "rr_correct",
            "refined_correct",
            "adaptive_correct",
            "refined_fp",
            "adaptive_fp",
            "new_unscored",
        ]
    )
    for cohort, rows in records.items():
        for patient, r in sorted(rows.items()):
            for t, ms in (("36", 100), ("54", 150)):
                row = r[t]
                rr, old, new = [np.array(row[k]["cm"]) for k in ("before", "refined", "adaptive")]
                calls = np.array(row["adaptive"]["calls"]) - row["refined"]["calls"]
                for j, c in enumerate("SV", 1):
                    writer.writerow(
                        [
                            cohort,
                            patient,
                            ms,
                            c,
                            rr[j].sum(),
                            rr[j, j],
                            old[j, j],
                            new[j, j],
                            old[:, j].sum() - old[j, j],
                            new[:, j].sum() - new[j, j],
                            calls[j - 1] - (new[:, j] - old[:, j]).sum(),
                        ]
                    )
    return output.getvalue()


if __name__ == "__main__":
    (REPORT / "pim-patients.csv").write_text(
        table(read("pim-results")["records"]), encoding="utf-8", newline=""
    )
