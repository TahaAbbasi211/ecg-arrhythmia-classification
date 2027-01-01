"""Reserve a disjoint test set by aggregate counts before viewing waveform scores."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from scripts.pnm_confirm_data import unused, FILE as OLD, fetch, SUMS, save, burden, name, download

FILE = Path("configs/npr.json")


def remaining():
    keys, seen = unused()
    old = json.loads(OLD.read_text())["records"]
    seen.update(r["hashes"]["dat"] for r in old.values())
    return sorted(set(keys) - set(old)), seen


def reserve():
    keys, seen = remaining()
    files = {name(k, i): {} for k in keys for i in range(1, 15)}
    with fetch("SHA256SUMS.txt", SUMS).open() as stream:
        for line in stream:
            h, fn = line.split()
            stem, _, ext = fn.rpartition(".")
            if stem in files and ext in ("atr", "dat", "hea"):
                files[stem][ext] = h
    files = {s: h for s, h in files.items() if len(h) == 3 and h["dat"] not in seen}
    counts = json.loads(OLD.read_text())["counts"]
    new = {s: h for s, h in files.items() if s not in counts}
    with ThreadPoolExecutor(12) as io:
        counts.update(dict(zip(new, io.map(burden, new.items()), strict=True)))
    records = {}
    for role, limit in (("V", 22), ("S", 34), ("Q", 40)):
        for s in sorted(files, key=lambda s: (-counts[s][role], -counts[s]["V"], s)):
            k = s.split("/")[1]
            if (
                k not in records
                and counts[s]["V"]
                and counts[s]["N"] >= 100
                and files[s]["dat"] not in seen
            ):
                records[k] = dict(segment=s, hashes=files[s])
                seen.add(files[s]["dat"])
            if len(records) == limit:
                break
    if len(records) != 40:
        raise ValueError("Too few independent records")
    return dict(records=records, counts={s: counts[s] for s in files})


def independent():
    records = json.loads(FILE.read_text())["records"]
    keys, seen = remaining()
    if (
        len(records) != 40
        or not set(records) <= set(keys)
        or len({r["hashes"]["dat"] for r in records.values()} - seen) != 40
        or any(k != r["segment"].split("/")[1] for k, r in records.items())
    ):
        raise ValueError("Invalid sample")
    return records


def prepare(records):
    from scripts.avd_cache import prepare as run, cache
    from scripts.lqr_cache import prepare as low_gain
    from scripts.pnm_cache import prepare as morphology

    with ThreadPoolExecutor(6) as io:
        list(io.map(download, records.items()))
    run(records)
    cache(records)
    low_gain(dict(npr=records))
    morphology(dict(npr=records))


if __name__ == "__main__":
    import sys

    if "--prepare" in sys.argv:
        prepare(independent())
    else:
        data = reserve()
        if FILE.exists() and json.loads(FILE.read_text()) != data:
            raise ValueError("Changed reservation")
        save(FILE, data)
        records = independent()
        print(
            {c: sum(data["counts"][r["segment"]][c] for r in records.values()) for c in "NSVQ"},
            flush=True,
        )
