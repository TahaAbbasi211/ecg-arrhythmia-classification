"""Run prior detectors on the reserved ECGs, then extract candidate features."""

import argparse
from scripts.avd_cache import prepare, cache
from scripts.lqr_cache import prepare as low_gain
from scripts.pnm_cache import prepare as morphology
from scripts.pnm_reserve import independent
from scripts.pnm_confirm_data import confirmation


def run(second):
    records = confirmation() if second else independent()
    prepare(records)
    cache(records)
    low_gain(dict(pnm=records))
    morphology(dict(confirmation=records) if second else dict(held=records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirmation", action="store_true")
    run(parser.parse_args().confirmation)
