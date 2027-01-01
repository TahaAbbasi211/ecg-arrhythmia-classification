"""Evaluate the protected rule on the second independently reserved patient group."""

from scripts.avd_confirm_data import confirmation
from scripts.avd_cache import prepare, cache
from scripts.avd_report import run

if __name__ == "__main__":
    records = confirmation()
    prepare(records)
    cache(records)
    run(confirm=True)
