import argparse
from src.datasets import AVAILABLE, DATABASES, validate

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=AVAILABLE, nargs="+", default=DATABASES)
    for db in p.parse_args().dataset:
        validate(db)
