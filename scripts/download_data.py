import argparse
from src.datasets import AVAILABLE, acquire

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=AVAILABLE, required=True)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    acquire(args.dataset, args.offline)
