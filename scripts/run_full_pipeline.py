from scripts.train import train
from scripts.export_model import export
from scripts.verify_assets import verify
from src.datasets import DATABASES, validate

if __name__ == "__main__":
    from scripts.evaluate import evaluate

    verify()
    for db in DATABASES:
        validate(db)
    export(train())
    evaluate()
