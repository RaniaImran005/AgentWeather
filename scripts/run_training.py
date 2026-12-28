"""Daily training: read the Feature Store, train, and publish better models.

Run from the project root:  python -m scripts.run_training
"""
from features.hopsworks_store import download_models, read_training_data
from models import train
from scripts import explain_models, publish_models


def main():
    data = read_training_data()
    print(f"Read {len(data)} rows, {data['timestamp'].min()} to {data['timestamp'].max()}")
    train.DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(train.DATA_FILE, index=False)

    # The current models, so a new one must beat them to replace them
    print("Downloaded models:", download_models(train.TARGETS))

    train.main()
    publish_models.main()
    explain_models.main()


if __name__ == "__main__":
    main()