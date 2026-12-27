from features.hopsworks_store import download_models
from models.train import TARGETS


def main():
    fetched = download_models(TARGETS)
    print(f"Downloaded {len(fetched)} of {len(TARGETS)} models: {', '.join(fetched)}")


if __name__ == "__main__":
    main()