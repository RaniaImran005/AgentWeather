from features.hopsworks_store import upload_history


def main():
    observations, features = upload_history()
    print(f"Uploaded {observations} raw observation rows and {features} feature rows.")


if __name__ == "__main__":
    main()