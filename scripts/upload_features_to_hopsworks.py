from features.hopsworks_store import upload_weather_features


def main():
    uploaded_rows = upload_weather_features()
    print(f"Successfully uploaded {uploaded_rows} weather feature rows to Hopsworks.")


if __name__ == "__main__":
    main()