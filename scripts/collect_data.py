
from features.ingestion import collect_all_data


def main():
    results = collect_all_data()

    print("\n========== AGENTWEATHER DATA COLLECTION ==========")

    if "openweather" in results:
        print("OpenWeather: SUCCESS")
    else:
        print("OpenWeather: FAILED")

    if "aqicn" in results:
        print("AQICN: SUCCESS")
    else:
        print("AQICN: FAILED")

    if "openmeteo" in results:
        print("Open-Meteo: SUCCESS")
        print("Forecast records:", len(results["openmeteo"]))
    else:
        print("Open-Meteo: FAILED")

    print("\nCollection process finished.")


if __name__ == "__main__":
    main()
