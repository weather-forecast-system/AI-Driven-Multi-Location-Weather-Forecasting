
import pandas as pd
import requests
import subprocess
import sys
from pathlib import Path
from datetime import date, timedelta

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "dataset" / "weather_data.csv"
PREPROCESS_PATH = BASE_DIR / "src" / "preprocessing.py"

# 20 Indian cities
cities = {
    "Coimbatore": (11.0168, 76.9558),
    "Chennai": (13.0827, 80.2707),
    "Madurai": (9.9252, 78.1198),
    "Bangalore": (12.9716, 77.5946),
    "Mumbai": (19.0760, 72.8777),
    "Delhi": (28.6139, 77.2090),
    "Hyderabad": (17.3850, 78.4867),
    "Kolkata": (22.5726, 88.3639),
    "Pune": (18.5204, 73.8567),
    "Kochi": (9.9312, 76.2673),
    "Trichy": (10.7905, 78.7047),
    "Salem": (11.6643, 78.1460),
    "Erode": (11.3410, 77.7172),
    "Tirunelveli": (8.7139, 77.7567),
    "Thanjavur": (10.7870, 79.1378),
    "Mysore": (12.2958, 76.6394),
    "Ahmedabad": (23.0225, 72.5714),
    "Jaipur": (26.9124, 75.7873),
    "Lucknow": (26.8467, 80.9462),
    "Visakhapatnam": (17.6868, 83.2185)
}

# Collect the previous 30 days
end_date = date.today() - timedelta(days=1)
start_date = end_date - timedelta(days=29)

url = "https://archive-api.open-meteo.com/v1/archive"

new_records = []

print("Starting weather data collection...")

for city, coordinates in cities.items():

    latitude, longitude = coordinates

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "daily": (
            "temperature_2m_mean,"
            "relative_humidity_2m_mean,"
            "precipitation_sum,"
            "wind_speed_10m_mean,"
            "pressure_msl_mean"
        ),
        "timezone": "Asia/Kolkata",
        "wind_speed_unit": "kmh"
    }

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()

        data = response.json()

        if "daily" not in data:
            print(f"No daily data available for {city}")
            continue

        daily = data["daily"]

        city_df = pd.DataFrame({
            "time": daily["time"],
            "temperature_2m_mean": daily["temperature_2m_mean"],
            "relative_humidity_2m_mean": daily["relative_humidity_2m_mean"],
            "precipitation_sum": daily["precipitation_sum"],
            "wind_speed_10m_mean": daily["wind_speed_10m_mean"],
            "pressure_msl_mean": daily["pressure_msl_mean"]
        })

        city_df["city"] = city

        new_records.append(city_df)

        print(f"Collected data for {city}")

    except Exception as e:
        print(f"Error collecting {city}: {e}")

# Save collected data
if new_records:

    new_data = pd.concat(new_records, ignore_index=True)

    if DATA_PATH.exists():
        old_data = pd.read_csv(DATA_PATH)
        combined = pd.concat([old_data, new_data], ignore_index=True)
    else:
        combined = new_data

    combined["time"] = pd.to_datetime(combined["time"])

    combined = combined.drop_duplicates(
        subset=["city", "time"],
        keep="last"
    )

    combined = combined.sort_values(["city", "time"])

    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)

    combined.to_csv(DATA_PATH, index=False)

    print("\nWeather data saved successfully!")
    print("Total records:", len(combined))

    # Run preprocessing automatically
    print("\nStarting preprocessing...")

    subprocess.run(
        [sys.executable, str(PREPROCESS_PATH)],
        cwd=BASE_DIR,
        check=True
    )

    print("\nDaily weather update completed!")

else:
    print("No new weather data was collected.")
