import pandas as pd
import numpy as np
import joblib
import os

from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load dataset
df = pd.read_csv("dataset/cleaned_weather_data.csv")

df["time"] = pd.to_datetime(df["time"])

# Five weather parameters
targets = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "pressure_msl_mean"
]

LOOKBACK = 15
FORECAST = 15

# Convert weather values to numeric
for col in targets:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["time", "city"] + targets)

# Create sequences
X_train_list = []
y_train_list = []
X_test_list = []
y_test_list = []
test_cities = []

for city, group in df.groupby("city"):

    group = group.sort_values("time").reset_index(drop=True)

    values = group[targets].values
    dates = group["time"]

    split_index = int(len(group) * 0.8)

    for i in range(len(group) - LOOKBACK - FORECAST + 1):

        # Ensure 30 consecutive calendar days
        window_dates = dates.iloc[i:i + LOOKBACK + FORECAST]

        if not (window_dates.diff().dropna().dt.days == 1).all():
            continue

        input_data = values[i:i + LOOKBACK]
        output_data = values[
            i + LOOKBACK:i + LOOKBACK + FORECAST
        ]

        X = input_data.flatten()
        y = output_data.flatten()

        target_start = i + LOOKBACK
        target_end = target_start + FORECAST

        if target_end <= split_index:
            X_train_list.append(X)
            y_train_list.append(y)

        elif target_start >= split_index:
            X_test_list.append(X)
            y_test_list.append(y)
            test_cities.append(city)

# Check data
if len(X_train_list) == 0 or len(X_test_list) == 0:
    raise ValueError(
        "Not enough consecutive daily data for training/testing."
    )

X_train = np.array(X_train_list)
y_train = np.array(y_train_list)

X_test = np.array(X_test_list)
y_test = np.array(y_test_list)

# Normalize data
x_scaler = StandardScaler()
y_scaler = StandardScaler()

X_train = x_scaler.fit_transform(X_train)
X_test = x_scaler.transform(X_test)

y_train = y_scaler.fit_transform(y_train)

# Train Random Forest Model
model = RandomForestRegressor(
    n_estimators=30,
    random_state=42,
    n_jobs=-1,
    verbose=1
)
print("model training started...",flush=True)
model.fit(X_train, y_train)

# Predict next 15 days
predictions_scaled = model.predict(X_test)

predictions = y_scaler.inverse_transform(
    predictions_scaled
)

# Evaluation
mae = mean_absolute_error(
    y_test.flatten(),
    predictions.flatten()
)

rmse = np.sqrt(
    mean_squared_error(
        y_test.flatten(),
        predictions.flatten()
    )
)

print("\nMODEL TRAINING COMPLETED")
print("-------------------------")
print("Training sequences:", len(X_train))
print("Testing sequences:", len(X_test))
print("Input days:", LOOKBACK)
print("Output days:", FORECAST)
print("Weather parameters:", len(targets))
print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))

# City-wise evaluation
print("\nCITY-WISE MAE")

results = []

for i, city in enumerate(test_cities):

    city_actual = y_test[i].reshape(FORECAST, len(targets))
    city_predicted = predictions[i].reshape(
        FORECAST, len(targets)
    )

    results.append({
        "city": city,
        "actual": city_actual.flatten(),
        "predicted": city_predicted.flatten()
    })

results_df = pd.DataFrame(results)

for city, group in results_df.groupby("city"):

    actual = np.concatenate(group["actual"].values)
    predicted = np.concatenate(group["predicted"].values)

    print(
        city,
        ":",
        round(mean_absolute_error(actual, predicted), 3)
    )

# Save model and scalers
os.makedirs("models", exist_ok=True)

joblib.dump(
    {
        "model": model,
        "x_scaler": x_scaler,
        "y_scaler": y_scaler,
        "targets": targets,
        "lookback": LOOKBACK,
        "forecast": FORECAST
    },
    "models/weather_15day_model.pkl"
)

print("\n15-DAY WEATHER MODEL SAVED SUCCESSFULLY!")