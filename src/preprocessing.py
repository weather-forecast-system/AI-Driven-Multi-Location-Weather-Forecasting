
import pandas as pd

# Load weather dataset
df = pd.read_csv("dataset/weather_data.csv")

print("Original Dataset Shape:", df.shape)

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())

# Remove duplicate records
df = df.drop_duplicates()

# Convert date column
df["time"] = pd.to_datetime(df["time"])

# Sort by city and date
df = df.sort_values(["city", "time"])

# Handle missing numerical values city-wise
numeric_columns = [
    "temperature_2m_mean",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_mean",
    "pressure_msl_mean"
]

df[numeric_columns] = (
    df.groupby("city")[numeric_columns]
    .transform(lambda group: group.interpolate())
)

# Remove remaining missing values
df = df.dropna()
# Save cleaned dataset
df.to_csv("dataset/cleaned_weather_data.csv", index=False)

print("\nPreprocessing Completed!")
print("Cleaned Dataset Shape:", df.shape)
print("\nCity Counts:")
print(df["city"].value_counts())
print("\nCleaned dataset saved successfully!")
