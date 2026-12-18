import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
import matplotlib.pyplot as plt
import pydeck as pdk
# Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "cleaned_weather_data.csv"
MODEL_PATH = BASE_DIR / "models" / "weather_15day_model.pkl"

# Page configuration
st.set_page_config(
    page_title="AI-Driven Multi-Location Weather Forecasting",
    page_icon="🌦️",
    layout="wide"
)

# Title
st.title("🌦️ AI-Driven Multi-Location Weather Forecasting and Predictive Analytics System")
# Fixed Top Navigation
st.markdown("""
<style>
.st-key-top_nav {
    position: fixed;
    top: 45px;
    right: 70px;
    z-index: 999999;
    background-color: #ffffff;
    padding: 8px;
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

if "selected_page" not in st.session_state:
    st.session_state.selected_page = "Home"

with st.container(key="top_nav"):
    nav_cols = st.columns([1, 1, 1, 1, 1])

    pages = [
        ("🏠 Home", "Home"),
        ("🗺️ Map", "Weather Map"),
        ("🤖 Prediction", "Weather Prediction"),
        ("📊 Analysis", "Weather Analysis"),
        ("📥 Report", "Download Report")
    ]

    for col, (label, page_name) in zip(nav_cols, pages):
        if col.button(label, use_container_width=True):
            st.session_state.selected_page = page_name

page = st.session_state.selected_page

st.divider()
# Load dataset and model
@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)
    data["time"] = pd.to_datetime(data["time"])
    return data

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    df = load_data()
    saved = load_model()

except Exception as e:
    st.error(f"Unable to load data or model: {e}")
    st.stop()

# Mod# Top Right Navigationel details
model = saved["model"]
x_scaler = saved["x_scaler"]
y_scaler = saved["y_scaler"]
targets = saved["targets"]

LOOKBACK = saved["lookback"]
FORECAST = saved["forecast"]

# City Selection for Required Pages
cities = sorted(df["city"].dropna().unique())

if page in ["Weather Prediction", "Weather Analysis", "Download Report"]:

    st.subheader("Select City")

    selected_city = st.selectbox(
        "Choose your city",
        cities
    )



# Home Page
if page == "Home":

    st.markdown("""
    <style>

    .hero-box {
        background: linear-gradient(120deg, #101C3A, #173B68, #075985);
        padding: 38px 25px;
        border-radius: 22px;
        text-align: center;
        color: white;
        border: 1px solid #3976A5;
        box-shadow: 0 8px 30px rgba(0,0,0,0.25);
        margin-bottom: 28px;
    }

    .hero-icon {
        font-size: 55px;
        display: inline-block;
        animation: floatIcon 3s ease-in-out infinite;
    }

    .hero-box h1 {
        color: white;
        font-size: 34px;
        margin-bottom: 10px;
    }

    .hero-box p {
        color: #C8E7FF;
        font-size: 16px;
    }

    .weather-grid {
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 20px;
        margin-top: 20px;
    }

    .weather-card {
        padding: 25px;
        border-radius: 18px;
        min-height: 150px;
        color: white;
        transition: all 0.35s ease;
        border: 1px solid rgba(255,255,255,0.18);
        box-shadow: 0 5px 15px rgba(0,0,0,0.18);
    }

    .weather-card:hover {
        transform: translateY(-10px) scale(1.02);
        box-shadow: 0 0 25px rgba(76,201,240,0.45);
        border: 1px solid #7DD3FC;
    }

    .weather-card .card-icon {
        font-size: 38px;
        display: inline-block;
        transition: transform 0.4s ease;
    }

    .weather-card:hover .card-icon {
        transform: scale(1.25) rotate(8deg);
    }

    .weather-card h3 {
        color: white;
        margin: 12px 0 8px 0;
        font-size: 21px;
    }

    .weather-card p {
        color: #E0F2FE;
        font-size: 14px;
        margin: 0;
    }

    .map-card {
        background: linear-gradient(135deg, #075985, #0E7490);
    }

    .prediction-card {
        background: linear-gradient(135deg, #4338CA, #6D28D9);
    }

    .analysis-card {
        background: linear-gradient(135deg, #047857, #0F766E);
    }

    .download-card {
        background: linear-gradient(135deg, #B45309, #C2410C);
    }

    .section-heading {
        color: #7DD3FC;
        font-size: 23px;
        font-weight: bold;
        margin-top: 25px;
        margin-bottom: 12px;
    }

    .parameter-box {
        background: #172B49;
        color: white;
        padding: 16px 8px;
        border-radius: 13px;
        text-align: center;
        border: 1px solid #345578;
        transition: all 0.3s ease;
    }

    .parameter-box:hover {
        transform: translateY(-6px);
        box-shadow: 0 0 18px rgba(56,189,248,0.4);
    }

    
.parameter-box span {
    font-size: 27px;
    display: inline-block;
}

/* Temperature */
.parameter-box.temperature-box:hover span {
    animation: heatEffect 0.6s infinite alternate;
}

/* Humidity */
.parameter-box.humidity-box:hover span {
    animation: dropEffect 0.5s infinite alternate;
}

/* Rainfall */
.parameter-box.rainfall-box:hover span {
    animation: rainEffect 0.4s infinite;
}

/* Wind */
.parameter-box.wind-box:hover span {
    animation: windEffect 0.6s infinite alternate;
}

/* Pressure */
.parameter-box.pressure-box:hover span {
    animation: pressureEffect 0.7s infinite alternate;
}

@keyframes heatEffect {
    from { transform: translateY(0) scale(1); filter: drop-shadow(0 0 2px orange); }
    to { transform: translateY(-8px) scale(1.15); filter: drop-shadow(0 0 12px orange); }
}

@keyframes dropEffect {
    from { transform: translateY(-3px); }
    to { transform: translateY(7px) scale(1.15); }
}

@keyframes rainEffect {
    0% { transform: translateY(-3px); }
    100% { transform: translateY(7px); }
}

@keyframes windEffect {
    from { transform: translateX(-5px) rotate(-10deg); }
    to { transform: translateX(5px) rotate(10deg); }
}

@keyframes pressureEffect {
    from { transform: scale(1); }
    to { transform: scale(1.2); }
}


/* FULL SCREEN WEATHER EFFECTS */


/* FULL SCREEN WEATHER EFFECTS */

.weather-effects {
    position: fixed;
    inset: 0;
    width: 100vw;
    height: 100vh;
    pointer-events: none;
    overflow: hidden;
    z-index:9999;
}

.effect-layer {
    position: absolute;
    inset: -10%;
    opacity: 0;
    pointer-events: none;
}

/* RAINFALL - MANY FALLING DROPS */
.rain-layer {
    background-image:
        radial-gradient(2px 7px at 10% 10%, rgba(210,235,255,.9), transparent 90%),
        radial-gradient(2px 7px at 30% 40%, rgba(210,235,255,.9), transparent 90%),
        radial-gradient(2px 7px at 55% 20%, rgba(210,235,255,.9), transparent 90%),
        radial-gradient(2px 7px at 75% 65%, rgba(210,235,255,.9), transparent 90%),
        radial-gradient(2px 7px at 90% 30%, rgba(210,235,255,.9), transparent 90%),
        linear-gradient(170deg, transparent 48%, rgba(190,225,255,.25) 50%, transparent 52%);
    background-size: 90px 110px, 120px 150px, 100px 130px, 130px 160px, 110px 140px, 100px 120px;
}
@keyframes fullRain {
    from { background-position: 0 0; }
    to { background-position: 30px 500px; }
}

/* HUMIDITY - FULL SCREEN WATER DROPLETS */
.humidity-layer {
    background-image:
        radial-gradient(circle, rgba(190,235,255,.8) 0 3px, transparent 5px),
        radial-gradient(circle, rgba(210,245,255,.7) 0 2px, transparent 5px),
        radial-gradient(circle, rgba(160,220,255,.65) 0 4px, transparent 7px),
        radial-gradient(ellipse, rgba(100,190,255,.18), transparent 70%);
    background-size: 85px 95px, 130px 120px, 170px 160px, 100% 100%;
    filter: blur(1px);
}
@keyframes fullHumidity {
    from { background-position: 0 0, 30px 20px, 0 0, 0 0; }
    to { background-position: 40px 180px, -30px 220px, 50px 150px, 0 0; }
}

/* WIND - MOVING SMOKE / MIST */
.wind-layer {
    background:
        radial-gradient(ellipse at 10% 25%, rgba(180,205,225,.65), transparent 35%),
        radial-gradient(ellipse at 35% 55%, rgba(210,225,240,.60), transparent 40%),
        radial-gradient(ellipse at 65% 30%, rgba(170,195,220,.65), transparent 38%),
        radial-gradient(ellipse at 85% 70%, rgba(200,220,240,.60), transparent 40%);
    filter: blur(18px);
}
@keyframes fullWind {
    0% {
        transform: translateX(-18%) translateY(3%) scale(1);
    }
    50% {
        transform: translateX(0%) translateY(-3%) scale(1.2);
    }
    100% {
        transform: translateX(18%) translateY(3%) scale(1);
    }
}


/* TEMPERATURE - DARK ORANGE / RED HEAT */
.heat-layer {
    background:
        linear-gradient(rgba(255,190,40,.35), rgba(255,220,80,.40)),
        radial-gradient(ellipse at 50% 100%, rgba(255,160,0,.75), transparent 65%),
        radial-gradient(ellipse at 20% 20%, rgba(255,230,80,.65), transparent 55%);
    filter: blur(5px);
}

@keyframes fullHeat {
    from { transform: skewX(-4deg) translateY(12px); }
    to { transform: skewX(4deg) translateY(-12px); }
}

/* ATMOSPHERIC PRESSURE */
.pressure-layer {
    background: repeating-radial-gradient(
        circle at center,
        transparent 0px,
        transparent 65px,
        rgba(90,190,255,.35) 68px,
        transparent 72px
    );
}
@keyframes fullPressure {
    from { transform: scale(.7); }
    to { transform: scale(1.5); }
}

/* HOVER EFFECTS */
body:has(.rainfall-box:hover) .rain-layer {
    opacity: .85;
    animation: fullRain .7s linear infinite;
}
body:has(.humidity-box:hover) .humidity-layer {
    opacity: .9;
    animation: fullHumidity 3s linear infinite;
}

body:has(.wind-box:hover) .wind-layer {
    opacity: 1;
    animation: fullWind 3s ease-in-out infinite;
}

}

body:has(.temperature-box:hover) .heat-layer {
    opacity: 1;
    animation: fullHeat 2s ease-in-out infinite alternate;
}
body:has(.pressure-box:hover) .pressure-layer {
    opacity: .8;
    animation: fullPressure 2s ease-in-out infinite alternate;
}

    </style>
    """, unsafe_allow_html=True)

    
    st.markdown("""

<div class="weather-effects">
    <div class="effect-layer rain-layer"></div>
    <div class="effect-layer humidity-layer"></div>
    <div class="effect-layer wind-layer"></div>
    <div class="effect-layer heat-layer"></div>
    <div class="effect-layer pressure-layer"></div>
</div>

<div class="hero-box">
    <div class="hero-icon">🌦️</div>
    <h1>WEATHER AI DASHBOARD</h1>
    <p>AI-Driven Multi-Location Weather Forecasting and Predictive Analytics System</p>
    <p>SMART INSIGHTS • MACHINE LEARNING • 15-DAY FORECAST</p>
</div>

<div class="section-heading">🌤️ Weather Parameters</div>

<div class="weather-grid">
    <div class="parameter-box temperature-box">
        <span>🌡️</span>
        <h4>Temperature</h4>
    </div>
    <div class="parameter-box humidity-box">
        <span>💧</span>
        <h4>Humidity</h4>
    </div>
    <div class="parameter-box rainfall-box">
        <span>🌧️</span>
        <h4>Rainfall</h4>
    </div>
    <div class="parameter-box wind-box">
        <span>💨</span>
        <h4>Wind Speed</h4>
    </div>
    <div class="parameter-box pressure-box">
        <span>🌡️</span>
        <h4>Atmospheric Pressure</h4>
    </div>
</div>

<div class="section-heading">🚀 Explore System Features</div>

<div class="weather-grid">
    <div class="weather-card map-card">
        <span class="card-icon">🌍</span>
        <h3>Weather Map</h3>
        <p>Explore weather locations across 20 cities in India.</p>
    </div>
    <div class="weather-card prediction-card">
        <span class="card-icon">🤖</span>
        <h3>AI Weather Prediction</h3>
        <p>Predict five weather parameters for the next 15 days.</p>
    </div>
    <div class="weather-card analysis-card">
        <span class="card-icon">📊</span>
        <h3>Weather Analysis</h3>
        <p>Understand historical weather patterns through graphs.</p>
    </div>
    <div class="weather-card download-card">
        <span class="card-icon">📥</span>
        <h3>Download Report</h3>
        <p>View and download weather records in CSV format.</p>
    </div>
</div>

<div class="footer-box">
    <h3>🌍 Explore Weather • Analyze Patterns • Predict the Future</h3>
    <p>Powered by Machine Learning</p>
</div>
""", unsafe_allow_html=True)


if page == "Weather Map":
    # India Map - 20 Cities
    st.subheader("📍 Weather Forecasting Locations")
    city_coordinates = {
        "Coimbatore": [11.0168, 76.9558],
        "Chennai": [13.0827, 80.2707],
        "Madurai": [9.9252, 78.1198],
        "Bangalore": [12.9716, 77.5946],
        "Mumbai": [19.0760, 72.8777],
        "Delhi": [28.6139, 77.2090],
        "Hyderabad": [17.3850, 78.4867],
        "Kolkata": [22.5726, 88.3639],
        "Pune": [18.5204, 73.8567],
        "Kochi": [9.9312, 76.2673],
        "Trichy": [10.7905, 78.7047],
        "Salem": [11.6643, 78.1460],
        "Erode": [11.3410, 77.7172],
        "Tirunelveli": [8.7139, 77.7567],
        "Thanjavur": [10.7870, 79.1378],
        "Mysore": [12.2958, 76.6394],
        "Ahmedabad": [23.0225, 72.5714],
        "Jaipur": [26.9124, 75.7873],
        "Lucknow": [26.8467, 80.9462],
        "Visakhapatnam": [17.6868, 83.2185]
    }

    map_data = pd.DataFrame([
        {
            "city": city,
            "latitude": coords[0],
            "longitude": coords[1]
        }
        for city, coords in city_coordinates.items()
        if city in cities
    ])

    # Get latest available weather details for each city
    latest_weather = (
        df.sort_values("time")
        .groupby("city")
        .tail(1)
        .rename(columns={
            "temperature_2m_mean": "temperature",
            "relative_humidity_2m_mean": "humidity",
            "precipitation_sum": "rainfall",
            "wind_speed_10m_mean": "wind_speed",
            "pressure_msl_mean": "pressure"
        })
    )

    map_data = map_data.merge(
        latest_weather[
            ["city", "temperature", "humidity",
            "rainfall", "wind_speed", "pressure"]
        ],
        on="city",
        how="left"
    )

    st.write("Total Cities on Map:", len(map_data))

    if not map_data.empty:

        city_layer = pdk.Layer(
            "ScatterplotLayer",
            data=map_data,
            get_position="[longitude, latitude]",
            get_fill_color=[0, 150, 136, 220],
            get_radius=9000,
            radius_min_pixels=6,
            radius_max_pixels=13,
            pickable=True
        )

        label_layer = pdk.Layer(
            "TextLayer",
            data=map_data,
            get_position="[longitude, latitude]",
            get_text="city",
            get_size=13,
            get_color=[30, 55, 75, 255],
            get_alignment_baseline="'bottom'",
            get_pixel_offset=[0, -12],
            pickable=True
        )

        view_state = pdk.ViewState(
            latitude=20.5937,
            longitude=78.9629,
            zoom=4,
            pitch=0
        )

        deck = pdk.Deck(
            layers=[city_layer, label_layer],
            initial_view_state=view_state,
            map_style="https://basemaps.cartocdn.com/gl/positron-gl-style/style.json",
            tooltip={
                "html": """
                    <b>City:</b> {city}<br/>
                    <b>Temperature:</b> {temperature} °C<br/>
                    <b>Humidity:</b> {humidity} %<br/>
                    <b>Rainfall:</b> {rainfall} mm<br/>
                    <b>Wind Speed:</b> {wind_speed} km/h<br/>
                    <b>Pressure:</b> {pressure} hPa
                """,
                "style": {
                    "backgroundColor": "white",
                    "color": "#17324d",
                    "fontSize": "14px",
                    "padding": "10px"
                }
            }
        )

        st.pydeck_chart(deck, height=550)

    else:
        st.warning("No matching city locations found in dataset.")

if page == "Weather Prediction":

    # Prediction button
    if st.button("Predict Next 15 Days", type="primary"):
        city_data = df[df["city"] == selected_city].copy()

        city_data = city_data.sort_values("time")
        city_data = city_data.dropna(subset=targets)

        # Get last 15 days
        last_15 = city_data.tail(LOOKBACK)

        if len(last_15) < LOOKBACK:
            st.error("Not enough data for prediction.")

        elif not (
            last_15["time"].diff().dropna().dt.days == 1
        ).all():
            st.error(
                "Last 15 records are not consecutive daily data. "
                "Please check the dataset."
            )

        else:

            # Prepare input
            input_data = last_15[targets].values

            input_data = input_data.flatten().reshape(1, -1)

            # Normalize input
            input_scaled = x_scaler.transform(input_data)

            # Predict
            prediction_scaled = model.predict(input_scaled)

            prediction = y_scaler.inverse_transform(
                prediction_scaled
            )

            prediction = prediction.reshape(
                FORECAST, len(targets)
            )

            # Create future dates
            last_date = last_15["time"].iloc[-1]

            future_dates = pd.date_range(
                start=last_date + pd.Timedelta(days=1),
                periods=FORECAST,
                freq="D"
            )

            # Prediction dataframe
            result = pd.DataFrame(
                prediction,
                columns=targets
            )

            result.insert(0, "Date", future_dates)

            result = result.round(2)

            # Download Forecast Report
            st.subheader("Download Weather Report")

            csv_data = result.to_csv(index=False).encode("utf-8")

            st.download_button(
                label="📥 Download 15-Day Forecast",
                data=csv_data,
                file_name=f"{selected_city}_15_Day_Weather_Forecast.csv",
                mime="text/csv"
            )

            # Display results
            st.success(
                f"15-Day Weather Prediction for {selected_city}"
            )

            st.subheader("Weather Prediction Results")

            st.dataframe(
                result,
                width="stretch",
                hide_index=True
            )
            # 15 Days Weather Forecast Graph
            st.subheader("📊 15 Days Weather Forecast Graph")

            graph_data = result.set_index("Date")

            st.write("🌡️ Temperature Forecast (°C)")
            st.line_chart(graph_data[["temperature_2m_mean"]])

            st.write("💧 Relative Humidity Forecast (%)")
            st.line_chart(graph_data[["relative_humidity_2m_mean"]])

            st.write("🌧️ Rainfall Forecast (mm)")
            st.bar_chart(graph_data[["precipitation_sum"]])

            st.write("💨 Wind Speed Forecast (km/h)")
            st.line_chart(graph_data[["wind_speed_10m_mean"]])

            st.write("🌡️ Atmospheric Pressure Forecast (hPa)")
            st.line_chart(graph_data[["pressure_msl_mean"]])
            st.subheader("Weather Parameters")

            latest = result.iloc[0]

            col1, col2, col3, col4, col5 = st.columns(5)

            col1.metric(
                "Temperature",
                f"{latest['temperature_2m_mean']:.2f}"
            )

            col2.metric(
                "Humidity",
                f"{latest['relative_humidity_2m_mean']:.2f}"
            )

            col3.metric(
                "Rainfall",
                f"{latest['precipitation_sum']:.2f}"
            )

            col4.metric(
                "Wind Speed",
                f"{latest['wind_speed_10m_mean']:.2f}"
            )

            col5.metric(
                "Pressure",
                f"{latest['pressure_msl_mean']:.2f}"
            )

            st.subheader("Prediction Completed")

            st.write(
                "The model predicted all five weather parameters "
                "for the next 15 days."
            )

# Weather Analysis Page
if page == "Weather Analysis":

    st.subheader("📊 Historical Weather Analysis")

    analysis_data = df[df["city"] == selected_city].copy()
    analysis_data = analysis_data.sort_values("time")

    st.write(f"Weather Analysis for {selected_city}")

    st.subheader("Temperature Analysis")
    st.line_chart(
        analysis_data.set_index("time")[["temperature_2m_mean"]]
    )

    st.subheader("Humidity Analysis")
    st.line_chart(
        analysis_data.set_index("time")[["relative_humidity_2m_mean"]]
    )

    st.subheader("Rainfall Analysis")
    st.bar_chart(
        analysis_data.set_index("time")[["precipitation_sum"]]
    )

    st.subheader("Wind Speed Analysis")
    st.line_chart(
        analysis_data.set_index("time")[["wind_speed_10m_mean"]]
    )

    st.subheader("Atmospheric Pressure Analysis")
    st.line_chart(
        analysis_data.set_index("time")[["pressure_msl_mean"]]
    )

# Download Report Page
if page == "Download Report":

    st.subheader("📥 Download Weather Report")

    report_data = df[df["city"] == selected_city].copy()
    report_data = report_data.sort_values("time")

    st.write(f"Historical Weather Report for {selected_city}")

    st.write("Total Records:", len(report_data))

    st.dataframe(
        report_data,
        width="stretch",
        hide_index=True
    )

    csv_report = report_data.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="📥 Download Weather Report",
        data=csv_report,
        file_name=f"{selected_city}_Weather_Report.csv",
        mime="text/csv"
    )

st.divider()

st.caption("AI-Driven Multi-Location Weather Forecasting and Predictive Analytics System")