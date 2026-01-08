# app.py
import streamlit as st
from streamlit_folium import st_folium
import folium
import requests
import joblib
import numpy as np
import datetime

# --- CONFIGURATION ---
MODEL_PATH = 'crop_recommender.pkl'

# --- LOAD MODEL ---
@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_PATH)
    except FileNotFoundError:
        st.error("Model file not found. Please run 'train_model.py' first.")
        return None

model = load_model()

# --- API FUNCTIONS ---
def get_weather_data(lat, lon):
    """
    Fetches average annual temperature, humidity, and rainfall from Open-Meteo.
    Uses data from the previous full year.
    """
    last_year = datetime.date.today().year - 1
    start_date = f"{last_year}-01-01"
    end_date = f"{last_year}-12-31"
    
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "daily": ["temperature_2m_mean", "rain_sum"],
        "hourly": ["relative_humidity_2m"],
        "timezone": "auto"
    }
    
    try:
        response = requests.get(url, params=params)
        response.raise_for_status()
        data = response.json()
        
        # Calculate Averages
        daily_temps = data['daily']['temperature_2m_mean']
        daily_rain = data['daily']['rain_sum']
        hourly_hum = data['hourly']['relative_humidity_2m']
        
        # Filter None values just in case
        clean_temps = [t for t in daily_temps if t is not None]
        clean_rain = [r for r in daily_rain if r is not None]
        clean_hum = [h for h in hourly_hum if h is not None]

        avg_temp = sum(clean_temps) / len(clean_temps)
        total_rain = sum(clean_rain) # Rainfall is sum, not average
        avg_hum = sum(clean_hum) / len(clean_hum)
        
        return avg_temp, avg_hum, total_rain
    except Exception as e:
        st.warning(f"Weather API Error: {e}. Using default values.")
        return 25.0, 70.0, 100.0  # Fallback defaults

def get_soil_data(lat, lon):
    """
    Fetches soil pH from ISRIC SoilGrids.
    Includes robust error handling for 502/503 server errors.
    """
    url = "https://rest.isric.org/soilgrids/v2.0/properties/query"
    params = {
        "lon": lon,
        "lat": lat,
        "property": "phh2o",
        "depth": "0-5cm",
        "value": "mean"
    }
    
    try:
        # Reduced timeout to 5 seconds so app doesn't hang
        response = requests.get(url, params=params, timeout=5)
        
        # Check if the request was successful
        if response.status_code == 200:
            data = response.json()
            # Path to value: properties -> layers -> depths -> values -> mean
            ph_scaled = data['properties']['layers'][0]['depths'][0]['values']['mean']
            if ph_scaled:
                return ph_scaled / 10.0
        else:
            print(f"⚠️ SoilGrids API Error: {response.status_code}")
            
    except Exception as e:
        print(f"⚠️ Connection Error: {e}")
        
    # FALLBACK: If API fails, return a neutral pH (6.5)
    # The user can still manually adjust this in the UI
    return 6.5

# --- UI LAYOUT ---
st.set_page_config(page_title="Smart-Soil AI", layout="wide")

st.markdown("""
    <h1 style='text-align: center; color: #2E8B57;'>🌱 Smart-Soil: Geo-Tagged Crop Recommender</h1>
    <p style='text-align: center;'>Drop a pin on the map to auto-detect Soil & Weather conditions.</p>
""", unsafe_allow_html=True)

col1, col2 = st.columns([2, 1])

# --- MAP SECTION ---
with col1:
    st.subheader("📍 Select Farm Location")
    m = folium.Map(location=[20.5937, 78.9629], zoom_start=5) # India center
    m.add_child(folium.LatLngPopup()) # Click to show lat/lon
    
    map_output = st_folium(m, height=500, width=800)

# --- INPUT & PREDICTION SECTION ---
with col2:
    st.subheader("📊 Soil & Weather Parameters")
    
    # Initialize session state for auto-filled values
    if 'lat' not in st.session_state:
        st.session_state['lat'] = 0.0
        st.session_state['lon'] = 0.0
        st.session_state['temp'] = 25.0
        st.session_state['hum'] = 70.0
        st.session_state['rain'] = 100.0
        st.session_state['ph'] = 6.5

    # Check if map was clicked
    if map_output['last_clicked']:
        clicked_lat = map_output['last_clicked']['lat']
        clicked_lon = map_output['last_clicked']['lng']
        
        # Only fetch if location changed
        if clicked_lat != st.session_state['lat']:
            st.session_state['lat'] = clicked_lat
            st.session_state['lon'] = clicked_lon
            
            with st.spinner(f"🛰️ Fetching Satellite Data for {clicked_lat:.2f}, {clicked_lon:.2f}..."):
                t, h, r = get_weather_data(clicked_lat, clicked_lon)
                p = get_soil_data(clicked_lat, clicked_lon)
                
                st.session_state['temp'] = t
                st.session_state['hum'] = h
                st.session_state['rain'] = r
                st.session_state['ph'] = p
            
            st.success("Data Fetched Successfully!")

    # Display Inputs (Manual Override allowed)
    st.write(" **1. Soil Nutrients (Manual Input)**")
    n = st.slider("Nitrogen (N)", 0, 140, 50, help="Nitrogen content in soil")
    p = st.slider("Phosphorous (P)", 0, 145, 50)
    k = st.slider("Potassium (K)", 0, 205, 50)

    st.write(" **2. Environmental Data (Auto-Detected)**")
    temp_in = st.number_input("Temperature (°C)", value=st.session_state['temp'], format="%.2f")
    hum_in = st.number_input("Humidity (%)", value=st.session_state['hum'], format="%.2f")
    ph_in = st.number_input("Soil pH", value=st.session_state['ph'], format="%.2f")
    rain_in = st.number_input("Rainfall (mm)", value=st.session_state['rain'], format="%.2f")

    # --- PREDICTION BUTTON ---
    if st.button("🔍 Recommend Crop", type="primary"):
        if model:
            # Prepare feature vector [N, P, K, Temp, Hum, pH, Rain]
            features = np.array([[n, p, k, temp_in, hum_in, ph_in, rain_in]])
            prediction = model.predict(features)
            
            st.divider()
            st.markdown(f"<h2 style='text-align: center; color: #FF4B4B;'>🌾 Recommendation: {prediction[0].upper()}</h2>", unsafe_allow_html=True)
            
            # Simple logic for image/emoji mapping could be added here