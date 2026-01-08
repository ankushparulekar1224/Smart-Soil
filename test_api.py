# test_api.py
import requests

def test_weather_api():
    print("Testing Open-Meteo Weather API...")
    # Test coordinates for Mumbai
    url = "https://archive-api.open-meteo.com/v1/archive?latitude=19.07&longitude=72.87&start_date=2023-01-01&end_date=2023-01-31&daily=temperature_2m_mean"
    try:
        response = requests.get(url)
        if response.status_code == 200:
            print("✅ Weather API Success!")
            print(f"Sample Data: {response.json()['daily']['temperature_2m_mean'][:3]}")
        else:
            print(f"❌ Weather API Failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Error: {e}")

def test_soil_api():
    print("\nTesting SoilGrids API...")
    # Test coordinates for Central India
    url = "https://rest.isric.org/soilgrids/v2.0/properties/query?lon=78.96&lat=20.59&property=phh2o&depth=0-5cm&value=mean"
    try:
        response = requests.get(url, timeout=10)
        if response.status_code == 200:
            print("✅ Soil API Success!")
            val = response.json()['properties']['layers'][0]['depths'][0]['values']['mean']
            print(f"Raw pH (scaled): {val} (Real pH: {val/10})")
        else:
            print(f"⚠️ Soil API Warning: {response.status_code} (This API is often unstable)")
    except Exception as e:
        print(f"⚠️ Soil API Timeout/Error: {e} (Using fallback in main app)")

if __name__ == "__main__":
    test_weather_api()
    test_soil_api()