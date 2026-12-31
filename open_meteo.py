import openmeteo_requests

import pandas as pd
import requests_cache
import requests
from retry_requests import retry

hourly_df = pd.DataFrame()
url = "https://historical-forecast-api.open-meteo.com/v1/forecast"

def setup():
    global cache_session, retry_session, openmeteo
    cache_session = requests_cache.CachedSession(".cache", expire_after=3600)
    retry_session = retry(cache_session, retries = 5, backoff_factor = 0.2)
    openmeteo = openmeteo_requests.Client(session = retry_session)

def get_weather_data(params):
    response = requests.get(url, params=params)
    if response.status_code == 200:
        return response.json()
    else:
        response.raise_for_status()

def get_hourly_temperature(latitude, longitude, start_date, end_date):
    """
    Fetches hourly temperature data for the given latitude and longitude using the Open-Meteo API.

    Args:
        latitude (float): The latitude of the location.
        longitude (float): The longitude of the location.
        start_date (str): The start date for the weather data.
        end_date (str): The end date for the weather data.
    """

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "hourly": "temperature_2m",
        "models": "ncep_gfs_seamless",
        "start_date": pd.Timestamp(start_date).strftime("%Y-%m-%d"),
        "end_date": pd.Timestamp(end_date).strftime("%Y-%m-%d")
    }
    response = get_weather_data(params)

    hourly = response["hourly"]
    hourly_df_temp = pd.DataFrame({
        "date": pd.to_datetime(hourly["time"], utc=True),
        "temperature_2m": hourly["temperature_2m"],
    })

    global hourly_df
    hourly_df = pd.concat([hourly_df,hourly_df_temp], ignore_index=True).drop_duplicates(subset=["date"], keep="first").sort_values(by="date").reset_index(drop=True)

    return hourly_df