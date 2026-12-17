import openmeteo_requests

import pandas as pd
import requests_cache
from retry_requests import retry

def setup():
    global cache_session, retry_session, openmeteo, url
    cache_session = requests_cache.CachedSession(".cache", expire_after=3600)
    retry_session = retry(cache_session, retries = 5, backoff_factor = 0.2)
    openmeteo = openmeteo_requests.Client(session = retry_session)
    url = "https://historical-forecast-api.open-meteo.com/v1/forecast"

def get_weather_data(params):
    """
    Fetches weather data for the given parameters using the Open-Meteo API.

    Args:
        params (dict): A dictionary containing the parameters for the API request.
    """
    response = openmeteo.get(url, params=params)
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
        "start_date": start_date,
        "end_date": end_date
    }
    response = get_weather_data(params)

    hourly = response.Hourly()
    hourly_temperature_2m = hourly.Variables(0).ValuesAsNumpy()

    hourly_data = {
        "date": pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq = pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left"
        )
    }

    hourly_data["temperature_2m"] = hourly_temperature_2m

    hourly_df = pd.DataFrame(data = hourly_data)

    return hourly_df