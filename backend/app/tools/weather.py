"""Explicit Open-Meteo adapter.

Open-Meteo requires two calls: first city name -> coordinates, then coordinates
-> daily forecast.  Keeping that provider-specific sequence here means later
agent code can simply ask for a typed WeatherResult.
"""

from datetime import date

import httpx
from pydantic import BaseModel

from app.models.trip import WeatherResult


class OpenMeteoLocation(BaseModel):
    """The small portion of a geocoding result needed for a forecast request."""

    name: str
    latitude: float
    longitude: float
    country: str | None = None


class LocationNotFoundError(ValueError):
    """Raised when Open-Meteo cannot resolve a requested city."""


class WeatherResponseError(ValueError):
    """Raised when Open-Meteo returns an incomplete response we cannot trust."""


class OpenMeteoWeatherClient:
    """Fetch and normalize one city's daily forecast from Open-Meteo.

    The caller owns the injected ``httpx.AsyncClient``.  This makes connection
    lifecycle explicit in the demo and lets tests substitute a mock transport.
    Retries intentionally do not live here yet: retry policy is Phase 4.
    """

    geocoding_url = "https://geocoding-api.open-meteo.com/v1/search"
    forecast_url = "https://api.open-meteo.com/v1/forecast"

    def __init__(self, http_client: httpx.AsyncClient) -> None:
        self._http_client = http_client

    async def geocode_location(self, city: str) -> OpenMeteoLocation:
        """Resolve ``city`` to the coordinates required by Open-Meteo forecast."""

        response = await self._http_client.get(
            self.geocoding_url,
            params={"name": city, "count": 1, "language": "en", "format": "json"},
        )
        response.raise_for_status()

        results = response.json().get("results", [])
        if not results:
            raise LocationNotFoundError(f"Open-Meteo could not find {city!r}")

        result = results[0]
        try:
            return OpenMeteoLocation(
                name=result["name"],
                latitude=result["latitude"],
                longitude=result["longitude"],
                country=result.get("country"),
            )
        except KeyError as error:
            raise WeatherResponseError("geocoding response lacks a required field") from error

    async def get_weather(self, city: str, requested_date: date) -> WeatherResult:
        """Return a typed daily forecast for ``city`` and ``requested_date``."""

        location = await self.geocode_location(city)
        response = await self._http_client.get(
            self.forecast_url,
            params={
                "latitude": location.latitude,
                "longitude": location.longitude,
                "daily": (
                    "temperature_2m_max,temperature_2m_min,precipitation_sum,"
                    "precipitation_probability_max,weather_code"
                ),
                "timezone": "auto",
                "start_date": requested_date.isoformat(),
                "end_date": requested_date.isoformat(),
            },
        )
        response.raise_for_status()

        daily = response.json().get("daily")
        if not isinstance(daily, dict):
            raise WeatherResponseError("forecast response does not contain daily data")

        try:
            return WeatherResult(
                location=location.name,
                date=requested_date,
                max_temperature_c=daily["temperature_2m_max"][0],
                min_temperature_c=daily["temperature_2m_min"][0],
                precipitation_mm=daily["precipitation_sum"][0],
                precipitation_probability=daily["precipitation_probability_max"][0],
                summary=weather_code_summary(daily["weather_code"][0]),
            )
        except (IndexError, KeyError, TypeError) as error:
            raise WeatherResponseError("forecast response has incomplete daily data") from error


def weather_code_summary(code: int) -> str:
    """Translate Open-Meteo's documented WMO weather code into a short label."""

    summaries = {
        0: "clear sky",
        1: "mainly clear",
        2: "partly cloudy",
        3: "overcast",
        45: "fog",
        48: "rime fog",
        51: "light drizzle",
        53: "moderate drizzle",
        55: "dense drizzle",
        56: "light freezing drizzle",
        57: "dense freezing drizzle",
        61: "slight rain",
        63: "moderate rain",
        65: "heavy rain",
        66: "light freezing rain",
        67: "heavy freezing rain",
        71: "slight snow fall",
        73: "moderate snow fall",
        75: "heavy snow fall",
        77: "snow grains",
        80: "slight rain showers",
        81: "moderate rain showers",
        82: "violent rain showers",
        85: "slight snow showers",
        86: "heavy snow showers",
        95: "thunderstorm",
        96: "thunderstorm with slight hail",
        99: "thunderstorm with heavy hail",
    }
    return summaries.get(code, f"unknown weather code ({code})")

