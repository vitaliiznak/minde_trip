from datetime import date

import httpx
import pytest

from app.tools.weather import LocationNotFoundError, OpenMeteoWeatherClient


@pytest.mark.asyncio
async def test_weather_client_geocodes_then_normalizes_forecast() -> None:
    requested_date = date(2026, 8, 29)
    observed_requests: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        observed_requests.append(request)
        if request.url.host == "geocoding-api.open-meteo.com":
            return httpx.Response(
                200,
                json={"results": [{"name": "Lugano", "latitude": 46.0, "longitude": 8.95}]},
            )
        return httpx.Response(
            200,
            json={
                "daily": {
                    "temperature_2m_max": [24.0],
                    "temperature_2m_min": [15.0],
                    "precipitation_sum": [0.0],
                    "precipitation_probability_max": [5],
                    "weather_code": [1],
                }
            },
        )

    transport = httpx.MockTransport(handler)
    async with httpx.AsyncClient(transport=transport) as http_client:
        weather = await OpenMeteoWeatherClient(http_client).get_weather("Lugano", requested_date)

    assert weather.location == "Lugano"
    assert weather.max_temperature_c == 24.0
    assert weather.summary == "mainly clear"
    assert len(observed_requests) == 2
    assert observed_requests[1].url.params["start_date"] == "2026-08-29"


@pytest.mark.asyncio
async def test_weather_client_reports_an_unknown_city_clearly() -> None:
    transport = httpx.MockTransport(lambda request: httpx.Response(200, json={"results": []}))
    async with httpx.AsyncClient(transport=transport) as http_client:
        client = OpenMeteoWeatherClient(http_client)
        with pytest.raises(LocationNotFoundError, match="could not find"):
            await client.geocode_location("Not a city")

