"""Call both real APIs and print their normalized Phase 1 results.

Run from backend/:
    uv run python scripts/demo_phase_1.py Lugano 2026-08-29
"""

import asyncio
import sys
from datetime import date

import httpx

from app.tools.transport import SwissTransportClient
from app.tools.weather import OpenMeteoWeatherClient


async def main(destination: str, requested_date: date) -> None:
    timeout = httpx.Timeout(15.0)
    async with httpx.AsyncClient(timeout=timeout) as client:
        weather_client = OpenMeteoWeatherClient(client)
        transport_client = SwissTransportClient(client)

        weather = await weather_client.get_weather(destination, requested_date)
        transport = await transport_client.search_connections(
            origin="Zurich",
            destination=destination,
            requested_date=requested_date,
        )

    print("WeatherResult:")
    print(weather.model_dump_json(indent=2))
    print("\nTransportOption:")
    print(transport.model_dump_json(indent=2))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python scripts/demo_phase_1.py DESTINATION YYYY-MM-DD")

    asyncio.run(main(sys.argv[1], date.fromisoformat(sys.argv[2])))

