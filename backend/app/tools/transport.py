"""Explicit adapter for transport.opendata.ch connections.

This adapter intentionally chooses one reasonable daytime departure window.  It
does not try to solve every timetable-search use case, because the agent needs
only enough transport data to compare controlled candidate destinations.
"""

from datetime import date, datetime

import httpx

from app.models.trip import TransportOption


class TransportResponseError(ValueError):
    """Raised when the transport API returns no usable connection data."""


class SwissTransportClient:
    """Fetch one normalized daytime transport connection from the Swiss API."""

    connections_url = "https://transport.opendata.ch/v1/connections"
    daytime_departure = "09:00"

    def __init__(self, http_client: httpx.AsyncClient) -> None:
        self._http_client = http_client

    async def search_connections(
        self,
        origin: str,
        destination: str,
        requested_date: date,
    ) -> TransportOption:
        """Return the first connection leaving around 09:00 on ``requested_date``."""

        response = await self._http_client.get(
            self.connections_url,
            params={
                "from": origin,
                "to": destination,
                "date": requested_date.isoformat(),
                "time": self.daytime_departure,
                "isArrivalTime": 0,
                "limit": 1,
            },
        )
        response.raise_for_status()

        connections = response.json().get("connections", [])
        if not connections:
            raise TransportResponseError(
                f"No daytime connection found from {origin!r} to {destination!r}"
            )

        return parse_connection(origin, destination, connections[0])


def parse_connection(origin: str, destination: str, connection: dict) -> TransportOption:
    """Translate the API's connection JSON into the application model."""

    try:
        departure = parse_api_datetime(connection["from"]["departure"])
        arrival = parse_api_datetime(connection["to"]["arrival"])
        duration_minutes = parse_duration_minutes(connection.get("duration"))
        if duration_minutes is None:
            duration_minutes = round((arrival - departure).total_seconds() / 60)

        sections = connection.get("sections", [])
        transfers = int(connection.get("transfers", max(len(sections) - 1, 0)))
        products = connection.get("products") or products_from_sections(sections)

        return TransportOption(
            origin=origin,
            destination=destination,
            departure=departure,
            arrival=arrival,
            duration_minutes=duration_minutes,
            transfers=transfers,
            products=products,
        )
    except (KeyError, TypeError, ValueError) as error:
        raise TransportResponseError("transport response has incomplete connection data") from error


def parse_api_datetime(value: str) -> datetime:
    """Parse ISO 8601 timestamps, including the ``Z`` UTC suffix when present."""

    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def parse_duration_minutes(value: str | None) -> int | None:
    """Convert the API's ``DDdHH:MM:SS`` duration to whole minutes."""

    if not value:
        return None

    try:
        days_text, clock_text = value.split("d", maxsplit=1)
        hours_text, minutes_text, seconds_text = clock_text.split(":")
        total_seconds = (
            int(days_text) * 24 * 60 * 60
            + int(hours_text) * 60 * 60
            + int(minutes_text) * 60
            + int(seconds_text)
        )
    except (TypeError, ValueError) as error:
        raise TransportResponseError(f"unsupported duration format: {value!r}") from error

    return round(total_seconds / 60)


def products_from_sections(sections: list[dict]) -> list[str]:
    """Provide a fallback product list when the top-level field is absent."""

    products: list[str] = []
    for section in sections:
        journey = section.get("journey") or {}
        product = journey.get("category") or journey.get("name")
        if product and product not in products:
            products.append(product)
    return products

