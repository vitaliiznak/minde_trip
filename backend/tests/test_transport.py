from datetime import date

import httpx
import pytest

from app.tools.transport import SwissTransportClient, parse_duration_minutes


@pytest.mark.asyncio
async def test_transport_client_normalizes_the_first_daytime_connection() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["from"] == "Zurich"
        assert request.url.params["to"] == "Lugano"
        assert request.url.params["time"] == "09:00"
        return httpx.Response(
            200,
            json={
                "connections": [
                    {
                        "from": {"departure": "2026-08-29T09:00:00+02:00"},
                        "to": {"arrival": "2026-08-29T11:05:00+02:00"},
                        "duration": "00d02:05:00",
                        "transfers": 1,
                        "products": ["IC", "RE"],
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http_client:
        option = await SwissTransportClient(http_client).search_connections(
            "Zurich", "Lugano", date(2026, 8, 29)
        )

    assert option.duration_minutes == 125
    assert option.transfers == 1
    assert option.products == ["IC", "RE"]


@pytest.mark.parametrize(
    ("value", "expected"),
    [("00d01:02:00", 62), ("01d00:00:00", 1440), (None, None)],
)
def test_duration_parser(value: str | None, expected: int | None) -> None:
    assert parse_duration_minutes(value) == expected

