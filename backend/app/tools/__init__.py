"""Small adapters for the real external APIs used in Phase 1."""

from app.tools.transport import SwissTransportClient
from app.tools.weather import OpenMeteoWeatherClient

__all__ = ["OpenMeteoWeatherClient", "SwissTransportClient"]

