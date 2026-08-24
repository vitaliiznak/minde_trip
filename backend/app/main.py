"""FastAPI entry point for the small Phase 7 React frontend."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator

import httpx
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.trips import TripService, router as trips_router
from app.observability import flush_langfuse
from app.tools.transport import SwissTransportClient
from app.tools.weather import OpenMeteoWeatherClient


def create_app(service: TripService | None = None) -> FastAPI:
    """Create the local API; tests can inject a service with fake clients."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if service is not None:
            app.state.trip_service = service
            try:
                yield
            finally:
                flush_langfuse()
            return

        async with httpx.AsyncClient() as http_client:
            app.state.trip_service = TripService(
                OpenMeteoWeatherClient(http_client),
                SwissTransportClient(http_client),
            )
            try:
                yield
            finally:
                flush_langfuse()

    app = FastAPI(title="Weekend Trip Agent", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(trips_router)

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
