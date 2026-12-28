"""IMS Envista API client — fetch meteorological data from Israeli weather stations."""

import logging
import math
import os
import time
from datetime import datetime
from pathlib import Path

import httpx
from dotenv import load_dotenv

from src.schemas.api import WeatherReading
from src.schemas.weather import IMSDataResponse, IMSObservation, IMSStation

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

load_dotenv(Path(__file__).parent.parent.parent / ".env")

IMS_BASE = "https://api.ims.gov.il/v1/envista"

# Map our air-quality station IDs to the nearest active IMS weather station.
# Built 2026-12-28 by haversine proximity, choosing stations with full
# channel coverage (TD, RH, WS, WD, Rain).
AQ_TO_IMS: dict[str, int] = {
    "4938": 43,  # Haifa Atzmaout   → HAIFA TECHNION    (5.1 km)
    "5923": 43,  # Neve Shaanan     → HAIFA TECHNION    (1.5 km)
    "6524": 178,  # Tel Aviv Central → TEL AVIV COAST    (1.8 km)
    "6635": 23,  # Jerusalem        → JERUSALEM CENTRE  (0.3 km)
    "11049": 178,  # Tel Aviv Antokol → TEL AVIV COAST    (3.7 km)
    "11056": 78,  # Haifa B.Eliezer  → AFEQ              (3.9 km)
    "6421": 65,  # Neot HaKikar     → SEDOM             (9.4 km)
}

WEATHER_CHANNELS = {"TD", "RH", "WS", "WD", "Rain"}


def _get_token() -> str:
    token = os.environ.get("IMS_TOKEN", "")
    if not token:
        msg = "IMS_TOKEN not set in .env"
        raise ValueError(msg)
    return token


def _extract_reading(
    station_id: str,
    obs: IMSObservation,
) -> WeatherReading | None:
    """Extract a WeatherReading from an IMS observation, skipping invalid channels."""
    values: dict[str, float] = {}
    for ch in obs.channels:
        if ch.name not in WEATHER_CHANNELS:
            continue
        if not ch.valid or ch.status != 1:
            continue
        if ch.value is None:
            continue
        if not math.isfinite(ch.value):
            continue
        values[ch.name] = ch.value

    if "TD" not in values:
        return None

    ws_ms = values.get("WS")
    return WeatherReading(
        station_id=station_id,
        timestamp=obs.datetime,
        temperature_c=values["TD"],
        wind_speed_kmh=round(ws_ms * 3.6, 1) if ws_ms is not None else None,
        wind_direction=str(int(values["WD"])) if values.get("WD") is not None else None,
        humidity_pct=values.get("RH"),
        rain_mm=values.get("Rain"),
    )


_MAX_RETRIES = 3


class IMSClient:
    """Client for the IMS Envista meteorological API."""

    def __init__(self, timeout: float = 30.0) -> None:
        token = _get_token()
        self.client = httpx.Client(
            base_url=IMS_BASE,
            headers={"Authorization": f"ApiToken {token}"},
            timeout=timeout,
        )

    def _get(self, path: str, params: dict[str, str] | None = None) -> httpx.Response:
        for attempt in range(_MAX_RETRIES + 1):
            resp = self.client.get(path, params=params)
            if resp.status_code != 429 or attempt == _MAX_RETRIES:
                break
            raw_delay = resp.headers.get("Retry-After", "1")
            try:
                delay = max(0.0, min(float(raw_delay), 30.0))
            except ValueError:
                delay = 1.0
            time.sleep(delay)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            safe_url = str(exc.request.url).split("?")[0]
            raise httpx.HTTPStatusError(
                message=f"HTTP {exc.response.status_code} for {safe_url}",
                request=httpx.Request(exc.request.method, safe_url),
                response=exc.response,
            ) from None
        return resp

    def get_stations(self, *, active_only: bool = True) -> list[IMSStation]:
        """Fetch all IMS stations."""
        resp = self._get("/stations")
        raw = resp.json()
        if not isinstance(raw, list):
            return []
        stations: list[IMSStation] = []
        for item in raw:
            try:
                station = IMSStation.model_validate(item)
            except (ValueError, TypeError):
                continue
            if active_only and not station.active:
                continue
            stations.append(station)
        return stations

    def get_latest(self, ims_station_id: int) -> IMSDataResponse | None:
        """Fetch the most recent observation for a station."""
        resp = self._get(f"/stations/{ims_station_id}/data/latest")
        if resp.status_code == 204:
            return None
        raw = resp.json()
        if not isinstance(raw, dict):
            return None
        try:
            return IMSDataResponse.model_validate(raw)
        except (ValueError, TypeError):
            return None

    def get_daily(
        self,
        ims_station_id: int,
        date: datetime | None = None,
    ) -> IMSDataResponse | None:
        """Fetch all observations for a single day (10-min resolution)."""
        if date is None:
            path = f"/stations/{ims_station_id}/data/daily"
        else:
            path = f"/stations/{ims_station_id}/data/daily/{date.strftime('%Y/%m/%d')}"
        resp = self._get(path)
        if resp.status_code == 204:
            return None
        raw = resp.json()
        if not isinstance(raw, dict):
            return None
        try:
            return IMSDataResponse.model_validate(raw)
        except (ValueError, TypeError):
            return None

    def get_range(
        self,
        ims_station_id: int,
        date_from: datetime,
        date_to: datetime,
    ) -> IMSDataResponse | None:
        """Fetch observations for a date range. Dates are inclusive-exclusive."""
        path = f"/stations/{ims_station_id}/data"
        params = {
            "from": date_from.strftime("%Y/%m/%d"),
            "to": date_to.strftime("%Y/%m/%d"),
        }
        resp = self._get(path, params=params)
        if resp.status_code == 204:
            return None
        raw = resp.json()
        if not isinstance(raw, dict):
            return None
        try:
            return IMSDataResponse.model_validate(raw)
        except (ValueError, TypeError):
            return None

    # -- High-level helpers that return WeatherReading objects --

    def get_current_weather(self, aq_station_id: str) -> WeatherReading | None:
        """Get the latest weather reading for an air-quality station."""
        ims_id = AQ_TO_IMS.get(aq_station_id)
        if ims_id is None:
            return None
        data = self.get_latest(ims_id)
        if data is None or len(data.data) == 0:
            return None
        return _extract_reading(aq_station_id, data.data[0])

    def get_weather_history(
        self,
        aq_station_id: str,
        date_from: datetime,
        date_to: datetime,
    ) -> list[WeatherReading]:
        """Get historical weather readings for an air-quality station."""
        ims_id = AQ_TO_IMS.get(aq_station_id)
        if ims_id is None:
            return []
        data = self.get_range(ims_id, date_from, date_to)
        if data is None:
            return []
        readings: list[WeatherReading] = []
        for obs in data.data:
            reading = _extract_reading(aq_station_id, obs)
            if reading is not None:
                readings.append(reading)
        return readings

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "IMSClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
