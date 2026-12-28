"""WAQI (World Air Quality Index) client for real-time AQI and PM2.5 data."""

import logging
import math
from datetime import datetime
from typing import Any

import httpx
import structlog

from src.schemas.api import AQIReading, StationInfo

logger = structlog.get_logger(__name__)

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

BASE_URL = "https://api.waqi.info"


class WAQIClient:
    """Client for the WAQI/AQICN API — real-time AQI for Israeli stations."""

    def __init__(self, api_token: str, timeout: float = 30.0) -> None:
        self.api_token = api_token
        self.client = httpx.Client(timeout=timeout)

    def _get(self, url: str, params: dict[str, str] | None = None) -> Any:
        all_params = {"token": self.api_token}
        if params:
            all_params.update(params)
        resp = self.client.get(url, params=all_params)
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            safe_url = str(exc.request.url).split("?")[0]
            raise httpx.HTTPStatusError(
                message=f"HTTP {exc.response.status_code} for {safe_url}",
                request=exc.request,
                response=exc.response,
            ) from None
        data: dict[str, Any] = resp.json()
        if data.get("status") != "ok":
            msg = data.get("data", "Unknown error")
            raise ValueError(f"WAQI API error: {msg}")
        return data["data"]

    def search_stations(self, keyword: str = "israel") -> list[StationInfo]:
        results = self._get(f"{BASE_URL}/search/", params={"keyword": keyword})
        if not isinstance(results, list):
            logger.warning("waqi_search_unexpected", keyword=keyword, type=type(results).__name__)
            return []
        stations: list[StationInfo] = []
        for item in results:
            try:
                station = item.get("station", {})
                geo = station.get("geo", [0, 0])
                uid = str(item.get("uid", ""))
                stations.append(
                    StationInfo(
                        station_id=uid,
                        name=station.get("name", uid),
                        city="Israel",
                        latitude=float(geo[0]) if len(geo) >= 1 else 0.0,
                        longitude=float(geo[1]) if len(geo) >= 2 else 0.0,
                        pollutants=["pm25", "pm10", "no2", "o3", "so2", "co"],
                    )
                )
            except (AttributeError, KeyError, ValueError, TypeError, IndexError):
                logger.warning("waqi_search_bad_item", keyword=keyword)
        logger.info("waqi_search", keyword=keyword, stations=len(stations))
        return stations

    def get_station_feed(self, station_id: str) -> dict[str, Any]:
        result = self._get(f"{BASE_URL}/feed/@{station_id}/")
        feed: dict[str, Any] = result
        return feed

    def get_readings(self, station_id: str) -> list[AQIReading]:
        feed = self.get_station_feed(station_id)

        iaqi = feed.get("iaqi", {})
        time_info = feed.get("time", {})
        ts_str = time_info.get("iso", "")
        try:
            ts = datetime.fromisoformat(ts_str)
        except (ValueError, TypeError):
            logger.warning("waqi_invalid_timestamp", station=station_id, raw=ts_str)
            return []

        station_name = feed.get("city", {}).get("name", station_id)
        readings: list[AQIReading] = []

        for pollutant in ("pm25", "pm10", "no2", "o3", "so2", "co"):
            if pollutant not in iaqi:
                continue
            pollutant_data = iaqi[pollutant]
            if not isinstance(pollutant_data, dict):
                continue
            val = pollutant_data.get("v")
            if val is None:
                continue
            try:
                float_val = float(val)
            except (ValueError, TypeError):
                logger.warning("waqi_non_numeric", station=station_id, pollutant=pollutant, raw=val)
                continue
            if not math.isfinite(float_val):
                logger.warning("waqi_non_finite", station=station_id, pollutant=pollutant, raw=val)
                continue
            readings.append(
                AQIReading(
                    station_id=station_id,
                    timestamp=ts,
                    pollutant=pollutant,
                    value=float_val,
                    unit="AQI",
                )
            )

        logger.info(
            "waqi_readings",
            station=station_name,
            pollutants=len(readings),
        )
        return readings

    def get_all_israel_readings(self) -> list[AQIReading]:
        stations = self.search_stations("israel")
        all_readings: list[AQIReading] = []
        for station in stations:
            try:
                readings = self.get_readings(station.station_id)
                all_readings.extend(readings)
            except Exception:
                logger.warning("waqi_station_failed", station=station.station_id)
        logger.info("waqi_total", readings=len(all_readings), stations=len(stations))
        return all_readings

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "WAQIClient":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()
