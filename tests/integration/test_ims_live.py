"""Integration test — hits the real IMS API. Skipped when IMS_TOKEN is absent."""

import os

import pytest

from src.data.ims_client import IMSClient

pytestmark = pytest.mark.skipif(
    not os.environ.get("IMS_TOKEN"),
    reason="IMS_TOKEN not set — skipping live integration test",
)


class TestIMSLive:
    def test_get_stations(self) -> None:
        with IMSClient() as client:
            stations = client.get_stations()
        assert len(stations) > 50

    def test_get_latest_jerusalem(self) -> None:
        with IMSClient() as client:
            data = client.get_latest(23)
        assert data is not None
        assert data.station_id == 23
        assert len(data.data) > 0
        channel_names = {ch.name for ch in data.data[0].channels}
        assert "TD" in channel_names

    def test_get_current_weather_for_aq_station(self) -> None:
        with IMSClient() as client:
            reading = client.get_current_weather("6635")
        assert reading is not None
        assert reading.station_id == "6635"
        assert reading.temperature_c is not None
