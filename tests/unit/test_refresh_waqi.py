"""Tests for refresh_waqi_data: mixed feeds, invalid timestamps, conversions."""

from typing import Any
from unittest.mock import patch

import httpx

from scripts.refresh_waqi_data import fetch_station


def _mock_feed(iaqi: dict[str, Any], iso: str = "2026-11-30T10:00:00+02:00") -> dict[str, Any]:
    return {
        "status": "ok",
        "data": {
            "iaqi": iaqi,
            "time": {"iso": iso},
            "city": {"name": "Test Station"},
        },
    }


def _patch_httpx(body: dict[str, Any]) -> Any:
    resp = httpx.Response(200, json=body, request=httpx.Request("GET", "https://x"))
    return patch("scripts.refresh_waqi_data.httpx.get", return_value=resp)


class TestMixedFeed:
    """Einat review: a non-numeric pollutant value must not discard valid siblings."""

    def test_valid_no2_survives_bad_o3(self) -> None:
        feed = _mock_feed({"no2": {"v": 50}, "o3": {"v": "-"}})
        with _patch_httpx(feed):
            rows = fetch_station("tok", "5781")
        assert len(rows) == 1
        assert rows[0]["pollutant"] == "no2"

    def test_all_bad_values_returns_empty(self) -> None:
        feed = _mock_feed({"no2": {"v": "N/A"}, "o3": {"v": None}})
        with _patch_httpx(feed):
            rows = fetch_station("tok", "5781")
        assert rows == []

    def test_non_dict_pollutant_data_skipped(self) -> None:
        feed = _mock_feed({"no2": {"v": 50}, "so2": "bad"})
        with _patch_httpx(feed):
            rows = fetch_station("tok", "5781")
        assert len(rows) == 1
        assert rows[0]["pollutant"] == "no2"


class TestInvalidTimestamp:
    """Einat review: missing/invalid timestamp must skip the station, not use now()."""

    def test_missing_iso_skips_station(self) -> None:
        feed = _mock_feed({"no2": {"v": 50}}, iso="")
        with _patch_httpx(feed):
            rows = fetch_station("tok", "5781")
        assert rows == []

    def test_garbage_iso_skips_station(self) -> None:
        feed = _mock_feed({"no2": {"v": 50}}, iso="not-a-date")
        with _patch_httpx(feed):
            rows = fetch_station("tok", "5781")
        assert rows == []

    def test_missing_time_key_skips_station(self) -> None:
        body = {"status": "ok", "data": {"iaqi": {"no2": {"v": 50}}, "city": {"name": "T"}}}
        with _patch_httpx(body):
            rows = fetch_station("tok", "5781")
        assert rows == []


class TestReplayIdempotence:
    """Einat review: replaying the same feed must produce identical timestamps."""

    def test_same_feed_same_timestamps(self) -> None:
        feed = _mock_feed({"no2": {"v": 50}}, iso="2026-12-01T12:00:00+02:00")
        with _patch_httpx(feed):
            rows1 = fetch_station("tok", "5781")
        with _patch_httpx(feed):
            rows2 = fetch_station("tok", "5781")
        assert rows1[0]["timestamp"] == rows2[0]["timestamp"]
