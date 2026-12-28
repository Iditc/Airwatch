"""Tests for WAQI client: token handling, response parsing, log suppression."""

from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.data.waqi_client import WAQIClient


@pytest.fixture()
def client() -> WAQIClient:
    return WAQIClient(api_token="test-token-123")


class TestTokenNotInURL:
    """API token must be passed as a query parameter, never embedded in the URL path."""

    def test_get_passes_token_as_param(self, client: WAQIClient) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {"status": "ok", "data": []}
        mock_response.raise_for_status = MagicMock()

        with patch.object(client.client, "get", return_value=mock_response) as mock_get:
            client._get("https://api.waqi.info/search/", params={"keyword": "israel"})

        call_args = mock_get.call_args
        url = call_args[0][0] if call_args[0] else call_args[1].get("url", "")
        # Token must NOT be in the URL path
        assert "test-token-123" not in url
        # Token must be in the params dict
        params = call_args[1].get("params") if call_args[1] else call_args.kwargs.get("params")
        assert params is not None
        assert params["token"] == "test-token-123"

    def test_search_stations_does_not_embed_token_in_url(self, client: WAQIClient) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {"status": "ok", "data": []}
        mock_response.raise_for_status = MagicMock()

        with patch.object(client.client, "get", return_value=mock_response) as mock_get:
            client.search_stations("israel")

        url = mock_get.call_args[0][0]
        assert "test-token-123" not in url

    def test_get_station_feed_does_not_embed_token_in_url(self, client: WAQIClient) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "status": "ok",
            "data": {"iaqi": {}, "time": {}, "city": {"name": "Test"}},
        }
        mock_response.raise_for_status = MagicMock()

        with patch.object(client.client, "get", return_value=mock_response) as mock_get:
            client.get_station_feed("6524")

        url = mock_get.call_args[0][0]
        assert "test-token-123" not in url


class TestSearchStations:
    def test_parses_stations(self, client: WAQIClient) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "status": "ok",
            "data": [
                {
                    "uid": 6524,
                    "station": {
                        "name": "Tel Aviv University",
                        "geo": [32.08, 34.78],
                    },
                }
            ],
        }
        mock_response.raise_for_status = MagicMock()

        with patch.object(client.client, "get", return_value=mock_response):
            stations = client.search_stations("israel")

        assert len(stations) == 1
        assert stations[0].station_id == "6524"
        assert stations[0].latitude == 32.08

    def test_handles_missing_geo(self, client: WAQIClient) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "status": "ok",
            "data": [{"uid": 100, "station": {"name": "No Geo"}}],
        }
        mock_response.raise_for_status = MagicMock()

        with patch.object(client.client, "get", return_value=mock_response):
            stations = client.search_stations()

        assert stations[0].latitude == 0.0
        assert stations[0].longitude == 0.0


class TestGetReadings:
    def test_parses_readings(self, client: WAQIClient) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "status": "ok",
            "data": {
                "iaqi": {"no2": {"v": 0.025}, "o3": {"v": 0.040}},
                "time": {"iso": "2026-11-30T10:00:00+02:00"},
                "city": {"name": "Test Station"},
            },
        }
        mock_response.raise_for_status = MagicMock()

        with patch.object(client.client, "get", return_value=mock_response):
            readings = client.get_readings("6524")

        assert len(readings) == 2
        pollutants = {r.pollutant for r in readings}
        assert "no2" in pollutants
        assert "o3" in pollutants

    def test_skips_none_values(self, client: WAQIClient) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "status": "ok",
            "data": {
                "iaqi": {"no2": {"v": 0.025}, "o3": {"v": None}},
                "time": {"iso": "2026-11-30T10:00:00+02:00"},
                "city": {"name": "Test"},
            },
        }
        mock_response.raise_for_status = MagicMock()

        with patch.object(client.client, "get", return_value=mock_response):
            readings = client.get_readings("6524")

        # o3 has None value, should be skipped
        assert len(readings) == 1
        assert readings[0].pollutant == "no2"


class TestErrorHandling:
    def test_api_error_raises_valueerror(self, client: WAQIClient) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {"status": "error", "data": "Invalid key"}
        mock_response.raise_for_status = MagicMock()

        with (
            patch.object(client.client, "get", return_value=mock_response),
            pytest.raises(ValueError, match="Invalid key"),
        ):
            client._get("https://api.waqi.info/search/")


class TestTokenRedactedOnHTTPError:
    """HTTPStatusError must not expose the API token in its message."""

    def test_http_error_hides_token(self) -> None:
        secret = "my-secret-waqi-token"

        def error_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(403, text="Forbidden")

        transport = httpx.MockTransport(error_handler)
        client = WAQIClient(api_token=secret)
        client.client = httpx.Client(transport=transport)

        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            client._get("https://api.waqi.info/search/", params={"keyword": "test"})

        assert secret not in str(exc_info.value)


class TestLogSuppression:
    """HTTPX INFO logs include the full request URL with the token — they must be suppressed."""

    def test_httpx_logger_suppressed_to_warning(self) -> None:
        import logging

        assert logging.getLogger("httpx").level >= logging.WARNING
        assert logging.getLogger("httpcore").level >= logging.WARNING

    def test_token_not_in_log_output(self, client: WAQIClient) -> None:
        """A successful request must not log the token at WARNING or above."""
        import logging
        from logging.handlers import MemoryHandler

        handler = MemoryHandler(capacity=100)
        httpx_logger = logging.getLogger("httpx")
        httpx_logger.addHandler(handler)

        try:

            def ok_handler(request: httpx.Request) -> httpx.Response:
                return httpx.Response(200, json={"status": "ok", "data": []})

            client.client = httpx.Client(transport=httpx.MockTransport(ok_handler))
            client._get("https://api.waqi.info/search/", params={"keyword": "test"})

            for record in handler.buffer:
                assert "test-token-123" not in record.getMessage()
        finally:
            httpx_logger.removeHandler(handler)


class TestNonFiniteValuesSkipped:
    """NaN and infinity values from the API must be rejected."""

    def test_nan_value_skipped(self, client: WAQIClient) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "status": "ok",
            "data": {
                "iaqi": {"no2": {"v": float("nan")}, "o3": {"v": 0.040}},
                "time": {"iso": "2026-11-30T10:00:00+02:00"},
                "city": {"name": "Test"},
            },
        }
        mock_response.raise_for_status = MagicMock()

        with patch.object(client.client, "get", return_value=mock_response):
            readings = client.get_readings("6524")

        assert len(readings) == 1
        assert readings[0].pollutant == "o3"

    def test_infinity_value_skipped(self, client: WAQIClient) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "status": "ok",
            "data": {
                "iaqi": {"no2": {"v": float("inf")}, "o3": {"v": float("-inf")}},
                "time": {"iso": "2026-11-30T10:00:00+02:00"},
                "city": {"name": "Test"},
            },
        }
        mock_response.raise_for_status = MagicMock()

        with patch.object(client.client, "get", return_value=mock_response):
            readings = client.get_readings("6524")

        assert readings == []

    def test_nan_string_value_skipped(self, client: WAQIClient) -> None:
        mock_response = MagicMock()
        mock_response.json.return_value = {
            "status": "ok",
            "data": {
                "iaqi": {"no2": {"v": "NaN"}, "pm25": {"v": 42.0}},
                "time": {"iso": "2026-11-30T10:00:00+02:00"},
                "city": {"name": "Test"},
            },
        }
        mock_response.raise_for_status = MagicMock()

        with patch.object(client.client, "get", return_value=mock_response):
            readings = client.get_readings("6524")

        assert len(readings) == 1
        assert readings[0].pollutant == "pm25"


class TestContextManager:
    def test_enter_returns_self(self) -> None:
        client = WAQIClient(api_token="test")
        assert client.__enter__() is client

    def test_exit_closes_client(self) -> None:
        client = WAQIClient(api_token="test")
        with patch.object(client.client, "close") as mock_close:
            client.__exit__()
            mock_close.assert_called_once()
