"""Tests for IMS Envista client: parsing, channel extraction, error handling."""

from datetime import datetime
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from src.data.ims_client import AQ_TO_IMS, IMSClient, _extract_reading
from src.schemas.weather import (
    IMSChannelReading,
    IMSDataResponse,
    IMSObservation,
    IMSStation,
)

_IMS_BASE = "https://api.ims.gov.il/v1/envista"


def _obs(channels: list[dict[str, Any]], dt: str = "2026-12-28T12:00:00+02:00") -> IMSObservation:
    ch_models = [IMSChannelReading(**c) for c in channels]
    return IMSObservation(datetime=datetime.fromisoformat(dt), channels=ch_models)


def _ch(name: str, value: float | None, status: int = 1, valid: bool = True) -> dict[str, Any]:
    return {"id": 1, "name": name, "value": value, "status": status, "valid": valid}


class TestExtractReading:
    """Unit tests for the _extract_reading helper."""

    def test_full_observation(self) -> None:
        obs = _obs(
            [
                _ch("TD", 22.5),
                _ch("RH", 65.0),
                _ch("WS", 3.5),
                _ch("WD", 270.0),
                _ch("Rain", 0.0),
            ]
        )
        r = _extract_reading("6524", obs)
        assert r is not None
        assert r.station_id == "6524"
        assert r.temperature_c == 22.5
        assert r.humidity_pct == 65.0
        assert r.wind_speed_kmh == 12.6  # 3.5 * 3.6
        assert r.wind_direction == "270"
        assert r.rain_mm == 0.0

    def test_missing_td_returns_none(self) -> None:
        obs = _obs([_ch("RH", 65.0), _ch("WS", 3.5)])
        assert _extract_reading("6524", obs) is None

    def test_invalid_channel_skipped(self) -> None:
        obs = _obs(
            [
                _ch("TD", 22.5),
                _ch("WS", 3.5, status=2),
                _ch("RH", 65.0, valid=False),
            ]
        )
        r = _extract_reading("6524", obs)
        assert r is not None
        assert r.temperature_c == 22.5
        assert r.wind_speed_kmh is None
        assert r.humidity_pct is None

    def test_none_value_skipped(self) -> None:
        obs = _obs([_ch("TD", 22.5), _ch("WS", None)])
        r = _extract_reading("6524", obs)
        assert r is not None
        assert r.wind_speed_kmh is None

    def test_non_weather_channels_ignored(self) -> None:
        obs = _obs([_ch("TD", 22.5), _ch("Grad", 510.0), _ch("STDwd", 13.4)])
        r = _extract_reading("6524", obs)
        assert r is not None
        assert r.temperature_c == 22.5

    def test_wind_direction_integer_string(self) -> None:
        obs = _obs([_ch("TD", 22.5), _ch("WD", 180.7)])
        r = _extract_reading("6524", obs)
        assert r is not None
        assert r.wind_direction == "180"

    def test_nan_value_skipped(self) -> None:
        obs = _obs([_ch("TD", 22.5), _ch("WD", float("nan")), _ch("WS", float("inf"))])
        r = _extract_reading("6524", obs)
        assert r is not None
        assert r.temperature_c == 22.5
        assert r.wind_direction is None
        assert r.wind_speed_kmh is None

    def test_nan_temperature_returns_none(self) -> None:
        obs = _obs([_ch("TD", float("nan")), _ch("RH", 65.0)])
        assert _extract_reading("6524", obs) is None


class TestAQToIMSMapping:
    """The station mapping must cover all expected stations."""

    def test_all_aq_stations_mapped(self) -> None:
        expected = {"4938", "5923", "6524", "6635", "11049", "11056", "6421"}
        assert set(AQ_TO_IMS.keys()) == expected

    def test_ims_ids_are_positive(self) -> None:
        for ims_id in AQ_TO_IMS.values():
            assert isinstance(ims_id, int)
            assert ims_id > 0


class TestIMSClientParsing:
    """Test that the client parses mocked API responses correctly."""

    @pytest.fixture()
    def client(self) -> IMSClient:
        with patch("src.data.ims_client._get_token", return_value="test-token"):
            return IMSClient()

    def _mock_response(self, body: Any, status: int = 200) -> httpx.Response:
        return httpx.Response(
            status,
            json=body,
            request=httpx.Request("GET", "https://api.ims.gov.il/v1/envista/test"),
        )

    def test_get_stations_parses_list(self, client: IMSClient) -> None:
        body = [
            {
                "stationId": 23,
                "name": "JERUSALEM CENTRE",
                "shortName": "JER CNTR",
                "location": {"latitude": 31.78, "longitude": 35.22},
                "timebase": 10,
                "active": True,
                "monitors": [
                    {"channelId": 7, "name": "TD", "active": True, "units": "degC"},
                ],
            }
        ]
        with patch.object(client, "_get", return_value=self._mock_response(body)):
            stations = client.get_stations()
        assert len(stations) == 1
        assert stations[0].station_id == 23
        assert stations[0].name == "JERUSALEM CENTRE"
        assert stations[0].location.latitude == 31.78

    def test_get_stations_skips_inactive(self, client: IMSClient) -> None:
        body = [
            {"stationId": 1, "name": "ACTIVE", "active": True, "monitors": []},
            {"stationId": 2, "name": "DEAD", "active": False, "monitors": []},
        ]
        with patch.object(client, "_get", return_value=self._mock_response(body)):
            stations = client.get_stations(active_only=True)
        assert len(stations) == 1
        assert stations[0].name == "ACTIVE"

    def test_get_stations_non_list_returns_empty(self, client: IMSClient) -> None:
        with patch.object(client, "_get", return_value=self._mock_response({"error": "bad"})):
            stations = client.get_stations()
        assert stations == []

    def test_get_latest_parses_data(self, client: IMSClient) -> None:
        body = {
            "stationId": 23,
            "data": [
                {
                    "datetime": "2026-12-28T12:00:00+02:00",
                    "channels": [
                        {"id": 7, "name": "TD", "value": 18.5, "status": 1, "valid": True},
                    ],
                }
            ],
        }
        with patch.object(client, "_get", return_value=self._mock_response(body)):
            result = client.get_latest(23)
        assert result is not None
        assert result.station_id == 23
        assert len(result.data) == 1
        assert result.data[0].channels[0].value == 18.5

    def test_get_latest_204_returns_none(self, client: IMSClient) -> None:
        resp = httpx.Response(
            204,
            request=httpx.Request("GET", "https://api.ims.gov.il/v1/envista/test"),
        )
        with patch.object(client, "_get", return_value=resp):
            result = client.get_latest(999)
        assert result is None

    def test_get_current_weather_full_flow(self, client: IMSClient) -> None:
        body = {
            "stationId": 23,
            "data": [
                {
                    "datetime": "2026-12-28T13:10:00+02:00",
                    "channels": [
                        {"id": 7, "name": "TD", "value": 17.8, "status": 1, "valid": True},
                        {"id": 8, "name": "RH", "value": 66.0, "status": 1, "valid": True},
                        {"id": 4, "name": "WS", "value": 7.7, "status": 1, "valid": True},
                        {"id": 5, "name": "WD", "value": 248.0, "status": 1, "valid": True},
                        {"id": 1, "name": "Rain", "value": 0.0, "status": 1, "valid": True},
                    ],
                }
            ],
        }
        with patch.object(client, "_get", return_value=self._mock_response(body)):
            reading = client.get_current_weather("6635")
        assert reading is not None
        assert reading.station_id == "6635"
        assert reading.temperature_c == 17.8
        assert reading.wind_speed_kmh == 27.7  # 7.7 * 3.6
        assert reading.humidity_pct == 66.0

    def test_get_current_weather_unknown_station(self, client: IMSClient) -> None:
        assert client.get_current_weather("9999") is None


class TestIMSClientErrorHandling:
    """Error handling and token safety."""

    @pytest.fixture()
    def client(self) -> IMSClient:
        with patch("src.data.ims_client._get_token", return_value="secret-token-123"):
            return IMSClient()

    def test_http_error_hides_token(self, client: IMSClient) -> None:
        def error_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(403, text="Forbidden")

        client.client = httpx.Client(
            transport=httpx.MockTransport(error_handler),
            base_url="https://api.ims.gov.il/v1/envista",
            headers={"Authorization": "ApiToken secret-token-123"},
        )
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            client._get("/stations")
        assert "secret-token-123" not in str(exc_info.value)

    def test_missing_token_raises(self) -> None:
        with (
            patch.dict("os.environ", {"IMS_TOKEN": ""}, clear=False),
            patch(
                "src.data.ims_client._get_token",
                side_effect=ValueError("IMS_TOKEN not set in .env"),
            ),
            pytest.raises(ValueError, match="IMS_TOKEN"),
        ):
            IMSClient()


class TestGetWeatherHistory:
    """Test the get_weather_history high-level helper."""

    @pytest.fixture()
    def client(self) -> IMSClient:
        with patch("src.data.ims_client._get_token", return_value="test-token"):
            return IMSClient()

    def _mock_response(self, body: Any, status: int = 200) -> httpx.Response:
        return httpx.Response(
            status,
            json=body,
            request=httpx.Request("GET", "https://api.ims.gov.il/v1/envista/test"),
        )

    def test_returns_readings_for_known_station(self, client: IMSClient) -> None:
        body = {
            "stationId": 23,
            "data": [
                {
                    "datetime": "2026-12-27T08:00:00+02:00",
                    "channels": [
                        {"id": 7, "name": "TD", "value": 10.2, "status": 1, "valid": True},
                        {"id": 4, "name": "WS", "value": 2.0, "status": 1, "valid": True},
                    ],
                },
                {
                    "datetime": "2026-12-27T08:10:00+02:00",
                    "channels": [
                        {"id": 7, "name": "TD", "value": 10.5, "status": 1, "valid": True},
                    ],
                },
            ],
        }
        dt_from = datetime(2026, 12, 27)
        dt_to = datetime(2026, 12, 28)
        with patch.object(client, "_get", return_value=self._mock_response(body)):
            readings = client.get_weather_history("6635", dt_from, dt_to)
        assert len(readings) == 2
        assert readings[0].station_id == "6635"
        assert readings[0].temperature_c == 10.2
        assert readings[0].wind_speed_kmh == 7.2  # 2.0 * 3.6
        assert readings[1].temperature_c == 10.5

    def test_unknown_station_returns_empty(self, client: IMSClient) -> None:
        assert (
            client.get_weather_history("9999", datetime(2026, 12, 27), datetime(2026, 12, 28)) == []
        )

    def test_204_returns_empty(self, client: IMSClient) -> None:
        resp = httpx.Response(
            204,
            request=httpx.Request("GET", "https://api.ims.gov.il/v1/envista/test"),
        )
        with patch.object(client, "_get", return_value=resp):
            readings = client.get_weather_history(
                "6635", datetime(2026, 12, 27), datetime(2026, 12, 28)
            )
        assert readings == []

    def test_skips_observations_without_temperature(self, client: IMSClient) -> None:
        body = {
            "stationId": 23,
            "data": [
                {
                    "datetime": "2026-12-27T08:00:00+02:00",
                    "channels": [
                        {"id": 7, "name": "TD", "value": 10.2, "status": 1, "valid": True},
                    ],
                },
                {
                    "datetime": "2026-12-27T08:10:00+02:00",
                    "channels": [
                        {"id": 4, "name": "WS", "value": 3.0, "status": 1, "valid": True},
                    ],
                },
            ],
        }
        with patch.object(client, "_get", return_value=self._mock_response(body)):
            readings = client.get_weather_history(
                "6635", datetime(2026, 12, 27), datetime(2026, 12, 28)
            )
        assert len(readings) == 1
        assert readings[0].temperature_c == 10.2


class TestIMSSchemaAliasParsing:
    """Verify Pydantic models correctly parse camelCase API fields."""

    def test_station_from_camelcase(self) -> None:
        raw = {
            "stationId": 178,
            "name": "TEL AVIV COAST",
            "shortName": "TLV COAST",
            "location": {"latitude": 32.06, "longitude": 34.76},
            "timebase": 10,
            "active": True,
            "monitors": [
                {"channelId": 7, "name": "TD", "active": True, "units": "degC"},
                {"channelId": 4, "name": "WS", "active": True, "units": "m/s"},
            ],
        }
        station = IMSStation.model_validate(raw)
        assert station.station_id == 178
        assert station.short_name == "TLV COAST"
        assert station.location.latitude == 32.06
        assert len(station.monitors) == 2
        assert station.monitors[0].channel_id == 7

    def test_data_response_from_camelcase(self) -> None:
        raw = {
            "stationId": 23,
            "data": [
                {
                    "datetime": "2026-12-28T12:00:00+02:00",
                    "channels": [
                        {"id": 1, "name": "TD", "value": 15.0, "status": 1, "valid": True},
                    ],
                }
            ],
        }
        resp = IMSDataResponse.model_validate(raw)
        assert resp.station_id == 23
        assert len(resp.data) == 1
        assert resp.data[0].channels[0].name == "TD"

    def test_station_from_snake_case(self) -> None:
        raw = {"station_id": 43, "name": "HAIFA TECHNION"}
        station = IMSStation.model_validate(raw)
        assert station.station_id == 43
        assert station.active is True
        assert station.monitors == []

    def test_station_missing_optional_fields(self) -> None:
        raw = {"stationId": 99, "name": "MINIMAL"}
        station = IMSStation.model_validate(raw)
        assert station.station_id == 99
        assert station.short_name == ""
        assert station.location.latitude is None


class TestIMSClientContextManager:
    """Verify the context manager opens and closes the httpx client."""

    def test_enter_returns_self(self) -> None:
        with patch("src.data.ims_client._get_token", return_value="test-token"):
            client = IMSClient()
        assert client.__enter__() is client

    def test_exit_closes_client(self) -> None:
        with patch("src.data.ims_client._get_token", return_value="test-token"):
            client = IMSClient()
        with patch.object(client.client, "close") as mock_close:
            client.__exit__()
            mock_close.assert_called_once()

    def test_with_statement(self) -> None:
        with (
            patch("src.data.ims_client._get_token", return_value="test-token"),
            IMSClient() as client,
        ):
            assert isinstance(client, IMSClient)
        assert client.client.is_closed


class TestResilientChannelParsing:
    """Malformed channels must not reject the entire observation."""

    def test_bad_value_string_skipped_keeps_good_channels(self) -> None:
        raw = {
            "stationId": 23,
            "data": [
                {
                    "datetime": "2026-12-28T12:00:00+02:00",
                    "channels": [
                        {"id": 7, "name": "TD", "value": 18.5, "status": 1, "valid": True},
                        {"id": 8, "name": "RH", "value": "-", "status": 0, "valid": False},
                    ],
                },
                {
                    "datetime": "2026-12-28T12:10:00+02:00",
                    "channels": [
                        {"id": 7, "name": "TD", "value": 18.8, "status": 1, "valid": True},
                        {"id": 8, "name": "RH", "value": "-", "status": 0, "valid": False},
                    ],
                },
            ],
        }
        resp = IMSDataResponse.model_validate(raw)
        assert len(resp.data) == 2
        assert len(resp.data[0].channels) == 1
        assert resp.data[0].channels[0].name == "TD"
        assert resp.data[0].channels[0].value == 18.5
        assert len(resp.data[1].channels) == 1
        assert resp.data[1].channels[0].value == 18.8

    def test_all_bad_channels_yields_empty_list(self) -> None:
        obs = IMSObservation.model_validate(
            {
                "datetime": "2026-12-28T12:00:00+02:00",
                "channels": [
                    {"id": "not-an-int", "name": "TD", "value": 18.5},
                    {"id": 8, "name": "RH", "value": "-"},
                ],
            }
        )
        assert obs.channels == []

    def test_full_flow_bad_channel_retains_both_readings(self) -> None:
        """Einat's exact scenario: two valid TD obs, one with bad RH."""
        body = {
            "stationId": 23,
            "data": [
                {
                    "datetime": "2026-12-28T08:00:00+02:00",
                    "channels": [
                        {"id": 7, "name": "TD", "value": 10.2, "status": 1, "valid": True},
                    ],
                },
                {
                    "datetime": "2026-12-28T08:10:00+02:00",
                    "channels": [
                        {"id": 7, "name": "TD", "value": 10.5, "status": 1, "valid": True},
                        {"id": 8, "name": "RH", "value": "-", "status": 0, "valid": False},
                    ],
                },
            ],
        }
        with patch("src.data.ims_client._get_token", return_value="test-token"):
            client = IMSClient()
        mock_resp = httpx.Response(
            200,
            json=body,
            request=httpx.Request("GET", f"{_IMS_BASE}/test"),
        )
        with patch.object(client, "_get", return_value=mock_resp):
            readings = client.get_weather_history(
                "6635", datetime(2026, 12, 28), datetime(2026, 12, 29)
            )
        assert len(readings) == 2
        assert readings[0].temperature_c == 10.2
        assert readings[1].temperature_c == 10.5


class TestRetryOn429:
    """429 responses must be retried, 401/403 must not."""

    @pytest.fixture()
    def client(self) -> IMSClient:
        with patch("src.data.ims_client._get_token", return_value="test-token"):
            return IMSClient()

    def test_retries_429_then_succeeds(self, client: IMSClient) -> None:
        responses = [
            httpx.Response(
                429,
                headers={"Retry-After": "0"},
                request=httpx.Request("GET", f"{_IMS_BASE}/stations"),
            ),
            httpx.Response(200, json=[], request=httpx.Request("GET", f"{_IMS_BASE}/stations")),
        ]
        call_count = 0

        def mock_get(path: str, params: dict | None = None) -> httpx.Response:
            nonlocal call_count
            resp = responses[min(call_count, len(responses) - 1)]
            call_count += 1
            return resp

        client.client.get = mock_get  # type: ignore[assignment]
        result = client._get("/stations")
        assert result.status_code == 200
        assert call_count == 2

    def test_gives_up_after_max_retries(self, client: IMSClient) -> None:
        def always_429(path: str, params: dict | None = None) -> httpx.Response:
            return httpx.Response(
                429,
                headers={"Retry-After": "0"},
                request=httpx.Request("GET", f"{_IMS_BASE}/stations"),
            )

        client.client.get = always_429  # type: ignore[assignment]
        with pytest.raises(httpx.HTTPStatusError) as exc_info:
            client._get("/stations")
        assert exc_info.value.response.status_code == 429

    def test_date_format_retry_after_uses_fallback(self, client: IMSClient) -> None:
        responses = [
            httpx.Response(
                429,
                headers={"Retry-After": "Thu, 01 Jan 2027 00:00:00 GMT"},
                request=httpx.Request("GET", f"{_IMS_BASE}/stations"),
            ),
            httpx.Response(200, json=[], request=httpx.Request("GET", f"{_IMS_BASE}/stations")),
        ]
        call_count = 0

        def mock_get(path: str, params: dict | None = None) -> httpx.Response:
            nonlocal call_count
            resp = responses[min(call_count, len(responses) - 1)]
            call_count += 1
            return resp

        client.client.get = mock_get  # type: ignore[assignment]
        result = client._get("/stations")
        assert result.status_code == 200
        assert call_count == 2

    def test_does_not_retry_403(self, client: IMSClient) -> None:
        call_count = 0

        def forbidden(path: str, params: dict | None = None) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            return httpx.Response(
                403,
                text="Forbidden",
                request=httpx.Request("GET", f"{_IMS_BASE}/stations"),
            )

        client.client.get = forbidden  # type: ignore[assignment]
        with pytest.raises(httpx.HTTPStatusError):
            client._get("/stations")
        assert call_count == 1

    def test_does_not_retry_401(self, client: IMSClient) -> None:
        call_count = 0

        def unauthorized(path: str, params: dict | None = None) -> httpx.Response:
            nonlocal call_count
            call_count += 1
            return httpx.Response(
                401,
                text="Unauthorized",
                request=httpx.Request("GET", f"{_IMS_BASE}/stations"),
            )

        client.client.get = unauthorized  # type: ignore[assignment]
        with pytest.raises(httpx.HTTPStatusError):
            client._get("/stations")
        assert call_count == 1


class TestLogSuppression:
    def test_httpx_loggers_suppressed(self) -> None:
        import logging

        assert logging.getLogger("httpx").level >= logging.WARNING
        assert logging.getLogger("httpcore").level >= logging.WARNING
