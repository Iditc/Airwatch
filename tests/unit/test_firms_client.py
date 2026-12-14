"""Tests for NASA FIRMS client: haversine, geo-fencing, fire proximity, key redaction."""

import math
from unittest.mock import patch

import httpx
import pytest

from src.data.firms_client import (
    _point_in_polygon,
    _point_to_segment_km,
    fetch_hotspots,
    find_nearby_fires,
    haversine_km,
    is_in_israel,
)


class TestHaversineKm:
    def test_same_point_is_zero(self) -> None:
        assert haversine_km(32.0, 34.7, 32.0, 34.7) == 0.0

    def test_known_distance(self) -> None:
        # Tel Aviv to Haifa ≈ 83 km
        dist = haversine_km(32.0853, 34.7818, 32.7940, 34.9896)
        assert 79 < dist < 86

    def test_symmetry(self) -> None:
        d1 = haversine_km(32.0, 34.0, 33.0, 35.0)
        d2 = haversine_km(33.0, 35.0, 32.0, 34.0)
        assert d1 == pytest.approx(d2)

    def test_small_distance_precision(self) -> None:
        # At lat 32, 0.001° longitude ≈ 0.094 km
        dist = haversine_km(32.0, 34.0, 32.0, 34.001)
        assert 0.08 < dist < 0.11

    def test_antipodal_points(self) -> None:
        dist = haversine_km(0.0, 0.0, 0.0, 180.0)
        assert dist == pytest.approx(math.pi * 6371, rel=0.01)


class TestPointInPolygon:
    def test_inside_square(self) -> None:
        square: list[tuple[float, float]] = [(0, 0), (0, 10), (10, 10), (10, 0)]
        assert _point_in_polygon(5, 5, square)

    def test_outside_square(self) -> None:
        square: list[tuple[float, float]] = [(0, 0), (0, 10), (10, 10), (10, 0)]
        assert not _point_in_polygon(15, 5, square)

    def test_tel_aviv_inside_israel(self) -> None:
        from src.data.firms_client import ISRAEL_POLYGON

        assert _point_in_polygon(32.08, 34.78, ISRAEL_POLYGON)

    def test_amman_outside_israel(self) -> None:
        from src.data.firms_client import ISRAEL_POLYGON

        assert not _point_in_polygon(31.95, 35.93, ISRAEL_POLYGON)


class TestPointToSegmentKm:
    def test_point_at_segment_start(self) -> None:
        dist = _point_to_segment_km(0, 0, 0, 0, 1, 1)
        assert dist == pytest.approx(0.0, abs=0.01)

    def test_point_perpendicular_to_segment(self) -> None:
        dist = _point_to_segment_km(1, 0, 0, 0, 0, 2)
        assert dist > 0

    def test_degenerate_segment(self) -> None:
        dist = _point_to_segment_km(1, 1, 0, 0, 0, 0)
        expected = haversine_km(1, 1, 0, 0)
        assert dist == pytest.approx(expected)


class TestIsInIsrael:
    def test_tel_aviv(self) -> None:
        assert is_in_israel(32.08, 34.78)

    def test_haifa(self) -> None:
        assert is_in_israel(32.79, 35.04)

    def test_eilat(self) -> None:
        assert is_in_israel(29.56, 34.95)

    def test_cairo_outside(self) -> None:
        assert not is_in_israel(30.04, 31.24)

    def test_near_border_within_buffer(self) -> None:
        # Point slightly outside the border polygon but within 10 km buffer
        assert is_in_israel(33.30, 35.60, buffer_km=10.0)

    def test_far_outside_border(self) -> None:
        assert not is_in_israel(40.0, 30.0)


class TestFindNearbyFires:
    @pytest.fixture()
    def sample_hotspots(self) -> list[dict[str, str]]:
        return [
            {"latitude": "32.09", "longitude": "34.79", "acq_date": "2026-11-30"},
            {"latitude": "32.10", "longitude": "34.80", "acq_date": "2026-11-30"},
            {"latitude": "40.00", "longitude": "30.00", "acq_date": "2026-11-30"},
        ]

    def test_filters_by_radius(self, sample_hotspots: list[dict[str, str]]) -> None:
        nearby = find_nearby_fires(sample_hotspots, 32.08, 34.78, radius_km=5)
        assert len(nearby) == 2

    def test_excludes_distant(self, sample_hotspots: list[dict[str, str]]) -> None:
        nearby = find_nearby_fires(sample_hotspots, 32.08, 34.78, radius_km=5)
        for fire in nearby:
            assert float(fire["distance_km"]) <= 5

    def test_sorted_by_distance(self, sample_hotspots: list[dict[str, str]]) -> None:
        nearby = find_nearby_fires(sample_hotspots, 32.08, 34.78, radius_km=50)
        distances = [float(f["distance_km"]) for f in nearby]
        assert distances == sorted(distances)

    def test_empty_hotspots(self) -> None:
        assert find_nearby_fires([], 32.0, 34.0) == []

    def test_includes_distance_field(self, sample_hotspots: list[dict[str, str]]) -> None:
        nearby = find_nearby_fires(sample_hotspots, 32.08, 34.78, radius_km=50)
        for fire in nearby:
            assert "distance_km" in fire

    def test_distance_is_rounded(self, sample_hotspots: list[dict[str, str]]) -> None:
        nearby = find_nearby_fires(sample_hotspots, 32.08, 34.78, radius_km=50)
        for fire in nearby:
            dist = float(fire["distance_km"])
            assert dist == round(dist, 1)

    def test_sort_uses_full_precision_not_rounded(self) -> None:
        """Two fires that round to the same distance must be sorted by actual distance."""
        # At lat 32, 0.0004° lon ≈ 0.038 km (rounds to 0.0)
        #            0.0002° lon ≈ 0.019 km (rounds to 0.0)
        station_lat, station_lon = 32.062, 34.777
        hotspots = [
            {"latitude": "32.062", "longitude": "34.7774", "id": "far"},
            {"latitude": "32.062", "longitude": "34.7772", "id": "close"},
        ]
        nearby = find_nearby_fires(hotspots, station_lat, station_lon, radius_km=1)
        assert len(nearby) == 2
        assert nearby[0]["id"] == "close"
        assert nearby[1]["id"] == "far"


class TestFetchHotspotsKeyRedaction:
    """FIRMS API key must not leak in HTTP error messages."""

    def test_http_error_hides_api_key(self) -> None:
        secret = "my-secret-firms-key"
        url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{secret}/VIIRS_NOAA20_NRT/34,29,36,34/1"
        request = httpx.Request("GET", url)
        response = httpx.Response(403, text="Forbidden", request=request)

        with (
            patch("src.data.firms_client.get_map_key", return_value=secret),
            patch("src.data.firms_client.httpx.Client") as mock_cls,
        ):
            mock_client = mock_cls.return_value.__enter__.return_value
            mock_client.get.return_value = response

            with pytest.raises(httpx.HTTPStatusError) as exc_info:
                fetch_hotspots(days=1, sources=["VIIRS_NOAA20_NRT"])

            assert secret not in str(exc_info.value)


class TestFetchHotspotsMalformedRows:
    """Malformed CSV rows must be skipped, not crash the whole fetch."""

    def _make_csv(self, rows_text: str) -> str:
        return (
            "latitude,longitude,acq_date,acq_time,satellite,confidence,frp,bright_ti4,daynight\n"
            + rows_text
        )

    def test_skips_row_with_missing_latitude(self) -> None:
        csv_text = self._make_csv(
            "32.08,34.78,2026-12-01,0100,N20,nominal,1.5,300.0,D\n"
            ",34.78,2026-12-01,0200,N20,nominal,1.5,300.0,D\n"
        )
        response = httpx.Response(200, text=csv_text, request=httpx.Request("GET", "http://test"))

        with (
            patch("src.data.firms_client.get_map_key", return_value="key"),
            patch("src.data.firms_client.httpx.Client") as mock_cls,
        ):
            mock_client = mock_cls.return_value.__enter__.return_value
            mock_client.get.return_value = response

            result = fetch_hotspots(days=1, sources=["VIIRS_NOAA20_NRT"])
            assert len(result) == 1

    def test_skips_row_with_non_numeric_longitude(self) -> None:
        csv_text = self._make_csv(
            "32.08,34.78,2026-12-01,0100,N20,nominal,1.5,300.0,D\n"
            "32.08,INVALID,2026-12-01,0200,N20,nominal,1.5,300.0,D\n"
        )
        response = httpx.Response(200, text=csv_text, request=httpx.Request("GET", "http://test"))

        with (
            patch("src.data.firms_client.get_map_key", return_value="key"),
            patch("src.data.firms_client.httpx.Client") as mock_cls,
        ):
            mock_client = mock_cls.return_value.__enter__.return_value
            mock_client.get.return_value = response

            result = fetch_hotspots(days=1, sources=["VIIRS_NOAA20_NRT"])
            assert len(result) == 1

    def test_skips_row_with_infinite_coordinates(self) -> None:
        csv_text = self._make_csv(
            "inf,35.0,2026-12-01,0100,N20,nominal,1.5,300.0,D\n"
            "32.08,34.78,2026-12-01,0200,N20,nominal,1.5,300.0,D\n"
        )
        response = httpx.Response(200, text=csv_text, request=httpx.Request("GET", "http://test"))

        with (
            patch("src.data.firms_client.get_map_key", return_value="key"),
            patch("src.data.firms_client.httpx.Client") as mock_cls,
        ):
            mock_client = mock_cls.return_value.__enter__.return_value
            mock_client.get.return_value = response

            result = fetch_hotspots(days=1, sources=["VIIRS_NOAA20_NRT"])
            assert len(result) == 1
