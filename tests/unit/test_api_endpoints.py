"""Tests for API endpoints: threading safety, connection lifecycle, and query logic."""

import sqlite3
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from freezegun import freeze_time

from src.api.main import app, get_db
from src.data.database import create_tables, get_connection


@pytest.fixture()
def test_db(tmp_path: Path) -> Path:
    """Create a temporary SQLite database with test data."""
    db_path = tmp_path / "test.db"
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA foreign_keys=ON")
    create_tables(conn)

    conn.execute(
        "INSERT INTO stations "
        "(station_id, name, short_name, city, latitude, longitude, pollutants) "
        "VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("6524", "Test Station", "Test", "Tel Aviv", 32.062, 34.777, "no2,o3"),
    )

    conn.execute(
        "INSERT INTO measurements (timestamp, station_id, pollutant, value, unit) "
        "VALUES (?, ?, ?, ?, ?)",
        ("2026-11-30T10:00:00+00:00", "6524", "no2", 0.025, "ppm"),
    )

    conn.commit()
    conn.close()
    return db_path


@pytest.fixture()
def client(test_db: Path) -> Generator[TestClient, None, None]:
    """FastAPI test client with database dependency overridden to use temp DB."""

    def override_get_db() -> Generator[sqlite3.Connection, None, None]:
        conn = get_connection(test_db)
        try:
            yield conn
        finally:
            conn.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


class TestHealthEndpoint:
    """Verify /health works correctly through the full FastAPI stack."""

    def test_returns_ok_without_threading_error(self, client: TestClient) -> None:
        """The endpoint must not raise sqlite3.ProgrammingError from cross-thread access."""
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

    def test_counts_active_stations(self, client: TestClient) -> None:
        response = client.get("/health")
        assert response.json()["stations_monitored"] == 1


class TestStationsEndpoint:
    def test_returns_stations_with_measurements(self, client: TestClient) -> None:
        response = client.get("/stations")
        assert response.status_code == 200
        stations = response.json()
        assert len(stations) == 1
        assert stations[0]["station_id"] == "6524"
        assert stations[0]["name"] == "Test"


class TestReadingsEndpoint:
    def test_returns_filtered_readings(self, client: TestClient) -> None:
        response = client.get("/readings?station_id=6524&pollutant=no2")
        assert response.status_code == 200
        readings = response.json()
        assert len(readings) == 1
        assert readings[0]["value"] == 0.025

    def test_empty_for_missing_station(self, client: TestClient) -> None:
        response = client.get("/readings?station_id=9999")
        assert response.status_code == 200
        assert response.json() == []


class TestNullCoordinatesHandling:
    def test_station_with_null_coords_does_not_crash(self, test_db: Path) -> None:
        """A station with NULL lat/lon must not crash /stations."""
        conn = sqlite3.connect(test_db)
        conn.execute(
            "INSERT INTO stations (station_id, name, short_name, pollutants) "
            "VALUES ('9999', 'No Coords', 'NC', 'no2')"
        )
        conn.execute(
            "INSERT INTO measurements (timestamp, station_id, pollutant, value, unit) "
            "VALUES ('2026-11-30T10:00:00+00:00', '9999', 'no2', 0.01, 'ppm')"
        )
        conn.commit()
        conn.close()

        def override_get_db() -> Generator[sqlite3.Connection, None, None]:
            c = get_connection(test_db)
            try:
                yield c
            finally:
                c.close()

        app.dependency_overrides[get_db] = override_get_db
        try:
            with TestClient(app) as c:
                resp = c.get("/stations")
                assert resp.status_code == 200
        finally:
            app.dependency_overrides.clear()


class TestFiresNearbyEndpoint:
    def test_returns_empty_list_with_no_hotspots(self, client: TestClient) -> None:
        response = client.get("/fires/nearby?station_id=6524")
        assert response.status_code == 200
        assert response.json() == []

    def test_returns_empty_for_unknown_station(self, client: TestClient) -> None:
        response = client.get("/fires/nearby?station_id=9999")
        assert response.status_code == 200
        assert response.json() == []

    @freeze_time("2026-12-11T12:00:00+00:00")
    def test_returns_nearby_hotspots_sorted_by_distance(self, test_db: Path) -> None:
        conn = sqlite3.connect(test_db)
        conn.execute(
            "INSERT INTO fire_hotspots "
            "(latitude, longitude, acq_date, acq_time, satellite, confidence, frp, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (32.065, 34.780, "2026-12-10", "0100", "N20", "nominal", 1.5, "VIIRS_NOAA20_NRT"),
        )
        conn.execute(
            "INSERT INTO fire_hotspots "
            "(latitude, longitude, acq_date, acq_time, satellite, confidence, frp, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (32.070, 34.785, "2026-12-10", "0200", "N20", "high", 3.0, "VIIRS_NOAA20_NRT"),
        )
        conn.execute(
            "INSERT INTO fire_hotspots "
            "(latitude, longitude, acq_date, acq_time, satellite, confidence, frp, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (40.000, 30.000, "2026-12-10", "0300", "N20", "nominal", 0.5, "VIIRS_NOAA20_NRT"),
        )
        conn.commit()
        conn.close()

        def override_get_db() -> Generator[sqlite3.Connection, None, None]:
            c = get_connection(test_db)
            try:
                yield c
            finally:
                c.close()

        app.dependency_overrides[get_db] = override_get_db
        try:
            with TestClient(app) as c:
                resp = c.get("/fires/nearby?station_id=6524&radius_km=50&days=7")
                assert resp.status_code == 200
                fires = resp.json()
                assert len(fires) == 2
                assert fires[0]["distance_km"] <= fires[1]["distance_km"]
                assert fires[0]["confidence"] in ("nominal", "high")
        finally:
            app.dependency_overrides.clear()

    @freeze_time("2026-12-11T01:30:00+00:00")
    def test_cutoff_includes_acq_time(self, test_db: Path) -> None:
        conn = sqlite3.connect(test_db)
        conn.execute(
            "INSERT INTO fire_hotspots "
            "(latitude, longitude, acq_date, acq_time, satellite, confidence, frp, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (32.065, 34.780, "2026-12-10", "0200", "N20", "nominal", 1.5, "VIIRS_NOAA20_NRT"),
        )
        conn.execute(
            "INSERT INTO fire_hotspots "
            "(latitude, longitude, acq_date, acq_time, satellite, confidence, frp, source) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (32.070, 34.785, "2026-12-10", "0100", "N21", "nominal", 2.0, "VIIRS_NOAA21_NRT"),
        )
        conn.commit()
        conn.close()

        def override_get_db() -> Generator[sqlite3.Connection, None, None]:
            c = get_connection(test_db)
            try:
                yield c
            finally:
                c.close()

        app.dependency_overrides[get_db] = override_get_db
        try:
            with TestClient(app) as c:
                resp = c.get("/fires/nearby?station_id=6524&radius_km=50&days=1")
                assert resp.status_code == 200
                fires = resp.json()
                assert len(fires) == 1
                assert fires[0]["acq_time"] == "0200"
        finally:
            app.dependency_overrides.clear()


class TestStationHealthEndpoint:
    def test_returns_health_for_known_station(self, client: TestClient) -> None:
        response = client.get("/stations/6524/health")
        assert response.status_code == 200
        data = response.json()
        assert data["station_id"] == "6524"
        assert data["total_readings"] == 1

    def test_returns_default_for_unknown_station(self, client: TestClient) -> None:
        response = client.get("/stations/9999/health")
        assert response.status_code == 200
        data = response.json()
        assert data["station_id"] == "9999"
        assert data["total_readings"] == 0
