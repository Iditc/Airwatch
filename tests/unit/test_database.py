"""Tests for database module: schema creation, connections, severity classification."""

import sqlite3
import threading
from pathlib import Path

import pytest

from src.data.database import classify_severity, create_tables, get_connection


class TestCreateTables:
    def test_creates_all_tables(self, tmp_path: Path) -> None:
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)
        create_tables(conn)

        tables = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        table_names = [t[0] for t in tables]

        assert "stations" in table_names
        assert "measurements" in table_names
        assert "exceedances_israel" in table_names
        assert "exceedances_who" in table_names
        assert "agent_results" in table_names
        assert "fire_hotspots" in table_names
        conn.close()

    def test_idempotent(self, tmp_path: Path) -> None:
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)
        create_tables(conn)
        create_tables(conn)  # second call should not error
        conn.close()

    def test_fire_hotspots_unique_constraint(self, tmp_path: Path) -> None:
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)
        conn.execute("PRAGMA foreign_keys=ON")
        create_tables(conn)

        conn.execute(
            "INSERT INTO fire_hotspots "
            "(latitude, longitude, acq_date, acq_time, satellite, confidence, source) "
            "VALUES (32.0, 34.7, '2026-11-30', '1200', 'N20', 'nominal', 'VIIRS')"
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO fire_hotspots "
                "(latitude, longitude, acq_date, acq_time, satellite, confidence, source) "
                "VALUES (32.0, 34.7, '2026-11-30', '1200', 'N20', 'nominal', 'VIIRS')"
            )
        conn.close()

    def test_measurements_unique_constraint(self, tmp_path: Path) -> None:
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)
        create_tables(conn)

        conn.execute("INSERT INTO stations (station_id, name) VALUES ('s1', 'Station 1')")
        conn.execute(
            "INSERT INTO measurements (timestamp, station_id, pollutant, value) "
            "VALUES ('2026-01-01T00:00:00', 's1', 'no2', 0.1)"
        )
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO measurements (timestamp, station_id, pollutant, value) "
                "VALUES ('2026-01-01T00:00:00', 's1', 'no2', 0.2)"
            )
        conn.close()

    def test_indexes_created(self, tmp_path: Path) -> None:
        db_path = tmp_path / "test.db"
        conn = sqlite3.connect(db_path)
        create_tables(conn)

        indexes = conn.execute("SELECT name FROM sqlite_master WHERE type='index'").fetchall()
        index_names = [i[0] for i in indexes]

        assert "idx_meas_lookup" in index_names
        assert "idx_fire_lookup" in index_names
        conn.close()


class TestGetConnection:
    def test_returns_connection(self, tmp_path: Path) -> None:
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)
        assert isinstance(conn, sqlite3.Connection)
        conn.close()

    def test_row_factory_set(self, tmp_path: Path) -> None:
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)
        assert conn.row_factory == sqlite3.Row
        conn.close()

    def test_wal_mode(self, tmp_path: Path) -> None:
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)
        mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert mode == "wal"
        conn.close()

    def test_foreign_keys_on(self, tmp_path: Path) -> None:
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)
        fk = conn.execute("PRAGMA foreign_keys").fetchone()[0]
        assert fk == 1
        conn.close()

    def test_cross_thread_access_allowed(self, tmp_path: Path) -> None:
        """get_connection must allow cross-thread access for FastAPI compatibility."""
        db_path = tmp_path / "test.db"
        conn = get_connection(db_path)
        create_tables(conn)
        error: Exception | None = None

        def use_on_another_thread() -> None:
            nonlocal error
            try:
                conn.execute("SELECT count(*) FROM stations").fetchone()
            except Exception as exc:
                error = exc

        t = threading.Thread(target=use_on_another_thread)
        t.start()
        t.join()
        conn.close()
        assert error is None, f"Cross-thread access raised: {error}"


class TestClassifySeverity:
    def test_low(self) -> None:
        assert classify_severity(1.2) == "low"

    def test_medium(self) -> None:
        assert classify_severity(1.7) == "medium"

    def test_high(self) -> None:
        assert classify_severity(2.5) == "high"

    def test_boundary_low_medium(self) -> None:
        assert classify_severity(1.5) == "medium"

    def test_boundary_medium_high(self) -> None:
        assert classify_severity(2.0) == "high"

    def test_ratio_1(self) -> None:
        assert classify_severity(1.0) == "low"
