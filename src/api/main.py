"""AirWatch REST API — air quality data and anomaly detection endpoints."""

import json
import sqlite3
from collections.abc import Generator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from src.data.database import get_connection
from src.data.firms_client import haversine_km
from src.data.ims_client import AQ_TO_IMS, IMSClient
from src.data.loader import ISRAEL_THRESHOLDS, WHO_THRESHOLDS
from src.schemas.anomaly import AnomalyEvent
from src.schemas.api import (
    AgentResult,
    AQIReading,
    ExceedanceIsrael,
    ExceedanceWHO,
    FireHotspot,
    HealthStatus,
    StationHealth,
    StationInfo,
    WeatherReading,
)

EVENTS_DIR = Path(__file__).parent.parent.parent / "data" / "events"


def get_db() -> Generator[sqlite3.Connection, None, None]:
    conn = get_connection(readonly=True)
    try:
        yield conn
    finally:
        conn.close()


DB = Depends(get_db)

app = FastAPI(
    title="AirWatch API",
    description="Real-time air quality monitoring and anomaly detection for Israel",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthStatus)
def health(conn: sqlite3.Connection = DB) -> HealthStatus:
    count = conn.execute("SELECT COUNT(DISTINCT station_id) FROM measurements").fetchone()[0]
    return HealthStatus(
        status="ok",
        version="0.1.0",
        timestamp=datetime.now(timezone.utc),
        stations_monitored=count,
    )


@app.get("/stations", response_model=list[StationInfo])
def get_stations(conn: sqlite3.Connection = DB) -> list[StationInfo]:
    rows = conn.execute(
        "SELECT station_id, short_name, city, latitude, longitude, pollutants "
        "FROM stations WHERE station_id IN (SELECT DISTINCT station_id FROM measurements)"
    ).fetchall()
    return [
        StationInfo(
            station_id=r["station_id"],
            name=r["short_name"] or r["station_id"],
            city=r["city"] or "Unknown",
            latitude=r["latitude"],
            longitude=r["longitude"],
            pollutants=r["pollutants"].split(",") if r["pollutants"] else [],
        )
        for r in rows
    ]


@app.get("/readings", response_model=list[AQIReading])
def get_readings(
    station_id: str = Query(..., description="Station ID"),
    pollutant: str | None = Query(None, description="Filter by pollutant"),
    limit: int = Query(200, ge=1, le=5000),
    conn: sqlite3.Connection = DB,
) -> list[AQIReading]:
    sql = (
        "SELECT station_id, timestamp, pollutant, value, unit "
        "FROM measurements WHERE station_id = ?"
    )
    params: list = [station_id]
    if pollutant:
        sql += " AND pollutant = ?"
        params.append(pollutant)
    sql += " ORDER BY timestamp DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    return [
        AQIReading(
            station_id=r["station_id"],
            timestamp=datetime.fromisoformat(r["timestamp"]),
            pollutant=r["pollutant"],
            value=r["value"],
            unit=r["unit"],
        )
        for r in rows
    ]


@app.get("/exceedances/israel", response_model=list[ExceedanceIsrael])
def get_exceedances_israel(
    station_id: str | None = Query(None, description="Filter by station"),
    pollutant: str | None = Query(None, description="Filter by pollutant"),
    severity: str | None = Query(None, description="Filter by severity (low/medium/high)"),
    limit: int = Query(200, ge=1, le=5000),
    conn: sqlite3.Connection = DB,
) -> list[ExceedanceIsrael]:
    sql = "SELECT * FROM exceedances_israel WHERE 1=1"
    params: list = []
    if station_id:
        sql += " AND station_id = ?"
        params.append(station_id)
    if pollutant:
        sql += " AND pollutant = ?"
        params.append(pollutant)
    if severity:
        sql += " AND severity = ?"
        params.append(severity)
    sql += " ORDER BY timestamp DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    return [
        ExceedanceIsrael(
            id=r["id"],
            measurement_id=r["measurement_id"],
            station_id=r["station_id"],
            timestamp=datetime.fromisoformat(r["timestamp"]),
            pollutant=r["pollutant"],
            value=r["value"],
            threshold=r["threshold"],
            ratio=r["ratio"],
            severity=r["severity"],
        )
        for r in rows
    ]


@app.get("/exceedances/who", response_model=list[ExceedanceWHO])
def get_exceedances_who(
    station_id: str | None = Query(None, description="Filter by station"),
    pollutant: str | None = Query(None, description="Filter by pollutant"),
    severity: str | None = Query(None, description="Filter by severity (low/medium/high)"),
    limit: int = Query(200, ge=1, le=5000),
    conn: sqlite3.Connection = DB,
) -> list[ExceedanceWHO]:
    sql = "SELECT * FROM exceedances_who WHERE 1=1"
    params: list = []
    if station_id:
        sql += " AND station_id = ?"
        params.append(station_id)
    if pollutant:
        sql += " AND pollutant = ?"
        params.append(pollutant)
    if severity:
        sql += " AND severity = ?"
        params.append(severity)
    sql += " ORDER BY window_end DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    return [
        ExceedanceWHO(
            id=r["id"],
            station_id=r["station_id"],
            window_end=datetime.fromisoformat(r["window_end"]),
            pollutant=r["pollutant"],
            window_hours=r["window_hours"],
            avg_value=r["avg_value"],
            threshold=r["threshold"],
            ratio=r["ratio"],
            severity=r["severity"],
        )
        for r in rows
    ]


@app.get("/agent-results", response_model=list[AgentResult])
def get_agent_results(
    exceedance_type: str | None = Query(None, description="Filter by type (israel/who)"),
    exceedance_id: int | None = Query(None, description="Filter by exceedance ID"),
    agent_type: str | None = Query(
        None,
        description="Filter by agent (root_cause/alert/sensor_health)",
    ),
    limit: int = Query(100, ge=1, le=1000),
    conn: sqlite3.Connection = DB,
) -> list[AgentResult]:
    sql = "SELECT * FROM agent_results WHERE 1=1"
    params: list = []
    if exceedance_type:
        sql += " AND exceedance_type = ?"
        params.append(exceedance_type)
    if exceedance_id is not None:
        sql += " AND exceedance_id = ?"
        params.append(exceedance_id)
    if agent_type:
        sql += " AND agent_type = ?"
        params.append(agent_type)
    sql += " ORDER BY created_at DESC LIMIT ?"
    params.append(limit)
    rows = conn.execute(sql, params).fetchall()
    return [
        AgentResult(
            id=r["id"],
            exceedance_type=r["exceedance_type"],
            exceedance_id=r["exceedance_id"],
            agent_type=r["agent_type"],
            created_at=datetime.fromisoformat(r["created_at"]),
            result_json=r["result_json"],
        )
        for r in rows
    ]


@app.get(
    "/stations/{station_id}/health",
    response_model=StationHealth,
)
def get_station_health(station_id: str, conn: sqlite3.Connection = DB) -> StationHealth:
    station = conn.execute(
        "SELECT station_id, short_name FROM stations WHERE station_id = ?",
        (station_id,),
    ).fetchone()
    if not station:
        return StationHealth(station_id=station_id, name=station_id)

    last = conn.execute(
        "SELECT timestamp FROM measurements WHERE station_id = ? ORDER BY timestamp DESC LIMIT 1",
        (station_id,),
    ).fetchone()

    total = conn.execute(
        "SELECT COUNT(*) FROM measurements WHERE station_id = ?",
        (station_id,),
    ).fetchone()[0]

    pollutants = conn.execute(
        "SELECT DISTINCT pollutant FROM measurements WHERE station_id = ?",
        (station_id,),
    ).fetchall()

    now = datetime.now(timezone.utc)
    week_ago = (now - timedelta(days=7)).isoformat()
    week_count = conn.execute(
        "SELECT COUNT(*) FROM measurements WHERE station_id = ? AND timestamp >= ?",
        (station_id, week_ago),
    ).fetchone()[0]

    last_ts = datetime.fromisoformat(last["timestamp"]) if last else None
    hours_since = (now - last_ts).total_seconds() / 3600 if last_ts else None
    n_pollutants = len(pollutants)
    expected_week = 7 * 24 * n_pollutants if n_pollutants else 1
    coverage = round(min(week_count / expected_week * 100, 100.0), 1)

    return StationHealth(
        station_id=station_id,
        name=station["short_name"] or station_id,
        last_reading=last_ts,
        hours_since_last=round(hours_since, 1) if hours_since else None,
        total_readings=total,
        pollutants_active=[r["pollutant"] for r in pollutants],
        coverage_pct=coverage,
    )


@app.get("/fires/nearby", response_model=list[FireHotspot])
def get_fires_nearby(
    station_id: str = Query(..., description="Station ID"),
    radius_km: float = Query(50.0, ge=1, le=200, description="Search radius in km"),
    days: int = Query(7, ge=1, le=30, description="Lookback days"),
    limit: int = Query(100, ge=1, le=1000),
    conn: sqlite3.Connection = DB,
) -> list[FireHotspot]:
    station = conn.execute(
        "SELECT latitude, longitude FROM stations WHERE station_id = ?",
        (station_id,),
    ).fetchone()
    if not station or station["latitude"] is None or station["longitude"] is None:
        return []

    cutoff_dt = datetime.now(timezone.utc) - timedelta(days=days)
    cutoff_date = cutoff_dt.strftime("%Y-%m-%d")
    cutoff_time = cutoff_dt.strftime("%H%M")
    rows = conn.execute(
        "SELECT * FROM fire_hotspots "
        "WHERE acq_date > ? OR (acq_date = ? AND acq_time >= ?) "
        "ORDER BY acq_date DESC, acq_time DESC",
        (cutoff_date, cutoff_date, cutoff_time),
    ).fetchall()

    nearby: list[tuple[float, FireHotspot]] = []
    for r in rows:
        dist = haversine_km(
            station["latitude"],
            station["longitude"],
            r["latitude"],
            r["longitude"],
        )
        if dist <= radius_km:
            nearby.append(
                (
                    dist,
                    FireHotspot(
                        id=r["id"],
                        latitude=r["latitude"],
                        longitude=r["longitude"],
                        acq_date=r["acq_date"],
                        acq_time=r["acq_time"],
                        satellite=r["satellite"],
                        confidence=r["confidence"],
                        frp=r["frp"],
                        bright_ti4=r["bright_ti4"],
                        daynight=r["daynight"],
                        source=r["source"],
                        distance_km=round(dist, 1),
                    ),
                )
            )
    nearby.sort(key=lambda x: x[0])
    return [hotspot for _, hotspot in nearby[:limit]]


@app.get("/anomalies", response_model=list[AnomalyEvent])
async def get_anomalies() -> list[AnomalyEvent]:
    events: list[AnomalyEvent] = []
    if EVENTS_DIR.exists():
        for f in sorted(EVENTS_DIR.glob("*.json"), reverse=True):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                continue
            if not isinstance(data, list):
                continue
            for item in data:
                try:
                    events.append(AnomalyEvent(**item))
                except (KeyError, ValueError, TypeError):
                    continue
    return events


@app.get("/thresholds")
async def get_thresholds() -> dict[str, Any]:
    return {"israel": ISRAEL_THRESHOLDS, "who": WHO_THRESHOLDS}


@app.get("/weather/current", response_model=WeatherReading | None)
def get_weather_current(
    station_id: str = Query(..., description="Air-quality station ID"),
) -> WeatherReading | None:
    if station_id not in AQ_TO_IMS:
        return None
    try:
        with IMSClient() as ims:
            return ims.get_current_weather(station_id)
    except (ValueError, httpx.HTTPError):
        raise HTTPException(status_code=502, detail="IMS weather service unavailable") from None


@app.get("/weather/history", response_model=list[WeatherReading])
def get_weather_history(
    station_id: str = Query(..., description="Air-quality station ID"),
    date_from: str = Query(..., description="Start date YYYY-MM-DD"),
    date_to: str = Query(..., description="End date YYYY-MM-DD"),
) -> list[WeatherReading]:
    if station_id not in AQ_TO_IMS:
        return []
    try:
        dt_from = datetime.strptime(date_from, "%Y-%m-%d")
        dt_to = datetime.strptime(date_to, "%Y-%m-%d")
    except ValueError:
        return []
    dt_to_exclusive = dt_to + timedelta(days=1)
    try:
        with IMSClient() as ims:
            return ims.get_weather_history(station_id, dt_from, dt_to_exclusive)
    except (ValueError, httpx.HTTPError):
        raise HTTPException(status_code=502, detail="IMS weather service unavailable") from None
