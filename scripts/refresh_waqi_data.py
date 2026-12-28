"""Fetch current WAQI readings, convert AQI→ppm, store in SQLite."""

import logging
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
from dotenv import load_dotenv

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

sys.path.insert(0, str(Path(__file__).parent.parent))

load_dotenv()

from src.data.database import create_tables, get_connection  # noqa: E402

WAQI_BASE = "https://api.waqi.info"

# WAQI station ID → our OpenAQ station ID
WAQI_TO_STATION: dict[str, str] = {
    "5781": "4938",  # Haifa (Atzmaout)
    "5783": "6524",  # Tel Aviv
    "5784": "6635",  # Jerusalem
    # Feed 5782 removed: labelled "Pardes Hanna" but was mapped to station
    # 11049 (Antokolsky, Tel Aviv ~40 km away). Re-add after verifying the
    # feed's identity via the WAQI API.
}

# EPA AQI breakpoint tables: (AQI_low, AQI_high, C_low, C_high)
# NO2, O3, SO2: concentration in ppb — divide by 1000 for ppm
# CO: concentration already in ppm
AQI_BREAKPOINTS: dict[str, list[tuple[float, float, float, float]]] = {
    "no2": [
        (0, 50, 0, 53),
        (51, 100, 54, 100),
        (101, 150, 101, 360),
        (151, 200, 361, 649),
        (201, 300, 650, 1249),
        (301, 500, 1250, 2049),
    ],
    "o3": [
        (0, 50, 0, 54),
        (51, 100, 55, 70),
        (101, 150, 71, 85),
        (151, 200, 86, 105),
        (201, 300, 106, 200),
    ],
    "so2": [
        (0, 50, 0, 35),
        (51, 100, 36, 75),
        (101, 150, 76, 185),
        (151, 200, 186, 304),
        (201, 300, 305, 604),
        (301, 500, 605, 1004),
    ],
    "co": [
        (0, 50, 0.0, 4.4),
        (51, 100, 4.5, 9.4),
        (101, 150, 9.5, 12.4),
        (151, 200, 12.5, 15.4),
        (201, 300, 15.5, 30.4),
        (301, 500, 30.5, 50.4),
    ],
}

PPB_POLLUTANTS = {"no2", "o3", "so2"}


def aqi_to_ppm(pollutant: str, aqi_value: float) -> float | None:
    """Convert an AQI sub-index value to ppm using EPA breakpoints."""
    if pollutant not in AQI_BREAKPOINTS:
        return None

    for aqi_lo, aqi_hi, c_lo, c_hi in AQI_BREAKPOINTS[pollutant]:
        if aqi_lo <= aqi_value <= aqi_hi:
            conc = c_lo + (c_hi - c_lo) * (aqi_value - aqi_lo) / (aqi_hi - aqi_lo)
            if pollutant in PPB_POLLUTANTS:
                conc /= 1000.0
            return round(conc, 6)

    return None


def fetch_station(token: str, waqi_id: str) -> list[dict]:
    """Fetch current readings from one WAQI station and convert to ppm."""
    url = f"{WAQI_BASE}/feed/@{waqi_id}/"
    resp = httpx.get(url, params={"token": token}, timeout=30)
    try:
        resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        safe_url = str(exc.request.url).split("?")[0]
        raise httpx.HTTPStatusError(
            message=f"HTTP {exc.response.status_code} for {safe_url}",
            request=exc.request,
            response=exc.response,
        ) from None
    body = resp.json()
    if not isinstance(body, dict):
        print(f"  WAQI unexpected response for {waqi_id}")
        return []

    if body.get("status") != "ok":
        print(f"  WAQI error for {waqi_id}: {body.get('data')}")
        return []

    feed = body.get("data")
    if not isinstance(feed, dict):
        print(f"  WAQI missing feed data for {waqi_id}")
        return []
    iaqi = feed.get("iaqi", {})
    time_info = feed.get("time", {})
    ts_str = time_info.get("iso", "")

    try:
        ts = datetime.fromisoformat(ts_str)
    except (ValueError, TypeError):
        print(f"  Skipping station {waqi_id}: missing or invalid timestamp {ts_str!r}")
        return []

    station_id = WAQI_TO_STATION[waqi_id]
    station_name = feed.get("city", {}).get("name", waqi_id)
    rows: list[dict] = []

    for pollutant in ["no2", "o3", "so2", "co"]:
        if pollutant not in iaqi:
            continue
        pollutant_data = iaqi[pollutant]
        if not isinstance(pollutant_data, dict):
            continue
        aqi_val = pollutant_data.get("v")
        if aqi_val is None:
            continue

        try:
            aqi_float = float(aqi_val)
        except (ValueError, TypeError):
            print(f"  {station_name} | {pollutant}: skipping non-numeric AQI value {aqi_val!r}")
            continue
        if not math.isfinite(aqi_float):
            print(f"  {station_name} | {pollutant}: skipping non-finite AQI value {aqi_val!r}")
            continue
        ppm = aqi_to_ppm(pollutant, aqi_float)
        if ppm is None:
            continue

        rows.append(
            {
                "timestamp": ts,
                "station_id": station_id,
                "pollutant": pollutant,
                "value": ppm,
                "unit": "ppm",
            }
        )
        print(f"  {station_name} | {pollutant}: AQI {aqi_val} -> {ppm:.6f} ppm")

    return rows


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    token = os.getenv("WAQI_API_TOKEN")
    if not token:
        print("Error: WAQI_API_TOKEN not set in .env")
        sys.exit(1)

    print(f"Fetching WAQI data for {len(WAQI_TO_STATION)} stations...")
    all_rows: list[dict] = []

    for waqi_id in WAQI_TO_STATION:
        try:
            rows = fetch_station(token, waqi_id)
            all_rows.extend(rows)
        except Exception as e:
            print(f"  Failed station {waqi_id}: {e}")

    if not all_rows:
        print("No data fetched.")
        sys.exit(1)

    conn = get_connection()
    try:
        create_tables(conn)

        expected_ids = set(WAQI_TO_STATION.values())
        placeholders = ",".join("?" * len(expected_ids))
        found = {
            r[0]
            for r in conn.execute(
                f"SELECT station_id FROM stations WHERE station_id IN ({placeholders})",
                list(expected_ids),
            ).fetchall()
        }
        missing = expected_ids - found
        if missing:
            print(f"Error: stations {sorted(missing)} not in database.")
            print("Run migrate_to_sqlite.py first.")
            sys.exit(1)

        db_rows = []
        for row in all_rows:
            ts = row["timestamp"]
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            db_rows.append(
                (
                    ts.astimezone(timezone.utc).isoformat(),
                    row["station_id"],
                    row["pollutant"],
                    round(row["value"], 6),
                    row["unit"],
                    "waqi",
                )
            )

        before = conn.execute("SELECT COUNT(*) FROM measurements").fetchone()[0]
        conn.executemany(
            "INSERT OR IGNORE INTO measurements "
            "(timestamp, station_id, pollutant, value, unit, source) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            db_rows,
        )
        conn.commit()
        after = conn.execute("SELECT COUNT(*) FROM measurements").fetchone()[0]
        new_count = after - before

        print(f"\nInserted {new_count} new readings ({len(db_rows) - new_count} duplicates)")
        print(f"  Stations: {sorted(set(r['station_id'] for r in all_rows))}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
