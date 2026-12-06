"""Fetch current WAQI readings, convert AQI→ppm, append to live measurements file."""

import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import httpx
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

DATA_DIR = Path(__file__).parent.parent / "data" / "processed"
LIVE_FILE = DATA_DIR / "measurements_live.parquet"

WAQI_BASE = "https://api.waqi.info"

# WAQI station ID → our OpenAQ station ID
WAQI_TO_STATION: dict[str, str] = {
    "5781": "4938",  # Haifa (Atzmaout)
    "5783": "6524",  # Tel Aviv
    "5784": "6635",  # Jerusalem
    "5782": "11049",  # Pardes Hanna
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

    if body.get("status") != "ok":
        print(f"  WAQI error for {waqi_id}: {body.get('data')}")
        return []

    feed = body["data"]
    iaqi = feed.get("iaqi", {})
    time_info = feed.get("time", {})
    ts_str = time_info.get("iso", "")

    try:
        ts = datetime.fromisoformat(ts_str)
    except (ValueError, TypeError):
        ts = datetime.now(timezone.utc)

    station_id = WAQI_TO_STATION[waqi_id]
    station_name = feed.get("city", {}).get("name", waqi_id)
    rows: list[dict] = []

    for pollutant in ["no2", "o3", "so2", "co"]:
        if pollutant not in iaqi:
            continue
        aqi_val = iaqi[pollutant].get("v")
        if aqi_val is None:
            continue

        ppm = aqi_to_ppm(pollutant, float(aqi_val))
        if ppm is None:
            continue

        rows.append(
            {
                "timestamp": ts,
                "station_id": station_id,
                "pollutant": pollutant,
                "value": ppm,
                "unit": "ppm",
                "is_gap": False,
            }
        )
        print(f"  {station_name} | {pollutant}: AQI {aqi_val} -> {ppm:.6f} ppm")

    # Extract daily forecast data (WAQI provides ~6 days for o3, pm10, pm25)
    forecast = feed.get("forecast", {}).get("daily", {})
    for poll_key, our_key in [("o3", "o3")]:
        if poll_key not in forecast:
            continue
        for day in forecast[poll_key]:
            avg_aqi = day.get("avg")
            day_str = day.get("day")
            if avg_aqi is None or day_str is None:
                continue
            ppm = aqi_to_ppm(our_key, float(avg_aqi))
            if ppm is None:
                continue
            day_ts = datetime.fromisoformat(f"{day_str}T12:00:00+02:00")
            rows.append(
                {
                    "timestamp": day_ts,
                    "station_id": station_id,
                    "pollutant": our_key,
                    "value": ppm,
                    "unit": "ppm",
                    "is_gap": False,
                }
            )
        print(f"  {station_name} | o3 forecast: {len(forecast[poll_key])} days")

    return rows


def main() -> None:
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
        return

    new_df = pd.DataFrame(all_rows)
    new_df["timestamp"] = pd.to_datetime(new_df["timestamp"], utc=True)

    if LIVE_FILE.exists():
        existing = pd.read_parquet(LIVE_FILE)
        combined = pd.concat([existing, new_df], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["timestamp", "station_id", "pollutant"], keep="last"
        )
    else:
        combined = new_df

    combined = combined.sort_values("timestamp").reset_index(drop=True)
    combined.to_parquet(LIVE_FILE, index=False)

    print(f"\nSaved {len(combined)} total rows to {LIVE_FILE.name}")
    print(f"  New readings: {len(new_df)}")
    print(f"  Stations: {sorted(new_df['station_id'].unique())}")


if __name__ == "__main__":
    main()
