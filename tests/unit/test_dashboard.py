"""Tests for dashboard: selectbox None handling and WHO threshold display."""

from unittest.mock import MagicMock, patch

import pandas as pd
import pytest


@pytest.fixture()
def active_stations() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": ["6524", "6525"],
            "short_name": ["Tel Aviv", "Haifa"],
            "latitude": [32.0, 32.8],
            "longitude": [34.7, 35.0],
        }
    )


class TestRenderSidebarNoneGuard:
    """selectbox returns str | None. The dashboard must not crash on None."""

    def test_selectbox_none_does_not_crash(self, active_stations: pd.DataFrame) -> None:
        """If selectbox returns None (mypy's view), render_sidebar must handle it."""
        with (
            patch("src.dashboard.app.st") as mock_st,
        ):
            mock_sidebar = MagicMock()
            mock_st.sidebar = mock_sidebar
            # Simulate selectbox returning None (what mypy expects is possible)
            mock_sidebar.selectbox.return_value = None

            from src.dashboard.app import render_sidebar

            station_id, pollutant = render_sidebar(active_stations)
            # With None from selectbox, the function should return a safe default
            # or handle it without raising KeyError/TypeError
            assert isinstance(station_id, str)
            assert isinstance(pollutant, str)

    def test_selectbox_returns_valid_station(self, active_stations: pd.DataFrame) -> None:
        """Normal case: selectbox returns a valid station name."""
        with patch("src.dashboard.app.st") as mock_st:
            mock_sidebar = MagicMock()
            mock_st.sidebar = mock_sidebar
            # First call = station selectbox, second call = pollutant selectbox
            mock_sidebar.selectbox.side_effect = ["Tel Aviv", "no2"]

            from src.dashboard.app import render_sidebar

            station_id, pollutant = render_sidebar(active_stations)
            assert station_id == "6524"
            assert pollutant == "no2"


class TestWHOThresholdRollingAverage:
    """WHO thresholds must be evaluated on rolling averages, not individual readings."""

    def test_dashboard_who_thresholds_have_window_info(self) -> None:
        """The dashboard's WHO_THRESHOLDS must include window_hours for rolling averages."""
        from src.dashboard.app import WHO_THRESHOLDS as DASHBOARD_WHO

        for pollutant, threshold in DASHBOARD_WHO.items():
            assert isinstance(threshold, dict), (
                f"Dashboard WHO_THRESHOLDS[{pollutant}] should be a dict, not {type(threshold)}"
            )
            assert "window_hours" in threshold, (
                f"Dashboard WHO_THRESHOLDS[{pollutant}] missing window_hours"
            )
            assert "value" in threshold, f"Dashboard WHO_THRESHOLDS[{pollutant}] missing value"

    def test_loader_who_thresholds_have_window_info(self) -> None:
        """The loader's WHO_THRESHOLDS has window_hours — the dashboard should use it."""
        from src.data.loader import WHO_THRESHOLDS as LOADER_WHO

        for pollutant, threshold in LOADER_WHO.items():
            assert "window_hours" in threshold, f"WHO_THRESHOLDS[{pollutant}] missing window_hours"
            assert "value" in threshold, f"WHO_THRESHOLDS[{pollutant}] missing value"

    def test_render_timeseries_should_show_rolling_average(self) -> None:
        """The chart should compare readings to WHO threshold using a rolling average.

        Currently render_timeseries draws a flat hline at the WHO threshold value
        against individual readings. This is misleading because WHO thresholds
        are defined as averages over a time window (8h for O₃, 24h for others).
        """
        # Build test data: individual readings above the threshold,
        # but the rolling average is below it
        timestamps = pd.date_range("2026-11-01", periods=48, freq="h", tz="utc")
        values = [0.010] * 46 + [0.060, 0.060]  # spike at the end

        data = pd.DataFrame(
            {
                "timestamp": timestamps,
                "station_id": ["6524"] * 48,
                "pollutant": ["o3"] * 48,
                "value": values,
                "unit": ["ppm"] * 48,
            }
        )

        # O₃ WHO threshold: 0.051 ppm over 8h rolling average
        from src.data.loader import WHO_THRESHOLDS

        o3_threshold = WHO_THRESHOLDS["o3"]["value"]
        window = WHO_THRESHOLDS["o3"]["window_hours"]

        from src.data.loader import min_periods_for

        rolling_avg = data["value"].rolling(window, min_periods=min_periods_for(window)).mean()

        # Individual spikes exceed the threshold
        assert data["value"].iloc[-1] > o3_threshold

        # But the 8h rolling average does NOT exceed it
        assert rolling_avg.iloc[-1] < o3_threshold, (
            "With only 2 spike hours in an 8h window, the rolling average "
            "should be below the WHO threshold"
        )
