"""Tests for preprocessing: anomaly labeling, time features, rolling stats."""

import pandas as pd

from scripts.preprocess_features import (
    add_anomaly_labels,
    add_rolling_features,
    add_time_features,
)


def _make_hourly_df(
    station_id: str = "6524",
    pollutant: str = "no2",
    hours: int = 48,
    base_value: float = 0.010,
) -> pd.DataFrame:
    """Create a simple hourly measurement DataFrame for testing."""
    timestamps = pd.date_range("2026-11-01", periods=hours, freq="h", tz="utc")
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "station_id": station_id,
            "pollutant": pollutant,
            "value": base_value,
            "unit": "ppm",
            "is_gap": False,
        }
    )


class TestAddTimeFeatures:
    def test_adds_hour_column(self) -> None:
        df = _make_hourly_df()
        result = add_time_features(df)
        assert "hour" in result.columns
        assert result["hour"].iloc[0] == 0

    def test_adds_weekend_flag(self) -> None:
        df = _make_hourly_df()
        result = add_time_features(df)
        assert "is_weekend" in result.columns
        assert result["is_weekend"].isin([0, 1]).all()

    def test_adds_season_dummies(self) -> None:
        df = _make_hourly_df()
        result = add_time_features(df)
        season_cols = [c for c in result.columns if c.startswith("season_")]
        assert len(season_cols) > 0

    def test_adds_holiday_flag(self) -> None:
        df = _make_hourly_df()
        result = add_time_features(df)
        assert "is_holiday" in result.columns

    def test_preserves_all_rows(self) -> None:
        df = _make_hourly_df(hours=24)
        result = add_time_features(df)
        assert len(result) == 24


class TestAddRollingFeatures:
    def test_adds_rolling_mean_columns(self) -> None:
        df = _make_hourly_df(hours=48)
        result = add_rolling_features(df)
        assert "rolling_mean_3h" in result.columns
        assert "rolling_mean_24h" in result.columns

    def test_adds_rolling_std_columns(self) -> None:
        df = _make_hourly_df(hours=48)
        result = add_rolling_features(df)
        assert "rolling_std_3h" in result.columns

    def test_adds_rate_of_change(self) -> None:
        df = _make_hourly_df(hours=48)
        result = add_rolling_features(df)
        assert "rate_of_change" in result.columns

    def test_gaps_null_rolling(self) -> None:
        df = _make_hourly_df(hours=48)
        df.loc[10, "is_gap"] = True
        result = add_rolling_features(df)
        assert pd.isna(result.loc[result.index[10], "rolling_mean_3h"])

    def test_preserves_all_rows(self) -> None:
        df = _make_hourly_df(hours=48)
        result = add_rolling_features(df)
        assert len(result) == 48


class TestAddAnomalyLabels:
    def test_labels_israel_exceedance(self) -> None:
        df = _make_hourly_df(pollutant="no2", base_value=0.010, hours=24)
        # Spike above Israeli threshold (0.106 ppm)
        df.loc[df.index[12], "value"] = 0.200
        result = add_anomaly_labels(df)
        assert result.loc[result.index[12], "label_israel"] == 1
        assert result.loc[result.index[0], "label_israel"] == 0

    def test_labels_who_rolling_avg_exceedance(self) -> None:
        """WHO labels use rolling averages, not individual readings."""
        # NO₂ WHO: 0.013 ppm over 24h window
        df = _make_hourly_df(pollutant="no2", base_value=0.020, hours=48)
        result = add_anomaly_labels(df)
        # Sustained 0.020 > 0.013 → rolling avg exceeds WHO → labels = 1
        # At least some rows near the end should be labeled
        assert result["label_who"].sum() > 0

    def test_who_spike_not_labeled_if_avg_below(self) -> None:
        """A short spike should NOT trigger WHO label if the rolling avg stays below."""
        # O₃ WHO: 0.051 ppm over 8h window
        df = _make_hourly_df(pollutant="o3", base_value=0.005, hours=48)
        # One hour spike
        df.loc[df.index[24], "value"] = 0.100
        result = add_anomaly_labels(df)
        # The 8h rolling average around the spike: (7*0.005 + 0.100) / 8 ≈ 0.017
        # This is below 0.051, so no WHO label
        assert result["label_who"].sum() == 0

    def test_labels_zscore_extreme(self) -> None:
        df = _make_hourly_df(base_value=0.010, hours=100)
        df.loc[df.index[50], "value"] = 1.0  # extreme spike
        result = add_anomaly_labels(df)
        assert result.loc[result.index[50], "label_zscore"] == 1

    def test_no_data_loss(self) -> None:
        """add_anomaly_labels must not lose rows — the original bug."""
        # Two stations, two pollutants
        df1 = _make_hourly_df(station_id="s1", pollutant="no2", hours=24)
        df2 = _make_hourly_df(station_id="s1", pollutant="o3", hours=24)
        df3 = _make_hourly_df(station_id="s2", pollutant="no2", hours=24)
        df = pd.concat([df1, df2, df3], ignore_index=True)
        original_len = len(df)
        result = add_anomaly_labels(df)
        assert len(result) == original_len, (
            f"add_anomaly_labels lost {original_len - len(result)} rows"
        )

    def test_multi_station_labels_independent(self) -> None:
        """Labels on one station must not affect another."""
        df_clean = _make_hourly_df(station_id="s1", pollutant="no2", base_value=0.001, hours=48)
        df_dirty = _make_hourly_df(station_id="s2", pollutant="no2", base_value=0.200, hours=48)
        df = pd.concat([df_clean, df_dirty], ignore_index=True)
        result = add_anomaly_labels(df)
        s1_labels = result[result["station_id"] == "s1"]["label_israel"]
        assert s1_labels.sum() == 0, "Clean station should have no Israeli exceedances"

    def test_sparse_readings_no_false_who_label(self) -> None:
        """3 readings 25h apart must not trigger WHO label — each 24h window has 1 reading."""
        timestamps = pd.to_datetime(
            [
                "2026-11-01T00:00:00+00:00",
                "2026-11-02T01:00:00+00:00",
                "2026-11-03T02:00:00+00:00",
            ]
        )
        df = pd.DataFrame(
            {
                "timestamp": timestamps,
                "station_id": "6524",
                "pollutant": "no2",
                "value": 0.050,
                "unit": "ppm",
                "is_gap": False,
            }
        )
        result = add_anomaly_labels(df)
        assert result["label_who"].sum() == 0, "Sparse readings should not produce WHO labels"

    def test_dense_readings_trigger_who_label(self) -> None:
        """3 readings within 24h above threshold must trigger WHO label."""
        timestamps = pd.to_datetime(
            [
                "2026-11-01T00:00:00+00:00",
                "2026-11-01T08:00:00+00:00",
                "2026-11-01T16:00:00+00:00",
            ]
        )
        df = pd.DataFrame(
            {
                "timestamp": timestamps,
                "station_id": "6524",
                "pollutant": "no2",
                "value": 0.050,
                "unit": "ppm",
                "is_gap": False,
            }
        )
        result = add_anomaly_labels(df)
        assert result["label_who"].sum() > 0, (
            "Dense readings above threshold should produce WHO labels"
        )
