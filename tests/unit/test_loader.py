"""Tests for data loader: threshold constants and utility functions."""

from src.data.loader import (
    ISRAEL_THRESHOLDS,
    WHO_THRESHOLDS,
    short_name,
)


class TestShortName:
    def test_removes_hebrew_prefix(self) -> None:
        assert short_name("תחנה:חיפה") == "חיפה"

    def test_no_prefix(self) -> None:
        assert short_name("Haifa") == "Haifa"

    def test_empty_string(self) -> None:
        assert short_name("") == ""

    def test_prefix_only(self) -> None:
        assert short_name("תחנה:") == ""


class TestIsraelThresholds:
    def test_all_pollutants_present(self) -> None:
        expected = {"co", "no2", "o3", "so2"}
        assert set(ISRAEL_THRESHOLDS.keys()) == expected

    def test_all_values_positive(self) -> None:
        for pollutant, value in ISRAEL_THRESHOLDS.items():
            assert value > 0, f"{pollutant} threshold must be positive"

    def test_known_values(self) -> None:
        assert ISRAEL_THRESHOLDS["co"] == 26.0
        assert ISRAEL_THRESHOLDS["no2"] == 0.106
        assert ISRAEL_THRESHOLDS["o3"] == 0.082
        assert ISRAEL_THRESHOLDS["so2"] == 0.134


class TestWHOThresholds:
    def test_all_pollutants_present(self) -> None:
        expected = {"co", "no2", "o3", "so2"}
        assert set(WHO_THRESHOLDS.keys()) == expected

    def test_all_have_required_keys(self) -> None:
        for pollutant, threshold in WHO_THRESHOLDS.items():
            assert "value" in threshold, f"{pollutant} missing 'value'"
            assert "window_hours" in threshold, f"{pollutant} missing 'window_hours'"
            assert "label" in threshold, f"{pollutant} missing 'label'"

    def test_all_values_positive(self) -> None:
        for pollutant, threshold in WHO_THRESHOLDS.items():
            assert threshold["value"] > 0, f"{pollutant} WHO value must be positive"
            assert threshold["window_hours"] > 0, f"{pollutant} window must be positive"

    def test_who_stricter_than_israel(self) -> None:
        """WHO guidelines should be stricter (lower) than Israeli standards."""
        for pollutant in WHO_THRESHOLDS:
            if pollutant in ISRAEL_THRESHOLDS:
                assert (
                    WHO_THRESHOLDS[pollutant]["value"] < ISRAEL_THRESHOLDS[pollutant]
                ), f"WHO {pollutant} threshold should be stricter than Israeli"

    def test_o3_uses_8h_window(self) -> None:
        assert WHO_THRESHOLDS["o3"]["window_hours"] == 8

    def test_others_use_24h_window(self) -> None:
        for pollutant in ["co", "no2", "so2"]:
            assert WHO_THRESHOLDS[pollutant]["window_hours"] == 24
