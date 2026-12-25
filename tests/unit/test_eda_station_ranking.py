"""Tests for station ranking: N/A display, heatmap alignment, coverage."""

from unittest.mock import patch

import pandas as pd
import pytest

from scripts.eda_station_ranking import _rolling_stats, plot_exceedance_heatmap, print_ranking

STATIONS = pd.DataFrame(
    [
        {"station_id": "alpha", "name": "Alpha"},
        {"station_id": "beta", "name": "Beta"},
    ]
)


def _sparse_station(station_id: str = "alpha") -> pd.DataFrame:
    """3 NO₂ readings 25h apart — each 24h window has only 1 reading."""
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-11-01T00:00+00:00",
                    "2026-11-02T01:00+00:00",
                    "2026-11-03T02:00+00:00",
                ]
            ),
            "station_id": station_id,
            "pollutant": "no2",
            "value": 0.050,
            "unit": "ppm",
        }
    )


def _dense_station(station_id: str = "beta") -> pd.DataFrame:
    """3 NO₂ readings 8h apart within 24h — qualifies for rolling window."""
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                [
                    "2026-11-01T00:00+00:00",
                    "2026-11-01T08:00+00:00",
                    "2026-11-01T16:00+00:00",
                ]
            ),
            "station_id": station_id,
            "pollutant": "no2",
            "value": 0.050,
            "unit": "ppm",
        }
    )


class TestRollingStats:
    def test_sparse_returns_zero_windows(self) -> None:
        group = _sparse_station()
        n_windows, exceed, coverage = _rolling_stats(group, window=24, threshold=0.013)
        assert n_windows == 0

    def test_dense_returns_eligible_windows(self) -> None:
        group = _dense_station()
        n_windows, exceed, coverage = _rolling_stats(group, window=24, threshold=0.013)
        assert n_windows > 0
        assert exceed > 0


class TestPrintRanking:
    def test_mixed_stations_na_and_measured(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Sparse station prints N/A, dense station prints a measured percentage."""
        measurements = pd.concat(
            [_sparse_station("alpha"), _dense_station("beta")], ignore_index=True
        )
        print_ranking(measurements, STATIONS)
        output = capsys.readouterr().out
        lines = output.splitlines()

        alpha_line = next(line for line in lines if "Alpha" in line)
        beta_line = next(line for line in lines if "Beta" in line)

        assert "N/A" in alpha_line, "Sparse station should show N/A"
        assert "nan" not in alpha_line.lower(), "Sparse station must not show nan"
        assert "%" in beta_line, "Dense station should show a percentage"


class TestPlotExceedanceHeatmap:
    def test_mixed_stations_na_cell_and_coverage(self, tmp_path: object) -> None:
        """Heatmap retains sparse station (N/A) and shows correct coverage for dense."""
        import matplotlib
        import matplotlib.axes

        matplotlib.use("Agg")

        measurements = pd.concat(
            [_sparse_station("alpha"), _dense_station("beta")], ignore_index=True
        )

        text_calls: list[tuple[object, ...]] = []
        orig_text = matplotlib.axes.Axes.text

        def capture_text(self: object, *args: object, **kwargs: object) -> object:
            text_calls.append(args)
            return orig_text(self, *args, **kwargs)  # type: ignore[arg-type]

        import scripts.eda_station_ranking as mod

        orig_dir = mod.FIGURES_DIR
        mod.FIGURES_DIR = tmp_path  # type: ignore[assignment]
        try:
            with patch.object(matplotlib.axes.Axes, "text", capture_text):
                plot_exceedance_heatmap(measurements, STATIONS)
        finally:
            mod.FIGURES_DIR = orig_dir

        drawn_texts = [str(a[2]) for a in text_calls if len(a) >= 3]
        assert "N/A" in drawn_texts, "Sparse station should draw N/A on heatmap"
        pct_texts = [t for t in drawn_texts if t.endswith("%")]
        assert len(pct_texts) > 0, "Dense station should draw a percentage"
        cov_texts = [t for t in drawn_texts if t.startswith("cov ")]
        assert len(cov_texts) > 0, "Dense station should draw a coverage annotation"
