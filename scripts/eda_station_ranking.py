"""Rank stations by pollution levels against regulatory thresholds."""

from pathlib import Path
from typing import cast

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.data.loader import WHO_THRESHOLDS, load_raw_data, min_periods_for, short_name

FIGURES_DIR = Path(__file__).parent.parent / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Regulatory thresholds in ppm (all data from OpenAQ is in ppm)
# Israeli Environmental Air Quality Standards + WHO 2021 guidelines
# Conversions: NO2 1 ppm=1880 µg/m³, O3 1 ppm=1960 µg/m³, SO2 1 ppm=2620 µg/m³
THRESHOLDS = {
    "co": {
        "unit": "ppm",
        "label_primary": "Israel 1h (26 ppm)",
        "label_secondary": "Israel 8h (9 ppm)",
        "primary": 26,
        "secondary": 9,
    },
    "no2": {
        "unit": "ppm",
        "label_primary": "Israel 1h (0.106 ppm)",
        "label_secondary": "WHO 24h avg (0.013 ppm)",
        "primary": 0.106,
        "secondary": 0.013,
    },
    "o3": {
        "unit": "ppm",
        "label_primary": "Israel 1h (0.082 ppm)",
        "label_secondary": "WHO 8h (0.051 ppm)",
        "primary": 0.082,
        "secondary": 0.051,
    },
    "so2": {
        "unit": "ppm",
        "label_primary": "Israel 1h (0.134 ppm)",
        "label_secondary": "WHO 24h (0.015 ppm)",
        "primary": 0.134,
        "secondary": 0.015,
    },
}

SECONDARY_WINDOW_HOURS: dict[str, int] = {
    "co": 8,
    "no2": WHO_THRESHOLDS["no2"]["window_hours"],
    "o3": WHO_THRESHOLDS["o3"]["window_hours"],
    "so2": WHO_THRESHOLDS["so2"]["window_hours"],
}


def _rolling_stats(group: pd.DataFrame, window: int, threshold: float) -> tuple[int, int, float]:
    """Compute rolling-window exceedances and mean data coverage.

    Returns (n_windows, exceed_count, mean_coverage) where mean_coverage
    is the average fraction of expected hourly readings present per window.
    Windows below the minimum coverage threshold are excluded.
    """
    sorted_g = group.sort_values("timestamp").set_index("timestamp")
    window_td = f"{window}h"
    min_p = min_periods_for(window)
    rolling_avg = sorted_g["value"].rolling(window_td, min_periods=min_p).mean()
    rolling_count = sorted_g["value"].rolling(window_td, min_periods=min_p).count()
    n_windows = int(rolling_avg.notna().sum())
    exceed = int((rolling_avg > threshold).sum())
    coverage = float(rolling_count.mean() / window) if n_windows > 0 else 0.0
    return n_windows, exceed, min(coverage, 1.0)


def print_ranking(measurements: pd.DataFrame, stations: pd.DataFrame) -> None:
    """Print station ranking per pollutant with threshold exceedances."""
    df = measurements.merge(stations[["station_id", "name"]], on="station_id", how="left")
    df["short"] = df["name"].apply(short_name)

    for pollutant in sorted(df["pollutant"].unique()):
        thresh = THRESHOLDS[pollutant]
        subset = df[df["pollutant"] == pollutant]

        print("=" * 70)
        print(f"  {pollutant.upper()} ({thresh['unit']})")
        print(f"  Thresholds: {thresh['label_primary']} | {thresh['label_secondary']}")
        print("=" * 70)

        window = SECONDARY_WINDOW_HOURS[pollutant]
        stats = []
        for name, group in subset.groupby("short"):
            n = len(group)
            exceed_primary = (group["value"] > thresh["primary"]).sum()

            n_windows, exceed_secondary, coverage = _rolling_stats(
                group, window, cast("float", thresh["secondary"])
            )

            stats.append(
                {
                    "station": name,
                    "mean": group["value"].mean(),
                    "p95": group["value"].quantile(0.95),
                    "max": group["value"].max(),
                    "exceed_primary": exceed_primary,
                    "pct_primary": 100 * exceed_primary / n,
                    "exceed_secondary": exceed_secondary,
                    "pct_secondary": 100 * exceed_secondary / n_windows if n_windows > 0 else None,
                    "coverage": coverage,
                    "count": n,
                }
            )

        stats_df = pd.DataFrame(stats).sort_values("mean", ascending=False)
        for _, row in stats_df.iterrows():
            pct_sec = f"{row['pct_secondary']:5.1f}%" if pd.notna(row["pct_secondary"]) else "  N/A"
            print(
                f"  {row['station']:25s} | "
                f"mean={row['mean']:8.4f} | "
                f"p95={row['p95']:8.4f} | "
                f"max={row['max']:8.4f} | "
                f">{thresh['primary']:g}: {row['pct_primary']:5.1f}% | "
                f">{thresh['secondary']:g}: {pct_sec} | "
                f"cov={row['coverage']:4.0%}"
            )

        winner = stats_df.iloc[0]
        print(f"\n  Most polluted: {winner['station']}")
        print()


def plot_ranking_with_thresholds(measurements: pd.DataFrame, stations: pd.DataFrame) -> None:
    """Bar chart of mean + p95 per station with threshold lines."""
    df = measurements.merge(stations[["station_id", "name"]], on="station_id", how="left")
    df["short"] = df["name"].apply(short_name)

    pollutants = sorted(df["pollutant"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, pollutant in zip(axes.flat, pollutants, strict=False):
        thresh = THRESHOLDS[pollutant]
        subset = df[df["pollutant"] == pollutant]

        stats = subset.groupby("short")["value"].agg(["mean", lambda x: x.quantile(0.95)])
        stats.columns = ["mean", "p95"]
        stats = stats.sort_values("mean", ascending=True)

        y = range(len(stats))
        ax.barh(y, stats["mean"], height=0.4, label="Mean", color="#3B82F6")
        ax.barh(
            [i + 0.4 for i in y],
            stats["p95"],
            height=0.4,
            label="P95",
            color="#F59E0B",
            alpha=0.8,
        )
        ax.set_yticks([i + 0.2 for i in y])
        ax.set_yticklabels(stats.index, fontsize=9)

        ax.axvline(
            x=thresh["primary"],
            color="red",
            linestyle="--",
            linewidth=1.5,
            label=thresh["label_primary"],
        )
        ax.axvline(
            x=thresh["secondary"],
            color="orange",
            linestyle=":",
            linewidth=1.5,
            label=thresh["label_secondary"],
        )

        ax.set_title(
            f"{pollutant.upper()} ({thresh['unit']})",
            fontweight="bold",
        )
        ax.legend(fontsize=7, loc="lower right")
        ax.grid(axis="x", alpha=0.3)

    plt.suptitle(
        "Station Ranking vs Regulatory Thresholds",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "station_ranking_thresholds.png", dpi=150)
    plt.close()
    print("Saved: station_ranking_thresholds.png")


def plot_exceedance_heatmap(measurements: pd.DataFrame, stations: pd.DataFrame) -> None:
    """Heatmap of % time each station exceeds WHO thresholds."""
    df = measurements.merge(stations[["station_id", "name"]], on="station_id", how="left")
    df["short"] = df["name"].apply(short_name)

    rows = []
    for (name, pollutant), group in df.groupby(["short", "pollutant"]):
        thresh_val = cast("float", THRESHOLDS[pollutant]["secondary"])
        window = SECONDARY_WINDOW_HOURS[pollutant]
        n_windows, exceed, coverage = _rolling_stats(group, window, thresh_val)
        pct = 100 * exceed / n_windows if n_windows > 0 else float("nan")
        rows.append(
            {
                "station": name,
                "pollutant": pollutant.upper(),
                "pct_exceed": round(pct, 1) if n_windows > 0 else float("nan"),
                "coverage": round(coverage, 2),
            }
        )

    exc_df = pd.DataFrame(rows)
    pivot = exc_df.pivot_table(
        index="station",
        columns="pollutant",
        values="pct_exceed",
        aggfunc="first",
        dropna=False,
    )
    cov_pivot = (
        exc_df.pivot_table(
            index="station",
            columns="pollutant",
            values="coverage",
            fill_value=0,
            dropna=False,
        )
        .reindex_like(pivot)
        .fillna(0)
    )

    masked = np.ma.masked_invalid(pivot.values)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns_cmap = plt.cm.YlOrRd
    sns_cmap.set_bad(color="#e0e0e0")
    im = ax.imshow(masked, cmap=sns_cmap, aspect="auto", vmin=0)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, fontsize=11)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=10)

    for i in range(len(pivot.index)):
        for j in range(len(pivot.columns)):
            val = pivot.values[i, j]
            cov = cov_pivot.values[i, j]
            if np.isnan(val):
                ax.text(
                    j,
                    i,
                    "N/A",
                    ha="center",
                    va="center",
                    fontsize=11,
                    fontweight="bold",
                    color="#888",
                )
                continue
            color = "white" if val > 40 else "black"
            ax.text(
                j,
                i - 0.12,
                f"{val:.1f}%",
                ha="center",
                va="center",
                fontsize=11,
                fontweight="bold",
                color=color,
            )
            ax.text(
                j,
                i + 0.22,
                f"cov {cov:.0%}",
                ha="center",
                va="center",
                fontsize=7,
                color=color,
                alpha=0.7,
            )

    plt.colorbar(im, ax=ax, label="% Readings Above Threshold")
    ax.set_title(
        "% Readings Exceeding WHO Guidelines per Station",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "station_who_exceedance.png", dpi=150)
    plt.close()
    print("Saved: station_who_exceedance.png")


def main() -> None:
    stations, measurements = load_raw_data()
    print_ranking(measurements, stations)

    print("=" * 70)
    print("GENERATING PLOTS")
    print("=" * 70)
    plot_ranking_with_thresholds(measurements, stations)
    plot_exceedance_heatmap(measurements, stations)
    print(f"\nAll figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
