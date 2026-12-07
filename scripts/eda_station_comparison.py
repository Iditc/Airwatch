"""Compare air quality patterns across Israeli monitoring stations."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.data.loader import load_raw_data, short_name

FIGURES_DIR = Path(__file__).parent.parent / "results" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def print_station_stats(measurements: pd.DataFrame, stations: pd.DataFrame) -> None:
    """Print comparison stats per station."""
    print("=" * 60)
    print("STATION COMPARISON")
    print("=" * 60)

    df = measurements.merge(stations[["station_id", "name"]], on="station_id", how="left")

    for pollutant in sorted(df["pollutant"].unique()):
        print(f"\n--- {pollutant.upper()} ---")
        subset = df[df["pollutant"] == pollutant]
        stats = (
            subset.groupby("name")["value"].agg(["mean", "median", "std", "max", "count"]).round(2)
        )
        stats = stats.sort_values("mean", ascending=False)
        for name, row in stats.iterrows():
            print(
                f"  {short_name(name):25s} | "
                f"mean={row['mean']:8.2f} | "
                f"median={row['median']:8.2f} | "
                f"std={row['std']:8.2f} | "
                f"max={row['max']:8.2f}"
            )


def plot_mean_per_station(measurements: pd.DataFrame, stations: pd.DataFrame) -> None:
    """Bar chart of mean pollutant values per station."""
    df = measurements.merge(stations[["station_id", "name"]], on="station_id", how="left")
    df["name"] = df["name"].apply(short_name)

    pollutants = sorted(df["pollutant"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, pollutant in zip(axes.flat, pollutants, strict=False):
        subset = df[df["pollutant"] == pollutant]
        means = subset.groupby("name")["value"].mean().sort_values(ascending=True)
        colors = plt.cm.Blues(np.linspace(0.3, 0.9, len(means)))
        ax.barh(means.index, means.values, color=colors)
        ax.set_title(f"{pollutant.upper()} — Mean Value", fontweight="bold")
        unit = subset["unit"].iloc[0]
        ax.set_xlabel(f"Mean ({unit})")

    plt.suptitle(
        "Average Pollutant Levels per Station",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "station_mean_comparison.png", dpi=150)
    plt.close()
    print("Saved: station_mean_comparison.png")


def plot_boxplots_per_station(measurements: pd.DataFrame, stations: pd.DataFrame) -> None:
    """Box plots comparing stations for each pollutant."""
    df = measurements.merge(stations[["station_id", "name"]], on="station_id", how="left")
    df["name"] = df["name"].apply(short_name)

    pollutants = sorted(df["pollutant"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, pollutant in zip(axes.flat, pollutants, strict=False):
        subset = df[df["pollutant"] == pollutant]
        order = subset.groupby("name")["value"].median().sort_values().index
        sns.boxplot(
            data=subset,
            x="name",
            y="value",
            ax=ax,
            order=order,
            fliersize=2,
        )
        ax.set_title(f"{pollutant.upper()}", fontweight="bold")
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=45)

    plt.suptitle(
        "Pollutant Distributions per Station",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "station_boxplots.png", dpi=150)
    plt.close()
    print("Saved: station_boxplots.png")


def count_outliers(series: pd.Series) -> int:
    """Count IQR-based outliers."""
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1
    upper = q3 + 1.5 * iqr
    return int((series > upper).sum())


def plot_outlier_counts(measurements: pd.DataFrame, stations: pd.DataFrame) -> None:
    """Bar chart of outlier counts per station per pollutant."""
    df = measurements.merge(stations[["station_id", "name"]], on="station_id", how="left")
    df["name"] = df["name"].apply(short_name)

    rows = []
    for (name, pollutant), group in df.groupby(["name", "pollutant"]):
        n_outliers = count_outliers(group["value"])
        pct = 100 * n_outliers / len(group) if len(group) > 0 else 0
        rows.append(
            {
                "name": name,
                "pollutant": pollutant,
                "outliers": n_outliers,
                "pct": round(pct, 1),
            }
        )

    outlier_df = pd.DataFrame(rows)

    print("\n" + "=" * 60)
    print("OUTLIER ANALYSIS (IQR method, upper only)")
    print("=" * 60)
    for pollutant in sorted(outlier_df["pollutant"].unique()):
        print(f"\n--- {pollutant.upper()} ---")
        sub = outlier_df[outlier_df["pollutant"] == pollutant]
        sub = sub.sort_values("pct", ascending=False)
        for _, row in sub.iterrows():
            print(
                f"  {row['name']:25s} | " f"{row['outliers']:5d} outliers | " f"{row['pct']:5.1f}%"
            )

    pivot = outlier_df.pivot_table(index="name", columns="pollutant", values="pct", fill_value=0)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(
        pivot,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        ax=ax,
        linewidths=0.5,
        cbar_kws={"label": "% Outliers"},
    )
    ax.set_title(
        "Outlier Percentage per Station & Pollutant (IQR method)",
        fontsize=14,
        fontweight="bold",
    )
    ax.set_ylabel("")
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "station_outlier_heatmap.png", dpi=150)
    plt.close()
    print("\nSaved: station_outlier_heatmap.png")


def plot_hourly_per_station(measurements: pd.DataFrame, stations: pd.DataFrame) -> None:
    """Hourly pattern comparison across stations for each pollutant."""
    df = measurements.merge(stations[["station_id", "name"]], on="station_id", how="left")
    df["name"] = df["name"].apply(short_name)
    df["hour"] = df["timestamp"].dt.hour

    pollutants = sorted(df["pollutant"].unique())
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    for ax, pollutant in zip(axes.flat, pollutants, strict=False):
        subset = df[df["pollutant"] == pollutant]
        hourly = subset.groupby(["hour", "name"])["value"].mean().reset_index()
        for name in sorted(hourly["name"].unique()):
            data = hourly[hourly["name"] == name]
            ax.plot(
                data["hour"],
                data["value"],
                marker="o",
                markersize=3,
                label=name,
            )
        ax.set_title(f"{pollutant.upper()}", fontweight="bold")
        ax.set_xlabel("Hour")
        ax.set_ylabel("Mean Value")
        ax.set_xticks(range(0, 24, 3))
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    plt.suptitle(
        "Hourly Patterns per Station",
        fontsize=14,
        fontweight="bold",
    )
    plt.tight_layout()
    fig.savefig(FIGURES_DIR / "station_hourly_comparison.png", dpi=150)
    plt.close()
    print("Saved: station_hourly_comparison.png")


def main() -> None:
    stations, measurements = load_raw_data()
    print_station_stats(measurements, stations)

    print("\n" + "=" * 60)
    print("GENERATING PLOTS")
    print("=" * 60)
    plot_mean_per_station(measurements, stations)
    plot_boxplots_per_station(measurements, stations)
    plot_outlier_counts(measurements, stations)
    plot_hourly_per_station(measurements, stations)
    print(f"\nAll figures saved to {FIGURES_DIR}")


if __name__ == "__main__":
    main()
