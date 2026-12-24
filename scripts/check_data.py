"""Data checks made before training: completeness, extreme rainfall and lagged correlations.

Reads the workbook described in data/README.md; writes results/lag_correlations.csv and
docs/figures/lag_correlations.png. Takes about two minutes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from prepare_data import read_series

from camels_lstm.config import PERIODS

ROOT = Path(__file__).resolve().parents[1]
MIN_COMPLETE = 0.8  # share of days with observed discharge, 1951-2020
MAX_LAG = {"P": 9, "T": 29}  # days
NAMES = {"P": "precipitation", "T": "temperature"}


def completeness(series: dict[str, pd.DataFrame]) -> pd.Series:
    """Share of days with observed discharge in each catchment."""
    return series["Q"].notna().mean()


def largest_rainfall(series: dict[str, pd.DataFrame], n: int = 5) -> pd.DataFrame:
    """The wettest catchment-days, with the discharge of the same day."""
    top = pd.concat(
        [column.nlargest(n).rename("P").to_frame().assign(gauge=name) for name, column in series["P"].items()]
    ).nlargest(n, "P")
    top["Q"] = [series["Q"].at[date, gauge] for date, gauge in zip(top.index, top["gauge"], strict=True)]
    top["gauge"] = top["gauge"].str.split("_").str[-1]
    return top[["gauge", "P", "Q"]]


def lag_correlations(series: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Mean over catchments of the correlation of discharge with earlier forcing.

    Training period only, so that the choice of inputs uses no validation or test data.
    """
    first, last = PERIODS["Training"]
    discharge = series["Q"].loc[first:last]
    rows = [
        (variable, lag, discharge.corrwith(series[variable].shift(lag).loc[first:last]).mean())
        for variable, max_lag in MAX_LAG.items()
        for lag in range(1, max_lag + 1)
    ]
    return pd.DataFrame(rows, columns=["variable", "lag_days", "mean_correlation"])


def plot(correlations: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True, layout="constrained")
    for ax, (variable, d) in zip(axes, correlations.groupby("variable"), strict=True):
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.plot(d["lag_days"], d["mean_correlation"], color="#2a78d6", lw=2, marker="o", ms=5)
        ax.set_title(f"Discharge and earlier {NAMES[variable]}", fontsize=10, loc="left")
        ax.set_xlabel("Lag (days)")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Mean correlation")
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(workbook: Path) -> None:
    series = read_series(workbook)
    complete = completeness(series)
    print(
        f"{len(complete)} catchments, {(complete >= MIN_COMPLETE).sum()} at least {MIN_COMPLETE:.0%} complete"
    )
    print(f"completeness: lowest {complete.min():.1%}, median {complete.median():.1%}")
    print("\nlargest daily rainfall (mm/day)\n" + largest_rainfall(series).to_string())
    correlations = lag_correlations(series)
    correlations.round(3).to_csv(ROOT / "results" / "lag_correlations.csv", index=False)
    print("\nmean correlation\n" + correlations.round(3).to_string(index=False))
    plot(correlations, ROOT / "docs" / "figures" / "lag_correlations.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    main(parser.parse_args().workbook)
