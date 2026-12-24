"""Compare the predictions for the ten ungauged catchments with observed discharge.

Reads results/ungauged_streamflow.csv.gz; writes results/ungauged_scores.csv and
docs/figures/ungauged_observed_vs_predicted.png.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from camels_lstm.metrics import kge, nse, pbias

ROOT = Path(__file__).resolve().parents[1]
START = "2007-01-01"  # same period as the 492-catchment test
YEAR = "2013"


def score(series: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gauge, d in series.groupby("gauge_id", sort=False):
        d = d[d["Date"] >= START].dropna()
        rows.append(
            {
                "gauge_id": gauge,
                "days": len(d),
                "NSE": nse(d["observed"], d["predicted"]),
                "KGE": kge(d["observed"], d["predicted"]),
                "PBIAS": pbias(d["observed"], d["predicted"]),
                "NSE_benchmark_lstm": nse(d["observed"], d["benchmark_lstm"]),
                "NSE_benchmark_hbv": nse(d["observed"], d["benchmark_hbv"]),
            }
        )
    return pd.DataFrame(rows)


def plot(series: pd.DataFrame, scores: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(5, 2, figsize=(11, 11), sharex=True, layout="constrained")
    for ax, row in zip(axes.flat, scores.itertuples(), strict=True):
        d = series[(series["gauge_id"] == row.gauge_id) & (series["Date"].dt.year == int(YEAR))]
        ax.plot(d["Date"], d["observed"], color="#52514e", lw=1.6, label="observed")
        ax.plot(d["Date"], d["predicted"], color="#2a78d6", lw=1.6, label="predicted")
        ax.set_title(f"{row.gauge_id}   NSE {row.NSE:.2f} (2007–2020)", fontsize=10, loc="left")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    figure.supylabel(f"Streamflow in {YEAR} (mm/day)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main() -> None:
    series = pd.read_csv(ROOT / "results" / "ungauged_streamflow.csv.gz", parse_dates=["Date"])
    scores = score(series)
    scores.round(3).to_csv(ROOT / "results" / "ungauged_scores.csv", index=False)
    print(scores.round(2).to_string(index=False))
    print("\nmedian\n" + scores.drop(columns=["gauge_id", "days"]).median().round(2).to_string())
    plot(series, scores, ROOT / "docs" / "figures" / "ungauged_observed_vs_predicted.png")


if __name__ == "__main__":
    main()
