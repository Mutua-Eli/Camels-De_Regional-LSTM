"""Compare the predictions for the ten ungauged catchments with observed discharge.

Reads results/ungauged_streamflow.csv.gz; writes results/ungauged_scores.csv and, in
docs/figures, ungauged_scores_by_regime.png and ungauged_observed_vs_predicted.png. With
--predictions, the predicted series is first replaced by the workbook that notebook 02
exports.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from camels_lstm.metrics import kge, nse, pbias

ROOT = Path(__file__).resolve().parents[1]
START = "2007-01-01"  # same period as the 492-catchment test
YEAR = "2013"
REGIMES = {  # two catchments held out per hydrological regime
    "Alpine snow/melt": ("DE213450", "DE210720"),
    "Pluvial/mixed alpine": ("DE213560", "DE110570"),
    "Pluvial lowland": ("DEA11090", "DE214090"),
    "Groundwater": ("DE411220", "DE810570"),
    "Flashy upland": ("DEA10160", "DEA10630"),
}
REGIME_OF = {gauge: regime for regime, gauges in REGIMES.items() for gauge in gauges}
MODELS = {  # score column: (label, colour)
    "NSE": ("this model", "#257de0"),
    "NSE_benchmark_lstm": ("LSTM benchmark", "#f47230"),
    "NSE_benchmark_hbv": ("HBV benchmark", "#00b894"),
}


def replace_predictions(series: pd.DataFrame, workbook: Path) -> pd.DataFrame:
    """Swap in new predictions, matched by catchment and date."""
    new = pd.read_excel(workbook, engine="calamine").melt("Date", None, "gauge_id", "predicted")
    merged = series.drop(columns="predicted").merge(
        new, on=["gauge_id", "Date"], how="left", validate="one_to_one"
    )
    if merged["predicted"].isna().any():
        raise ValueError(f"{workbook} does not cover every catchment and day")
    return merged[series.columns].round({"predicted": 4})


def score(series: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for gauge, d in series.groupby("gauge_id", sort=False):
        d = d[d["Date"] >= START].dropna()
        rows.append(
            {
                "gauge_id": gauge,
                "regime": REGIME_OF[gauge],
                "days": len(d),
                "NSE": nse(d["observed"], d["predicted"]),
                "KGE": kge(d["observed"], d["predicted"]),
                "PBIAS": pbias(d["observed"], d["predicted"]),
                "NSE_benchmark_lstm": nse(d["observed"], d["benchmark_lstm"]),
                "NSE_benchmark_hbv": nse(d["observed"], d["benchmark_hbv"]),
            }
        )
    return pd.DataFrame(rows)


def regime_means(scores: pd.DataFrame) -> pd.DataFrame:
    return scores.drop(columns=["gauge_id", "days"]).groupby("regime").mean().loc[list(REGIMES)]


def plot_regimes(means: pd.DataFrame, path: Path) -> None:
    figure, (left, right) = plt.subplots(
        1, 2, figsize=(11, 4.2), sharey=True, width_ratios=[3, 2], layout="constrained"
    )
    x = range(len(means))
    for i, (column, (label, colour)) in enumerate(MODELS.items()):
        bars = left.bar([v + (i - 1) * 0.27 for v in x], means[column], 0.24, color=colour, label=label)
        left.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    bars = right.bar(x, means["KGE"], 0.5, color=MODELS["NSE"][1])
    right.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    left.set_title("Mean NSE", fontsize=10, loc="left")
    right.set_title("Mean KGE, this model", fontsize=10, loc="left")
    left.set_ylim(0, 1)
    for ax in (left, right):
        ax.set_xticks(
            x, [name.replace(" ", "\n").replace("/mixed", "/\nmixed") for name in means.index], fontsize=9
        )
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    handles, labels = left.get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def plot(series: pd.DataFrame, scores: pd.DataFrame, path: Path) -> None:
    figure, axes = plt.subplots(5, 2, figsize=(11, 11), sharex=True, layout="constrained")
    for ax, row in zip(axes.flat, scores.itertuples(), strict=True):
        d = series[(series["gauge_id"] == row.gauge_id) & (series["Date"].dt.year == int(YEAR))]
        ax.plot(d["Date"], d["observed"], color="#52514e", lw=1.6, label="observed")
        ax.plot(d["Date"], d["predicted"], color="#257de0", lw=1.6, label="predicted")
        ax.set_title(f"{row.gauge_id}, {row.regime}   NSE {row.NSE:.2f} (2007–2020)", fontsize=10, loc="left")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    figure.supylabel(f"Streamflow in {YEAR} (mm/day)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(predictions: Path | None = None) -> None:
    path = ROOT / "results" / "ungauged_streamflow.csv.gz"
    series = pd.read_csv(path, parse_dates=["Date"])
    if predictions is not None:
        series = replace_predictions(series, predictions)
        series.to_csv(path, index=False, date_format="%Y-%m-%d")
    scores = score(series)
    scores.round(3).to_csv(ROOT / "results" / "ungauged_scores.csv", index=False)
    print(scores.round(2).to_string(index=False))
    print("\nmedian\n" + scores.drop(columns=["gauge_id", "regime", "days"]).median().round(2).to_string())
    means = regime_means(scores)
    print("\nmean by regime\n" + means.round(2).to_string())
    plot_regimes(means, ROOT / "docs" / "figures" / "ungauged_scores_by_regime.png")
    plot(series, scores, ROOT / "docs" / "figures" / "ungauged_observed_vs_predicted.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path)
    main(parser.parse_args().predictions)
