"""Hydrographs of 2013, the year of the June floods in Germany.

Draws the six highest-scoring flood catchments of the test set, and six ungauged
catchments with both benchmarks, from the files in results/. With --workbook (see
data/README.md), the 2013 predictions of all test catchments are first recalculated
with the weights in models/, which takes about five minutes.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from evaluate_ungauged import MODELS, REGIME_OF

from camels_lstm.config import MODELS_DIR, WINDOW, standardize
from camels_lstm.metrics import nse

ROOT = Path(__file__).resolve().parents[1]
RESULTS, FIGURES = ROOT / "results", ROOT / "docs" / "figures"
YEAR = "2013"
FLOOD = ("2013-05-25", "2013-06-20")
RARE = 10  # the flood peak is among this many highest daily flows on record
UNGAUGED = ("DE213450", "DE110570", "DE214090", "DEA10160", "DEA10630", "DE810570")
SERIES = {"predicted": "NSE", "benchmark_lstm": "NSE_benchmark_lstm", "benchmark_hbv": "NSE_benchmark_hbv"}


def predict_year(series: dict[str, pd.DataFrame], model) -> pd.DataFrame:
    """Predicted discharge of every catchment in YEAR."""
    from camels_lstm.model import predict_discharge

    dates = series["P"].loc[YEAR].index
    first = series["P"].index.get_loc(dates[0]) - WINDOW
    period = slice(first, first + WINDOW + len(dates))
    forcing = [standardize(series[v].iloc[period], v) for v in ("P", "T")]
    return pd.DataFrame(
        {name: predict_discharge(model, np.column_stack([f[name] for f in forcing])) for name in series["P"]},
        index=dates,
    )


def flood_table(discharge: pd.DataFrame, predicted: pd.DataFrame, test_nse: pd.Series) -> pd.DataFrame:
    """Flood peak and scores of each catchment with observations in the flood period."""
    rows = []
    for gauge in predicted:
        observed = discharge[gauge].loc[YEAR]
        flood = observed.loc[slice(*FLOOD)]
        if flood.isna().any():
            continue
        rows.append(
            {
                "gauge_id": gauge,
                "NSE_2007_2020": test_nse[gauge],
                "NSE_2013": nse(observed, predicted[gauge]),
                "observed_peak": flood.max(),
                "predicted_peak": predicted[gauge].loc[slice(*FLOOD)].max(),
                "highest_of_2013": flood.max() == observed.max(),
                "rank_on_record": int((discharge[gauge] > flood.max()).sum()) + 1,
            }
        )
    return pd.DataFrame(rows).set_index("gauge_id")


def select(table: pd.DataFrame, n: int = 6) -> list[str]:
    """Best test scores among the catchments with a rare flood in 2013."""
    rare = table[table["highest_of_2013"] & (table["rank_on_record"] <= RARE)]
    return rare["NSE_2007_2020"].nlargest(n).index.tolist()


def recalculate(workbook: Path) -> None:
    from prepare_data import read_series

    from camels_lstm.model import load_trained_model

    series = read_series(workbook)
    for table in series.values():
        table.columns = table.columns.str.split("_").str[-1]
    test_nse = pd.read_csv(RESULTS / "test_scores.csv", index_col="gauge_id")["NSE"]
    predicted = predict_year(series, load_trained_model(MODELS_DIR))
    table = flood_table(series["Q"], predicted, test_nse)
    table.round(3).to_csv(RESULTS / "flood_2013_scores.csv")
    chosen = select(table)
    pd.concat(
        [
            pd.DataFrame({"gauge_id": g, "observed": series["Q"][g].loc[YEAR], "predicted": predicted[g]})
            for g in chosen
        ]
    ).round(4).to_csv(RESULTS / "flood_2013_streamflow.csv", index_label="Date")


def plot(series: pd.DataFrame, titles: dict[str, str], columns: list[str], path: Path) -> None:
    figure, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True, layout="constrained")
    for ax, (gauge, title) in zip(axes.flat, titles.items(), strict=True):
        d = series[series["gauge_id"] == gauge]
        ax.axvspan(*pd.to_datetime(FLOOD), color="#52514e", alpha=0.1, lw=0, label="flood period")
        ax.plot(d["Date"], d["observed"], color="#0b0b0b", lw=1.8, label="observed")
        for column in columns:
            label, colour = MODELS[SERIES[column]]
            ax.plot(d["Date"], d[column], color=colour, lw=1.3, label=label)
        ax.set_title(title, fontsize=10, loc="left")
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
    figure.supylabel(f"Streamflow in {YEAR} (mm/day)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside upper center", ncols=len(labels), frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)


def main(workbook: Path | None = None) -> None:
    if workbook is not None:
        recalculate(workbook)
    table = pd.read_csv(RESULTS / "flood_2013_scores.csv", index_col="gauge_id")
    flooded = table[table["highest_of_2013"]]
    share = flooded["predicted_peak"] / flooded["observed_peak"]
    print(f"{len(flooded)} of {len(table)} catchments had their highest flow of {YEAR} in the flood period")
    print(f"predicted / observed peak there: median {share.median():.2f}, above 1 in {(share > 1).sum()}")
    print(f"NSE in {YEAR}, all catchments: median {table['NSE_2013'].median():.2f}\n")
    chosen = select(table)
    print(table.loc[chosen].round(2).to_string(), "\n")
    tested = pd.read_csv(RESULTS / "flood_2013_streamflow.csv", parse_dates=["Date"])
    titles = {
        g: f"{g}   NSE {table['NSE_2013'][g]:.2f} (2013), {table['NSE_2007_2020'][g]:.2f} (2007–2020)"
        for g in chosen
    }
    plot(tested, titles, ["predicted"], FIGURES / "flood_2013_test_catchments.png")

    ungauged = pd.read_csv(RESULTS / "ungauged_streamflow.csv.gz", parse_dates=["Date"])
    ungauged = ungauged[ungauged["Date"].dt.year == int(YEAR)]
    rows = {}
    for gauge, d in ungauged.groupby("gauge_id", sort=False):
        flood = d[d["Date"].between(*FLOOD)]
        rows[gauge] = {f"NSE {c}": nse(d["observed"], d[c]) for c in SERIES}
        rows[gauge] |= {f"peak {c}": flood[c].max() for c in ("observed", *SERIES)}
    scores = pd.DataFrame(rows).T
    print(scores.round(2).to_string())
    titles = {g: f"{g}, {REGIME_OF[g]}   NSE {scores['NSE predicted'][g]:.2f} (2013)" for g in UNGAUGED}
    plot(ungauged, titles, list(SERIES), FIGURES / "flood_2013_ungauged.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workbook", type=Path)
    main(parser.parse_args().workbook)
