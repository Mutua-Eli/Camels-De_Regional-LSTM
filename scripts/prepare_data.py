"""Write the six standardised input files of notebook 01 from one workbook of daily series.

The workbook has the sheets Discharge, Precipitation and Temperature. Each holds a
date column followed by one column per catchment, in mm/day, mm/day and deg C.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from camels_lstm.config import CATCHMENT_COL, PERIODS, STATS

SHEETS = {"P": "Precipitation", "T": "Temperature", "Q": "Discharge"}


def read_series(workbook: Path) -> dict[str, pd.DataFrame]:
    """One table per variable, all with the same dates and catchments."""
    series = {}
    for variable, sheet in SHEETS.items():
        table = pd.read_excel(workbook, sheet_name=sheet, engine="calamine", index_col=0)
        table.index = pd.DatetimeIndex(table.index, name="Date")
        series[variable] = table.astype(float)
    reference = series["Q"]
    for variable, table in series.items():
        if not table.index.equals(reference.index) or set(table) != set(reference):
            raise ValueError(f"{SHEETS[variable]}: dates or catchments differ from Discharge")
        series[variable] = table[reference.columns]
    return series


def training_statistics(series: dict[str, pd.DataFrame]) -> dict[str, tuple[float, float]]:
    """Mean and standard deviation over the training days with observed discharge."""
    first, last = PERIODS["Training"]
    observed = series["Q"].loc[first:last].notna().to_numpy()
    stats = {}
    for variable, table in series.items():
        values = table.loc[first:last].to_numpy()[observed]
        stats[variable] = (float(np.nanmean(values)), float(np.nanstd(values)))
    return stats


def long_table(series, stats, variables, first, last) -> pd.DataFrame:
    columns = {
        v: ((series[v].loc[first:last] - stats[v][0]) / stats[v][1]).to_numpy().ravel(order="F")
        for v in variables
    }
    dates = series["Q"].loc[first:last].index.strftime("%Y-%m-%d")
    names = series["Q"].columns
    ids = {"Date": np.tile(dates, len(names)), CATCHMENT_COL: np.repeat(names, len(dates))}
    return pd.DataFrame(ids | columns)


def main(workbook: Path, out: Path) -> None:
    series = read_series(workbook)
    stats = training_statistics(series)
    for variable, (mean, std) in stats.items():
        print(f"{variable}: mean {mean:.6f}, std {std:.6f}")
    if not all(np.allclose(stats[v], STATS[v], rtol=1e-6) for v in STATS):
        print("These differ from STATS in config.py: update it before you train or predict.")
    out.mkdir(parents=True, exist_ok=True)
    for period, (first, last) in PERIODS.items():
        for kind, variables in (("INPUT", ["P", "T"]), ("TARGET", ["Q"])):
            path = out / f"{period}_Features_Standardized_{kind}.csv"
            long_table(series, stats, variables, first, last).to_csv(path, index=False, float_format="%.6f")
            print("wrote", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workbook", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    main(args.workbook, args.out)
