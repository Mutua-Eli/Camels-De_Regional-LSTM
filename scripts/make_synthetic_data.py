"""Write a tiny SYNTHETIC data set with the file names and columns the notebooks expect.

It exists to test that the code runs. The numbers are random and say nothing
about CAMELS-DE catchments.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from camels_lstm.config import standardize

GAUGES = ["DEA10000", "DEA10040", "DEA10060"]
UNGAUGED = ["DE213450", "DE210720", "DE213560", "DE110570", "DEA11090",
            "DE214090", "DE411220", "DEA10160", "DE810570", "DEA10630"]  # fmt: skip
SPLITS = {"Training": "1951-01-01", "Validation": "1980-01-01", "Testing": "1990-01-01"}


def climate(rng: np.random.Generator, days: pd.DatetimeIndex) -> pd.DataFrame:
    """Random P and T, and Q from a linear reservoir fed by P minus a crude PET."""
    season = np.sin(2 * np.pi * (days.dayofyear.to_numpy() - 110) / 365.25)
    P = rng.gamma(0.4, 6.0, len(days))
    T = 8 + 9 * season + rng.normal(0, 2, len(days))
    storage, Q = 20.0, np.empty(len(days))
    for i, rain in enumerate(np.maximum(P - np.maximum(T, 0) * 0.12, 0)):
        storage += rain
        Q[i] = 0.05 * storage
        storage -= Q[i]
    return pd.DataFrame({"P": P, "T": T, "Q": Q})


def main(out: Path, days: int = 430) -> None:
    rng = np.random.default_rng(0)
    out.mkdir(parents=True, exist_ok=True)
    for split, start in SPLITS.items():
        dates = pd.date_range(start, periods=days)
        frames = []
        for gauge in GAUGES:
            frame = climate(rng, dates).apply(lambda col: standardize(col, col.name))
            frame.insert(0, "Catchment_ID", f"CAMELS_DE_hydromet_timeseries_{gauge}")
            frame.insert(0, "Date", dates.strftime("%Y-%m-%d"))
            frames.append(frame)
        table = pd.concat(frames, ignore_index=True)
        table.loc[5, "Q"] = np.nan  # observed records have gaps
        stem = out / f"{split}_Features_Standardized"
        table.drop(columns="Q").to_csv(f"{stem}_INPUT.csv", index=False)
        table.drop(columns=["P", "T"]).to_csv(f"{stem}_TARGET.csv", index=False)

    pd.DataFrame({"gauge_id": GAUGES, "NSE_lstm": 0.5, "NSE_hbv": 0.5}).to_csv(
        out / "CAMELS_DE_simulation_benchmark.csv", index=False
    )
    dates = pd.date_range("2012-01-01", "2013-12-31")
    data = {g: climate(rng, dates) for g in UNGAUGED}
    with pd.ExcelWriter(out / "Ungauged_Catchments.xlsx") as book:
        for sheet, var in (("Precipitation", "P"), ("Temperature", "T")):
            table = pd.DataFrame({"Date": dates, **{g: data[g][var] for g in UNGAUGED}})
            table.to_excel(book, sheet_name=sheet, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    main(parser.parse_args().out)
