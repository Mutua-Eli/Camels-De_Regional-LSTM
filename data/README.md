# Input files

Only `Ungauged_Catchments.xlsx` is in git; the other files are too large. Put them here, or set `CAMELS_LSTM_DATA` to a folder that holds them all.

| File | Contents |
|---|---|
| `Training_Features_Standardized_INPUT.csv` | `Date, Catchment_ID, P, T`, standardised |
| `Training_Features_Standardized_TARGET.csv` | `Date, Catchment_ID, Q`, standardised |
| `Validation_…_INPUT.csv`, `Validation_…_TARGET.csv` | the same for the validation period |
| `Testing_…_INPUT.csv`, `Testing_…_TARGET.csv` | the same for the test period |
| `CAMELS_DE_simulation_benchmark.csv` | published benchmark scores (`gauge_id, NSE_lstm, NSE_hbv`) |
| `Ungauged_Catchments.xlsx` | sheets `Precipitation` and `Temperature`: `Date` and one column per catchment, in mm/day and °C |
| `LSTM128_P_T.keras` (optional, here or in `results/`) | your own trained network; without it, the one in `models/` is used |

The first six are written by the preparation script, which takes two to three minutes and needs about 1.3 GB of disk space:

```bash
python scripts/prepare_data.py CAMELS_Input_Catchments.xlsx data/
```

The workbook has the sheets `Discharge`, `Precipitation` and `Temperature`, each with a date column and one column per catchment (mm/day, mm/day, °C). The series come from the CAMELS-DE dataset ([Zenodo](https://doi.org/10.5281/zenodo.13837553)). Notebook 01 also needs its 64- and 96-unit networks in `results/`, or `RETRAIN_MODELS = True`.

`python scripts/make_synthetic_data.py some_folder` writes small synthetic files with the same layout, for testing only.
