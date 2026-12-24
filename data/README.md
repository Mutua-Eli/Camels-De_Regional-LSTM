# Input files

None of these files is in git. Put them here, or set `CAMELS_LSTM_DATA` to their folder.

| File | Contents |
|---|---|
| `Training_Features_Standardized_INPUT.csv` | `Date, Catchment_ID, P, T`, standardised |
| `Training_Features_Standardized_TARGET.csv` | `Date, Catchment_ID, Q`, standardised |
| `Validation_…_INPUT.csv`, `Validation_…_TARGET.csv` | the same for the validation period |
| `Testing_…_INPUT.csv`, `Testing_…_TARGET.csv` | the same for the test period |
| `CAMELS_DE_simulation_benchmark.csv` | published benchmark scores (`gauge_id, NSE_lstm, NSE_hbv`) |
| `Ungauged_Catchments.xlsx` | sheets `Precipitation` and `Temperature`: `Date` and one column per catchment, in mm/day and °C |
| `LSTM128_P_T.keras` (here or in `results/`) | trained network, written by notebook 01 |

The first seven come from the CAMELS-DE dataset ([Zenodo](https://doi.org/10.5281/zenodo.13837553)) after a preparation step that is not part of this repository. The means and standard deviations it used are in `src/camels_lstm/config.py`.

`python scripts/make_synthetic_data.py some_folder` writes small synthetic files with the same layout, for testing only.
