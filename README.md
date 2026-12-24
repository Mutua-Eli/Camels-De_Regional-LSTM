# Regional LSTM for Streamflow Prediction in Germany

[![CI](https://github.com/Eli-M-tech/Camels-De_Regional-LSTM/actions/workflows/ci.yml/badge.svg)](https://github.com/Eli-M-tech/Camels-De_Regional-LSTM/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

Conventional rainfall–runoff models are calibrated one river basin at a time, which limits their use where discharge is not measured. This project trains a single regional LSTM network that predicts next-day discharge (mm/day) from the previous 365 days of precipitation and temperature. It is tested on 492 German catchments from CAMELS-DE and on 10 more that were left out of training to represent ungauged basins.

![Observed and predicted streamflow in 2013 for ten catchments left out of training](docs/figures/ungauged_observed_vs_predicted.png)

## Key results

### Test period, 492 catchments

Nash-Sutcliffe efficiency (NSE; 1 is perfect). This model is scored on 2007–2020; the published CAMELS-DE benchmark scores cover 2000–2020:

| Model | Median | 25 %–75 % | Mean | Worst | Best |
|---|---|---|---|---|---|
| This model: precipitation and temperature, 128 units | 0.60 | 0.48–0.67 | 0.36 | −14.69 | 0.83 |
| LSTM, benchmark | 0.86 | 0.81–0.90 | 0.83 | −0.27 | 0.96 |
| HBV, benchmark | 0.75 | 0.66–0.81 | 0.71 | −0.45 | 0.92 |

![Distribution of NSE over 492 catchments for this model and both benchmarks](docs/figures/nse_vs_benchmarks.png)

Rerunning the weights in `models/` on all 492 catchments gives the same summary as the original notebook (median 0.599). Scores for each catchment are in [results/test_scores.csv](results/test_scores.csv).

### Ten ungauged catchments, two per hydrological regime

The network never saw data from these catchments. Over all ten, the median NSE against observed flow in 2007–2020 is 0.54, against 0.82 for the LSTM benchmark and 0.75 for HBV on the same days.

![Mean NSE and KGE by hydrological regime](docs/figures/ungauged_scores_by_regime.png)

| Regime | Catchments | NSE of this model |
|---|---|---|
| Alpine snow/melt dominated | DE213450, DE210720 | 0.59, 0.32 |
| Pluvial / mixed alpine | DE213560, DE110570 | 0.55, 0.86 |
| Pluvial lowland | DEA11090, DE214090 | 0.53, 0.72 |
| Groundwater dominated | DE411220, DE810570 | 0.19, 0.42 |
| Flashy upland | DEA10160, DEA10630 | 0.61, 0.52 |

- **Volumes are too low.** The median bias is −28 %, and large flood peaks are strongly underestimated.
- **Groundwater-dominated catchments are hardest.** Their observed flow changes slowly, but the model responds sharply to each rainfall.
- **The comparison favours the benchmarks.** Both used flow records from these ten catchments: HBV was calibrated for each catchment, and the benchmark LSTM was trained on all catchments together.

All scores are in [results/ungauged_scores.csv](results/ungauged_scores.csv).

### The June 2013 floods

In 348 of the 489 test catchments with complete flood records, the highest flow of 2013 fell between 25 May and 20 June. The figure shows the six with the best test scores among those where the flood ranks in the ten highest daily flows on record:

![Observed and predicted streamflow in 2013 for six high-scoring flood catchments](docs/figures/flood_2013_test_catchments.png)

The model times the flood well: the predicted peak falls within one day of the observed one in all six, and in 85 % of the 348. Its size is the weakness. In five of the six it is only 53–68 % of the observed one; in DE110060 it is 50 % too high. These are the best cases: over all 348 catchments the median is 58 %, and the median NSE for 2013 in all 489 is 0.57.

The same year in six of the ungauged catchments, with both benchmarks:

![Observed and predicted streamflow in 2013 for six ungauged catchments, with both benchmarks](docs/figures/flood_2013_ungauged.png)

At DE213450 all three models miss most of the flood peak of 75 mm/day: this model reaches 24, HBV 36 and the LSTM benchmark 42. Scores for each test catchment are in [results/flood_2013_scores.csv](results/flood_2013_scores.csv).

### Limitations and recommendations

The model is useful in most catchments but stays below both benchmarks, and it performs poorly in a few, which lowers the mean. Likely reasons, and priorities for further work:

- **Expand the inputs.** The benchmark LSTM also uses radiation, minimum and maximum temperature, the spatial variation of rainfall and static catchment attributes. Without attributes, this network cannot tell catchments apart and learns one average response.
- **Standardise per catchment.** Global standardisation can hide the discharge variability of small or atypical catchments. Plain mean squared error also gives most weight to catchments with high flow; the benchmark averages its loss by catchment.
- **Improve flood peaks.** Check that extreme events are fairly spread over the training and validation periods.
- **Separate regulated rivers.** Score catchments with and without dams and reservoirs separately, because regulation is hard for any rainfall–runoff model.
- **Use the rainfall of the day itself.** Each prediction uses the previous 365 days only.
- **Validate on more data.** Validation uses 100 batches (12,800 days) from a few randomly chosen catchments per epoch, so the comparison between 64, 96 and 128 units is noisy. Training on a data set of this size is computationally demanding, which limits such experiments.

## Quick start

```bash
git clone https://github.com/Eli-M-tech/Camels-De_Regional-LSTM.git
cd Camels-De_Regional-LSTM
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -e ".[dev]"
pytest
python scripts/smoke_test_notebooks.py    # runs both notebooks on synthetic data, about 1 minute
```

Repeat the ungauged scores and the 2013 flood figures, using the data in the repository:

```bash
python scripts/evaluate_ungauged.py
python scripts/plot_flood_2013.py       # hydrographs of the 2013 floods
```

To run the notebooks on real data, put the files listed in [data/README.md](data/README.md) in `data/`, or point `CAMELS_LSTM_DATA` to their folder, then open the notebooks:

```bash
pip install jupyterlab
jupyter lab notebooks/
```

| Notebook | Purpose |
|---|---|
| `01_regional_lstm_training.ipynb` | Train or load 64, 96 and 128 units, choose by validation loss, evaluate and compare |
| `02_ungauged_prediction.ipynb` | Apply the chosen network to 10 catchments and export the hydrographs |

The notebooks keep the outputs of the original runs. Notebook 02 was rerun with the exact training statistics; the original run used slightly different ones, which changed the median NSE by less than 0.01.

## Methods

### 1. Data selection

CAMELS-DE has daily series for 1,582 catchments from 1951 to 2020. Catchments with at least 80 % of their discharge record were kept:

| Hydrological regime | Dominant response | All | Kept | Share |
|---|---|---|---|---|
| Alpine snow/melt dominated | Snowmelt | 497 | 207 | 41.6 % |
| Pluvial / mixed alpine | Rainfall and snow | 235 | 134 | 57.0 % |
| Pluvial lowland | Rainfall | 415 | 66 | 15.9 % |
| Groundwater dominated | Baseflow | 190 | 22 | 11.6 % |
| Flashy upland | Rapid runoff | 245 | 73 | 29.8 % |
| **Total** | | **1,582** | **502** | **31.7 %** |

Regimes were assigned by location. The two catchments with the best records in each regime were set aside as ungauged, which leaves **492 for training, validation and testing**. The records of the ten are complete, except in the groundwater regime (95 % and 82 %).

Outliers were kept, because the largest values are real floods: four of the five highest daily rainfalls fall on 12 August 2002, during the 2002 floods in Germany.

### 2. Split and standardisation

| Period | Years | Length |
|---|---|---|
| Training | 1951–1991 | 41 years |
| Validation | 1992–2005 | 14 years |
| Testing | 2006–2020 | 15 years |

The first 365 days of each period only serve as input, so test scores start in 2007. Precipitation, temperature and discharge are standardised with the mean and standard deviation of the training period over all catchments.

### 3. Input selection

Discharge was correlated with earlier precipitation and temperature in each catchment, using the training period only, and averaged over the 492 catchments. The correlation with precipitation falls from 0.391 after one day to 0.125 after nine. With temperature it strengthens from −0.175 to −0.285 over 29 days, which points to a slow, seasonal influence and supports a long input window.

![Mean correlation of discharge with earlier precipitation and temperature](docs/figures/lag_correlations.png)

### 4. Network and training

```text
365 days × (P, T), standardised  →  LSTM (64 / 96 / 128 units)  →  Dense(1)  →  Q on the next day (mm/day)
```

Windows are built for each catchment separately, so none crosses from one catchment to another. Training uses Adam with a learning rate of 0.001, mean squared error as the loss, mean absolute error as an extra metric, batches of 128 and up to 50 epochs of 1,000 batches. It stops after 5 epochs without improvement and restores the best weights.

| Hidden units | Lowest validation loss (MSE, standardised) |
|---|---|
| 64 | 0.0730 |
| 96 | 0.1903 |
| **128, selected** | **0.0285** |

### 5. Evaluation

NSE, Kling-Gupta efficiency (KGE, 2012 version) and percent bias (PBIAS) are calculated for each catchment in mm/day and compared with the published CAMELS-DE benchmarks: a regional LSTM and HBV, a conceptual model calibrated for each catchment.

## Repository structure

```text
├── notebooks/           training and prediction
├── src/camels_lstm/     settings, sequences, network, metrics
├── scripts/             data checks and preparation, ungauged evaluation, notebook smoke test
├── models/              trained weights, 128 units
├── results/             scores, lag correlations, 2013 floods and the ungauged streamflow series
├── tests/
├── data/README.md       files the notebooks expect
└── docs/figures/
```

## Data and trained weights

The trained 128-unit network and all data for the ten ungauged catchments are in this repository, so notebook 02 runs as it is. The daily series of the 492 catchments are too large for git. With a workbook of those series, the checks are repeated and the input files created by:

```bash
python scripts/check_data.py CAMELS_Input_Catchments.xlsx      # completeness, extremes, lag correlations
python scripts/prepare_data.py CAMELS_Input_Catchments.xlsx data/
```

File names and formats are in [data/README.md](data/README.md). The series in `results/` and `data/Ungauged_Catchments.xlsx` come from CAMELS-DE ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), except the column `predicted`.

## Reference

Loritz, R. et al. (2024), *CAMELS-DE: hydro-meteorological time series and attributes for 1582 catchments in Germany*, Earth System Science Data 16, 5625–5642, [doi:10.5194/essd-16-5625-2024](https://doi.org/10.5194/essd-16-5625-2024).
