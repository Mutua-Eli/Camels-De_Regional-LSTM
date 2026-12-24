# Regional LSTM for Streamflow Prediction in Germany

[![CI](https://github.com/Eli-M-tech/Camels-De_Regional-LSTM/actions/workflows/ci.yml/badge.svg)](https://github.com/Eli-M-tech/Camels-De_Regional-LSTM/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

Many rivers have no discharge records, so their flow must be estimated from weather data and from what is learned in other catchments. This project trains a single LSTM network on daily rainfall and temperature from German catchments in the CAMELS-DE dataset, evaluates it on 492 catchments, and predicts 10 more catchments that were left out of training.

![Observed and predicted streamflow in 2013 for ten catchments left out of training](docs/figures/ungauged_observed_vs_predicted.png)

## Key results

### Test period, 492 catchments

Nash-Sutcliffe efficiency (NSE; 1 is perfect). This model is scored on 2007–2020; the published CAMELS-DE benchmark scores cover 2000–2020:

| Model | Median | 25 %–75 % | Mean |
|---|---|---|---|
| This model: rainfall and temperature, 128 units | 0.60 | 0.48–0.67 | 0.36 |
| HBV, benchmark | 0.75 | 0.66–0.81 | 0.71 |
| LSTM, benchmark | 0.86 | 0.81–0.90 | 0.83 |

Rerunning the weights in `models/` on all 492 catchments gives the same summary as the original notebook (median 0.599). Scores for each catchment are in [results/test_scores.csv](results/test_scores.csv).

### Ten ungauged catchments

The network never saw data from these catchments. Median scores against observed flow, 2007–2020:

| Model | Median NSE | Range |
|---|---|---|
| This model | 0.54 | 0.19–0.86 |
| HBV, benchmark | 0.75 | 0.42–0.86 |
| LSTM, benchmark | 0.82 | 0.68–0.94 |

- **Volumes are too low.** The median bias is −28 %, and large flood peaks are strongly underestimated.
- **Slow catchments are hard.** In DE411220 and DE810570 the observed flow changes slowly, but the model responds sharply to each rainfall.
- **The comparison favours the benchmarks.** Both used flow records from these ten catchments: HBV was calibrated for each catchment, and the benchmark LSTM was trained on all catchments together.

Scores for each catchment are in [results/ungauged_scores.csv](results/ungauged_scores.csv).

### Limitations

The model is useful in most catchments but stays below both benchmarks, and it performs poorly in a few (lowest NSE −14.7, which lowers the mean). Likely reasons, and priorities for further work:

- **Fewer inputs.** The benchmark LSTM also uses radiation, minimum and maximum temperature, the spatial variation of rainfall and static catchment attributes. Without attributes, this network cannot tell catchments apart and learns one average response.
- **Loss function.** Plain mean squared error gives most weight to catchments with high flow. The benchmark uses a loss averaged by catchment.
- **Forcing stops the day before.** Each prediction uses the previous 365 days but not the rainfall of the day itself.
- **Little validation data per epoch.** Validation uses 100 batches (12,800 days) taken from a few randomly chosen catchments, so the comparison between 64, 96 and 128 units is noisy.

## Quick start

```bash
git clone https://github.com/Eli-M-tech/Camels-De_Regional-LSTM.git
cd Camels-De_Regional-LSTM
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -e ".[dev]"
pytest
python scripts/smoke_test_notebooks.py    # runs both notebooks on synthetic data, about 1 minute
```

Compare the ungauged predictions with observations, using the data in the repository:

```bash
python scripts/evaluate_ungauged.py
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

```text
365 days × (P, T), standardised  →  LSTM (64 / 96 / 128 units)  →  Dense(1)  →  Q on the next day (mm/day)
```

Training uses 1951–1991, validation 1992–2005 and testing 2007–2020, with 2006 as the lead-in year. The training period was recovered from the stored scaling statistics; the validation years are inferred from the periods on either side.

Adam with a learning rate of 0.001, mean squared error, batches of 128, up to 50 epochs of 1,000 batches, and early stopping after 5 epochs without improvement.

## Repository structure

```text
├── notebooks/           training and prediction
├── src/camels_lstm/     settings, sequences, network, metrics
├── scripts/             data preparation, ungauged evaluation, notebook smoke test
├── models/              trained weights, 128 units
├── results/             scores and the ungauged streamflow series
├── tests/
├── data/README.md       files the notebooks expect
└── docs/figures/
```

## Data and trained weights

The trained 128-unit network and all data for the ten ungauged catchments are in this repository, so notebook 02 runs as it is. The daily series of the 492 catchments are too large for git. With a workbook of those series, the input files are created by:

```bash
python scripts/prepare_data.py CAMELS_Input_Catchments.xlsx data/
```

File names and formats are in [data/README.md](data/README.md). The series in `results/` and `data/Ungauged_Catchments.xlsx` come from CAMELS-DE ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)), except the column `predicted`.

## Reference

Loritz, R. et al. (2024), *CAMELS-DE: hydro-meteorological time series and attributes for 1582 catchments in Germany*, Earth System Science Data 16, 5625–5642, [doi:10.5194/essd-16-5625-2024](https://doi.org/10.5194/essd-16-5625-2024).
