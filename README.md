# Regional LSTM for Streamflow Prediction in Germany

[![CI](https://github.com/Eli-M-tech/RNN/actions/workflows/ci.yml/badge.svg)](https://github.com/Eli-M-tech/RNN/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)

Many rivers have no discharge records, so their flow must be estimated from weather data and from what is learned in other catchments. This project trains a single LSTM network on daily rainfall and temperature from German catchments in the CAMELS-DE dataset, evaluates it on 492 catchments, and applies it to 10 catchments treated as ungauged.

![Predicted hydrographs for ten catchments treated as ungauged, 2013](docs/figures/ungauged_hydrographs_2013.png)

## Key results

Nash-Sutcliffe efficiency (NSE; 1 is perfect) over the 492 test catchments, against the published CAMELS-DE benchmarks:

| Model | Median | 25 %–75 % | Mean |
|---|---|---|---|
| This model: rainfall and temperature, 128 units | 0.60 | 0.48–0.67 | 0.36 |
| HBV, benchmark | 0.75 | 0.66–0.81 | 0.71 |
| LSTM, benchmark | 0.86 | 0.81–0.90 | 0.83 |

The model is useful in most catchments but stays below both benchmarks, and it performs poorly in a few (lowest NSE −14.7, which lowers the mean). Likely reasons, and priorities for further work:

- **No catchment attributes.** The network cannot tell catchments apart, so it learns one average response.
- **Forcing stops the day before.** Each prediction uses the previous 365 days but not the rainfall of the day itself.
- **Little validation data per epoch.** Validation uses 100 batches (12,800 days) taken from a few randomly chosen catchments, so the comparison between 64, 96 and 128 units is noisy.

The predictions for the 10 ungauged catchments have not been compared with observations.

## Quick start

```bash
git clone https://github.com/Eli-M-tech/RNN.git
cd RNN
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -e ".[dev]"
pytest
python scripts/smoke_test_notebooks.py    # runs both notebooks on synthetic data, about 1 minute
```

To work with real data, put the files listed in [data/README.md](data/README.md) in `data/`, or point `CAMELS_LSTM_DATA` to their folder, then open the notebooks:

```bash
pip install jupyterlab
jupyter lab notebooks/
```

| Notebook | Purpose |
|---|---|
| `01_regional_lstm_training.ipynb` | Train or load 64, 96 and 128 units, choose by validation loss, evaluate and compare |
| `02_ungauged_prediction.ipynb` | Apply the chosen network to 10 catchments and export the hydrographs |

The notebooks keep the outputs of the original runs, which used the full data. **The prepared data and trained weights are not in this repository**, so these results cannot be reproduced from it alone.

## Methods

```text
365 days × (P, T), standardised  →  LSTM (64 / 96 / 128 units)  →  Dense(1)  →  Q on the next day (mm/day)
```

Adam with a learning rate of 0.001, mean squared error, batches of 128, up to 50 epochs of 1,000 batches, and early stopping after 5 epochs without improvement.

## Repository structure

```text
├── notebooks/           training and prediction
├── src/camels_lstm/     settings, sequences, network, metrics
├── scripts/             synthetic data and notebook smoke test
├── tests/
├── data/README.md       files the notebooks expect
└── docs/figures/
```

## Data and trained weights

The code and tests run without any download. To reproduce the reported results you also need:

| Purpose | Files |
|---|---|
| Ungauged predictions | trained weights and `Ungauged_Catchments.xlsx` |
| Evaluation on 492 catchments | trained weights, the two testing files and the benchmark file |
| Training from scratch | the training and validation files |

File names and formats are in [data/README.md](data/README.md).

## Reference

Loritz, R. et al. (2024), *CAMELS-DE: hydro-meteorological time series and attributes for 1582 catchments in Germany*, Earth System Science Data 16, 5625–5642, [doi:10.5194/essd-16-5625-2024](https://doi.org/10.5194/essd-16-5625-2024).
