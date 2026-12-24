import numpy as np
import pandas as pd
import pytest

from camels_lstm.config import STATS, data_dir, standardize, unstandardize
from camels_lstm.data import build_catchment_arrays, make_windows, sequence_generator, valid_samples
from camels_lstm.metrics import kge, nse, pbias


def tables(days=12):
    dates = pd.date_range("2000-01-01", periods=days).strftime("%Y-%m-%d")
    frames = [
        pd.DataFrame({"Date": dates, "Catchment_ID": c, "P": base + np.arange(days), "T": 1.0})
        for c, base in (("a", 0), ("b", 100))
    ]
    inputs = pd.concat(frames, ignore_index=True)
    targets = inputs[["Date", "Catchment_ID"]].assign(Q=inputs["P"] * 10)
    return inputs, targets


def test_window_predicts_the_following_day():
    X = np.arange(20, dtype=np.float32).reshape(10, 2)
    w = make_windows(X, 4)
    assert w.shape == (6, 4, 2)
    np.testing.assert_array_equal(w[0], X[:4])
    np.testing.assert_array_equal(w[-1], X[5:9])
    assert make_windows(X, 10).shape == (0, 10, 2)


def test_catchments_are_aligned_by_date():
    inputs, targets = tables()
    arrays = build_catchment_arrays(inputs, targets.drop(index=3))  # one missing day in "a"
    X, Q = arrays["a"]
    assert np.isnan(Q[3])
    ok = ~np.isnan(Q)
    np.testing.assert_allclose(Q[ok], X[ok, 0] * 10)
    assert list(arrays) == ["a", "b"]


def test_missing_values_are_skipped():
    X = np.ones((10, 2), np.float32)
    Q = np.arange(10, dtype=np.float32)
    X[2, 0], Q[9] = np.nan, np.nan
    _, targets = valid_samples(X, Q, 3)
    np.testing.assert_array_equal(targets, [6, 7, 8])


def test_generator_never_mixes_catchments():
    arrays = build_catchment_arrays(*tables())
    gen = sequence_generator(arrays, 5, np.random.default_rng(0))
    for _ in range(50):
        window, target = next(gen)
        assert target == pytest.approx((window[-1, 0] + 1) * 10)


def test_generator_fails_instead_of_hanging():
    with pytest.raises(ValueError, match="window"):
        next(sequence_generator(build_catchment_arrays(*tables()), 365))


def test_metrics():
    obs = np.array([1.0, 2.0, 3.0, np.nan, 5.0])
    assert nse(obs, obs) == 1 and kge(obs, obs) == pytest.approx(1) and pbias(obs, obs) == 0
    assert nse(obs, np.full(5, np.nanmean(obs))) == pytest.approx(0)
    assert pbias(obs, obs * 1.1) == pytest.approx(10)
    assert kge(obs, obs * 1.1) == pytest.approx(0.9)
    assert np.isnan(nse([2, 2], [1, 3])) and np.isnan(kge([], []))


def test_standardisation_round_trip():
    x = np.array([0.0, 1.5, 20.0])
    for name in STATS:
        np.testing.assert_allclose(unstandardize(standardize(x, name), name), x, atol=1e-12)


def test_data_dir_can_be_set(monkeypatch, tmp_path):
    monkeypatch.setenv("CAMELS_LSTM_DATA", str(tmp_path))
    assert data_dir() == tmp_path


def test_model_saves_loads_and_marks_gaps(tmp_path):
    pytest.importorskip("tensorflow")
    from camels_lstm.model import build_model, load_trained_model, predict_discharge

    build_model(4, window=5).save(tmp_path / "LSTM128_P_T.keras")
    model = load_trained_model(tmp_path)
    X = np.random.default_rng(0).normal(size=(12, 2)).astype(np.float32)
    X[0, 0] = np.nan
    q = predict_discharge(model, X, window=5)
    assert q.shape == (7,)
    assert np.isnan(q[0]) and np.isfinite(q[1:]).all()
    with pytest.raises(FileNotFoundError):
        load_trained_model(tmp_path, "unknown.keras")


def test_shipped_weights_load_and_predict(tmp_path):
    from camels_lstm.model import load_trained_model, predict_discharge

    model = load_trained_model(tmp_path)  # an empty folder: falls back to models/
    assert model.input_shape == (None, 365, 2)
    assert model.count_params() == 67201
    wet, dry = (np.tile(np.array([[standardize(p, "P"), standardize(8.0, "T")]]), (366, 1)) for p in (6, 0))
    assert predict_discharge(model, wet)[0] > predict_discharge(model, dry)[0] + 0.5


def test_shipped_ungauged_data_match_the_streamflow_series():
    from pathlib import Path

    root = Path(__file__).parents[1]
    book = pd.read_excel(root / "data" / "Ungauged_Catchments.xlsx", sheet_name=None, engine="calamine")
    series = pd.read_csv(root / "results" / "ungauged_streamflow.csv.gz")
    for sheet in ("Precipitation", "Temperature"):
        assert list(book[sheet].columns[1:]) == list(series["gauge_id"].unique())
        assert len(book[sheet]) - 365 == series["Date"].nunique()
        assert not book[sheet].isna().any(axis=None)


def test_ungauged_catchments_cover_five_regimes_and_are_not_in_the_test_set():
    from pathlib import Path

    results = Path(__file__).parents[1] / "results"
    held_out = pd.read_csv(results / "ungauged_scores.csv")
    assert (held_out["regime"].value_counts() == 2).all() and held_out["regime"].nunique() == 5
    tested = pd.read_csv(results / "test_scores.csv")
    names = tested.iloc[:, 0].astype(str).str.split("_").str[-1]
    assert len(names) == 492 and not set(names) & set(held_out["gauge_id"])


def test_preparation_standardises_with_the_training_period(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import prepare_data

    dates = pd.date_range("1990-01-01", "2006-12-31", name="Date")
    rng = np.random.default_rng(1)
    book = tmp_path / "book.xlsx"
    with pd.ExcelWriter(book) as writer:
        for sheet in ("Discharge", "Precipitation", "Temperature"):
            table = pd.DataFrame(rng.gamma(2, 1, (len(dates), 2)), dates, ["g_1", "g_2"])
            if sheet == "Discharge":
                table.iloc[3, 1] = np.nan
            table.to_excel(writer, sheet_name=sheet)
    prepare_data.main(book, tmp_path)
    inputs, target = (
        pd.read_csv(tmp_path / f"Training_Features_Standardized_{k}.csv") for k in ("INPUT", "TARGET")
    )
    assert len(inputs) == len(target) == 2 * 730
    used = target["Q"].notna()
    assert used.sum() == 2 * 730 - 1
    stats = pd.concat([inputs[["P", "T"]], target[["Q"]]], axis=1)[used].agg(
        ["mean", lambda c: c.std(ddof=0)]
    )
    np.testing.assert_allclose(stats, [[0, 0, 0], [1, 1, 1]], atol=1e-5)


def test_data_checks_find_the_lag_and_the_wettest_day():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    import check_data

    dates = pd.date_range("1951-01-01", "1953-12-31", name="Date")
    rain = pd.DataFrame(np.random.default_rng(2).gamma(1, 1, (len(dates), 2)), dates, ["x_A", "x_B"])
    rain.iloc[100, 1] = 99.0
    flow = rain.shift(3)
    series = {"P": rain, "T": rain, "Q": flow}
    assert check_data.completeness(series).round(4).tolist() == [round(1 - 3 / len(dates), 4)] * 2
    top = check_data.largest_rainfall(series, 1).iloc[0]
    assert (top["gauge"], top["P"]) == ("B", 99.0)
    correlations = check_data.lag_correlations(series).query("variable == 'P'").set_index("lag_days")
    assert correlations["mean_correlation"].idxmax() == 3
    assert correlations["mean_correlation"][3] == pytest.approx(1)


def test_flood_catchments_are_the_best_scores_among_rare_floods():
    import sys
    from pathlib import Path

    root = Path(__file__).parents[1]
    sys.path.insert(0, str(root / "scripts"))
    import plot_flood_2013

    table = pd.read_csv(root / "results" / "flood_2013_scores.csv", index_col="gauge_id")
    chosen = plot_flood_2013.select(table)
    series = pd.read_csv(root / "results" / "flood_2013_streamflow.csv")
    assert len(chosen) == 6 and chosen == list(series["gauge_id"].unique())
    for gauge, d in series.groupby("gauge_id"):
        assert len(d) == 365
        assert nse(d["observed"], d["predicted"]) == pytest.approx(table["NSE_2013"][gauge], abs=1e-3)

    dates = pd.date_range("2012-01-01", "2013-12-31")
    flow = pd.DataFrame({"a": 1.0, "b": 1.0}, index=dates)
    flow.loc["2013-06-02", "a"] = 9.0
    flow.loc["2013-02-01", "b"] = 9.0
    scores = plot_flood_2013.flood_table(flow, flow.loc["2013"] * 0.5, pd.Series({"a": 0.6, "b": 0.9}))
    assert scores.loc["a", ["observed_peak", "predicted_peak", "rank_on_record"]].tolist() == [9.0, 4.5, 1]
    assert plot_flood_2013.select(scores) == ["a"]
