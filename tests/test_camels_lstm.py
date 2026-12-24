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
        load_trained_model(tmp_path / "nowhere")
