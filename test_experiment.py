"""Проверки правила тревог, расстановки эпизодов и чисел из курсовой работы.

Запуск: python -m pytest test_experiment.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import experiment as ex

DATA = Path(__file__).parent / "data" / "telemetry_5min.csv"


@pytest.fixture(scope="module")
def bins():
    return ex.load_bins(DATA)[0]


@pytest.fixture(scope="module")
def detectors(bins):
    return ex.Detectors(bins)


def flags(*values):
    return pd.Series(values, index=pd.date_range("2020-01-01", periods=len(values), freq="5min"), dtype="boolean")


def test_alarm_needs_two_exceedances_in_a_row():
    assert ex.events(flags(True, False, True, False, True)) == []
    assert len(ex.events(flags(False, True, True, True))) == 1


def test_alarm_closes_after_two_quiet_intervals():
    one_gap = flags(True, True, False, True, True)
    two_gaps = flags(True, True, False, False, True, True)
    assert len(ex.events(one_gap)) == 1
    assert len(ex.events(two_gaps)) == 2


def test_gap_in_data_resets_the_counter():
    assert ex.events(flags(True, pd.NA, True)) == []


def test_random_episodes_do_not_overlap(bins):
    _, second = ex.split_points(len(bins))
    rng = np.random.default_rng(0)
    for _ in range(50):
        starts = ex.random_starts(bins, second, rng)
        assert len(starts) == ex.EPISODES
        assert min(np.diff(starts)) >= len(ex.PROFILE) + ex.GAP
        assert starts[0] >= second and starts[-1] + len(ex.PROFILE) <= len(bins)


def test_trial_marks_exactly_the_injected_intervals(bins):
    trial = ex.make_trial(bins, ex.SCENARIOS["drift"])
    assert int(trial.truth.sum()) == ex.EPISODES * len(ex.PROFILE)
    changed = (trial.test["humidity"] - bins["humidity"].loc[trial.test.index]).abs() > 1e-9
    assert changed.sum() == trial.truth.sum()
    assert (trial.test["temp"] == bins["temp"].loc[trial.test.index]).all()


def test_knn_decision_function_is_score_minus_threshold(detectors):
    sample = detectors.scaler.transform(detectors.calibration.head(20))
    knn = detectors.knn
    assert np.allclose(knn.decision_function(sample), knn.score_samples(sample) - knn.threshold_)


@pytest.mark.parametrize("method, f1, episodes, outside", [
    (ex.FOREST, 0.673, 5, 1), (ex.TEMP, 0.857, 6, 0), (ex.KNN, 0.777, 6, 1)])
def test_heating_results_match_the_paper(bins, detectors, method, f1, episodes, outside):
    trial = ex.make_trial(bins, ex.SCENARIOS["heating"])
    _, _, results = ex.evaluate_all(detectors, trial)
    result = results[method]
    assert result["f1"] == pytest.approx(f1, abs=5e-4)
    assert sum(t is not None for t in result["event_starts"]) == episodes
    assert result["opens_outside_events"] == outside


def test_thresholds_match_the_paper(detectors):
    thresholds = detectors.thresholds()
    assert thresholds[ex.TEMP] == pytest.approx(23.24)
    assert thresholds[ex.FOREST] == pytest.approx(0.61636, abs=5e-6)


def test_temperature_rule_is_blind_to_humidity_drift(bins, detectors):
    trial = ex.make_trial(bins, ex.SCENARIOS["drift"])
    _, _, results = ex.evaluate_all(detectors, trial)
    assert results[ex.TEMP]["tp"] == 0
